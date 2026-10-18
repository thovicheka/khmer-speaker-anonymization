"""systems/a_en_openvoice/anonymize.py (A7): the wrapper around OpenVoice V2, without OpenVoice or its weights.

What is tested: target selection (must equal A2's), the ~20 s reference rule (Seed-VC v1's), and the wrapper's I/O
(any input → 16 kHz mono, per-utterance seeding, which embeddings go into convert()). The OpenVoice model itself is
replaced by a stand-in object with the same two methods; nothing here says anything about the real model's output.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from conftest import REPO, load_module, synth_speech

ov = load_module("a_en_openvoice_anon", "systems/a_en_openvoice/anonymize.py")   # no torch/openvoice at import


@pytest.fixture
def libri(tmp_path):
    """LibriSpeech-like tree with the 40 real test-clean speaker ids/genders (from A2's committed run log)."""
    log = json.loads((REPO / "results/a_en_knnvc/run_log.json").read_text())
    pool = {r["target"]: r["target_gender"] for r in log}
    d = tmp_path / "LibriSpeech"
    d.mkdir()
    (d / "SPEAKERS.TXT").write_text(";ID|SEX|SUBSET|MINUTES|NAME\n" + "".join(
        f"{s} | {g} | test-clean | 8.0 | x\n" for s, g in pool.items()) + "19 | F | train-clean-100 | 25 | y\n")
    old = (ov.LIBRI, ov.TARGET_DIR, dict(ov._se), ov._conv)
    ov.configure(librispeech_dir=str(d), target_dir=str(tmp_path / "targets"))
    yield d, log, pool
    ov.LIBRI, ov.TARGET_DIR, ov._conv = old[0], old[1], old[3]
    ov._se.clear()
    ov._se.update(old[2])


def test_openvoice_targets_equal_a2_targets(libri):
    _, log, pool = libri
    assert ov.pool_speakers() == dict(sorted(pool.items()))
    bad = [r["utt_id"] for r in log if ov.pick_target(r["utt_id"]) != r["target"]]
    assert not bad, bad[:5]


def test_openvoice_reference_is_first_20s_of_sorted_utterances(libri):
    d, _, _ = libri
    for ch in ("134686", "134691"):
        p = d / "test-clean" / "1089" / ch
        p.mkdir(parents=True)
        for i in range(3):
            sf.write(p / f"1089-{ch}-{i:04d}.flac", synth_speech(16000, 4.0, seed=i), 16000)
    ref = ov.reference("1089")
    info = sf.info(ref)
    assert (info.samplerate, info.channels, info.frames) == (16000, 1, 20 * 16000)
    first, _ = sf.read(sorted((d / "test-clean/1089").glob("*/*.flac"))[0], dtype="float32")
    np.testing.assert_allclose(sf.read(ref, dtype="float32")[0][: len(first)], first, atol=1 / 16384)
    with pytest.raises(FileNotFoundError):
        ov.reference("121")                                          # no audio for this speaker


class _StandIn:
    """Stand-in for ToneColorConverter (same method names). convert() returns the source resampled to 22.05 kHz plus
    torch noise scaled by tau, so seeding and tau are observable."""

    class _H:
        class data:                                                  # noqa: N801 (mirrors hps.data)
            sampling_rate = 22050
    hps = _H

    def __init__(self):
        self.calls = []

    def extract_se(self, paths):
        import torch
        info = sf.info(paths[0])
        self.calls.append(("extract_se", info.samplerate, info.channels))
        return torch.full((1, 256, 1), float(info.frames))

    def convert(self, audio_src_path, src_se, tgt_se, output_path=None, tau=0.3, message="default"):
        import torch
        from shared.io import load_audio
        self.calls.append(("convert", float(src_se.flatten()[0]), float(tgt_se.flatten()[0]), tau, output_path))
        x = load_audio(audio_src_path, sr=22050, normalize=False)
        return x + tau * 0.01 * torch.randn(len(x)).numpy()


@pytest.mark.parametrize("sr,channels", [(16000, 1), (44100, 2), (22050, 1)])
def test_openvoice_wrapper_io(libri, make_wav, tmp_path, sr, channels):
    pytest.importorskip("torch")
    import torch
    src = make_wav(sr, 2.0, channels)
    stand_in = _StandIn()
    ov._conv = stand_in
    ov._se.update({s: torch.full((1, 256, 1), -1.0) for s in ov.pool_speakers()})
    r = ov.anonymize(str(src), str(tmp_path / "a.wav"), utt_id="iany_x_1")
    assert r["target"] == ov.pick_target("iany_x_1") and r["target_gender"] in ("F", "M")
    info = sf.info(tmp_path / "a.wav")
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert abs(r["out_dur_ratio"] - 1.0) < 0.01
    n16 = int(np.ceil(sf.info(src).frames * 16000 / sr))
    # the source embedding comes from the 16 kHz mono input clip; the target embedding from the cache; tau 0.3
    assert stand_in.calls[0] == ("extract_se", 16000, 1)
    assert stand_in.calls[1] == ("convert", float(n16), -1.0, 0.3, None)
    ov.anonymize(str(src), str(tmp_path / "b.wav"), utt_id="iany_x_1")
    ov.anonymize(str(src), str(tmp_path / "c.wav"), item={"utt_id": "iany_x_2"})
    a, b, c = (sf.read(tmp_path / f"{n}.wav")[0] for n in "abc")
    assert np.array_equal(a, b)                                      # torch seeded per utterance
    assert not np.array_equal(a, c)


def test_openvoice_live_call_without_utt_id_is_seeded_from_audio(libri, make_wav, tmp_path):
    pytest.importorskip("torch")
    import torch
    ov._conv = _StandIn()
    ov._se.update({s: torch.zeros((1, 256, 1)) for s in ov.pool_speakers()})
    src = make_wav(44100, 1.5, 2)
    r1 = ov.anonymize(str(src), str(tmp_path / "a.wav"))
    r2 = ov.anonymize(str(src), str(tmp_path / "b.wav"))
    assert r1 == r2 and (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()
