"""systems/a_common/targets.py (shared pseudo-target rule) and the A8 CosyVoice wrapper, without CosyVoice or weights.

The CosyVoice model is replaced by a stand-in object with the same `inference_vc` / `sample_rate` interface; these tests
only cover target selection and the wrapper's I/O, nothing about the real model.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from conftest import REPO, load_module, synth_speech

from a_common import targets  # noqa: E402

cv = load_module("a_zh_cosyvoice_anon", "systems/a_zh_cosyvoice/anonymize.py")      # no torch/cosyvoice at import
ov = load_module("a_en_openvoice_anon", "systems/a_en_openvoice/anonymize.py")


@pytest.fixture
def libri(tmp_path):
    """LibriSpeech-like SPEAKERS.TXT with the 40 real test-clean ids/genders (from A2's committed run log)."""
    log = json.loads((REPO / "results/a_en_knnvc/run_log.json").read_text())
    pool = {r["target"]: r["target_gender"] for r in log}
    d = tmp_path / "LibriSpeech"
    d.mkdir()
    (d / "SPEAKERS.TXT").write_text(";ID|SEX|SUBSET|MINUTES|NAME\n" + "".join(
        f"{s} | {g} | test-clean | 8.0 | x\n" for s, g in pool.items()) + "19 | F | train-clean-100 | 25 | y\n")
    old = (cv.LIBRI, cv.REF_DIR, cv._model)
    cv.configure(librispeech_dir=str(d), ref_dir=str(tmp_path / "refs"))
    yield d, log, pool
    cv.LIBRI, cv.REF_DIR, cv._model = old


def test_shared_rule_reproduces_a2_targets(libri):
    d, log, pool = libri
    assert targets.pool_speakers(d) == dict(sorted(pool.items()))
    bad = [r["utt_id"] for r in log if targets.pick_target(r["utt_id"], None, d) != r["target"]]
    assert not bad, bad[:5]


def test_openvoice_and_cosyvoice_use_the_shared_rule(libri, tmp_path):
    d, log, _ = libri
    old = ov.LIBRI
    ov.configure(librispeech_dir=str(d))
    try:
        for r in log[:200]:
            assert ov.pick_target(r["utt_id"]) == r["target"]
    finally:
        ov.LIBRI = old
    assert cv.targets is targets and ov.targets is targets


def test_shared_reference_rule(tmp_path):
    lib = tmp_path / "LibriSpeech"
    for ch, n in (("134686", 2), ("134691", 4)):
        p = lib / "test-clean" / "1089" / ch
        p.mkdir(parents=True)
        for i in range(n):
            sf.write(p / f"1089-{ch}-{i:04d}.flac", synth_speech(16000, 6.0, seed=i), 16000)
    ref = targets.reference("1089", tmp_path / "refs", lib, seconds=20.0)
    info = sf.info(ref)
    assert (info.samplerate, info.channels, info.frames) == (16000, 1, 320000)
    files = sorted((lib / "test-clean/1089").glob("*/*.flac"))
    expected = np.concatenate([sf.read(f, dtype="float32")[0] for f in files[:4]])[:320000]  # 4 × 6 s ≥ 20 s
    np.testing.assert_allclose(sf.read(ref, dtype="float32")[0], expected, atol=1 / 16384)
    ref.write_bytes(b"cached")                                         # cached: not rebuilt
    assert targets.reference("1089", tmp_path / "refs", lib).read_bytes() == b"cached"


class _StandInCosyVoice:
    """Same interface as the release's CosyVoice object: sample_rate + inference_vc generator of {'tts_speech'}."""
    sample_rate = 22050

    def __init__(self):
        self.calls = []

    def inference_vc(self, source_speech_16k, prompt_speech_16k, stream=False, speed=1.0):
        import torch
        self.calls.append((tuple(source_speech_16k.shape), tuple(prompt_speech_16k.shape), stream, speed))
        n = int(round(source_speech_16k.shape[1] * self.sample_rate / 16000))
        y = 0.1 * torch.randn(1, n)                                    # observable seeding
        yield {"tts_speech": y[:, : n // 2]}                           # two chunks, as a generator may give
        yield {"tts_speech": y[:, n // 2:]}


@pytest.fixture
def stand_in(libri, monkeypatch):
    pytest.importorskip("torch")
    import torch
    d, _, pool = libri
    for spk in pool:                                                   # fake 20 s prompts already cached
        p = cv.REF_DIR / f"{spk}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, synth_speech(16000, 20.0, seed=int(spk) % 97), 16000, subtype="PCM_16")
    monkeypatch.setattr(cv, "_load_prompt", lambda path: torch.from_numpy(sf.read(path, dtype="float32")[0])[None])
    m = _StandInCosyVoice()
    cv._model = m
    return m


@pytest.mark.parametrize("sr,channels", [(16000, 1), (44100, 2), (22050, 1)])
def test_cosyvoice_wrapper_io(stand_in, make_wav, tmp_path, sr, channels):
    src = make_wav(sr, 2.0, channels)
    r = cv.anonymize(str(src), str(tmp_path / "a.wav"), utt_id="iany_x_1")
    assert r["target"] == targets.pick_target("iany_x_1", None, cv.LIBRI)
    assert r["target_gender"] in ("F", "M") and abs(r["out_dur_ratio"] - 1.0) < 0.01
    info = sf.info(tmp_path / "a.wav")
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    n16 = int(np.ceil(sf.info(src).frames * 16000 / sr))
    assert stand_in.calls[0] == ((1, n16), (1, 320000), False, 1.0)   # 16 kHz source, 20 s prompt, release defaults
    cv.anonymize(str(src), str(tmp_path / "b.wav"), utt_id="iany_x_1")
    cv.anonymize(str(src), str(tmp_path / "c.wav"), item={"utt_id": "iany_x_2"})
    a, b, c = (sf.read(tmp_path / f"{n}.wav")[0] for n in "abc")
    assert np.array_equal(a, b) and not np.array_equal(a, c)         # torch seeded per utterance


def test_cosyvoice_rejects_inputs_over_30s(stand_in, make_wav, tmp_path):
    with pytest.raises(ValueError, match="30"):
        cv.anonymize(str(make_wav(16000, 31.0)), str(tmp_path / "x.wav"), utt_id="u")
    assert stand_in.calls == []
