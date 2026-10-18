"""systems/a_en_mcadams/anonymize.py (A1, VPC 2024 B2): signal processing only, so it runs fully here."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from conftest import REPO, load_module

mc = load_module("a_en_mcadams_anon", "systems/a_en_mcadams/anonymize.py")
from a_common.runner import load_16k_mono  # noqa: E402


def _read(path):
    info = sf.info(path)
    y, sr = sf.read(path, dtype="float64")
    return y, sr, info


@pytest.mark.parametrize("sr", [16000, 22050, 44100])
@pytest.mark.parametrize("channels", [1, 2])
def test_any_input_rate_and_channels_gives_16k_mono_same_length(make_wav, tmp_path, sr, channels):
    src = make_wav(sr, 2.5, channels)
    out = tmp_path / "out.wav"
    info_ret = mc.anonymize(str(src), str(out), utt_id="u1")
    y, osr, info = _read(out)
    assert (osr, info.channels, info.subtype) == (16000, 1, "PCM_16")
    n16 = len(load_16k_mono(src))
    assert len(y) == n16                                           # same number of 16 kHz samples
    assert abs(info.duration - sf.info(src).duration) <= 1 / 16000 + 1e-9
    assert np.isfinite(y).all()
    assert abs(np.abs(y).max() - 0.95) < 2 / 32768                 # peak-normalized (write_16k mode="peak")
    assert set(info_ret) == {"mcadams"} and 0.5 <= info_ret["mcadams"] <= 0.9


def test_deterministic_for_a_fixed_utt_id(make_wav, tmp_path):
    src = make_wav(22050, 2.0)
    r1 = mc.anonymize(str(src), str(tmp_path / "a.wav"), utt_id="iany_x_1")
    r2 = mc.anonymize(str(src), str(tmp_path / "b.wav"), utt_id="iany_x_1")
    assert r1 == r2
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()


def test_item_utt_id_is_used_like_utt_id(make_wav, tmp_path):
    src = make_wav(16000, 1.5)
    r1 = mc.anonymize(str(src), str(tmp_path / "a.wav"), utt_id="slr42_1_2")
    r2 = mc.anonymize(str(src), str(tmp_path / "b.wav"), item={"utt_id": "slr42_1_2", "speaker": "s"}, args=None)
    assert r1 == r2 == {"mcadams": round(mc.pick_coefficient("slr42_1_2"), 4)}


def test_without_utt_id_the_coefficient_is_seeded_from_the_audio(make_wav, tmp_path):
    a = make_wav(16000, 1.5, seed=1)
    b = make_wav(16000, 1.5, seed=2)
    ra1 = mc.anonymize(str(a), str(tmp_path / "a1.wav"))
    ra2 = mc.anonymize(str(a), str(tmp_path / "a2.wav"))
    rb = mc.anonymize(str(b), str(tmp_path / "b.wav"))
    assert ra1 == ra2                                              # live demo: same clip → same voice
    assert ra1 != rb


def test_alpha_one_is_identity_up_to_level(make_wav, tmp_path):
    # φ → φ^1 leaves every LPC pole unchanged: analysis + synthesis with the same filter and the
    # perfect-reconstruction window give the input back (except the first/last partial frames).
    src = make_wav(22050, 2.0)
    out = tmp_path / "id.wav"
    assert mc.anonymize(str(src), str(out), mcadams=1.0) == {"mcadams": 1.0}
    y, _, _ = _read(out)
    x = load_16k_mono(src).astype(np.float64)
    core = slice(320, len(x) - 640)
    assert np.corrcoef(x[core], y[core])[0, 1] > 0.999


def test_smaller_alpha_moves_further_from_the_input(make_wav, tmp_path):
    src = make_wav(22050, 2.0)
    x = load_16k_mono(src).astype(np.float64)
    core = slice(320, len(x) - 640)
    corr = {}
    for a in (0.6, 0.8, 0.9):
        mc.anonymize(str(src), str(tmp_path / f"{a}.wav"), mcadams=a)
        y, _, _ = _read(tmp_path / f"{a}.wav")
        corr[a] = np.corrcoef(x[core], y[core])[0, 1]
    assert corr[0.6] < corr[0.8] < corr[0.9] < 0.999               # different α → different output


def test_pick_coefficient_follows_vpc_b2_uniform_range():
    coefs = np.array([mc.pick_coefficient(f"utt_{i}") for i in range(2000)])
    assert coefs.min() >= 0.5 and coefs.max() <= 0.9
    assert abs(coefs.mean() - 0.7) < 0.01                          # U(0.5, 0.9)
    hist, _ = np.histogram(coefs, bins=4, range=(0.5, 0.9))
    assert hist.min() > 400                                        # roughly flat (500 expected per bin)


def test_committed_run_log_is_reproducible_from_the_code():
    # Every α in results/a_en_mcadams/run_log.json (852 utts) must follow from pick_coefficient(utt_id).
    log = json.loads((REPO / "results" / "a_en_mcadams" / "run_log.json").read_text())
    assert len(log) == 852
    bad = [r["utt_id"] for r in log if round(mc.pick_coefficient(r["utt_id"]), 4) != r["mcadams"]]
    assert not bad, bad[:5]


def test_vpc_b2_settings_are_the_official_ones():
    # configs/anon_mcadams.yaml of VPC 2024 (and VPC 2026 Track 1)
    assert mc.VPC_B2 == {"n_coeffs": 20, "mc_coeff_min": 0.5, "mc_coeff_max": 0.9,
                         "winLengthinms": 20, "shiftLengthinms": 10}
