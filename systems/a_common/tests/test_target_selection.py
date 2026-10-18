"""Target / pseudo-voice selection of the neural Track A systems, without weights.

Only the pure selection code is exercised (numpy RNGs seeded from utt_id or audio). Modules that import torch at
module level (A2, A4, Seed-VC) are skipped when torch is not installed; no model is ever loaded.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from conftest import REPO, load_module, synth_speech


def _manifest_gender():
    g = {}
    for f in (REPO / "shared/sets/demo_v1.csv", REPO / "shared/sets/eval_v1/utts.csv"):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                g[r["utt_id"]] = r["gender"]
    return g


def _speakers_txt(tmp_path, speakers: dict[str, str]):
    """A LibriSpeech SPEAKERS.TXT with the given test-clean speakers (+ one from another subset)."""
    d = tmp_path / "LibriSpeech"
    d.mkdir()
    lines = [";ID  |SEX| SUBSET           |MINUTES| NAME"]
    lines += [f"{s:<5}| {g} | test-clean       | 8.00 | Reader" for s, g in speakers.items()]
    lines += ["19   | F | train-clean-100  | 25.19 | Not test-clean"]
    (d / "SPEAKERS.TXT").write_text("\n".join(lines) + "\n")
    return d


# ---------------------------------------------------------------- A2 kNN-VC (and Seed-VC v1: same rule)

@pytest.fixture
def knnvc(tmp_path):
    pytest.importorskip("torch")
    mod = load_module("a_en_knnvc_anon", "systems/a_en_knnvc/anonymize.py")
    log = json.loads((REPO / "results/a_en_knnvc/run_log.json").read_text())
    pool = {r["target"]: r["target_gender"] for r in log}          # the 40 LibriSpeech test-clean speakers
    old = mod.LIBRI
    mod.configure(librispeech_dir=str(_speakers_txt(tmp_path, pool)))
    yield mod, log, pool
    mod.LIBRI = old


def test_knnvc_pool_parsing_keeps_only_test_clean(knnvc):
    mod, _, pool = knnvc
    spk = mod.pool_speakers()
    assert spk == dict(sorted(pool.items())) and "19" not in spk
    assert len(spk) == 40 and Counter(spk.values()) == {"F": 20, "M": 20}


def test_knnvc_committed_targets_are_reproducible(knnvc):
    mod, log, _ = knnvc
    assert len(log) == 852
    bad = [r["utt_id"] for r in log if mod.pick_target(r["utt_id"]) != r["target"]]
    assert not bad, bad[:5]


def test_knnvc_live_target_is_seeded_from_audio(knnvc):
    mod, _, pool = knnvc
    a, b = synth_speech(16000, 1.0, seed=1), synth_speech(16000, 1.0, seed=2)
    assert mod.pick_target(None, a) == mod.pick_target(None, a.copy()) in pool
    picks = {mod.pick_target(None, synth_speech(16000, 0.5, seed=s)) for s in range(60)}
    assert len(picks) > 20                                         # spreads over the pool


def test_seedvc_v1_uses_the_same_target_rule(knnvc, tmp_path):
    mod, log, _ = knnvc
    sv = load_module("a_zh_seedvc_anon", "systems/a_zh_seedvc/anonymize.py")
    old = sv.LIBRI
    sv.configure(librispeech_dir=str(mod.LIBRI))
    try:
        assert sv.pool_speakers() == mod.pool_speakers()
        assert all(sv.pick_target(r["utt_id"]) == r["target"] for r in log[:100])
    finally:
        sv.LIBRI = old


def test_seedvc_reference_is_20s_of_sorted_utterances(tmp_path):
    pytest.importorskip("torch")
    sv = load_module("a_zh_seedvc_anon", "systems/a_zh_seedvc/anonymize.py")
    libri = _speakers_txt(tmp_path, {"1089": "M"})
    for ch, n in (("134686", 3), ("134691", 3)):
        d = libri / "test-clean" / "1089" / ch
        d.mkdir(parents=True)
        for i in range(n):
            sf.write(d / f"1089-{ch}-{i:04d}.flac", synth_speech(16000, 4.0, seed=i), 16000)
    old = (sv.LIBRI, sv.REF_DIR)
    sv.LIBRI, sv.REF_DIR = libri, tmp_path / "refs"
    try:
        p = sv.reference("1089")
        info = sf.info(p)
        assert (info.samplerate, info.channels, info.frames) == (16000, 1, int(sv.REF_SECONDS * 16000))
        first, _ = sf.read(sorted((libri / "test-clean/1089").glob("*/*.flac"))[0], dtype="float32")
        ref, _ = sf.read(p, dtype="float32")
        np.testing.assert_allclose(ref[: len(first)], first, atol=1 / 16384)   # starts with the first utterance
    finally:
        sv.LIBRI, sv.REF_DIR = old


def test_drain_returns_the_generator_return_value():
    pytest.importorskip("torch")
    sv = load_module("a_zh_seedvc_anon", "systems/a_zh_seedvc/anonymize.py")

    def gen():
        yield 1
        yield 2
        return "audio"
    assert sv._drain(gen()) == "audio"


# ---------------------------------------------------------------- A4 Private kNN-VC

def test_private_knnvc_committed_targets_are_reproducible():
    pytest.importorskip("torch")
    mod = load_module("a_en_private_knnvc_anon", "systems/a_en_private_knnvc/anonymize.py")
    gender = _manifest_gender()
    log = json.loads((REPO / "results/a_en_private_knnvc/run_log.json").read_text())
    assert len(log) == 852
    bad = [r["utt_id"] for r in log
           if mod.TARGETS[mod.pick_target(r["utt_id"], gender[r["utt_id"]])] != (r["target"], r["target_gender"])]
    assert not bad, bad[:5]


def test_private_knnvc_same_gender_rule():
    pytest.importorskip("torch")
    mod = load_module("a_en_private_knnvc_anon", "systems/a_en_private_knnvc/anonymize.py")
    for i in range(300):
        assert mod.TARGETS[mod.pick_target(f"u{i}", "female")][1] == "female"
        assert mod.TARGETS[mod.pick_target(f"u{i}", "male")][1] == "male"
    anyg = Counter(mod.pick_target(f"u{i}", None) for i in range(400))   # unknown gender (live demo): all 4
    assert set(anyg) == {0, 1, 2, 3}


# ---------------------------------------------------------------- A3 SSL-SAS pseudo-speaker selection

def _bp():
    return load_module("a_en_sslsas_build_pool", "systems/a_en_sslsas/build_pool.py")


def test_sslsas_cosine_affinity_is_negative_cosine_distance():
    bp = _bp()
    src = np.array([1.0, 0.0, 0.0])
    aff = bp.cosine_affinity(src, {"same": np.array([5.0, 0, 0]), "orth": np.array([0, 2.0, 0]),
                                   "opp": np.array([-1.0, 0, 0])})
    assert aff == pytest.approx({"same": 0.0, "orth": -1.0, "opp": -2.0})


def _fake_pool(n_near=150, n_far=250, n_other_gender=300, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    src = np.zeros(dim)
    src[0] = 1.0
    pool, gender = {}, {}
    for i in range(n_near):              # same gender, close to the source
        pool[f"near{i}"] = src * 5 + 0.5 * rng.standard_normal(dim)
        gender[f"near{i}"] = "F"
    for i in range(n_far):               # same gender, pointing away from the source
        pool[f"far{i}"] = -src * 5 + 0.5 * rng.standard_normal(dim)
        gender[f"far{i}"] = "F"
    for i in range(n_other_gender):      # other gender, even farther away (must never be chosen)
        pool[f"m{i}"] = -src * 50 + 0.1 * rng.standard_normal(dim)
        gender[f"m{i}"] = "M"
    return src, pool, gender


def test_sslsas_pseudo_vector_follows_the_released_rule():
    # gen_pseudo_xvecs.py: same gender, 200 farthest by cosine, 100 of them at random, mean.
    bp = _bp()
    assert (bp.WORLD, bp.REGION, bp.SEED) == (200, 100, "2020")
    src, pool, gender = _fake_pool()
    rng = random.Random()
    rng.seed(bp.SEED)
    xv, chosen = bp.pseudo_vector(src, "F", pool, gender, rng)
    assert len(chosen) == 100 == len(set(chosen))
    assert all(gender[c] == "F" for c in chosen)
    aff = bp.cosine_affinity(src, {p: v for p, v in pool.items() if gender[p] == "F"})
    farthest = {p for p, _ in sorted(aff.items(), key=lambda kv: kv[1])[:200]}
    assert set(chosen) <= farthest and all(c.startswith("far") for c in chosen)
    np.testing.assert_allclose(xv, np.mean([pool[c] for c in chosen], axis=0))
    # deterministic for the same seed; the RNG state carries over between speakers (as in the release)
    rng2 = random.Random()
    rng2.seed(bp.SEED)
    assert bp.pseudo_vector(src, "F", pool, gender, rng2)[1] == chosen
    assert bp.pseudo_vector(src, "F", pool, gender, rng2)[1] != chosen


def test_sslsas_live_seed_differs_per_clip():
    bp = _bp()
    from a_common.runner import audio_seed
    src, pool, gender = _fake_pool()
    a = bp.pseudo_vector(src, "F", pool, gender, random.Random(audio_seed(synth_speech(16000, 1.0, seed=1))))[1]
    b = bp.pseudo_vector(src, "F", pool, gender, random.Random(audio_seed(synth_speech(16000, 1.0, seed=2))))[1]
    assert a != b and len(a) == len(b) == 100


def test_sslsas_committed_run_log_uses_precomputed_speaker_level_voices():
    log = json.loads((REPO / "results/a_en_sslsas/run_log.json").read_text())
    assert len(log) == 852
    assert all(r["pseudo_live"] is False and r["pseudo_n"] == 100 for r in log)


# ---------------------------------------------------------------- A12 StreamVoiceAnon reference picking

def _vctk_pool(tmp_path, n_spk=6, per_spk=3, seconds=(3.5, 5.0)):
    sva = load_module("a_zh_streamvoiceanon_anon", "systems/a_zh_streamvoiceanon/anonymize.py")
    pool = []
    for s in range(n_spk):
        for u in range(per_spk):
            p = tmp_path / f"p{s}_{u}.wav"
            sf.write(p, synth_speech(sva.MODEL_SR, seconds[u % 2], seed=s * 10 + u), sva.MODEL_SR)
            pool.append({"speaker": f"p{s}", "gender": "F" if s % 2 else "M", "path": str(p)})
    return sva, pool


def test_streamvoiceanon_pick_refs_vctk_4rnd(tmp_path):
    sva, pool = _vctk_pool(tmp_path)
    assert (sva.ALPHA, sva.DELAY, sva.N_REFS, sva.CROP_S) == (0.9, 2, 4, 3.0)   # paper §3.3 settings
    for seed in range(20):
        chosen = sva.pick_refs(seed, pool)
        assert len(chosen) == 4 and len({r["speaker"] for r, _, _ in chosen}) == 4   # 4 different speakers
        for r, start, crop in chosen:
            n = sf.info(r["path"]).frames
            assert crop == int(3.0 * sva.MODEL_SR) and 0 <= start <= n - crop     # crop inside the clip
    assert sva.pick_refs(7, pool) == sva.pick_refs(7, pool)                     # seeded per utterance
    assert sva.pick_refs(7, pool) != sva.pick_refs(8, pool)


def test_streamvoiceanon_refs_csv_paths_resolve_against_repo(tmp_path):
    sva, pool = _vctk_pool(tmp_path, n_spk=4, per_spk=1)
    csv_p = tmp_path / "refs.csv"
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speaker", "gender", "path"])
        w.writeheader()
        w.writerow({**pool[0], "path": "data/a_agent/streamvoiceanon_refs/x.wav"})
        w.writerows(pool[1:])
    sva._refs.clear()
    try:
        rows = sva.refs(str(csv_p))
        assert rows[0]["path"] == str(REPO / "data/a_agent/streamvoiceanon_refs/x.wav")
        assert rows[1]["path"] == pool[1]["path"]
    finally:
        sva._refs.clear()


def test_sslsas_pseudo_table_is_cached_per_file(tmp_path):
    # anonymize(..., pseudo_path=...) must use the given pool file, also after another file was loaded
    mod = load_module("a_en_sslsas_anon", "systems/a_en_sslsas/anonymize.py")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"meta": {}, "speakers": {"s1": {"xv": [1.0], "gender": "female", "chosen": ["x"]}}}))
    b.write_text(json.dumps({"meta": {}, "speakers": {"s2": {"xv": [2.0], "gender": "male", "chosen": ["y"]}}}))
    assert set(mod.pseudo_table(str(a))) == {"s1"}
    assert set(mod.pseudo_table(str(b))) == {"s2"}
    assert mod.pseudo_table(str(a)) is mod.pseudo_table(str(a))   # loaded once per file
