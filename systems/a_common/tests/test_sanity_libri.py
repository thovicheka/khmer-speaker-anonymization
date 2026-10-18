"""systems/a_common/sanity_libri.py (A11): set + trial-list construction on a fake LibriSpeech dev-clean tree.

The fake tree mimics LibriSpeech's layout (SPEAKERS.TXT, <spk>/<chapter>/<spk>-<chapter>-<utt>.flac,
*.trans.txt) with tiny synthetic FLAC files, so make_set() runs unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from conftest import REPO, load_module

sl = load_module("a_common_sanity_libri", "systems/a_common/sanity_libri.py")

SR = 8000   # small files; make_set only reads durations


def _fake_libri(root, speakers: dict[str, str], n_long: int, n_short: int = 0):
    """speakers: {id: 'F'|'M'}. Each speaker: n_long clips of 3.2 s + n_short clips of 2.0 s, two chapters."""
    libri = root / "data" / "a_agent" / "LibriSpeech"
    lines = [";ID  |SEX| SUBSET           |MINUTES| NAME"]
    lines += [f"{s:<5}| {g} | dev-clean        | 8.00 | Reader {s}" for s, g in speakers.items()]
    lines += ["999  | F | train-clean-100  | 25.0 | Not in dev-clean"]
    libri.mkdir(parents=True)
    (libri / "SPEAKERS.TXT").write_text("\n".join(lines) + "\n")
    rng = np.random.default_rng(0)
    for s in speakers:
        for ch in ("100", "200"):
            d = libri / "dev-clean" / s / ch
            d.mkdir(parents=True)
            trans = []
            n_ch_long = n_long // 2 + (n_long % 2 if ch == "100" else 0)
            n_ch_short = n_short // 2 + (n_short % 2 if ch == "100" else 0)
            for i in range(n_ch_long + n_ch_short):
                u = f"{s}-{ch}-{i:04d}"
                dur = 3.2 if i < n_ch_long else 2.0
                sf.write(d / f"{u}.flac", (0.01 * rng.standard_normal(int(dur * SR))).astype(np.float32), SR)
                trans.append(f"{u} TEXT OF {u}")
            (d / f"{s}-{ch}.trans.txt").write_text("\n".join(trans) + "\n")
    return libri


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    def _setup(speakers, n_long, n_short=0):
        libri = _fake_libri(tmp_path, speakers, n_long, n_short)
        monkeypatch.setattr(sl, "REPO", tmp_path)
        monkeypatch.setattr(sl, "LIBRI", libri)
        monkeypatch.setattr(sl, "SET_DIR", tmp_path / "data" / "a_agent" / "sanity_libri")
        sl.make_set()
        d = tmp_path / "data" / "a_agent" / "sanity_libri"
        return pd.read_csv(d / "utts.csv"), pd.read_csv(d / "trials.csv"), libri
    return _setup


def test_full_size_set_matches_the_planned_counts(fake_env):
    # research/05 §6 + TASKS A11: 40 speakers (20 F / 20 M) → 520 utts, 8,000 same-gender trials (400 target)
    spk = {str(100 + i): ("F" if i % 2 else "M") for i in range(40)}
    utts, trials, _ = fake_env(spk, n_long=13)
    assert len(utts) == 520 and utts.speaker.nunique() == 40
    assert (utts.groupby("speaker").role.value_counts().unstack() == [3, 10]).all().all()   # enroll, trial
    sg = trials[trials.same_gender]
    assert len(sg) == 8000
    assert (sg.label == "target").sum() == 400 and (sg.label == "nontarget").sum() == 7600


def test_trials_structure_and_harness_format(fake_env):
    spk = {"84": "F", "174": "M", "251": "M", "422": "F"}
    utts, trials, _ = fake_env(spk, n_long=13)
    # same columns (the harness reads them by name; order differs) + dtypes as the Khmer harness's trial lists
    ref = pd.read_csv(REPO / "shared" / "sets" / "eval_v1" / "trials_test.csv", nrows=5)
    assert set(trials.columns) == set(ref.columns)
    assert trials.same_gender.dtype == ref.same_gender.dtype == bool
    tr = utts[utts.role == "trial"]
    assert len(trials) == len(spk) * len(tr)                     # every enrolled speaker × every trial utt
    assert not trials.duplicated(["enroll_speaker", "trial_utt"]).any()
    gender = dict(zip(utts.speaker, utts.gender))
    assert (trials.label == np.where(trials.enroll_speaker == trials.trial_speaker, "target", "nontarget")).all()
    assert (trials.same_gender == (trials.enroll_speaker.map(gender) == trials.trial_speaker.map(gender))).all()
    assert (trials.gender == trials.enroll_speaker.map(gender)).all()
    assert trials[trials.label == "target"].same_gender.all()
    assert trials.same_gender.sum() == sum(n * n for n in pd.Series(gender).value_counts()) * 10
    # speaker-disjoint roles inside a speaker: enrollment and trial clips never overlap
    enr = set(utts[utts.role == "enroll"].utt_id)
    assert enr.isdisjoint(set(tr.utt_id)) and set(trials.trial_utt) == set(tr.utt_id)


def test_selection_rules(fake_env):
    # 26 long + 4 short clips per speaker: short ones (< 3 s) excluded, every 2nd long clip taken (spread)
    spk = {"1272": "M", "1462": "F"}
    utts, _, libri = fake_env(spk, n_long=26, n_short=4)
    assert utts.speaker.tolist() == ["libri_1272"] * 13 + ["libri_1462"] * 13      # numeric speaker order
    assert set(utts.gender) == {"male", "female"} and (utts.split == "test").all()
    assert (utts.dataset == "librispeech_dev_clean").all()
    for s in spk:
        files = sorted((libri / "dev-clean" / s).glob("*/*.flac"))
        long_files = [f for f in files if sf.info(f).duration >= 3.0]
        expected = [f"libri_{f.stem}" for f in long_files[::2][:13]]
        assert utts[utts.speaker == f"libri_{s}"].utt_id.tolist() == expected
    for r in utts.itertuples():
        assert r.text == f"TEXT OF {r.utt_id.removeprefix('libri_')}"
        assert not r.path.startswith("/") and (sl.REPO / r.path).exists()   # repo-relative, as the runner expects


def test_make_set_is_deterministic(fake_env, tmp_path):
    spk = {"84": "F", "174": "M", "251": "M", "422": "F"}
    fake_env(spk, n_long=14)
    d = tmp_path / "data" / "a_agent" / "sanity_libri"
    first = ((d / "utts.csv").read_bytes(), (d / "trials.csv").read_bytes())
    sl.make_set()
    assert ((d / "utts.csv").read_bytes(), (d / "trials.csv").read_bytes()) == first


def test_too_few_long_clips_fails_loudly(tmp_path, monkeypatch):
    libri = _fake_libri(tmp_path, {"84": "F"}, n_long=12, n_short=5)
    monkeypatch.setattr(sl, "REPO", tmp_path)
    monkeypatch.setattr(sl, "LIBRI", libri)
    monkeypatch.setattr(sl, "SET_DIR", tmp_path / "out")
    with pytest.raises(AssertionError):
        sl.make_set()


def test_trial_list_scores_with_the_harness_eer_code(fake_env):
    """The A11 lists feed shared.eval.run's speaker_models / score_trials / eer_block unchanged (read-only import).

    Synthetic embeddings stand in for ECAPA: one random direction per speaker + per-utterance noise.
    """
    pytest.importorskip("torch")                                   # shared.eval.run imports shared.eval.models
    from shared.eval.run import eer_block, score_trials, speaker_models
    spk = {str(100 + i): ("F" if i % 2 else "M") for i in range(8)}
    utts, trials, _ = fake_env(spk, n_long=13)
    rng = np.random.default_rng(0)
    centre = {s: rng.standard_normal(192) for s in utts.speaker.unique()}

    def emb(noise):
        out = {}
        for u, s in zip(utts.utt_id, utts.speaker):
            v = centre[s] + noise * rng.standard_normal(192)
            out[u] = (v / np.linalg.norm(v)).tolist()
        return out

    clean = eer_block(trials, score_trials(trials, speaker_models(emb(0.3), utts), emb(0.3)), ci=True)
    assert clean["eer"] == pytest.approx(0.0, abs=1e-9)            # separable speakers → EER 0 %
    assert {"ci95", "eer_male", "eer_female", "eer_all_trials"} <= set(clean)
    noisy = eer_block(trials, score_trials(trials, speaker_models(emb(50.0), utts), emb(50.0)), ci=False)
    assert 25 < noisy["eer"] < 75                                  # identity drowned in noise → around chance
