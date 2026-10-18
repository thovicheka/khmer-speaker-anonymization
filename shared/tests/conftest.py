"""Shared fixtures for shared/ tests: synthetic audio + tiny synthetic sets, all written under pytest's tmp_path.

Nothing here touches the network, model weights, data/, results/ or shared/sets/. Modules that read the repo
layout (shared.io.REPO/SETS/RESULTS, imported by name into run.py, batch.py, compare.py, attacker.py) are
pointed at a fake repo root in tmp_path with monkeypatch (see `fake_repo`).

Run:  .venvs/eval/bin/python -m pytest shared/tests -q
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SR = 16000


# ------------------------------------------------------------------ synthetic audio

def synth_voice(spk: int, dur: float = 2.0, seed: int = 0, sr: int = SR) -> np.ndarray:
    """A vowel-like 'speaker': harmonics of a speaker-specific F0, shaped by speaker-specific formant peaks,
    with a 4 Hz syllable-like envelope, slow intonation and a little noise. Utterances of the same speaker
    differ in phases, intonation rate and noise (seed)."""
    rng = np.random.default_rng(1000 * spk + seed)
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    f0 = 90.0 + 23.0 * spk
    f0_t = f0 * (1 + 0.04 * np.sin(2 * np.pi * (2.0 + rng.random()) * t))
    phase = 2 * np.pi * np.cumsum(f0_t) / sr
    formants = np.array([450.0, 1400.0, 2600.0]) * (1 + 0.09 * (spk % 7))
    x = np.zeros(n)
    for k in range(1, int(7000 / f0)):
        amp = np.exp(-(((k * f0 - formants) / 180.0) ** 2)).sum() + 0.02
        x += amp * np.sin(k * phase + rng.uniform(0, 2 * np.pi))
    x *= 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 2 * np.pi))
    x += 0.01 * rng.standard_normal(n)
    return (0.5 * x / np.abs(x).max()).astype(np.float32)


def write_wav(path: Path, wav: np.ndarray, sr: int = SR, subtype: str = "PCM_16") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype=subtype)
    return path


def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


# ------------------------------------------------------------------ tiny eval set (same columns as shared/sets/eval_v1)

KHMER_TEXTS = ["ថ្ងៃស្អែកយើងទៅណាលេងល្អ", "បឹងទន្លេសាប ជាបឹងទឹកសាបធំបំផុត", "ក្មេងៗហ្វឹកហាត់ច្រៀង", "ខ្ញុំមានអាយុដប់បួនឆ្នាំ"]


def build_tiny_sets(root: Path, n_enroll: int = 2, n_trial: int = 3) -> dict:
    """Fake repo under `root`: shared/sets/eval_v1/{utts,trials_*,cer_*}.csv, attacker_train_v1.csv and the clips.

    test: 6 speakers (3 male, 3 female), dev: 4 speakers (2 male, 2 female); attacker: 4 speakers × 4 clips.
    Paths in the CSVs are relative to `root`, as in the real sets.
    """
    sets = root / "shared" / "sets"
    plan = {"test": [(0, "male"), (1, "male"), (2, "male"), (3, "female"), (4, "female"), (5, "female")],
            "dev": [(6, "male"), (7, "male"), (8, "female"), (9, "female")]}
    utts = []
    for split, spks in plan.items():
        for idx, gender in spks:
            spk = f"spk{idx}"
            for j in range(n_enroll + n_trial):
                role = "enroll" if j < n_enroll else "trial"
                uid = f"{spk}_u{j}"
                rel = f"data/khm/clips/{uid}.wav"
                write_wav(root / rel, synth_voice(idx, 2.0, seed=j))
                utts.append({"utt_id": uid, "speaker": spk, "gender": gender, "dataset": "iany" if idx % 2 else "slr42",
                             "text": KHMER_TEXTS[j % len(KHMER_TEXTS)], "path": rel, "split": split, "role": role,
                             "sentence_id": f"s{j}", "duration": 2.0})
    write_csv(sets / "eval_v1" / "utts.csv", utts)
    for split in plan:
        su = [u for u in utts if u["split"] == split]
        enroll_spk = sorted({u["speaker"] for u in su})
        g_of = {u["speaker"]: u["gender"] for u in su}
        trials = []
        for u in (u for u in su if u["role"] == "trial"):
            for e in enroll_spk:
                same = g_of[e] == u["gender"]
                trials.append({"enroll_speaker": e, "trial_utt": u["utt_id"], "trial_speaker": u["speaker"],
                               "label": "target" if e == u["speaker"] else "nontarget",
                               "same_gender": same, "gender": u["gender"] if same else "mixed"})
        write_csv(sets / "eval_v1" / f"trials_{split}.csv", trials)
        write_csv(sets / "eval_v1" / f"cer_{split}.csv",
                  [{k: u[k] for k in ("utt_id", "speaker", "gender", "dataset", "text", "path")}
                   for u in su if u["role"] == "trial"])
    att = []
    for a, gender in ((10, "male"), (11, "female"), (12, "male"), (13, "female")):
        for j in range(4):
            uid = f"libri_{a}-{j}"
            rel = f"data/attacker/libri100/{uid}.wav"
            write_wav(root / rel, synth_voice(a, 2.0, seed=j))
            att.append({"utt_id": uid, "speaker": f"libri-{a}", "gender": gender, "dataset": "librispeech100",
                        "text": "FAKE", "path": rel})
    write_csv(sets / "attacker_train_v1.csv", att)
    # harness 1.1 defaults: eval_v2 / attacker_train_v2. Here exact copies of v1, so every expectation computed from
    # eval_v1 holds; tests of the v1 ↔ v2 difference relabel eval_v2 themselves (relabel_v2 below).
    import shutil
    shutil.copytree(sets / "eval_v1", sets / "eval_v2")
    shutil.copy(sets / "attacker_train_v1.csv", sets / "attacker_train_v2.csv")
    return {"root": root, "sets": sets, "results": root / "results", "utts": utts, "attacker": att}


def relabel_v2(sets: Path, speaker: str, gender: str):
    """Make eval_v2 differ from eval_v1 like the real one: one speaker's gender changes, pairs stay the same."""
    import pandas as pd
    d = sets / "eval_v2"
    u = pd.read_csv(d / "utts.csv")
    u.loc[u.speaker == speaker, "gender"] = gender
    u.to_csv(d / "utts.csv", index=False)
    g = dict(zip(u.speaker, u.gender))
    for f in d.glob("trials_*.csv"):
        t = pd.read_csv(f)
        t["same_gender"] = t.enroll_speaker.map(g) == t.trial_speaker.map(g)
        t["gender"] = [g[s] if sg else "mixed" for s, sg in zip(t.trial_speaker, t.same_gender)]
        t.to_csv(f, index=False)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A tiny fake repo in tmp_path; every shared module that captured REPO/SETS/RESULTS points at it."""
    info = build_tiny_sets(tmp_path)
    import shared.io as sio
    mods = [sio]
    for name in ("shared.batch", "shared.eval.run", "shared.eval.compare", "shared.eval.attacker",
                 "shared.eval.leaderboard", "shared.eval.audit", "shared.eval.evalsets"):
        try:
            mods.append(__import__(name, fromlist=["_"]))
        except ImportError:        # e.g. torch-free venv: those modules are skipped by their own tests
            pass
    for m in mods:
        for attr, val in (("REPO", tmp_path), ("SETS", info["sets"]), ("RESULTS", info["results"])):
            if hasattr(m, attr):
                monkeypatch.setattr(m, attr, val)
        if hasattr(m, "gender_changed_utts"):         # lru_cache keyed on set names: never reuse another repo's
            m.gender_changed_utts.cache_clear()
    return info


def fake_embedding(path: str, dim: int = 192) -> np.ndarray:
    """Deterministic stand-in for ECAPA: mean log-power spectrum (Welch) projected to `dim`, L2-normalized."""
    import scipy.signal
    from shared.io import load_audio
    _, pxx = scipy.signal.welch(load_audio(path), fs=SR, nperseg=512)
    feat = np.log(pxx + 1e-10)
    feat -= feat.mean()
    proj = np.random.default_rng(0).standard_normal((dim, feat.size))
    v = proj @ feat
    return v / np.linalg.norm(v)


@pytest.fixture
def fake_models(fake_repo, monkeypatch):
    """shared.eval.models with fakes: ECAPA → fake_embedding; "ASR" → the reference text for original clips and
    the text minus its first character for anything under results/ (system outputs). No weights, no network."""
    from shared.eval import models
    texts = {u["utt_id"]: u["text"] for u in fake_repo["utts"]}
    results = str(fake_repo["results"])
    monkeypatch.setattr(models, "ecapa_embed", lambda paths: np.stack([fake_embedding(p) for p in paths]))
    monkeypatch.setattr(models, "transcribe",
                        lambda paths: [texts[Path(p).stem][1:] if p.startswith(results) else texts[Path(p).stem]
                                       for p in paths])
    return texts
