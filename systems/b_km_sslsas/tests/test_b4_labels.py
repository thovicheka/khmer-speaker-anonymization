"""B4 pseudo-voice tables per label set (eval_v1 / eval_v2) and the label guard in anonymize().

Run: .venvs/b_km_sslsas/bin/python -m pytest -q systems/b_km_sslsas/tests
Needs the built tables in data/b_agent/sslsas/ (build_pseudo.py, with and without --labels eval_v2); no model is
loaded (convert is replaced by a stub).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "systems" / "b_km_sslsas"))
import anonymize as A  # noqa: E402

SETS = REPO / "shared" / "sets"
need_tables = pytest.mark.skipif(
    not all(A.pseudo_file(p, l).exists() for p in ("km", "en") for l in ("eval_v1", "eval_v2")),
    reason="pseudo tables not built")


def rows(name: str) -> list[dict]:
    p = SETS / name / "utts.csv" if (SETS / name).is_dir() else SETS / f"{name}.csv"
    return list(csv.DictReader(open(p)))


@need_tables
@pytest.mark.parametrize("pool", ["km", "en"])
def test_v2_table_changes_only_the_relabelled_speakers(pool):
    v1 = json.loads(A.pseudo_file(pool, "eval_v1").read_text())["speakers"]
    v2 = json.loads(A.pseudo_file(pool, "eval_v2").read_text())["speakers"]
    g1 = {r["speaker"]: r["gender"] for r in rows("eval_v1")}
    relabelled = {r["speaker"] for r in rows("eval_v2") if r["gender"] != g1[r["speaker"]]}
    assert relabelled and set(v1) == set(v2)
    assert {s for s in v1 if v1[s] != v2[s]} == relabelled
    gender_v2 = {r["speaker"]: r["gender"] for r in rows("eval_v2")}
    assert all(v2[s]["gender"] == gender_v2[s] for s in relabelled)


@need_tables
def test_attacker_rows_match_both_tables():
    """E1 anonymizes the attacker sets with the eval-time table: their genders must agree with every table."""
    att = {r["speaker"]: r["gender"] for r in rows("attacker_train_v1")}
    for pool in ("km", "en"):
        for labels in ("eval_v1", "eval_v2"):
            t = A.pseudo(pool, labels)
            assert all(t[s]["gender"] == g for s, g in att.items())


@pytest.fixture
def stub(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "convert", lambda wav, xv, vocoder: np.zeros(1600, dtype=np.float32))
    wav = tmp_path / "in.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)
    return wav, tmp_path / "out.wav"


@need_tables
def test_guard_refuses_a_table_with_other_labels(stub):
    wav, out = stub
    r = next(r for r in rows("eval_v2") if r["dataset"] == "slr42")
    assert r["gender"] == "female"
    with pytest.raises(ValueError, match="pseudo table says male"):
        A.anonymize(str(wav), str(out), pool="km", labels="eval_v1", utt=r)
    res = A.anonymize(str(wav), str(out), pool="km", labels="eval_v2", utt=r)
    assert not res["pseudo_live"] and all(c.startswith("f-") for c in res["pseudo_from"])


@need_tables
def test_unchanged_speaker_gets_the_same_voice_under_both_labels(stub):
    wav, out = stub
    r = next(r for r in rows("eval_v2") if r["dataset"] == "iany")
    a = A.anonymize(str(wav), str(out), pool="km", labels="eval_v1", utt=r)
    b = A.anonymize(str(wav), str(out), pool="km", labels="eval_v2", utt=r)
    assert a == b


def test_unknown_labels_rejected():
    with pytest.raises(ValueError):
        A.pseudo_file("km", "eval_v3")
