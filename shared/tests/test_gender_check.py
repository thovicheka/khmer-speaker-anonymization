"""shared/data_prep/gender_check.py on a fake CSV in tmp_path, with playback and keyboard stubbed."""

import csv
import hashlib
import importlib.util
from pathlib import Path

import pytest

from conftest import build_tiny_sets

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gender_check_test", REPO / "shared" / "data_prep" / "gender_check.py")
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def _digest():
    files = sorted((REPO / "shared" / "sets" / "eval_v1").glob("*.csv")) + [REPO / "shared" / "sets" / "roles.csv"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


FROZEN = _digest()


def _fake_csv(tmp_path):
    rows = [{"speaker": f"slr42-000{i}", "utt_id": f"u{i}", "path": f"data/khm/clips/u{i}.wav", "current_label": "male",
             "f0_median_hz": "", "perceived_gender": "", "listener": "", "notes": ""} for i in range(3)]
    p = tmp_path / "check.csv"
    gc.write(p, rows)
    return p


def _keys(*answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_listen_records_answers_notes_and_replays(tmp_path):
    p = _fake_csv(tmp_path)
    played = []
    gc.listen(p, "VT", player=played.append, ask=_keys("r", "x", "m", "f  sounds female, low noise", "U"))
    rows = gc.read(p)
    assert [r["perceived_gender"] for r in rows] == ["male", "female", "unsure"]
    assert {r["listener"] for r in rows} == {"VT"} and rows[1]["notes"] == "sounds female, low noise"
    assert [q.name for q in played] == ["u0.wav", "u0.wav", "u0.wav", "u1.wav", "u2.wav"]   # replay + re-prompt


def test_quit_keeps_answers_and_resume_asks_only_the_rest(tmp_path):
    p = _fake_csv(tmp_path)
    gc.listen(p, "VT", player=lambda q: None, ask=_keys("f", "q"))
    assert [r["perceived_gender"] for r in gc.read(p)] == ["female", "", ""]
    asked = []
    gc.listen(p, "AB", player=asked.append, ask=_keys("m", "m"))
    rows = gc.read(p)
    assert [q.name for q in asked] == ["u1.wav", "u2.wav"]
    assert [r["listener"] for r in rows] == ["VT", "AB", "AB"]


def test_summary_counts(tmp_path, capsys):
    p = _fake_csv(tmp_path)
    gc.listen(p, "VT", player=lambda q: None, ask=_keys("m", "f", "u"))
    s = gc.summary(p)
    assert s == {"rated": 3, "total": 3, "agree": 1, "differ": ["slr42-0001"], "unsure": ["slr42-0002"]}
    assert "eval_v1 stays frozen" in capsys.readouterr().out


def test_build_rows_first_enrollment_and_committed_f0_only(tmp_path):
    info = build_tiny_sets(tmp_path)                    # slr42 = even-numbered fake speakers
    rows = gc.build_rows(info["sets"] / "eval_v1" / "utts.csv")
    slr = sorted({u["speaker"] for u in info["utts"] if u["dataset"] == "slr42"})
    assert [r["speaker"] for r in rows] == slr
    for r in rows:
        first = next(u for u in info["utts"] if u["speaker"] == r["speaker"] and u["role"] == "enroll")
        assert r["utt_id"] == first["utt_id"] and r["f0_median_hz"] == "" and r["perceived_gender"] == ""


def test_build_refuses_to_erase_answers(tmp_path):
    p = _fake_csv(tmp_path)
    gc.listen(p, "VT", player=lambda q: None, ask=_keys("m", "q"))
    with pytest.raises(SystemExit, match="already has answers"):
        gc.main(["--build", "--csv", str(p)])


def test_frozen_files_are_refused(tmp_path):
    for target in (REPO / "shared/sets/roles.csv", REPO / "shared/sets/eval_v1/utts.csv"):
        with pytest.raises(SystemExit, match="frozen"):
            gc.write(target, [])
    assert _digest() == FROZEN


def test_committed_csv_matches_eval_v1():
    """shared/sets/slr42_gender_check.csv = build_rows(eval_v1) for the fixed columns (answers may differ)."""
    with open(REPO / "shared/sets/slr42_gender_check.csv", newline="", encoding="utf-8") as f:
        committed = list(csv.DictReader(f))
    built = gc.build_rows(REPO / "shared/sets/eval_v1/utts.csv")
    fixed = ("speaker", "utt_id", "path", "current_label", "f0_median_hz")
    assert [{k: r[k] for k in fixed} for r in committed] == [{k: r[k] for k in fixed} for r in built]
    assert len(committed) == 16 and {r["current_label"] for r in committed} == {"male"}
    assert {r["speaker"]: r["f0_median_hz"] for r in committed if r["f0_median_hz"]} == gc.F0_COMMITTED


def test_play_without_afplay_prints_the_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gc.shutil, "which", lambda name: None)
    gc.play(tmp_path / "clip.wav")
    assert str(tmp_path / "clip.wav") in capsys.readouterr().out
