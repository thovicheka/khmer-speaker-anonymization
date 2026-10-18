"""W7 listening test. Run: .venvs/website/bin/python -m pytest website/tests -q"""

import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))
import listening  # noqa: E402
import loader  # noqa: E402

SR = 16000


def wav(path: Path, f0=150.0, gain=0.2, dur=3.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(dur * SR)) / SR
    sf.write(str(path), (gain * np.sin(2 * np.pi * f0 * t)).astype(np.float32), SR, subtype="PCM_16")


@pytest.fixture
def repo(tmp_path):
    """Fake repo: 4 female + 4 male test speakers (2 enroll + 6 trial each, 8 shared sentence ids),
    2 complete systems, 1 with missing outputs, 1 mock, 1 without metrics."""
    root = tmp_path / "repo"
    rows = []
    for g, spks in (("female", "abcd"), ("male", "efgh")):
        for spk in spks:
            for i in range(8):
                role = "enroll" if i < 2 else "trial"
                utt = f"u_{spk}_{i}"
                rows.append({"utt_id": utt, "speaker": f"s-{spk}", "gender": g, "dataset": "iany", "text": "ក",
                             "path": f"data/clips/{utt}.wav", "split": "test", "role": role,
                             "sentence_id": f"sent-{i}", "duration": "3.0"})
                wav(root / "data" / "clips" / f"{utt}.wav", f0=120 + 10 * i)
    # dev rows and too-short clips must be ignored
    rows.append({**rows[5], "utt_id": "dev_x", "split": "dev"})
    rows.append({**rows[5], "utt_id": "short_x", "duration": "1.0"})
    sets = root / "shared" / "sets" / "eval_v1"
    sets.mkdir(parents=True)
    with open(sets / "utts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    trials = [r["utt_id"] for r in rows if r["role"] == "trial" and r["split"] == "test" and r["duration"] == "3.0"]
    res = root / "results"
    for sid, n_out, extra in (("a_en_one", len(trials), {}), ("b_km_two", len(trials), {}),
                              ("b_km_partial", len(trials) - 1, {}), ("a_en_mock", len(trials), {"mock": True}),
                              ("a_en_nometrics", len(trials), None)):
        (res / sid).mkdir(parents=True)
        (res / sid / "system.json").write_text(json.dumps({"id": sid, "name": sid, **(extra or {})}))
        if extra is not None:
            (res / sid / "metrics.json").write_text(json.dumps({"eer_lazy": 40}))
        for utt in trials[:n_out]:
            wav(res / sid / "eval_audio" / f"{utt}.wav", f0=300, gain=0.6)
    (res / "original").mkdir()
    (res / "original" / "system.json").write_text(json.dumps({"id": "original"}))
    return root


def make_plan(repo, **kw):
    kw = {"k": 2, "m": 2, "n_anchor": 2, "n_raters": 6, **kw}
    return listening.build_plan(root=repo, **kw)


def test_plan_conditions_and_latin_square(repo):
    plan = make_plan(repo)
    assert plan["conditions"] == ["original", "a_en_one", "b_km_two"]
    ex = plan["excluded"]
    assert set(ex) == {"b_km_partial", "a_en_mock", "a_en_nometrics"}
    assert "1/48" in ex["b_km_partial"] and ex["a_en_mock"] == "mock data" and ex["a_en_nometrics"] == "no metrics.json"
    assert plan["pool_size"] == 48
    C, conds, systems = 3, plan["conditions"], plan["conditions"][1:]
    meta = {}
    with open(repo / "shared/sets/eval_v1/utts.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["utt_id"]] = r
    for r, items in enumerate(plan["raters"]):
        q = [it for it in items if it["block"] == "quality"]
        assert items[:len(q)] == q                                   # Part 1 first, then Part 2
        assert Counter(it["condition"] for it in q) == {c: 2 for c in conds}
        assert len({it["a"]["utt"] for it in q}) == len(q)           # no utterance twice
        assert len({meta[it["a"]["utt"]]["sentence_id"] for it in q}) == len(q)   # no sentence twice
        p = [it for it in items if it["block"] == "pair"]
        kinds = Counter(it["kind"] for it in p)
        assert kinds == {"system": 4, "anchor_same": 2, "anchor_diff": 2, "check_identical": 2,
                         "check_cross_gender": 1}
        for it in p:
            a, b = it["a"], it["b"]
            assert a["src"].startswith("data/clips/")               # A is always original audio
            assert meta[a["utt"]]["role"] == "enroll"
            if it["kind"] == "system":
                assert a["speaker"] == b["speaker"] and b["src"].startswith(f"results/{it['condition']}/")
            if it["kind"] == "anchor_same":
                assert a["speaker"] == b["speaker"] and a["utt"] != b["utt"]
            if it["kind"] == "anchor_diff":
                assert a["speaker"] != b["speaker"] and a["gender"] == b["gender"]
            if it["kind"] == "check_identical":
                assert a == b
            if it["kind"] == "check_cross_gender":
                assert a["gender"] != b["gender"]
            if it["kind"] != "system":
                assert b["src"].startswith("data/clips/")
        assert Counter(it["condition"] for it in p if it["kind"] == "system") == {s: 2 for s in systems}
    # one Latin-square group (C raters): every utterance heard in every condition exactly once
    for g in range(2):
        seen = defaultdict(set)
        for items in plan["raters"][g * C:(g + 1) * C]:
            for it in items:
                if it["block"] == "quality":
                    seen[it["a"]["utt"]].add(it["condition"])
        assert all(v == set(conds) for v in seen.values()) and len(seen) == 2 * C
    # pairs: within a group of S raters, each (A, B-utterance) pair is heard once per system
    S = len(systems)
    combos = Counter((it["a"]["utt"], it["b"]["utt"], it["condition"]) for items in plan["raters"][:S]
                     for it in items if it["kind"] == "system")
    assert set(combos.values()) == {1}
    assert make_plan(repo)["raters"] == plan["raters"]               # deterministic
    with pytest.raises(ValueError, match="b_km_partial"):
        make_plan(repo, systems=["a_en_one", "b_km_partial"])
    assert make_plan(repo, systems=["b_km_two"])["conditions"] == ["original", "b_km_two"]


def _answer_all(sess, data_dir, identical=5, stop_after=None):
    """Answer like a careful rater: naturalness by condition, systems hide the voice."""
    nat = {"original": 5, "a_en_one": 2, "b_km_two": 3}
    sim = {"system": 2, "anchor_same": 5, "anchor_diff": 1, "check_identical": identical, "check_cross_gender": 1}
    done = False
    while not done:
        if stop_after is not None and sess["pos"] >= stop_after:
            return False
        it = sess["items"][sess["pos"]]
        sess["plays"]["a"] += 1
        r = ({"naturalness": nat[it["condition"]], "intelligibility": 4} if it["block"] == "quality"
             else {"similarity": sim[it["kind"]]})
        done = listening.record_answer(sess, r, data_dir=data_dir)
    return True


def test_session_flow_and_summary(repo, tmp_path):
    data_dir = tmp_path / "ld"
    plan = make_plan(repo)
    listening.save_plan(plan, data_dir)
    assert listening.summarize(data_dir=data_dir) is None           # plan, but no answers yet

    s1 = listening.start_session(plan, headphones=True, root=repo, data_dir=data_dir)
    assert s1["rater_index"] == 0
    files = [Path(it[x]["file"]) for it in s1["items"] for x in ("a", "b") if x in it]
    assert all(f.is_file() and f.parent == data_dir / "stim" / s1["rater_id"] for f in files)
    assert len({f.name for f in files}) == len(files)               # random names, even for identical pairs
    assert not any("a_en" in f.name or "u_" in f.name for f in files)
    q = [it for it in s1["items"] if it["block"] == "quality"]
    loud = sf.read(next(it["a"]["file"] for it in q if it["condition"] == "a_en_one"))[0]   # source gain 0.6
    quiet = sf.read(next(it["a"]["file"] for it in q if it["condition"] == "original"))[0]  # source gain 0.2
    assert abs(np.sqrt((loud ** 2).mean()) - np.sqrt((quiet ** 2).mean())) < 0.01   # loudness-normalized
    assert _answer_all(s1, data_dir)
    assert not (data_dir / "stim" / s1["rater_id"]).exists()        # stimuli deleted at the end

    s2 = listening.start_session(plan, headphones=False, root=repo, data_dir=data_dir)
    _answer_all(s2, data_dir, identical=1)                          # fails the identical-pair check
    s3 = listening.start_session(plan, headphones=True, root=repo, data_dir=data_dir)
    assert not _answer_all(s3, data_dir, stop_after=3)              # quit early (Part 1 only)
    assert (s2["rater_index"], s3["rater_index"]) == (1, 2)

    res = listening.summarize(data_dir=data_dir, n_boot=200)
    assert res["raters"] == {"started": 3, "finished": 2, "with_answers": 3, "used": 1,
                             "excluded_failed_check": 1, "excluded_incomplete_checks": 1}
    q = res["quality"]
    assert q["original"]["naturalness"]["mean"] == 5 and q["a_en_one"]["naturalness"]["mean"] == 2
    assert q["b_km_two"]["intelligibility"]["n"] == 2 and q["b_km_two"]["intelligibility"]["n_raters"] == 1
    assert q["original"]["naturalness"]["ci95_rater_boot"] is None  # one rater: no cluster bootstrap
    sim = res["similarity"]
    assert sim["a_en_one"]["mean"] == 2 and sim["a_en_one"]["share_same_4_5"] == 0
    assert sim["original (same speaker)"]["share_same_4_5"] == 1
    assert sim["original (diff speaker)"]["mean"] == 1
    md = listening.summary_markdown(res)
    assert "**1 used**" in md and "| a_en_one |" in md

    sessions = list(csv.DictReader(open(data_dir / "answers" / "sessions.csv", encoding="utf-8")))
    assert [r["event"] for r in sessions] == ["start", "finish", "start", "finish", "start"]
    assert sessions[2]["headphones"] == "no"
    assert set(sessions[0]) == set(listening.SESSION_FIELDS)        # no personal data columns


def test_concurrent_appends_and_unique_rater_indices(tmp_path):
    """4 processes x 25 sessions: every row intact, every rater index handed out exactly once."""
    data_dir = tmp_path / "ld"
    script = f"""
import sys; sys.path.insert(0, {str(WEB)!r})
import listening
from pathlib import Path
d = Path({str(data_dir)!r})
for i in range(25):
    def row(existing):
        n = sum(1 for e in existing if e["event"] == "start")
        return {{"time_utc": "t", "event": "start", "plan_id": "p", "rater_id": f"{{sys.argv[1]}}-{{i}}",
                "rater_index": n, "consent": "yes", "headphones": "no", "n_items": 1}}
    listening._append(d / "answers" / "sessions.csv", listening.SESSION_FIELDS, row)
"""
    procs = [subprocess.Popen([sys.executable, "-c", script, str(p)]) for p in range(4)]
    assert all(p.wait(60) == 0 for p in procs)
    rows = list(csv.DictReader(open(data_dir / "answers" / "sessions.csv", encoding="utf-8")))
    assert len(rows) == 100 and all(r["consent"] == "yes" for r in rows)
    assert sorted(int(r["rater_index"]) for r in rows) == list(range(100))


def test_summary_cli_without_answers(repo, tmp_path, monkeypatch, capsys):
    data_dir = tmp_path / "ld"
    monkeypatch.setattr(listening, "DATA_DIR", data_dir)
    out = tmp_path / "s.json"
    listening.main(["summary", "--json", str(out)])                 # no plan at all
    listening.save_plan(make_plan(repo), data_dir)
    listening.main(["summary", "--json", str(out)])                 # plan, no answers
    assert capsys.readouterr().out.count("No responses yet") == 2 and not out.exists()


def test_tab_only_in_lab_mode(repo, tmp_path, monkeypatch):
    import app
    data_dir = tmp_path / "ld"
    monkeypatch.setattr(listening, "DATA_DIR", data_dir)
    listening.save_plan(make_plan(repo), data_dir)
    data = loader.load(repo / "results", demo_csv=tmp_path / "none.csv")

    def labels(blocks):
        import gradio as gr
        return [b.label for b in blocks.blocks.values() if isinstance(b, gr.Tab)]

    assert "Listening test" not in labels(app.build(data))

    class FakeLab:
        lab = True
        listing = staticmethod(lambda: [])
        busy = staticmethod(lambda: "")
    monkeypatch.setattr(app, "BACKEND", FakeLab())
    assert "Listening test" in labels(app.build(data))
