"""shared/eval/leaderboard.py (E3 pre-registered comparisons) and the semi-informed ΔEER in compare.py.
Synthetic caches only; no models."""

import json

import numpy as np
import pandas as pd
import pytest

from test_compare_identity import _run_compare, _write_cache, caches  # noqa: F401  (fixture re-export)


# ------------------------------------------------------------------ Holm + decision rule (pure functions)

def test_holm_step_down():
    from shared.eval.leaderboard import holm
    # sorted 0.01 ≤ .05/3 → reject; 0.03 > .05/2 → stop, everything after is kept
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": True, "b": False, "c": False}
    assert holm({"a": 0.001, "b": 0.02, "c": 0.04}) == {"a": True, "b": True, "c": True}


def test_holm_missing_comparisons_count_as_p1():
    """The registered family is 7; pending ones enter with p = 1, so a lone p = 0.045 is not significant."""
    from shared.eval.leaderboard import holm
    fam = {"C1": 0.045, **{f"C{i}": 1.0 for i in range(2, 8)}}
    assert holm(fam)["C1"] is False
    fam["C1"] = 0.005                      # ≤ 0.05 / 7
    assert holm(fam)["C1"] is True


def test_p_two_sided():
    from shared.eval.leaderboard import p_two_sided
    assert p_two_sided(0.0) == 0.0 and p_two_sided(1.0) == 0.0
    assert p_two_sided(0.5) == 1.0 and p_two_sided(0.98) == pytest.approx(0.04)


def _c(primary, reject, d_cer, lazy, semi=None):
    r = {"delta_cer": {"observed": d_cer[0], "ci95": d_cer[1:]},
         "delta_eer_lazy": {"observed": lazy[0], "ci95": lazy[1:]}}
    if semi:
        r["delta_eer_semi"] = {"observed": semi[0], "ci95": semi[1:]}
    return {"primary": primary, "holm_reject": reject, "result": r}


def test_verdicts():
    from shared.eval.leaderboard import verdict
    assert verdict(_c("cer", True, (-5, -8, -2), (1, -3, 4))) == "better"
    assert verdict(_c("cer", True, (-5, -8, -2), (-4, -9, 1))) == "trade-off"        # lazy CI below −5
    assert verdict(_c("cer", True, (4, 2, 6), (1, -3, 4))) == "worse"
    assert verdict(_c("cer", False, (-2, -5, 1), (-8, -11, -6))) == "worse"           # whole CI below −5
    assert verdict(_c("cer", False, (-2, -5, 1), (1, -3, 4))) == "no evidence"
    # semi replaces lazy when both systems have it
    assert verdict(_c("cer", True, (-5, -8, -2), (1, -3, 4), semi=(-6, -9, -2))) == "trade-off"
    assert verdict(_c("cer", True, (-5, -8, -2), (1, -3, 4), semi=(-7, -9, -5.5))) == "trade-off"  # still a trade-off
    assert verdict(_c("cer", False, (-1, -4, 2), (1, -3, 4), semi=(-7, -9, -5.5))) == "worse"
    assert verdict(_c("privacy", True, (6, 1, 12), (5, 2, 8))).startswith("more private, CER cost +6")


# ------------------------------------------------------------------ ΔEER semi in compare.py

def _write_semi(results, sid, emb, ck_bytes=b"ck"):
    d = results / sid / "eval_cache"
    (d / "asv_semi.pt").write_bytes(ck_bytes)
    ck = d / "asv_semi.pt"
    (d / "semi_emb_test.json").write_text(json.dumps(
        {"checkpoint_sig": f"{ck.stat().st_size}:{ck.stat().st_mtime_ns}",
         "emb": {u: [float(x) for x in v] for u, v in emb.items()}}))


def test_delta_semi_matches_harness_eer(fake_repo, caches, monkeypatch, capsys):  # noqa: F811
    from shared.eval import run
    sets = fake_repo["sets"] / "eval_v1"
    utts = pd.read_csv(sets / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(sets / "trials_test.csv")
    # semi-informed embeddings: 'good' system's attacker sees through it, 'anon' system's attacker does not
    _write_semi(fake_repo["results"], "good", caches["good"])
    _write_semi(fake_repo["results"], "anon", caches["anon"])
    out = _run_compare(monkeypatch, capsys, "good", "anon")

    def e(emb):
        return run.eer_block(trials, run.score_trials(trials, run.speaker_models(emb, utts), emb), ci=False)["eer"]
    assert out["delta_eer_semi"]["observed"] == pytest.approx(round(e(caches["anon"]) - e(caches["good"]), 2), abs=0.011)
    assert out["delta_eer_lazy"]["observed"] == out["delta_eer_semi"]["observed"]   # same embeddings here


def test_delta_semi_absent_if_one_side_missing_or_stale(fake_repo, caches, monkeypatch, capsys):  # noqa: F811
    _write_semi(fake_repo["results"], "good", caches["good"])
    assert "delta_eer_semi" not in _run_compare(monkeypatch, capsys, "good", "anon", 50)
    _write_semi(fake_repo["results"], "anon", caches["anon"])
    (fake_repo["results"] / "anon" / "eval_cache" / "asv_semi.pt").write_bytes(b"retrained!")   # new checkpoint
    assert "delta_eer_semi" not in _run_compare(monkeypatch, capsys, "good", "anon", 50)


def test_leaderboard_end_to_end(fake_repo, caches, monkeypatch):  # noqa: F811
    """Registered pairs whose systems don't exist are 'pending'; an existing pair is compared."""
    from shared.eval import leaderboard as lb
    for sid in ("original", "good", "anon"):
        (fake_repo["results"] / sid / "metrics.json").write_text(json.dumps({"eer_lazy": 1.0}))
    monkeypatch.setattr(lb, "PRIMARY", [("C1", "good", "anon", "q", "cer", False),
                                        ("C2", "good", "missing_sys", "q", "cer", False)])
    monkeypatch.setattr(lb, "SECONDARY", [])
    monkeypatch.setattr(lb, "REPORTS", fake_repo["root"] / "reports")
    comp = lb.comparisons(n_boot=100)
    c1, c2 = comp["primary"]
    assert c1["status"] == "done" and c1["holm_m"] == 2 and c1["verdict"] in ("worse", "trade-off")
    assert c2["status"] == "pending" and "verdict" not in c2
    lb.write(lb.table_rows(), comp)
    assert (fake_repo["root"] / "reports" / "comparisons.md").read_text().count("| C") == 2


def test_p_two_sided_identical_systems_and_floor():
    """Δ ≡ 0 (identical systems) must give p = 1, not 0; continuous Δ unchanged; one-sided extremes → 0."""
    from shared.eval.leaderboard import p_two_sided
    assert p_two_sided(1.0, 0.0) == 1.0                    # every resample exactly 0
    assert p_two_sided(0.0225, 0.0225) == 0.045            # C1-like, no ties: as before
    assert p_two_sided(1.0, 1.0) == 0.0 and p_two_sided(0.0) == 0.0
    assert p_two_sided(0.6, 0.5) == min(1.0, 2 * min(0.55, 0.45))
