"""E4 harness audit: are all results/*/metrics.json rows comparable? Read-only except for the report files.

    .venvs/eval/bin/python -m shared.eval.audit                      # eval_v2 headline → shared/eval/reports/audit.{json,md}
    .venvs/eval/bin/python -m shared.eval.audit --eval-set eval_v1   # reference → shared/eval/reports/eval_v1/audit.*

For every results/<id>/ it checks, against the CURRENT frozen sets and the reference row:
  harness      harness.version, eval_set, headline split, package versions (same as `original`?)
  coverage     details.test.coverage, n_speakers, n_trials (same-gender) vs. the trial list
  metrics      which headline metrics exist (eer_ignorant/lazy/semi, cer, utmos, rho_f0, demo_similarity)
  freshness    every test-split output file still matches the cache signature it was scored with
               (size + mtime, run.py's Cache.sig). A mismatch = audio regenerated after the eval → stale numbers
  ties         EER is tie-order dependent (scoring.eer, flagged 2026-10-03): count trial scores that are
               exactly equal across a target / non-target pair boundary; 0 means the issue cannot bite
  semi         eer_semi rests on eval_cache/semi_emb_test.json for the current checkpoint and eval outputs
  sets         sha256 of the set files (recorded so a later silent change is detectable)
Nothing in results/ is modified. Status per row: OK | PROVISIONAL | STALE | PARTIAL | NO_METRICS.
eval_v1 rows may carry harness 1.0 (1.1 only added --eval-set; v1 numbers are byte-identical).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.eval import evalsets
from shared.eval.attacker import audio_sig
from shared.eval.run import HARNESS_VERSION, Cache, find_output, speaker_models
from shared.io import REPO, RESULTS, SETS

REPORTS = Path(__file__).parent / "reports"
HEADLINE = ("eer_ignorant", "eer_lazy", "eer_semi", "cer", "utmos", "rho_f0")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def tied_scores(scores: np.ndarray, labels: np.ndarray) -> int:
    """Number of target scores exactly equal to some non-target score (ties that make eer() order-dependent)."""
    return int(np.isin(scores[labels == 1], scores[labels == 0]).sum())


EVAL_SET = evalsets.HEADLINE
OK_VERSIONS = {"eval_v1": {"1.0", HARNESS_VERSION}, "eval_v2": {HARNESS_VERSION}}


def audit_row(sid: str, utts: pd.DataFrame, trials: pd.DataFrame, ref: dict, ref_pkgs: dict) -> dict:
    d = RESULTS / sid
    row = {"system": sid, "issues": []}
    n_eval = len(list((d / "eval_audio").glob("*.wav"))) if (d / "eval_audio").exists() else 0
    row["eval_files"] = n_eval
    row["system_json"] = (d / "system.json").exists()
    mp = evalsets.metrics_path(d, EVAL_SET)
    if not mp.exists():
        row["status"] = "NO_METRICS"
        row["issues"].append(f"no {mp.name} ({n_eval}/832 eval files)")
        return row
    m = json.loads(mp.read_text())
    h = m.get("harness", {})
    row.update({"date": m.get("date"), "harness": h.get("version"), "eval_set": m.get("eval_set"), "split": m.get("split"),
                "coverage": m.get("details", {}).get("test", {}).get("coverage"),
                "n_speakers": m.get("n_speakers"), "n_trials": m.get("n_trials"),
                **{k: m.get(k) for k in HEADLINE}, "demo_similarity": bool(m.get("demo_similarity"))})
    if h.get("version") not in OK_VERSIONS[EVAL_SET]:
        row["issues"].append(f"harness {h.get('version')} not in {sorted(OK_VERSIONS[EVAL_SET])}")
    if m.get("eval_set") != evalsets.label(EVAL_SET):
        row["issues"].append(f"eval_set {m.get('eval_set')}")
    if m.get("split") != "test":
        row["issues"].append(f"headline split {m.get('split')}")
    n_sg = int(trials.same_gender.sum())
    if m.get("n_trials") != n_sg or m.get("n_speakers") != utts.speaker.nunique():
        row["issues"].append(f"n_trials {m.get('n_trials')} / n_speakers {m.get('n_speakers')} "
                             f"vs. set {n_sg} / {utts.speaker.nunique()}")
    cov = row["coverage"] or "?/?"
    partial = cov.split("/")[0] != cov.split("/")[-1]
    if partial:
        row["issues"].append(f"partial coverage {cov}")
    diff_pkgs = {k: v for k, v in h.get("packages", {}).items() if ref_pkgs.get(k) != v}
    if diff_pkgs:
        row["issues"].append(f"package versions differ from original: {diff_pkgs}")
    missing = [k for k in HEADLINE if m.get(k) is None]
    if missing:
        row["missing_metrics"] = missing

    # freshness: the audio scored is the audio on disk now
    cache = ref if sid == "original" else Cache(d / "eval_cache" / "features.json").data
    stale, absent = 0, 0
    for u, p in zip(utts.utt_id, utts.path):
        f = REPO / p if sid == "original" else find_output(d, u)
        c = cache.get(f"asv:{u}")
        if not f.exists() or c is None:
            absent += 1
        elif c["sig"] != Cache.sig(f):
            stale += 1
    row["stale_files"], row["unscored_files"] = stale, absent
    if stale:
        row["issues"].append(f"{stale} test outputs changed after they were scored")

    # ties in the trial scores (ignorant + lazy), same-gender trials
    if absent == 0:
        e_ref = {u: np.asarray(ref[f"asv:{u}"]["v"]) for u in utts.utt_id}
        e_sys = {u: np.asarray(cache[f"asv:{u}"]["v"]) for u in utts.utt_id}
        lab = (trials.label == "target").to_numpy().astype(int)
        ties = {}
        for att, enr in (("ignorant", e_ref), ("lazy", e_sys)):
            mod = speaker_models(enr, utts)
            s = np.array([mod[a] @ e_sys[b] for a, b in zip(trials.enroll_speaker, trials.trial_utt)])
            ties[att] = tied_scores(s[trials.same_gender.to_numpy()], lab[trials.same_gender.to_numpy()])
        row["tied_target_scores"] = ties
        if any(ties.values()):
            row["issues"].append(f"tied scores {ties}")

    # semi-informed embeddings: same checkpoint and same eval outputs as now
    if m.get("eer_semi") is not None:
        se, ck = d / "eval_cache" / "semi_emb_test.json", d / "eval_cache" / "asv_semi.pt"
        c = json.loads(se.read_text()) if se.exists() else {}
        files = [REPO / p if sid == "original" else find_output(d, u) for u, p in zip(utts.utt_id, utts.path)]
        if not ck.exists() or c.get("checkpoint_sig") != f"{ck.stat().st_size}:{ck.stat().st_mtime_ns}":
            row["issues"].append("eer_semi: checkpoint changed after scoring")
            stale += 1
        elif "audio_sig" in c and absent == 0 and c["audio_sig"] != audio_sig(files):
            row["issues"].append("eer_semi: eval outputs changed after semi scoring")
            stale += 1
        row["semi_train_set"] = m.get("details", {}).get("test", {}).get("asv", {}).get("semi", {}).get(
            "attacker", {}).get("train_set")
    if m.get("provisional"):
        row["issues"].append("provisional: " + m["provisional"])

    row["status"] = ("STALE" if stale else "PARTIAL" if partial else "PROVISIONAL" if m.get("provisional") else "OK")
    return row


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default=evalsets.HEADLINE, choices=evalsets.EVAL_SETS)
    global EVAL_SET
    EVAL_SET = ap.parse_args().eval_set
    sd = evalsets.set_dir(EVAL_SET)
    utts = pd.read_csv(sd / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(sd / "trials_test.csv")
    ref = Cache(RESULTS / "original" / "eval_cache" / "features.json").data
    ref_pkgs = json.loads(evalsets.metrics_path(RESULTS / "original", EVAL_SET).read_text()).get(
        "harness", {}).get("packages", {})
    rows = [audit_row(p.name, utts, trials, ref, ref_pkgs) for p in sorted(RESULTS.iterdir())
            if p.is_dir() and not p.name.startswith(".")]
    sets = {str(p.relative_to(REPO)): sha(p) for p in sorted(sd.glob("*.csv"))}
    for extra in (evalsets.demo_csv(EVAL_SET), *sorted(SETS.glob("attacker_train_v*.csv"))):
        sets[str(extra.relative_to(REPO))] = sha(extra)
    out = {"date": dt.date.today().isoformat(), "harness_version": HARNESS_VERSION, "eval_set": evalsets.label(EVAL_SET),
           "set_sha256_16": sets, "rows": rows}
    rdir = REPORTS if EVAL_SET == evalsets.HEADLINE else REPORTS / EVAL_SET
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    def f(v):
        return "" if v is None else f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    md = [f"# Harness audit ({out['date']}, harness {HARNESS_VERSION}, {out['eval_set']}, test split)", "",
          "Generated by `python -m shared.eval.audit`; do not edit by hand.", "",
          "| System | Status | Date | Coverage | EER ign | EER lazy | EER semi | CER | UTMOS | ρF0 | Ties (ign/lazy) | Issues |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t = r.get("tied_target_scores")
        md.append(f"| `{r['system']}` | {r['status']} | {f(r.get('date'))} | {f(r.get('coverage')) or str(r['eval_files']) + '/832 files'} "
                  f"| {f(r.get('eer_ignorant'))} | {f(r.get('eer_lazy'))} | {f(r.get('eer_semi'))} | {f(r.get('cer'))} "
                  f"| {f(r.get('utmos'))} | {f(r.get('rho_f0'))} | {'' if t is None else str(t['ignorant']) + '/' + str(t['lazy'])} "
                  f"| {'; '.join(r['issues'])} |")
    md += ["", "Set fingerprints (sha256, first 16 hex):", ""] + [f"- `{k}` `{v}`" for k, v in sets.items()]
    (rdir / "audit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
