"""B5 sweep driver: McAdams coefficient range for Khmer, chosen on DEV with a rule fixed before any data was seen.

    python3 systems/b_km_mcadams_tuned/sweep.py grid                 # print the pre-registered grid
    python3 systems/b_km_mcadams_tuned/sweep.py run [--dry-run] [--points c080_h05,...]
    python3 systems/b_km_mcadams_tuned/sweep.py select [--allow-missing] [--eval-set eval_v1]
    python3 systems/b_km_mcadams_tuned/sweep.py final  [--dry-run]

run     per grid point (resumable: points with dev metrics are skipped):
          <B5 venv> -m shared.batch --system b_km_mcadams_tuned/sweep/<id> ... --sets eval_v2 --splits dev
          <eval venv> -m shared.eval.run --system b_km_mcadams_tuned/sweep/<id> --splits dev --metrics asv,cer
                      --eval-set eval_v2                      → metrics.json            (selection)
          <eval venv> ... same with --eval-set eval_v1        → metrics_eval_v1.json    (sensitivity, from caches)
        → results/b_km_mcadams_tuned/sweep/<id>/{metrics*.json, run_log.json, eval_audio/ (gitignored)}
select  reads ONLY details.dev of every point, applies RULE (below), writes .../sweep/selection.json
        (--eval-set eval_v1: the same rule on the v1 labels → selection_eval_v1.json, a sensitivity check only)
final   the selected range as system b_km_mcadams_tuned: demo_v2 + eval_v2 → card → harness on TEST (once;
        eval_v2 headline, then eval_v1 appendix from the caches) → paired comparison with A1
        (shared.eval.compare a_en_mcadams b_km_mcadams_tuned) → compare_vs_a1.json (+ _eval_v1.json)

Eval set (deviation, 2026-10-07, before any B5 output existed): the pre-registration said "eval_v1 dev". The LEAD
made eval_v2 (eval_v1 with the 16 SLR42 speakers relabelled female; same utterances and pairs) the headline protocol
on 2026-10-07 22:30, so selection uses eval_v2 dev. McAdams ignores gender, so the audio is the same under both
label sets; only which dev trials count as same-gender changes. The v1 selection is reported as a sensitivity check.

Pre-registered (2026-10-03, before any B5 output existed; also in README.md and research/06 §B5):
  GRID  alpha ~ U(c − h, c + h) per utterance, c ∈ {0.70, 0.75, 0.80, 0.85, 0.90}, h ∈ {0, 0.05, 0.10}
        (h = 0: one fixed alpha), plus the A1 reference U(0.50, 0.90) = VPC 2024 B2. 16 points.
  RULE  privacy P = min(EER_ignorant, EER_lazy) on dev same-gender trials (harness definition, pooled genders);
        content = dev corpus CER (harness). Feasible: P >= P of the A1 reference point (same sweep, same dev
        data). Choose the feasible point with the LOWEST CER. Ties (equal at the 2 decimals stored in
        metrics.json): higher P, then smaller h, then larger c. The A1 point is always feasible, so the rule
        always returns a point; if it returns A1 itself, the finding is "no better range on the grid".
  TEST  only the selected point is run on test, once; reported with paired 95% CIs against A1.
Only depends on the standard library (subprocesses use the two venvs), so plain `python3` runs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SYSTEM = "b_km_mcadams_tuned"
OUT = REPO / "results" / SYSTEM
SWEEP = OUT / "sweep"
ENTRY = f"systems/{SYSTEM}/anonymize.py:anonymize"
B5_PY = os.environ.get("B5_PY", str(REPO / ".venvs" / SYSTEM / "bin" / "python"))
EVAL_PY = os.environ.get("EVAL_PY", str(REPO / ".venvs" / "eval" / "bin" / "python"))

CENTRES = (0.70, 0.75, 0.80, 0.85, 0.90)
HALF_WIDTHS = (0.0, 0.05, 0.10)
REF_ID = "c070_h20"                                  # U(0.50, 0.90) = A1 / VPC 2024 B2
EVAL_SET, REF_SET = "eval_v2", "eval_v1"             # headline (selection, test) / appendix (sensitivity)
DEMO_SET = "demo_v2"


def metrics_file(d: Path, eval_set: str = EVAL_SET) -> Path:
    """The harness's file for an eval set (shared/eval/evalsets.py: headline → metrics.json)."""
    return d / ("metrics.json" if eval_set == EVAL_SET else f"metrics_{eval_set}.json")


def point_id(c: float, h: float) -> str:
    return f"c{round(c * 100):03d}_h{round(h * 100):02d}"


def grid() -> dict[str, dict]:
    pts = {}
    for c in CENTRES:
        for h in HALF_WIDTHS:
            pts[point_id(c, h)] = {"c": c, "h": h, "alpha_low": round(c - h, 2), "alpha_high": round(c + h, 2)}
    pts[REF_ID] = {"c": 0.70, "h": 0.20, "alpha_low": 0.50, "alpha_high": 0.90}
    return pts


RULE = ("P = min(EER_ignorant, EER_lazy) on dev same-gender trials; feasible if P >= P(A1 reference "
        f"{REF_ID} = U(0.50, 0.90)); choose the feasible point with the lowest dev CER; ties at the stored "
        "2 decimals: higher P, then smaller h, then larger c.")


# ------------------------------------------------------------------ selection (pure, unit-tested)

def dev_row(metrics: dict) -> dict:
    """The numbers the rule may use: dev split only. Refuses metrics that contain test-split results."""
    det = metrics.get("details", {})
    if "test" in det:
        raise ValueError(f"{metrics.get('system_id')}: sweep points must be evaluated on dev only (found test)")
    d = det["dev"]
    ign, lazy = d["asv"]["ignorant"], d["asv"]["lazy"]
    return {"eer_ignorant": ign["eer"], "eer_lazy": lazy["eer"], "P": min(ign["eer"], lazy["eer"]),
            "eer_ignorant_ci95": ign.get("ci95"), "eer_lazy_ci95": lazy.get("ci95"),
            "eer_ignorant_by_gender": [ign.get("eer_male"), ign.get("eer_female")],
            "eer_lazy_by_gender": [lazy.get("eer_male"), lazy.get("eer_female")],
            "cer": d["cer"], "cer_original": d["cer_original"], "cer_by_dataset": d.get("cer_by_dataset"),
            "n_speakers": d.get("n_speakers"), "n_trials": d.get("n_trials"), "coverage": d.get("coverage")}


def select(rows: dict[str, dict], pts: dict[str, dict] | None = None) -> dict:
    """rows: point id → dev_row(). Returns {"chosen", "feasible", "ref_P"} following RULE."""
    pts = pts or grid()
    if REF_ID not in rows:
        raise ValueError(f"the A1 reference point {REF_ID} has no dev metrics: the rule cannot be applied")
    ref_p = rows[REF_ID]["P"]
    feasible = sorted(k for k, r in rows.items() if r["P"] >= ref_p)
    chosen = min(feasible, key=lambda k: (rows[k]["cer"], -rows[k]["P"], pts[k]["h"], -pts[k]["c"]))
    return {"chosen": chosen, "feasible": feasible, "ref_P": ref_p}


# ------------------------------------------------------------------ steps

def sh(cmd: list[str], dry: bool) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return 0 if dry else subprocess.call(cmd, cwd=REPO)


def has_dev_metrics(pid: str, eval_set: str = EVAL_SET) -> bool:
    p = metrics_file(SWEEP / pid, eval_set)
    if not p.exists():
        return False
    d = json.loads(p.read_text()).get("details", {}).get("dev", {})
    return "cer" in d and "lazy" in d.get("asv", {})


def cmd_run(args):
    pts = grid()
    ids = args.points.split(",") if args.points else list(pts)
    failed = []
    for pid in ids:
        p = pts[pid]
        if has_dev_metrics(pid) and not args.dry_run:
            print(f"[{pid}] dev metrics exist, skipped")
            continue
        sid = f"{SYSTEM}/sweep/{pid}"
        params = json.dumps({"alpha_low": p["alpha_low"], "alpha_high": p["alpha_high"]})
        rc = sh([B5_PY, "-m", "shared.batch", "--system", sid, "--entrypoint", ENTRY, "--params", params,
                 "--sets", EVAL_SET, "--splits", "dev"], args.dry_run)
        for es in (EVAL_SET, REF_SET):           # v1 = re-scoring the same audio from the caches (seconds)
            rc = rc or sh([EVAL_PY, "-m", "shared.eval.run", "--system", sid, "--splits", "dev",
                           "--metrics", "asv,cer", "--eval-set", es], args.dry_run)
        if rc:
            failed.append(pid)
            print(f"!!! [{pid}] failed (exit {rc}); continuing", flush=True)
    if args.dry_run:
        print(f"dry run: {len(ids)} points, nothing executed")
        return 0
    print(f"sweep done: {len(ids) - len(failed)}/{len(ids)} points ok" + (f", failed: {failed}" if failed else ""))
    return 1 if failed else 0


def cmd_select(args):
    pts = grid()
    rows, missing = {}, []
    for pid in pts:
        p = metrics_file(SWEEP / pid, args.eval_set)
        if not has_dev_metrics(pid, args.eval_set):
            missing.append(pid)
            continue
        rows[pid] = dev_row(json.loads(p.read_text()))
    if missing and not args.allow_missing:
        sys.exit(f"{len(missing)}/{len(pts)} points have no dev metrics: {missing}. Run `sweep.py run`, or pass "
                 "--allow-missing to apply the rule to the points that ran (the missing ones are reported).")
    origs = {r["cer_original"] for r in rows.values()}
    if len(origs) != 1:
        sys.exit(f"dev cer_original differs between points ({sorted(origs)}): not the same CER utterances")
    sel = select(rows, pts)
    out = {"rule": RULE, "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest()[:16],
           "grid": pts, "split": "dev", "eval_set": args.eval_set,
           "role": "selection" if args.eval_set == EVAL_SET else "sensitivity check only (not used for the test run)",
           "missing_points": missing, **sel,
           "chosen_params": {k: pts[sel["chosen"]][k] for k in ("alpha_low", "alpha_high")},
           "rows": rows}
    SWEEP.mkdir(parents=True, exist_ok=True)
    sel_path = SWEEP / ("selection.json" if args.eval_set == EVAL_SET else f"selection_{args.eval_set}.json")
    sel_path.write_text(json.dumps(out, indent=2))
    print("| point | alpha range | EER ign | EER lazy | P | CER | feasible |\n|---|---|---|---|---|---|---|")
    for pid in sorted(rows, key=lambda k: (pts[k]["c"], pts[k]["h"])):
        r, p = rows[pid], pts[pid]
        mark = "**chosen**" if pid == sel["chosen"] else ("yes" if pid in sel["feasible"] else "")
        print(f"| {pid}{' (A1)' if pid == REF_ID else ''} | {p['alpha_low']:.2f}–{p['alpha_high']:.2f} | "
              f"{r['eer_ignorant']} | {r['eer_lazy']} | {r['P']} | {r['cer']} | {mark} |")
    print(f"→ {sel_path}  chosen {sel['chosen']} {out['chosen_params']}")


CARD = dict(
    name="McAdams coefficient, range tuned for Khmer on dev", family="signal-processing",
    how_it_works="The same signal processing as the McAdams baseline (each 20 ms frame's formants are moved by "
                 "raising the LPC pole angles to a power alpha), but alpha is drawn from a range chosen on Khmer "
                 "development speakers instead of the English-tuned 0.5–0.9.",
    khmer_adaptation="McAdams coefficient range selected on the Khmer eval_v1 DEV split with a pre-registered rule "
                     "(lowest dev CER among ranges whose privacy is not below A1's on dev); A1's code is run "
                     "unchanged. Selection record: results/b_km_mcadams_tuned/sweep/selection.json.",
    baseline="a_en_mcadams (A1, VPC 2024 B2: alpha ~ U(0.5, 0.9))",
    source={"paper": "https://arxiv.org/abs/2011.01130",
            "code": "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024", "weights": None},
    license="GPL-3.0 (VPC 2024 code, run unchanged from systems/a_en_mcadams)",
    entrypoint=ENTRY)


def cmd_final(args):
    sel = json.loads((SWEEP / "selection.json").read_text())
    chosen, params = sel["chosen"], sel["chosen_params"]
    mpath = OUT / "metrics.json"
    if mpath.exists() and "test" in json.loads(mpath.read_text()).get("details", {}) and not args.rerun:
        sys.exit(f"{mpath} already has test-split results: B5 reports on test ONCE. Pass --rerun only for a "
                 "harness rerun of the same selected system (never to try another grid point).")
    print(f"final: {chosen} {params}")
    rc = sh([B5_PY, "-m", "shared.batch", "--system", SYSTEM, "--entrypoint", ENTRY, "--params", json.dumps(params),
             "--sets", f"{DEMO_SET},{EVAL_SET}"], args.dry_run)
    if rc:
        return rc
    if not args.dry_run:            # determinism check: the dev outputs must equal the sweep point's
        same = n = 0
        for f in sorted((SWEEP / chosen / "eval_audio").glob("*.wav")):
            g = OUT / "eval_audio" / f.name
            n += 1
            same += g.exists() and g.read_bytes() == f.read_bytes()
        repro = f"{same}/{n} dev outputs byte-identical to sweep point {chosen}"
        print(repro)
        sys.path.insert(0, str(REPO / "systems" / "b_common"))
        import card
        card.CARDS[SYSTEM] = {**CARD, "run_params": params,
                              "params": {"lp_order": 20, "win_ms": 20, "shift_ms": 10,
                                         "mcadams_coefficient": f"U({params['alpha_low']}, {params['alpha_high']}) "
                                                                "per utterance, seeded with sha256(utt_id) as in A1",
                                         "selected_point": chosen, "selection_rule": sel["rule"]}}
        card.write(SYSTEM, extra={"selection": f"results/{SYSTEM}/sweep/selection.json", "sweep_reproduced": repro})
    for es in (EVAL_SET, REF_SET):               # headline first; the appendix re-scores from the caches
        rc = sh([EVAL_PY, "-m", "shared.eval.run", "--system", SYSTEM, "--eval-set", es], args.dry_run)
        if rc:
            return rc
    for es in (EVAL_SET, REF_SET):
        name = "compare_vs_a1.json" if es == EVAL_SET else f"compare_vs_a1_{es}.json"
        cmd = [EVAL_PY, "-m", "shared.eval.compare", "a_en_mcadams", SYSTEM, "--n-boot", "2000", "--eval-set", es]
        print("$ " + " ".join(cmd) + f" > results/{SYSTEM}/{name}", flush=True)
        if not args.dry_run:
            res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            if res.returncode:
                print(res.stderr[-2000:])
                return res.returncode
            (OUT / name).write_text(res.stdout)
            print(res.stdout)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("grid")
    r = sub.add_parser("run")
    r.add_argument("--points", help="comma list of point ids (default: all 16)")
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("--allow-missing", action="store_true")
    s.add_argument("--eval-set", default=EVAL_SET, choices=(EVAL_SET, REF_SET),
                   help=f"{EVAL_SET} = the selection; {REF_SET} = sensitivity check (selection_{REF_SET}.json)")
    f = sub.add_parser("final")
    f.add_argument("--dry-run", action="store_true")
    f.add_argument("--rerun", action="store_true", help="recompute the SAME selected system (e.g. harness fix)")
    args = ap.parse_args()
    if args.cmd == "grid":
        print(json.dumps({"grid": grid(), "reference": REF_ID, "rule": RULE}, indent=1))
        return 0
    return {"run": cmd_run, "select": cmd_select, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
