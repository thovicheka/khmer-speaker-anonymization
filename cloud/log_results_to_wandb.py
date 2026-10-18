"""Push results/<id>/metrics.json (+ system.json card, run_log.json, demo clips) to Weights & Biases.

One W&B run per system (name = system id, config = the system card, summary = the metrics), plus one
`leaderboard` run holding a wandb.Table of every system, so the team and the advisor can sort, filter and
listen without cloning the repo. Re-running overwrites the same runs (id = system id), so it is idempotent.

Usage (repo root):
    python cloud/log_results_to_wandb.py --dry-run                 # print what would be logged, no network
    python cloud/log_results_to_wandb.py                           # every system
    python cloud/log_results_to_wandb.py --system b_km_knnvc_kmpool --audio
Env: WANDB_PROJECT (default khmer-speaker-anonymization), WANDB_ENTITY (your team), WANDB_API_KEY.
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRIC_KEYS = ["eer_ignorant", "eer_lazy", "eer_semi", "cer", "cer_original", "utmos", "utmos_original",
               "rho_f0", "demo_similarity", "n_speakers", "n_trials"]
TABLE_COLS = ["system", "track", "family", "origin_language", "eval_set", "date", "status"] + METRIC_KEYS + [
    "eer_ci95_lo", "eer_ci95_hi", "rtf"]


def load(sysdir: Path) -> dict | None:
    m = sysdir / "metrics.json"
    if not m.exists():
        return None
    metrics = json.loads(m.read_text())
    card = json.loads((sysdir / "system.json").read_text()) if (sysdir / "system.json").exists() else {}
    run_log = json.loads((sysdir / "run_log.json").read_text()) if (sysdir / "run_log.json").exists() else {}
    if not isinstance(run_log, dict):  # some runners write a list of per-utterance timings
        run_log = {}
    # eer_ci95 = {"eer_ignorant": [lo, hi], "eer_lazy": [...], "eer_semi": [...]} (TASKS.md §1.4)
    ci = (metrics.get("eer_ci95") or {}).get("eer_ignorant") or [None, None]
    row = {"system": sysdir.name,
           "track": card.get("track", "reference" if sysdir.name == "original" else ""),
           "family": card.get("family", ""), "origin_language": card.get("origin_language", ""),
           "eval_set": metrics.get("eval_set", ""), "date": metrics.get("date", ""),
           "status": card.get("status", ""),
           "eer_ci95_lo": ci[0], "eer_ci95_hi": ci[1], "rtf": card.get("rtf", run_log.get("rtf"))}
    for k in METRIC_KEYS:
        row[k] = metrics.get(k)
    return {"row": row, "metrics": metrics, "card": card, "run_log": run_log}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", action="append", help="system id(s); default: every results/<id> with metrics.json")
    ap.add_argument("--audio", action="store_true", help="also upload the 20 demo clips in results/<id>/audio/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "khmer-speaker-anonymization"))
    ap.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"))
    args = ap.parse_args()

    ids = args.system or sorted(p.name for p in RESULTS.iterdir() if p.is_dir())
    loaded = {i: load(RESULTS / i) for i in ids}
    loaded = {i: v for i, v in loaded.items() if v}
    if not loaded:
        raise SystemExit("no results/<id>/metrics.json found")

    if args.dry_run:
        head = ["system", "track", "eer_ignorant", "eer_lazy", "eer_semi", "cer", "utmos", "rho_f0", "rtf"]
        print(" | ".join(f"{h:>13}" for h in head))
        for i, v in loaded.items():
            r = v["row"]
            print(" | ".join(f"{(r[h] if r[h] is not None else '-')!s:>13}" for h in head))
        print(f"\n{len(loaded)} systems → project {args.project!r}, entity {args.entity!r} (dry run, nothing sent)")
        return

    import wandb  # imported late so --dry-run needs no install

    for i, v in loaded.items():
        run = wandb.init(project=args.project, entity=args.entity, id=i, name=i, resume="allow",
                         job_type="evaluate", tags=[t for t in (v["row"]["track"], v["row"]["eval_set"]) if t],
                         config={"card": v["card"], "harness": v["metrics"].get("harness"),
                                 "notes": v["metrics"].get("notes")}, reinit=True)
        run.summary.update({k: v["row"][k] for k in METRIC_KEYS + ["eer_ci95_lo", "eer_ci95_hi", "rtf"]})
        run.summary.update({f"ci95/{k}": ci for k, ci in (v["metrics"].get("eer_ci95") or {}).items()})
        art = wandb.Artifact(f"{i}-results", type="metrics")
        for f in ("metrics.json", "system.json", "run_log.json"):
            if (RESULTS / i / f).exists():
                art.add_file(str(RESULTS / i / f))
        run.log_artifact(art)
        if args.audio:
            clips = sorted((RESULTS / i / "audio").glob("*.wav"))
            run.log({"demo_clips": [wandb.Audio(str(c), caption=c.stem) for c in clips]})
        run.finish()

    run = wandb.init(project=args.project, entity=args.entity, id="leaderboard", name="leaderboard",
                     resume="allow", job_type="report", reinit=True)
    table = wandb.Table(columns=TABLE_COLS, data=[[v["row"][c] for c in TABLE_COLS] for v in loaded.values()])
    run.log({"leaderboard": table})
    run.finish()
    print(f"logged {len(loaded)} systems + leaderboard to {args.project}")


if __name__ == "__main__":
    main()
