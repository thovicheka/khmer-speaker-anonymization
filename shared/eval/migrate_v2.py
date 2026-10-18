"""One-time switch to harness 1.1 / eval_v2 headline (LEAD 2026-10-07 22:30), from the caches only.

    .venvs/eval/bin/python -m shared.eval.migrate_v2 [--systems a b ...] [--dry-run]

For every results/<id>/metrics.json that still holds khm_eval_v1: run.py --eval-set eval_v2 with the same metrics
and splits as the v1 file (cer_alt too if it had it). run.py first moves the v1 file, byte-identical, to
metrics_eval_v1.json. Then the semi-informed attacker is re-scored on both sets from its cached embeddings
(attacker.py --rescore) if the system has one.
Every model call is replaced by a function that raises, so a cache miss stops the system instead of silently
running ECAPA / Qwen3-ASR / UTMOS (no lock needed; the systems with a miss are listed at the end).
"""

from __future__ import annotations

import argparse
import json
import sys

from shared.eval import evalsets, models
from shared.io import RESULTS


class CacheMiss(RuntimeError):
    pass


def _no_model(name):
    def f(*a, **k):
        raise CacheMiss(f"{name} would run (cache miss)")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="also re-score systems already on eval_v2 (full metrics)")
    args = ap.parse_args()
    for fn in ("ecapa_embed", "transcribe", "transcribe_alt", "utmos", "rho_f0"):
        setattr(models, fn, _no_model(fn))
    from shared.eval import attacker, run

    todo = []
    for d in sorted(p for p in RESULTS.iterdir() if (p / "metrics.json").exists()):
        if args.systems and d.name not in args.systems:
            continue
        m = json.loads((d / "metrics.json").read_text())
        if m.get("eval_set") == evalsets.label("eval_v1") or (args.refresh and m.get("eval_set") == evalsets.label("eval_v2")):
            todo.append((d.name, m))
    # `original` first: every other system's ignorant attacker reads the reference cache
    todo.sort(key=lambda t: t[0] != "original")
    failed = {}
    for sid, m in todo:
        det = m.get("details", {})
        splits = [s for s in ("dev", "test") if s in det] or ["test"]
        runs = [["--metrics", ",".join(run.ALL_METRICS), "--splits", ",".join(splits)]]
        alt = [s for s in splits if "cer_alt" in det.get(s, {})]          # opt-in metric: only where v1 had it
        if alt:
            runs.append(["--metrics", "cer_alt", "--splits", ",".join(alt)])
        mp, v1p = RESULTS / sid / "metrics.json", RESULTS / sid / "metrics_eval_v1.json"
        try:
            for extra in runs:
                argv = ["run", "--system", sid, "--eval-set", "eval_v2", *extra]
                print(" ".join(argv[1:]), flush=True)
                if args.dry_run:
                    continue
                sys.argv = argv
                run.main()
            if args.dry_run:
                continue
        except CacheMiss as e:
            failed[sid] = str(e)
            if not mp.exists() and v1p.exists():          # undo the move: leave the system as it was
                v1p.rename(mp)
            continue
        if (RESULTS / sid / "eval_cache" / "semi_emb_test.json").exists():
            sys.argv = ["attacker", "--system", sid, "--rescore", "--device", "cpu"]
            try:
                attacker.main()
            except SystemExit as e:
                failed[sid] = f"semi rescore: {e}"
    print(json.dumps({"migrated": [s for s, _ in todo if s not in failed], "failed": failed}, indent=1))


if __name__ == "__main__":
    main()
