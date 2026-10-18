"""CER per group (dataset × gender) from the harness eval caches, read-only.

Uses the harness's own `corpus_cer` (shared/eval/scoring.py) on the cached ASR text, so the overall value equals
`metrics.json` → `cer` when a system has full coverage. Groups follow the labels of --eval-set (default eval_v2, the
headline: SLR42 = female; eval_v1 labels SLR42 male). CER itself does not depend on the labels, only the grouping.

Usage: .venvs/eval/bin/python systems/b_common/group_cer.py original a_en_private_knnvc b_km_private_knnvc [--split test]
       [--eval-set eval_v1]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.eval.scoring import corpus_cer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-set", default="eval_v2", choices=["eval_v1", "eval_v2"])
    a = ap.parse_args()
    rows = list(csv.DictReader(open(REPO / f"shared/sets/{a.eval_set}/cer_{a.split}.csv")))
    groups = sorted({f"{r['dataset']} {r['gender']}" for r in rows})
    print("| System | n | all | " + " | ".join(groups) + " |")
    print("|---" * (len(groups) + 3) + "|")
    for sid in a.systems:
        cache = json.load(open(REPO / "results" / sid / "eval_cache" / "features.json"))
        hyp = {r["utt_id"]: cache.get(f"asr:{r['utt_id']}", {}).get("v") for r in rows}
        have = [r for r in rows if hyp[r["utt_id"]] is not None]

        def cer(rs):
            return corpus_cer([r["text"] for r in rs], [hyp[r["utt_id"]] for r in rs]) if rs else float("nan")
        cells = [f"{cer([r for r in have if f'{r['dataset']} {r['gender']}' == g]):.1f}" for g in groups]
        print(f"| {sid} | {len(have)}/{len(rows)} | {cer(have):.2f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
