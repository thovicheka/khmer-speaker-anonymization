"""Slot ⑪ helper: start `<id>_v2` (a gender-dependent system re-run on eval_v2 labels) from the v1 system `<id>`.

    .venvs/eval/bin/python -m shared.eval.fork_v2 b_km_knnvc_kmpool_samegender [--dry-run]
    → results/<id>_v2/{eval_audio,audio}/  copies (shutil.copy2: same bytes, same mtime) of the outputs of every
                                           utterance whose speaker's gender is the SAME in eval_v1 and eval_v2
      results/<id>_v2/eval_cache/features.json  the cache entries of exactly those copied files
      results/<id>_v2/eval_cache/asv_semi.pt    the E1 attacker of <id>: its training set (LibriSpeech, anonymized with
                                                LibriSpeech's own gender labels) does not change with eval_v2, so the
                                                same attacker applies; `python -m shared.eval.attacker --system <id>_v2`
                                                then only re-embeds + scores (≈ 1–2 min, no training). The semi embedding
                                                cache is NOT copied (the relabelled speakers' outputs change).
Then the owner (who owns results/<id>_v2/) writes system.json for `<id>_v2` and runs
`shared.batch --system <id>_v2 --sets demo_v2,eval_v2` (it skips the copied files, so only the relabelled
speakers' utterances are converted with the v2 gender) and `shared.eval.run --system <id>_v2` (it recomputes only
the files whose cache signature is missing). Valid because the systems seed every per-utterance choice from
utt_id + gender (AGENT-B / AGENT-A, TASKS §6 22:40 / 22:45): an utterance whose label did not change gets the same
output. results/<id>/ (the v1 system) is never modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from shared.eval import evalsets
from shared.eval.run import Cache, find_output
from shared.io import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    src, dst = RESULTS / args.system, RESULTS / f"{args.system}_v2"
    if args.system not in evalsets.GENDER_DEPENDENT:
        raise SystemExit(f"{args.system} is not gender-dependent: re-score it, do not re-run it")
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} exists and is not empty")
    changed = evalsets.gender_changed_utts()
    utts = pd.read_csv(evalsets.set_dir("eval_v2") / "utts.csv")
    dcsv = evalsets.demo_csv("eval_v2")
    demo = pd.read_csv(dcsv) if dcsv.exists() else pd.DataFrame({"utt_id": []})
    plan = []                                                    # (source file, destination file, utt_id)
    for u in utts.utt_id:
        if u in changed:
            continue
        f = find_output(src, u)
        if f.exists():
            plan.append((f, dst / f.relative_to(src), u))
    for u in demo.utt_id:
        f = src / "audio" / f"{u}.wav"
        if u not in changed and f.exists() and (dst / "audio" / f.name) not in {p[1] for p in plan}:
            plan.append((f, dst / "audio" / f.name, u))
    old = Cache(src / "eval_cache" / "features.json").data
    names = {str(p[0]) for p in plan}
    keep = {}
    for k, v in old.items():
        u = k.rsplit(":", 1)[-1]
        f = find_output(src, u)
        if str(f) in names or str(src / "audio" / f"{u}.wav") in names:
            if v.get("sig") == Cache.sig(f if str(f) in names else src / "audio" / f"{u}.wav"):
                keep[k] = v
    print(json.dumps({"from": args.system, "to": dst.name, "copy_files": len(plan), "cache_entries": len(keep),
                      "relabelled_utts_left_to_run": len(set(utts.utt_id) & changed),
                      "relabelled_demo_clips_left_to_run": len(set(demo.utt_id) & changed)}, indent=1))
    if args.dry_run:
        return
    for a, b, _ in plan:
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(a, b)
        assert Cache.sig(a) == Cache.sig(b)                       # same size + mtime → the cache entry stays valid
    c = Cache(dst / "eval_cache" / "features.json")
    c.data = keep
    c.save()
    ck = src / "eval_cache" / "asv_semi.pt"
    if ck.exists():
        shutil.copy2(ck, dst / "eval_cache" / "asv_semi.pt")
        print(f"copied the E1 attacker checkpoint → {dst.name}/eval_cache/asv_semi.pt")


if __name__ == "__main__":
    main()
