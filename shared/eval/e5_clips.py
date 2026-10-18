"""E5 listening test: the frozen clip list and Latin-square assignment (no audio is processed; no lock needed).

    .venvs/eval/bin/python -m shared.eval.e5_clips [--groups 3] [--k 6] [--m 4] [--seed 20261008]
    → shared/eval/listening/e5_clips.csv     one row per (group, item); per-rater condition columns
    → shared/eval/listening/e5_clips.json    parameters, counts, checks

Design (research/08 §9, conditions fixed by the LEAD 2026-10-08 10:30, before any rating):
  conditions  original + B1 b_km_knnvc_kmpool (flagship) + A2 a_en_knnvc + B2 b_km_asr_tts + B3 b_km_private_knnvc
              + A1 a_en_mcadams  → C = 6
  raters      Latin-square groups of C = 6 raters; --groups 3 → up to 18 raters (target 12–18)
  Part 1      quality (naturalness + intelligibility, 1–5): each group shares k·C = 36 test trial utterances, all
              with different texts (speakers spread: ≤ 2 utterances per speaker, since iAny speakers share prompts);
              rater j of the group hears utterance i in condition
              (i + j) mod C, so every rater hears every utterance once and every condition k times
  Part 2      similarity (same person? 1–5): A = an ORIGINAL enrollment clip of the speaker, B = the speaker's trial
              utterance anonymized by system (i + j) mod (C − 1): m·(C − 1) = 20 system pairs per rater; plus 3
              anchors "same speaker" (original), 3 anchors "different speaker, same gender" (original), 2 checks
              "identical file" (must be ≥ 4) and 1 check "different gender" (must be ≤ 2)
  clips       eval_v2 test trial utterances of 2–7 s, outputs present for all 6 conditions; gender from eval_v2
              (SLR42 = female); Part 2 utterances never reused from Part 1 within a group
Items per rater: 36 + 20 + 6 + 3 = 65 (≈ the 72-item, ~18 min W7 dry run [estimate]).
The website (W7, AGENT-W) plays these items; this file only fixes WHICH clips and WHICH condition each rater gets.
B3 is provisional on eval_v2 (§5.4 item 2): if `b_km_private_knnvc_v2` is evaluated before the plan is frozen,
rerun with `--b3 b_km_private_knnvc_v2`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from shared.eval import evalsets
from shared.eval.run import find_output
from shared.io import REPO, RESULTS

OUT = Path(__file__).parent / "listening"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--k", type=int, default=6, help="Part 1 clips per condition per rater")
    ap.add_argument("--m", type=int, default=4, help="Part 2 pairs per system per rater")
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--b3", default="b_km_private_knnvc")
    args = ap.parse_args()
    conds = ["original", "b_km_knnvc_kmpool", "a_en_knnvc", "b_km_asr_tts", args.b3, "a_en_mcadams"]
    systems = conds[1:]
    C = len(conds)
    rng = random.Random(args.seed)

    sd = evalsets.set_dir("eval_v2")
    utts = pd.read_csv(sd / "utts.csv")
    test = utts[utts.split == "test"]
    trial = test[(test.role == "trial") & test.duration.between(2.0, 7.0)].copy()
    trial = trial[[all(find_output(RESULTS / s, u).exists() for s in systems) for u in trial.utt_id]]
    enroll = test[test.role == "enroll"]
    gender = dict(zip(test.speaker, test.gender))
    spk_all = sorted(trial.speaker.unique())

    def path(cond, u, orig_path):
        return orig_path if cond == "original" else str(find_output(RESULTS / cond, u).relative_to(REPO))

    rows, used_global = [], set()
    n1, n2 = args.k * C, args.m * (C - 1)
    for g in range(args.groups):
        used, texts = set(), set()
        # Part 1: one utterance per speaker (distinct texts), speakers in a fresh random order per group
        spks = spk_all[:]
        rng.shuffle(spks)
        part1 = []
        for s in spks * 2:                                  # second pass only if 43 speakers were not enough
            if len(part1) == n1:
                break
            cand = trial[(trial.speaker == s) & ~trial.utt_id.isin(used | used_global) & ~trial.text.isin(texts)]
            if cand.empty:
                continue
            r = cand.sample(1, random_state=rng.randrange(2**31)).iloc[0]
            part1.append(r); used.add(r.utt_id); texts.add(r.text)
        assert len(part1) == n1, (g, len(part1))
        for i, r in enumerate(part1):
            row = {"group": g, "part": 1, "item": i, "kind": "quality", "utt_id": r.utt_id, "speaker": r.speaker,
                   "gender": r.gender, "dataset": r.dataset, "text": r.text, "duration": r.duration,
                   "a_utt_id": "", "a_path": ""}
            for j in range(C):
                c = conds[(i + j) % C]
                row[f"r{j}_cond"], row[f"r{j}_path"] = c, path(c, r.utt_id, r.path)
            rows.append(row)
        # Part 2: system pairs (A = original enrollment of the same speaker, B = anonymized trial utterance)
        spks2 = spk_all[:]
        rng.shuffle(spks2)
        part2 = []
        for s in spks2 * 2:
            if len(part2) == n2:
                break
            cand = trial[(trial.speaker == s) & ~trial.utt_id.isin(used | used_global)]
            if cand.empty:
                continue
            r = cand.sample(1, random_state=rng.randrange(2**31)).iloc[0]
            part2.append(r); used.add(r.utt_id)
        assert len(part2) == n2, (g, len(part2))
        for i, r in enumerate(part2):
            a = enroll[enroll.speaker == r.speaker].sample(1, random_state=rng.randrange(2**31)).iloc[0]
            row = {"group": g, "part": 2, "item": i, "kind": "system", "utt_id": r.utt_id, "speaker": r.speaker,
                   "gender": r.gender, "dataset": r.dataset, "text": r.text, "duration": r.duration,
                   "a_utt_id": a.utt_id, "a_path": a.path}
            for j in range(C):
                c = systems[(i + j) % (C - 1)]
                row[f"r{j}_cond"], row[f"r{j}_path"] = c, path(c, r.utt_id, r.path)
            rows.append(row)
        # anchors + checks: original audio only, same for every rater of the group
        extra = [("anchor_same", 3), ("anchor_diff", 3), ("check_identical", 2), ("check_cross_gender", 1)]
        item = n2
        for kind, n in extra:
            for _ in range(n):
                r = trial[~trial.utt_id.isin(used | used_global)].sample(1, random_state=rng.randrange(2**31)).iloc[0]
                used.add(r.utt_id)
                if kind == "check_identical":
                    a_utt, a_path = r.utt_id, r.path
                else:
                    if kind == "anchor_same":
                        pool = enroll[enroll.speaker == r.speaker]
                    else:                                   # another speaker: same gender (anchor) or not (check)
                        other = enroll[enroll.speaker != r.speaker]
                        same_g = other.speaker.map(gender) == gender[r.speaker]
                        pool = other[same_g] if kind == "anchor_diff" else other[~same_g]
                    a = pool.sample(1, random_state=rng.randrange(2**31)).iloc[0]
                    a_utt, a_path = a.utt_id, a.path
                row = {"group": g, "part": 2, "item": item, "kind": kind, "utt_id": r.utt_id, "speaker": r.speaker,
                       "gender": r.gender, "dataset": r.dataset, "text": r.text, "duration": r.duration,
                       "a_utt_id": a_utt, "a_path": a_path}
                for j in range(C):
                    row[f"r{j}_cond"], row[f"r{j}_path"] = "original", r.path
                rows.append(row)
                item += 1
        used_global |= used

    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "e5_clips.csv", index=False)

    # checks: balance per rater, distinct texts in Part 1, gender logic of anchors/checks
    p1 = df[df.part == 1]
    per_rater = {f"g{g}r{j}": p1[p1.group == g][f"r{j}_cond"].value_counts().to_dict()
                 for g in range(args.groups) for j in range(C)}
    assert all(set(v.values()) == {args.k} and len(v) == C for v in per_rater.values())
    assert all(p1[p1.group == g].text.is_unique for g in range(args.groups))
    sp = df[df.kind == "system"]
    assert all(set(sp[sp.group == g][f"r{j}_cond"].value_counts()) == {args.m}
               for g in range(args.groups) for j in range(C))
    a_g = {u: gender[s] for u, s in zip(enroll.utt_id, enroll.speaker)}
    for _, r in df[df.kind.isin(["anchor_diff", "check_cross_gender"])].iterrows():
        assert (a_g[r.a_utt_id] == r.gender) == (r.kind == "anchor_diff"), r.kind
    info = {"conditions": conds, "C": C, "groups": args.groups, "max_raters": C * args.groups, "k": args.k, "m": args.m,
            "seed": args.seed, "gender_source": "shared/sets/eval_v2/utts.csv",
            "items_per_rater": int(len(df[df.group == 0])), "part1_items": n1, "part2_system_pairs": n2,
            "anchors_checks": 9, "eligible_trial_utts": int(len(trial)),
            "speakers_part1_per_group": [int(p1[p1.group == g].speaker.nunique()) for g in range(args.groups)],
            "gender_part1_per_group": [p1[p1.group == g].drop_duplicates("speaker").gender.value_counts().to_dict()
                                       for g in range(args.groups)],
            "audio_minutes_per_rater": round(float(df[df.group == 0].duration.sum()
                                                   + df[(df.group == 0) & (df.part == 2)].a_utt_id.map(
                                                       dict(zip(test.utt_id, test.duration))).sum()) / 60, 1)}
    (OUT / "e5_clips.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
