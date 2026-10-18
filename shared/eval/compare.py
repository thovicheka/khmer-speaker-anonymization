"""Paired comparison of two systems on the same test speakers (no new model runs: uses eval caches).

    .venvs/eval/bin/python -m shared.eval.compare a_en_knnvc b_km_knnvc_kmpool [--split test] [--n-boot 2000]
                                                  [--allow-partial] [--eval-set eval_v2|eval_v1]
The eval set only decides which trials are same-gender (headline eval_v2; eval_v1 = reference appendix).

For each resample, the SAME trial speakers are drawn for both systems; we record
  ΔEER (B − A) for the ignorant and lazy attackers (same-gender trials, as in metrics.json)
  ΔCER (B − A) on the CER utterances of the drawn speakers (corpus CER)
  ΔEER semi (B − A), only when BOTH systems have eval_cache/semi_emb_<split>.json from shared.eval.attacker
  (each system scored by its own fine-tuned attacker, as in metrics.json)
and report the observed difference, the 95% percentile CI and the share of resamples with Δ ≤ 0
(≈ one-sided p-value for "B is not higher"). Speaker-level resampling = the honest unit with ~43 speakers.
Requires `shared.eval.run` to have been run for both systems on that split (features are read from caches).

Coverage. An utterance counts as covered when the system's cache has its ECAPA embedding (and, for CER
utterances, its ASR text). If either system lacks some utterances of the split (e.g. it was evaluated with
`shared.eval.run --allow-partial`), compare stops with a list of what is missing, as run.py does. With
--allow-partial, BOTH systems are compared on the utterances covered by both, using run.py's rule: drop the
missing utterances everywhere, keep trials whose trial utterance is covered and whose enrollment speaker
still has at least one enrollment utterance. The output then has a "coverage" block, and its observed values
are not the metrics.json headline values (those use each system's own coverage).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from shared.eval import evalsets
from shared.eval.run import Cache, speaker_models
from shared.eval.scoring import edit_distance, eer, normalize_khmer
from shared.io import RESULTS, SETS


def load_cache(sid: str) -> dict:
    ref = Cache(RESULTS / "original" / "eval_cache" / "features.json").data
    return ref if sid == "original" else Cache(RESULTS / sid / "eval_cache" / "features.json").data


def coverage(cache: dict, utts: pd.DataFrame, cer_set: pd.DataFrame) -> tuple[list, list, bool]:
    """(utts without an ECAPA embedding, CER utts without ASR text, has any ASR text for this split).
    A system whose cache has no ASR text at all for the split was not CER-evaluated: ΔCER is left out."""
    no_asv = sorted(u for u in utts.utt_id if f"asv:{u}" not in cache)
    has_asr = any(f"asr:{u}" in cache for u in cer_set.utt_id)
    no_asr = sorted(u for u in cer_set.utt_id if f"asr:{u}" not in cache) if has_asr else []
    return no_asv, no_asr, has_asr


def load_semi(sid: str, split: str) -> dict | None:
    """Per-utterance semi-informed embeddings written by shared.eval.attacker, or None (not run / stale)."""
    p = RESULTS / sid / "eval_cache" / f"semi_emb_{split}.json"
    ck = RESULTS / sid / "eval_cache" / "asv_semi.pt"
    if not p.exists() or not ck.exists():
        return None
    d = json.loads(p.read_text())
    if d.get("checkpoint_sig") != f"{ck.stat().st_size}:{ck.stat().st_mtime_ns}":
        return None                                    # checkpoint retrained after these embeddings were written
    return {u: np.asarray(v) for u, v in d["emb"].items()}


def restrict(utts, trials, cer_set, keep: set):
    """run.py's partial-coverage rule (evaluate_split, --allow-partial), applied to a set of kept utts."""
    utts = utts[utts.utt_id.isin(keep)]
    trials = trials[trials.trial_utt.isin(keep)
                    & trials.enroll_speaker.isin(utts[utts.role == "enroll"].speaker.unique())]
    return utts, trials.reset_index(drop=True), cer_set[cer_set.utt_id.isin(keep)]


def trial_scores(trials, enroll_models, trial_emb):
    E = np.stack([enroll_models[s] for s in trials.enroll_speaker])
    T = np.stack([trial_emb[u] for u in trials.trial_utt])
    return (E * T).sum(1)


def compare(a: str, b: str, split: str = "test", n_boot: int = 2000, allow_partial: bool = False,
            eval_set: str = evalsets.HEADLINE) -> dict:
    """The paired comparison as a dict (what main() prints). Raises SystemExit like the CLI on missing caches."""
    args = argparse.Namespace(a=a, b=b, split=split, n_boot=n_boot, allow_partial=allow_partial)
    sd = evalsets.set_dir(eval_set)
    utts = pd.read_csv(sd / "utts.csv")
    utts = utts[utts.split == args.split]
    trials = pd.read_csv(sd / f"trials_{args.split}.csv")
    trials = trials[trials.same_gender].reset_index(drop=True)
    cer_set = pd.read_csv(sd / f"cer_{args.split}.csv")

    ref = load_cache("original")
    caches = {"a": load_cache(args.a), "b": load_cache(args.b)}
    sid = {"a": args.a, "b": args.b}
    all_ids = set(utts.utt_id)
    missing_ref = sorted(u for u in utts.utt_id if f"asv:{u}" not in ref)
    if missing_ref:
        sys.exit(f"original cache lacks {len(missing_ref)} {args.split} embeddings (e.g. {missing_ref[:3]}): "
                 f"run `shared.eval.run --system original --splits {args.split}` first")
    cov = {k: coverage(c, utts, cer_set) for k, c in caches.items()}
    gaps = [f"{sid[k]}: {len(no_asv)}/{len(all_ids)} {args.split} utterances without an ECAPA embedding"
            + (f" (e.g. {no_asv[:3]})" if no_asv else "")
            + (f", {len(no_asr)}/{len(cer_set)} CER utterances without ASR text (e.g. {no_asr[:3]})" if no_asr else "")
            for k, (no_asv, no_asr, _) in cov.items() if no_asv or no_asr]
    if gaps:
        msg = "; ".join(gaps) + " in the eval cache"
        if not args.allow_partial:
            sys.exit(f"{msg}. Evaluate them with shared.eval.run, or pass --allow-partial to compare both "
                     "systems on their common coverage.")
        print(f"WARNING: {msg}. Comparing on the common coverage.", file=sys.stderr)
        utts, trials, cer_set = restrict(utts, trials, cer_set, all_ids - set(cov["a"][0]) - set(cov["b"][0]))
        cer_set = cer_set[~cer_set.utt_id.isin(set(cov["a"][1]) | set(cov["b"][1]))]
    labels = (trials.label == "target").to_numpy().astype(int)
    semi = {k: load_semi(sid[k], args.split) for k in caches}
    has_semi = all(v is not None and all(u in v for u in utts.utt_id) for v in semi.values())

    e_ref = {u: np.asarray(ref[f"asv:{u}"]["v"]) for u in utts.utt_id}
    per = {}
    for k, c in caches.items():                       # keyed by position, so a system can be compared with itself
        e_sys = {u: np.asarray(c[f"asv:{u}"]["v"]) for u in utts.utt_id}
        per[k] = {
            "ignorant": trial_scores(trials, speaker_models(e_ref, utts), e_sys),
            "lazy": trial_scores(trials, speaker_models(e_sys, utts), e_sys),
            # per-utterance (edits, ref_len) for corpus CER on any speaker subset
            "cer": {u: (edit_distance(normalize_khmer(t), normalize_khmer(c[f"asr:{u}"]["v"])), len(normalize_khmer(t)))
                    for u, t in zip(cer_set.utt_id, cer_set.text) if f"asr:{u}" in c},
        }
        if has_semi:
            per[k]["semi"] = trial_scores(trials, speaker_models(semi[k], utts), semi[k])

    spk = trials.trial_speaker.to_numpy()
    uniq = np.unique(spk)
    idx_by = {s: np.where(spk == s)[0] for s in uniq}
    cer_by = {s: list(cer_set[cer_set.speaker == s].utt_id) for s in uniq}

    def stats(pick):
        idx = np.concatenate([idx_by[s] for s in pick])
        out = {}
        for att in ("ignorant", "lazy"):
            out[f"eer_{att}"] = eer(per["b"][att][idx], labels[idx]) - eer(per["a"][att][idx], labels[idx])
        us = [u for s in pick for u in cer_by[s]]
        cer = {}
        for k in ("a", "b"):
            c = per[k]["cer"]
            if all(u in c for u in us):
                cer[k] = 100 * sum(c[u][0] for u in us) / max(sum(c[u][1] for u in us), 1)
        out["cer"] = cer["b"] - cer["a"] if len(cer) == 2 else np.nan
        if has_semi:
            out["eer_semi"] = eer(per["b"]["semi"][idx], labels[idx]) - eer(per["a"]["semi"][idx], labels[idx])
        return out

    obs = stats(uniq)
    rng = np.random.default_rng(0)
    boots = [stats(rng.choice(uniq, len(uniq), replace=True)) for _ in range(args.n_boot)]
    res = {"a": args.a, "b": args.b, "split": args.split, "eval_set": eval_set, "n_speakers": int(len(uniq)),
           "n_boot": args.n_boot}
    if gaps:
        res["coverage"] = {"mode": "common (--allow-partial)", "n_utts": int(len(utts)),
                           "n_same_gender_trials": int(len(trials)), "n_cer_utts": int(len(cer_set)),
                           "missing": {sid[k]: {"ecapa": a, "asr": b} for k, (a, b, _) in cov.items() if a or b},
                           "note": "observed values are on the common coverage, not the metrics.json headline"}
    no_cer = [sid[k] for k, (_, _, has_asr) in cov.items() if not has_asr]
    if no_cer:
        res["note"] = f"no ASR text for this split in the cache of {no_cer}: delta_cer left out"
    for k in obs:
        v = np.array([b[k] for b in boots])
        v = v[~np.isnan(v)]
        if len(v) == 0:
            continue
        res[f"delta_{k}"] = {"observed": round(float(obs[k]), 2),
                             "ci95": [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)],
                             "share_le_0": round(float((v <= 0).mean()), 4),
                             "share_lt_0": round(float((v < 0).mean()), 4)}     # ties at 0: see leaderboard.p_two_sided
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-set", default=evalsets.HEADLINE, choices=evalsets.EVAL_SETS)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-partial", action="store_true",
                    help="compare on the utterances covered by BOTH systems (run.py's dropping rule)")
    args = ap.parse_args()
    print(json.dumps(compare(args.a, args.b, args.split, args.n_boot, args.allow_partial, args.eval_set), indent=1))


if __name__ == "__main__":
    main()
