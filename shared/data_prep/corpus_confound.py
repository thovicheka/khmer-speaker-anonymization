"""Corpus (recording-channel) confound in the eval_v1 trials (TASKS D7, AGENT-D 2026-10-07).

    .venvs/eval/bin/python -m shared.data_prep.corpus_confound     # → shared/sets/CORPUS_CONFOUND.{md,json}

eval_v1 mixes two recording conditions: SLR42 (studio, 48 kHz source) and iAny (contributors' own devices). A
speaker-verification model can tell the two apart from the channel alone, so a trial that pairs an SLR42 enrollment
with an iAny trial utterance (or the reverse) is an *easy* non-target, whoever the speakers are. This script
measures how large that effect is on the original audio and on every evaluated system:

  1. mean ECAPA cosine of non-target pairs by corpus pair × gender (original test audio);
  2. ignorant and lazy EER on the same-gender test trials, with all non-targets (as in the harness) and with
     within-corpus non-targets only (target trials are always within one corpus), under the v1 labels and under
     the corrected SLR42 labels (shared/sets/slr42_gender_evidence.csv).

Reads the frozen eval_v1 lists and each system's eval cache; runs no model and changes no set or result file.
INDICATIVE: the headline numbers stay the harness's eval_v1 numbers (TASKS §0 rule 10).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.eval.run import Cache, eer_block, score_trials, speaker_models
from shared.io import RESULTS, SETS

OUT = SETS / "CORPUS_CONFOUND"


def corpus_of(speaker: str) -> str:
    return speaker.split("-")[0]          # "slr42-0308" → slr42, "iany-s-…" → iany


def with_labels(trials: pd.DataFrame, gender: dict) -> pd.DataFrame:
    t = trials.copy()
    ge, gt = t.enroll_speaker.map(gender), t.trial_speaker.map(gender)
    t["same_gender"] = (ge == gt).to_numpy()
    t["gender"] = np.where(t.same_gender, gt, "mixed")
    t["pair"] = [f"{corpus_of(a)}~{corpus_of(b)}" for a, b in zip(t.enroll_speaker, t.trial_speaker)]
    t["cross"] = [corpus_of(a) != corpus_of(b) for a, b in zip(t.enroll_speaker, t.trial_speaker)]
    return t


def eer(t: pd.DataFrame, enroll: dict, emb: dict) -> float:
    return round(eer_block(t, score_trials(t, enroll, emb), ci=False)["eer"], 2)


def main():
    utts = pd.read_csv(SETS / "eval_v1" / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(SETS / "eval_v1" / "trials_test.csv")
    g_v1 = dict(zip(utts.speaker, utts.gender))
    ev = pd.read_csv(SETS / "slr42_gender_evidence.csv")
    ev = ev[ev.dataset == "slr42"]        # iAny/DDD rows are validation references, not corrections (some = "conflict")
    g_corr = {**g_v1, **{s: v for s, v in zip(ev.speaker, ev.evidence_verdict) if s in g_v1}}
    labels = {"v1": with_labels(trials, g_v1), "corrected": with_labels(trials, g_corr)}

    ref = Cache(RESULTS / "original" / "eval_cache" / "features.json").data
    e_ref = {u: np.asarray(ref[f"asv:{u}"]["v"]) for u in utts.utt_id}
    m_ref = speaker_models(e_ref, utts)

    # 1. non-target cosine by corpus pair × gender (original audio, corrected labels, every pair incl. mixed gender)
    t = labels["corrected"]
    t = t.assign(score=score_trials(t, m_ref, e_ref))
    nt = t[t.label == "nontarget"]
    cos = (nt.groupby(["gender", "pair"]).score.agg(["count", "mean", "std"]).round(3).reset_index()
           .rename(columns={"count": "n"}))
    tg = t[t.label == "target"].groupby("pair").score.agg(["count", "mean"]).round(3).reset_index()

    # 2. EER with and without cross-corpus non-targets
    rows = []
    for d in sorted(p for p in RESULTS.iterdir() if (p / "metrics.json").exists()):
        sid = d.name
        cache = ref if sid == "original" else Cache(d / "eval_cache" / "features.json").data
        if not all(f"asv:{u}" in cache for u in utts.utt_id):
            continue
        e_sys = {u: np.asarray(cache[f"asv:{u}"]["v"]) for u in utts.utt_id}
        m = json.loads((d / "metrics.json").read_text())
        row = {"system": sid}
        for att, enr in (("ignorant", m_ref), ("lazy", speaker_models(e_sys, utts))):
            for lab, tl in labels.items():
                sg = tl[tl.same_gender]
                full = eer(sg, enr, e_sys)
                if lab == "v1":
                    assert full == m[f"eer_{att}"], (sid, att, full, m[f"eer_{att}"])   # harness number reproduced
                row[f"{att}_{lab}_all"] = full
                row[f"{att}_{lab}_within"] = eer(sg[~sg.cross], enr, e_sys)
        rows.append(row)

    counts = {lab: {"same_gender": int(tl.same_gender.sum()),
                    "same_gender_cross_corpus_nontarget": int((tl.same_gender & tl.cross).sum())}
              for lab, tl in labels.items()}
    out = {"date": dt.date.today().isoformat(), "trial_counts": counts,
           "nontarget_cosine_original": cos.to_dict("records"), "target_cosine_original": tg.to_dict("records"),
           "rows": rows}
    OUT.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

    md = ["# Corpus (channel) confound in eval_v1 (indicative; headline stays eval_v1)", "",
          f"Generated by `python -m shared.data_prep.corpus_confound` on {out['date']} (AGENT-D, D7). Test split, "
          "frozen eval_v1 pairs, cached ECAPA embeddings; no model run. `within` = same-gender trials with the "
          "cross-corpus (SLR42 ↔ iAny) non-targets removed; target trials are unchanged.", "",
          "## Trial counts (test, same-gender)", "",
          "| Labels | same-gender trials | of which cross-corpus non-targets |", "|---|---|---|"]
    for lab, c in counts.items():
        md.append(f"| {lab} | {c['same_gender']} | {c['same_gender_cross_corpus_nontarget']} |")
    md += ["", "## Original audio: mean ECAPA cosine (enrollment model vs. trial utterance), corrected labels", "",
           "| Trial gender | Corpus pair (enroll~trial) | n | mean | sd |", "|---|---|---|---|---|"]
    for r in cos.to_dict("records"):
        md.append(f"| {r['gender']} | {r['pair']} | {r['n']} | {r['mean']:.3f} | {r['std']:.3f} |")
    for r in tg.to_dict("records"):
        md.append(f"| target | {r['pair']} | {r['count']} | {r['mean']:.3f} | |")
    md += ["", "## EER (%) with all vs. within-corpus non-targets", "",
           "| System | ign v1 all | ign v1 within | ign corr. all | ign corr. within | lazy v1 all | lazy v1 within "
           "| lazy corr. all | lazy corr. within |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['system']}` | " + " | ".join(
            f"{r[f'{a}_{l}_{w}']:.2f}" for a in ("ignorant", "lazy") for l in ("v1", "corrected")
            for w in ("all", "within")) + " |")
    md += ["", "## How to read this", "",
           "- Target trials and within-corpus non-targets are the same under both label sets (every SLR42 speaker "
           "carries the same label either way), so the `within` columns do **not** depend on the SLR42 gender "
           "question: v1 within = corrected within.",
           "- `all` − `within` is the effect of the cross-corpus non-targets. Lower `all` means the attacker "
           "looks stronger, i.e. the headline EER understates privacy for systems where `within` is higher.",
           "- Under v1 labels, the cross-corpus \"male\" non-targets are really SLR42 women vs. iAny men, so their "
           "scores sit at the mixed-gender level. The pure channel effect is the female cross- vs. within-corpus "
           "gap in the cosine table under corrected labels."]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
