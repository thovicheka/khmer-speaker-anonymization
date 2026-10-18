"""Sensitivity analysis: headline EERs if the SLR42 speakers' gender is corrected (TASKS D1, AGENT-D 2026-10-07).

    .venvs/eval/bin/python -m shared.eval.sensitivity_gender     # → shared/eval/reports/gender_sensitivity.{json,md}

eval_v1 labels all 16 SLR42 speakers `male`; AGENT-D's evidence (shared/sets/SLR42_GENDER.md) says they are female
(human listening check H6 still pending). The trial list of eval_v1 already contains EVERY enrollment speaker ×
trial utterance pair, so correcting the labels only changes which pairs count as same-gender. This script
re-derives the same-gender flag with the corrected labels and re-scores the ignorant and lazy EER of every system
from its eval cache (no model is run, no file in results/ or shared/sets/ is changed).

INDICATIVE ONLY: these are not headline numbers. The headline stays eval_v1 until the LEAD decides on eval_v2
(TASKS §0 rule 10). What it cannot show: systems that CHOSE their targets by gender (same-gender kNN-VC pools,
Private kNN-VC, SSL-SAS pseudo-speakers) gave SLR42 women male targets at anonymization time; re-scoring does not
change their audio, so for those systems the corrected-label number describes the system as it was run.

Also reports the WITHIN-CORPUS same-gender EER (non-targets only between speakers of the same corpus, SLR42–SLR42
or iAny–iAny; target trials unchanged). Every SLR42 speaker carries the same label under either label set, so
this number does not depend on the gender question (AGENT-D, shared/sets/CORPUS_CONFOUND.md). Descriptive only.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.eval.run import Cache, eer_block, score_trials, speaker_models
from shared.io import RESULTS, SETS

REPORTS = Path(__file__).parent / "reports"


def corrected_trials(trials: pd.DataFrame, utts: pd.DataFrame, gender: dict) -> pd.DataFrame:
    """Same pairs, same labels; same_gender / gender recomputed from the corrected speaker→gender map."""
    t = trials.copy()
    ge, gt = t.enroll_speaker.map(gender), t.trial_speaker.map(gender)
    t["same_gender"] = (ge == gt).to_numpy()
    t["gender"] = np.where(t.same_gender, gt, "mixed")
    return t


def main():
    utts = pd.read_csv(SETS / "eval_v1" / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(SETS / "eval_v1" / "trials_test.csv")
    # corrected labels = the frozen eval_v2 (LEAD 2026-10-07 22:30; same utts and pairs as eval_v1). Before the
    # freeze this read the SLR42 rows of slr42_gender_evidence.csv; the first version also applied the iAny/DDD
    # validation rows and dropped 3 iAny test women (bug found by AGENT-D, TASKS §6 20:45).
    u2 = pd.read_csv(SETS / "eval_v2" / "utts.csv")
    u2 = u2[u2.split == "test"]
    assert list(u2.utt_id) == list(utts.utt_id), "eval_v2 must have the same test utterances as eval_v1"
    gender = dict(zip(utts.speaker, utts.gender))
    changed = {s: g for s, g in zip(u2.speaker, u2.gender) if gender[s] != g}
    gender.update(changed)
    t2 = corrected_trials(trials, utts, gender)
    frozen = pd.read_csv(SETS / "eval_v2" / "trials_test.csv")
    assert (frozen.same_gender.to_numpy() == t2.same_gender.to_numpy()).all(), "re-derived flags != frozen eval_v2"
    corpus = dict(zip(utts.speaker, utts.dataset))
    within = (trials.enroll_speaker.map(corpus) == trials.trial_speaker.map(corpus)).to_numpy()
    tw = trials[within].reset_index(drop=True)
    n_m = sum(1 for s in utts.speaker.unique() if gender[s] == "male")
    ref = Cache(RESULTS / "original" / "eval_cache" / "features.json").data
    e_ref = {u: np.asarray(ref[f"asv:{u}"]["v"]) for u in utts.utt_id}

    rows = []
    for d in sorted(p for p in RESULTS.iterdir() if (p / "metrics_eval_v1.json").exists()):
        sid = d.name
        cache = ref if sid == "original" else Cache(d / "eval_cache" / "features.json").data
        if not all(f"asv:{u}" in cache for u in utts.utt_id):
            continue
        e_sys = {u: np.asarray(cache[f"asv:{u}"]["v"]) for u in utts.utt_id}
        m = json.loads((d / "metrics_eval_v1.json").read_text())          # v1 headline (harness 1.1 layout)
        row = {"system": sid}
        for att, enr in (("ignorant", e_ref), ("lazy", e_sys)):
            v1 = eer_block(trials, score_trials(trials, speaker_models(enr, utts), e_sys), ci=False)
            v2 = eer_block(t2, score_trials(t2, speaker_models(enr, utts), e_sys), ci=True)
            assert round(v1["eer"], 2) == m[f"eer_{att}"], (sid, att, v1["eer"], m[f"eer_{att}"])   # v1 reproduces
            if (d / "metrics.json").exists():                       # harness eval_v2 headline = this re-derivation
                m2 = json.loads((d / "metrics.json").read_text())
                if m2.get("eval_set") == "khm_eval_v2":
                    assert round(v2["eer"], 2) == m2[f"eer_{att}"], (sid, att, v2["eer"], m2[f"eer_{att}"])
            vw = eer_block(tw, score_trials(tw, speaker_models(enr, utts), e_sys), ci=True)
            row[att] = {"v1": m[f"eer_{att}"], "corrected": round(v2["eer"], 2), "corrected_ci95": v2["ci95"],
                        "corrected_male": round(v2["eer_male"], 2), "corrected_female": round(v2["eer_female"], 2),
                        "within_corpus": round(vw["eer"], 2), "within_corpus_ci95": vw["ci95"]}
        rows.append(row)

    out = {"date": dt.date.today().isoformat(), "relabelled": changed,
           "test_speakers_male_female": [n_m, utts.speaker.nunique() - n_m],
           "same_gender_trials": {"v1": int(trials.same_gender.sum()), "corrected": int(t2.same_gender.sum()),
                                  "within_corpus": int(tw.same_gender.sum())},
           "rows": rows}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "gender_sensitivity.json").write_text(json.dumps(out, indent=1))
    md = ["# Gender labels: eval_v1 (reference) vs eval_v2 (headline since 2026-10-07)", "",
          f"Generated by `python -m shared.eval.sensitivity_gender` on {out['date']}. {len(changed)} SLR42 test speakers "
          f"relabelled male → female (frozen eval_v2 = harness headline since 2026-10-07). Test speakers M/F: "
          f"{n_m}/{out['test_speakers_male_female'][1]} (v1: 26/17). Same-gender trials: "
          f"{out['same_gender_trials']['v1']} → {out['same_gender_trials']['corrected']}. Same pairs and caches; "
          "only the same-gender flag changes. Systems that picked targets by gender were run with the v1 labels.", "",
          "| System | EER ign v1 | EER ign corrected [95% CI] | M / F | EER lazy v1 | EER lazy corrected [95% CI] | M / F |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        i, l = r["ignorant"], r["lazy"]
        md.append(f"| `{r['system']}` | {i['v1']:.2f} | {i['corrected']:.2f} [{i['corrected_ci95'][0]:.2f}, "
                  f"{i['corrected_ci95'][1]:.2f}] | {i['corrected_male']:.2f} / {i['corrected_female']:.2f} | {l['v1']:.2f} | "
                  f"{l['corrected']:.2f} [{l['corrected_ci95'][0]:.2f}, {l['corrected_ci95'][1]:.2f}] | "
                  f"{l['corrected_male']:.2f} / {l['corrected_female']:.2f} |")
    md += ["", "## Within-corpus same-gender EER (label-robust, descriptive)", "",
           f"Same-gender trials whose enrollment and trial speakers come from the same corpus "
           f"({out['same_gender_trials']['within_corpus']} trials; cross-corpus SLR42 ↔ iAny non-targets removed, "
           "target trials unchanged). Identical under v1 and corrected labels.", "",
           "| System | EER ign v1 (all) | EER ign within [95% CI] | EER lazy v1 (all) | EER lazy within [95% CI] |",
           "|---|---|---|---|---|"]
    for r in rows:
        i, l = r["ignorant"], r["lazy"]
        md.append(f"| `{r['system']}` | {i['v1']:.2f} | {i['within_corpus']:.2f} [{i['within_corpus_ci95'][0]:.2f}, "
                  f"{i['within_corpus_ci95'][1]:.2f}] | {l['v1']:.2f} | {l['within_corpus']:.2f} "
                  f"[{l['within_corpus_ci95'][0]:.2f}, {l['within_corpus_ci95'][1]:.2f}] |")
    (REPORTS / "gender_sensitivity.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
