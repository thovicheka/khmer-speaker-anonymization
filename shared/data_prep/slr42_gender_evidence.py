"""Objective evidence for the SLR42 gender labels (TASKS D1; question raised by AGENT-P, TASKS §6 2026-10-03).

OpenSLR 42 ships only `km_kh_male.zip`, so eval_v1 labels all 16 SLR42 speakers `male`. This script measures,
per SLR42 eval speaker, two things that do not depend on that label, and calibrates both on speakers whose
gender is known from their own metadata:

  1. Median F0 over all voiced frames of the speaker's 13 eval_v1 utterances (pyworld DIO + StoneMask, 50–600 Hz,
     the harness's own F0 tracker `shared.eval.models.f0_track`).
  2. ECAPA speaker embeddings (the harness's ASV model, speechbrain/spkrec-ecapa-voxceleb):
     a. p(female) from a logistic regression trained on iAny adult eval speakers only (utterance level),
        averaged over the speaker's utterances;
     b. the 5 nearest reference speakers (cosine between speaker means) and how many of them are female.

References with self-reported gender:
  * iAny adult eval speakers (48: 23 M / 25 F, `gender` column of the iAny metadata), ECAPA from the harness cache
    `results/original/eval_cache/features.json` (read-only; written by `shared.eval.run --system original`).
  * DDD target-pool speakers (17, gender = the `f-`/`m-` prefix of the DDD speaker ID, from `speaker_metadata.xlsx`),
    12 clips each from `data/b_agent/ddd_pool/`. DDD is never used to train the classifier, so it is an
    out-of-corpus check that the classifier and the F0 threshold transfer to another Khmer corpus.

    .venvs/eval/bin/python -m shared.data_prep.slr42_gender_evidence      # ~1 min on CPU, no lock needed

Writes `shared/sets/slr42_gender_evidence.csv` (one row per reference or SLR42 speaker) and prints a summary.
It does not write `slr42_gender_check.csv`: the listening check stays blind to this evidence (gender_check.py
only shows F0 in `--summary`, after rating). eval_v1 and roles.csv stay frozen.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SETS = REPO / "shared" / "sets"
UTTS = SETS / "eval_v1" / "utts.csv"
CACHE = REPO / "results" / "original" / "eval_cache" / "features.json"
DDD_POOL = REPO / "data" / "b_agent" / "ddd_pool"
OUT = SETS / "slr42_gender_evidence.csv"
N_DDD_CLIPS = 12
K_NN = 5
SEED = 2026


def f0_stats(paths: list[str]) -> tuple[float, float, float, int]:
    from shared.eval.models import f0_track
    f0 = np.concatenate([f0_track(str(REPO / p)) for p in paths])
    v = f0[f0 > 0]
    return float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90)), int(v.size)


def main() -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    with open(UTTS, newline="", encoding="utf-8") as f:
        utts = list(csv.DictReader(f))
    cache = json.load(open(CACHE))
    spk: dict[str, dict] = {}
    for u in utts:
        s = spk.setdefault(u["speaker"], {"dataset": u["dataset"], "label": u["gender"], "paths": [], "emb": []})
        s["paths"].append(u["path"])
        s["emb"].append(cache[f"asv:{u['utt_id']}"]["v"])

    # DDD pool: 12 clips per speaker (sorted, so reproducible), ECAPA computed here.
    from shared.eval.models import ecapa_embed
    for d in sorted(p for p in DDD_POOL.iterdir() if p.is_dir()):
        clips = sorted(d.glob("*.wav"))[:N_DDD_CLIPS]
        spk[f"ddd-{d.name}"] = {"dataset": "ddd", "label": {"f": "female", "m": "male"}[d.name[0]],
                                "paths": [str(c.relative_to(REPO)) for c in clips],
                                "emb": [e.tolist() for e in ecapa_embed([str(c) for c in clips])]}

    for s in spk.values():
        s["emb"] = np.asarray(s["emb"], dtype=np.float64)
        m = s["emb"].mean(0)
        s["mean"] = m / np.linalg.norm(m)
        s["f0_med"], s["f0_p10"], s["f0_p90"], s["n_voiced"] = f0_stats(s["paths"])

    iany = [k for k, s in spk.items() if s["dataset"] == "iany"]
    X = np.concatenate([spk[k]["emb"] for k in iany])
    y = np.concatenate([[spk[k]["label"] == "female"] * len(spk[k]["emb"]) for k in iany]).astype(int)
    g = np.concatenate([[i] * len(spk[k]["emb"]) for i, k in enumerate(iany)])
    clf = LogisticRegression(C=1.0, max_iter=2000)
    # Speaker-grouped CV on iAny: out-of-fold p(female) for every iAny speaker (it never saw that speaker).
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        oof[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    for i, k in enumerate(iany):
        spk[k]["p_female"] = float(oof[g == i].mean())
    clf.fit(X, y)
    for k, s in spk.items():
        if s["dataset"] != "iany":
            s["p_female"] = float(clf.predict_proba(s["emb"])[:, 1].mean())

    refs = [k for k, s in spk.items() if s["dataset"] in ("iany", "ddd")]
    R = np.stack([spk[k]["mean"] for k in refs])
    for k, s in spk.items():
        sims = R @ s["mean"]
        order = [j for j in np.argsort(-sims) if refs[j] != k][:K_NN]
        s["nn"] = [(refs[j], float(sims[j])) for j in order]
        s["nn_female"] = sum(spk[refs[j]]["label"] == "female" for j in order)

    # F0 threshold: midpoint between the male and female reference medians (iAny + DDD, per speaker).
    ref_m = [spk[k]["f0_med"] for k in refs if spk[k]["label"] == "male"]
    ref_f = [spk[k]["f0_med"] for k in refs if spk[k]["label"] == "female"]
    thr = (np.median(ref_m) + np.median(ref_f)) / 2

    def verdict(s):
        votes = [s["f0_med"] > thr, s["p_female"] > 0.5, s["nn_female"] > K_NN / 2]
        return "female" if all(votes) else "male" if not any(votes) else "conflict"

    fields = ["speaker", "dataset", "label", "n_utts", "f0_median_hz", "f0_p10_hz", "f0_p90_hz", "n_voiced_frames",
              "p_female_ecapa", "nn5_female", "nn5", "evidence_verdict"]
    rows = []
    for k in sorted(spk, key=lambda k: (spk[k]["dataset"] != "slr42", spk[k]["dataset"], k)):
        s = spk[k]
        rows.append({"speaker": k, "dataset": s["dataset"], "label": s["label"], "n_utts": len(s["paths"]),
                     "f0_median_hz": f"{s['f0_med']:.1f}", "f0_p10_hz": f"{s['f0_p10']:.1f}",
                     "f0_p90_hz": f"{s['f0_p90']:.1f}", "n_voiced_frames": s["n_voiced"],
                     "p_female_ecapa": f"{s['p_female']:.3f}", "nn5_female": s["nn_female"],
                     "nn5": " ".join(f"{n}({spk[n]['label'][0]},{c:.2f})" for n, c in s["nn"]),
                     "evidence_verdict": verdict(s)})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Summary: how well each signal separates the references, then the SLR42 speakers.
    print(f"F0 threshold (midpoint of reference medians): {thr:.1f} Hz "
          f"(male median {np.median(ref_m):.1f}, female median {np.median(ref_f):.1f})")
    for ds in ("iany", "ddd"):
        ks = [k for k in refs if spk[k]["dataset"] == ds]
        ok_f0 = sum((spk[k]["f0_med"] > thr) == (spk[k]["label"] == "female") for k in ks)
        ok_p = sum((spk[k]["p_female"] > 0.5) == (spk[k]["label"] == "female") for k in ks)
        ok_nn = sum((spk[k]["nn_female"] > K_NN / 2) == (spk[k]["label"] == "female") for k in ks)
        note = "out-of-fold" if ds == "iany" else "out-of-corpus"
        print(f"{ds:5s} n={len(ks):2d}: F0 correct {ok_f0}/{len(ks)}, ECAPA-LR ({note}) {ok_p}/{len(ks)}, "
              f"5-NN {ok_nn}/{len(ks)}")
        for lab in ("male", "female"):
            v = [spk[k]["f0_med"] for k in ks if spk[k]["label"] == lab]
            print(f"      {lab:6s} F0 median range {min(v):.0f}–{max(v):.0f} Hz (n={len(v)})")
    slr = [r for r in rows if r["dataset"] == "slr42"]
    print(f"\nSLR42 (label 'male', n={len(slr)}):")
    for r in slr:
        print(f"  {r['speaker']:11s} F0 {r['f0_median_hz']:>6s} Hz  p(F) {r['p_female_ecapa']}  "
              f"5-NN female {r['nn5_female']}/5  → {r['evidence_verdict']}")
    from collections import Counter
    print("verdicts:", dict(Counter(r["evidence_verdict"] for r in slr)))
    print(f"→ {OUT.relative_to(REPO)}")
    impact(utts, cache)
    return 0


def _eer(tgt, non) -> float:
    t, n = np.sort(tgt), np.sort(non)
    thr = np.unique(np.concatenate([t, n]))
    frr = np.searchsorted(t, thr, side="left") / len(t)
    far = 1 - np.searchsorted(n, thr, side="left") / len(n)
    i = np.argmin(np.abs(frr - far))
    return 100 * (frr[i] + far[i]) / 2


def impact(utts: list[dict], cache: dict) -> None:
    """What changes if every SLR42 speaker is relabelled female (indicative only; official numbers = AGENT-E's harness).

    1. Same-gender trials and the `original` EER (cosine to the mean of the 3 enrollment embeddings, as the harness
       does) under the v1 labels and under SLR42 → female.
    2. Which runs picked a target / pseudo-voice by the source's gender, and which gender they gave SLR42 utterances.
    """
    from collections import Counter, defaultdict
    emb = {u["utt_id"]: np.asarray(cache[f"asv:{u['utt_id']}"]["v"]) for u in utts}
    enr = defaultdict(list)
    for u in utts:
        if u["role"] == "enroll":
            enr[u["speaker"]].append(emb[u["utt_id"]])
    model = {s: np.mean(v, 0) / np.linalg.norm(np.mean(v, 0)) for s, v in enr.items()}
    split = {u["speaker"]: u["split"] for u in utts}
    g1 = {u["speaker"]: u["gender"] for u in utts}
    g2 = {s: "female" if s.startswith("slr42") else g for s, g in g1.items()}
    print("\nImpact on eval_v1 same-gender trials, `original` (indicative, not the harness):")
    for sp in ("dev", "test"):
        with open(SETS / "eval_v1" / f"trials_{sp}.csv", newline="", encoding="utf-8") as f:
            trials = list(csv.DictReader(f))
        for name, g in (("v1 labels", g1), ("SLR42→female", g2)):
            tn, per = ([], []), defaultdict(lambda: ([], []))
            for r in trials:
                if g[r["enroll_speaker"]] != g[r["trial_speaker"]]:
                    continue
                x = emb[r["trial_utt"]]
                sc = float(model[r["enroll_speaker"]] @ x / np.linalg.norm(x))
                k = 0 if r["label"] == "target" else 1
                tn[k].append(sc)
                per[g[r["trial_speaker"]]][k].append(sc)
            n_spk = Counter(g[s] for s in model if split[s] == sp)
            print(f"  {sp:4s} {name:13s} M/F speakers {n_spk['male']}/{n_spk['female']}, same-gender trials "
                  f"{len(tn[0]) + len(tn[1])} (target {len(tn[0])}), EER {_eer(*tn):.2f}% | "
                  + ", ".join(f"{k} {_eer(*v):.2f}%" for k, v in sorted(per.items())))
    print("\nTarget / pseudo-voice gender given to SLR42 utterances (run logs, gender-dependent systems):")
    for f in sorted((REPO / "results").glob("*/run_log.json")):
        d = json.load(open(f))
        items = d if isinstance(d, list) else [dict(utt_id=u, **i) for v in d.get("sets", {}).values()
                                               for u, i in v.get("per_utt", {}).items()]
        c = Counter(str(i.get("target_gender")) for i in items if i["utt_id"].startswith("slr42"))
        if c and set(c) != {"None"}:
            print(f"  {f.parent.name:32s} {dict(c)}")
    for name, p in (("SSL-SAS pseudo (A3)", REPO / "data/a_agent/sslsas_pool/pseudo_libritts500.json"),
                    *((f"SSL-SAS pseudo (B4 {k})", REPO / f"data/b_agent/sslsas/pseudo_{k}.json")
                      for k in ("km", "en", "libritts500"))):
        if p.exists():
            sp_ = json.load(open(p)).get("speakers", {})
            print(f"  {name:32s} {dict(Counter(str(v.get('gender')) for k, v in sp_.items() if 'slr42' in k))}")


if __name__ == "__main__":
    raise SystemExit(main())
