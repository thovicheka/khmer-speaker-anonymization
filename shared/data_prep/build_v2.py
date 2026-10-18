"""Staged builders for the two v2 sets proposed on 2026-10-07 (TASKS D3 / D2, AGENT-D). Nothing new is recorded.

    .venvs/eval/bin/python -m shared.data_prep.build_v2 eval-labels    # eval_v2 (v2-labels) + demo_v2 → staging
    .venvs/eval/bin/python -m shared.data_prep.build_v2 attacker       # attacker_train_v2           → staging
    ... add --freeze to write into shared/sets/ — ONLY after a LEAD go in TASKS §6 (TASKS §0 rule 10)

eval_v2 (option "v2-labels" of shared/sets/EVAL_V2_PROPOSAL.md): eval_v1 with the 16 SLR42 speakers relabelled
female (evidence: shared/sets/SLR42_GENDER.md: the corpus paper's Table 1 + F0 + ECAPA). Same speakers, utterances,
splits, texts, paths and trial pairs; only `gender`, and in the trial lists `same_gender`/`gender`, change.
demo_v2.csv = demo_v1.csv with the same relabelling (6 SLR42 clips), so gender-dependent systems pick female targets.

attacker_train_v2: attacker_train_v1 minus the 20 LibriSpeech train-clean-100 speakers of SALT's target pool
(shared/sets/LEAKAGE_AUDIT.md §B), so one attacker set fits every system. Same audio files, nothing re-anonymized
except that the 120 dropped clips are simply not used.

Every build checks that nothing but the intended change differs from v1, and writes MANIFEST.json (sha256 of the
inputs and outputs). Default output: data/d_agent/staging/ (gitignored, not a set). --freeze refuses to overwrite.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from shared.io import REPO, SETS

STAGING = REPO / "data" / "d_agent" / "staging"
EVIDENCE = SETS / "slr42_gender_evidence.csv"
AUDIT = REPO / "data" / "d_agent" / "leakage_audit.json"
SALT_ASSETS = REPO / "data" / "a_agent" / "SALT" / "assets"          # AGENT-A's download, read-only
SALT_KEY = "A13 SALT pool (librispeech-pack)"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def slr42_relabel() -> dict[str, str]:
    """speaker → corrected gender, from the 16 SLR42 rows ONLY (iAny/DDD rows are validation references)."""
    ev = pd.read_csv(EVIDENCE)
    ev = ev[ev.dataset == "slr42"]
    assert len(ev) == 16 and set(ev.evidence_verdict) == {"female"}, ev.evidence_verdict.value_counts()
    return dict(zip(ev.speaker, ev.evidence_verdict))


def relabel(df: pd.DataFrame, fix: dict) -> pd.DataFrame:
    out = df.copy()
    out["gender"] = [fix.get(s, g) for s, g in zip(out.speaker, out.gender)]
    return out


def retrial(t: pd.DataFrame, gender: dict) -> pd.DataFrame:
    """Same pairs and target labels; same_gender / gender recomputed as build_sets.py does."""
    out = t.copy()
    ge, gt = out.enroll_speaker.map(gender), out.trial_speaker.map(gender)
    assert ge.notna().all() and gt.notna().all()
    out["same_gender"] = (ge == gt).to_numpy()
    out["gender"] = [b if a == b else "mixed" for a, b in zip(ge, gt)]
    return out


def same_except(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], what: str):
    keep = [c for c in a.columns if c not in cols]
    assert list(a.columns) == list(b.columns), what
    assert a[keep].equals(b[keep]), f"{what}: columns other than {cols} changed"


def build_eval_labels(out: Path) -> dict:
    src = SETS / "eval_v1"
    fix = slr42_relabel()
    dst = out / "eval_v2"
    dst.mkdir(parents=True)
    utts = pd.read_csv(src / "utts.csv")
    gender = dict(zip(utts.speaker, relabel(utts, fix).gender))
    stats = {}
    for name in ("utts.csv", "speakers.csv", "cer_dev.csv", "cer_test.csv"):
        a = pd.read_csv(src / name)
        b = relabel(a, fix)
        same_except(a, b, ["gender"], name)
        b.to_csv(dst / name, index=False)
        stats[name] = int((a.gender != b.gender).sum())
    for sp in ("dev", "test"):
        a = pd.read_csv(src / f"trials_{sp}.csv")
        b = retrial(a, gender)
        same_except(a, b, ["same_gender", "gender"], f"trials_{sp}")
        b.to_csv(dst / f"trials_{sp}.csv", index=False)
        stats[f"trials_{sp}"] = {"same_gender_v1": int(a.same_gender.sum()), "same_gender_v2": int(b.same_gender.sum()),
                                 "targets_same_gender_v2": int((b.same_gender & (b.label == "target")).sum())}
        assert (b.label == "target").sum() == (b[b.same_gender].label == "target").sum()   # targets never lost
    demo_a = pd.read_csv(SETS / "demo_v1.csv")
    demo_b = relabel(demo_a, fix)
    same_except(demo_a, demo_b, ["gender"], "demo_v1")
    demo_b.to_csv(out / "demo_v2.csv", index=False)
    stats["demo_v2.csv"] = int((demo_a.gender != demo_b.gender).sum())
    spk = pd.read_csv(dst / "speakers.csv")
    stats["speakers_m_f"] = {sp: spk[spk.split == sp].gender.value_counts().to_dict() for sp in ("dev", "test")}
    stats["demo_m_f"] = demo_b.drop_duplicates("speaker").gender.value_counts().to_dict()
    inputs = [*(src / n for n in ("utts.csv", "speakers.csv", "cer_dev.csv", "cer_test.csv", "trials_dev.csv",
                                  "trials_test.csv")), SETS / "demo_v1.csv", EVIDENCE]
    outputs = [*sorted(dst.iterdir()), out / "demo_v2.csv"]
    return {"relabelled": fix, "stats": stats, "inputs": inputs, "outputs": outputs}


def salt_speakers() -> list[str]:
    rec = json.loads(AUDIT.read_text())["english_sets"][SALT_KEY]["overlap_attacker"]
    if SALT_ASSETS.exists():                       # re-derive from the packs, as leakage_audit.py does
        now = sorted({re.match(r"librispeech-(\d+)-", p.name).group(1) for p in SALT_ASSETS.glob("librispeech-*.pack")})
        assert sorted(rec) == now, ("SALT pool changed since the audit", rec, now)
    assert len(rec) == 20
    return sorted(rec)


def build_attacker(out: Path) -> dict:
    src = SETS / "attacker_train_v1.csv"
    a = pd.read_csv(src)
    drop = {f"libri-{s}" for s in salt_speakers()}
    assert drop <= set(a.speaker), drop - set(a.speaker)
    b = a[~a.speaker.isin(drop)]
    assert a[a.speaker.isin(b.speaker)].equals(b)          # the kept rows are byte-for-byte the v1 rows
    out.mkdir(parents=True, exist_ok=True)
    b.to_csv(out / "attacker_train_v2.csv", index=False)
    g = lambda d: d.drop_duplicates("speaker").gender.value_counts().to_dict()
    stats = {"speakers_v1": a.speaker.nunique(), "speakers_v2": b.speaker.nunique(), "clips_v1": len(a),
             "clips_v2": len(b), "gender_v1": g(a), "gender_v2": g(b), "dropped": sorted(drop),
             "dropped_gender": g(a[a.speaker.isin(drop)])}
    return {"stats": stats, "inputs": [src, AUDIT], "outputs": [out / "attacker_train_v2.csv"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["eval-labels", "attacker"])
    ap.add_argument("--freeze", action="store_true", help="write into shared/sets/ (only after a LEAD go)")
    args = ap.parse_args()
    out = SETS if args.freeze else STAGING / args.what
    targets = ([out / "eval_v2", out / "demo_v2.csv"] if args.what == "eval-labels" else [out / "attacker_train_v2.csv"])
    if args.freeze:
        if any(t.exists() for t in targets):
            raise SystemExit(f"refusing: {[str(t) for t in targets if t.exists()]} exists (frozen sets are never rebuilt)")
    else:
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
    res = build_eval_labels(out) if args.what == "eval-labels" else build_attacker(out)
    man = {"set": args.what, "date": dt.datetime.now().isoformat(timespec="seconds"), "frozen": args.freeze,
           "builder": "shared/data_prep/build_v2.py", "stats": res["stats"],
           **({"relabelled": res["relabelled"]} if "relabelled" in res else {}),
           "inputs": {str(p.relative_to(REPO)): sha(p) for p in res["inputs"]},
           "outputs": {str(p.relative_to(REPO)): sha(p) for p in res["outputs"]}}
    mpath = (out / "eval_v2" / "MANIFEST.json") if args.what == "eval-labels" else (out / "attacker_train_v2.MANIFEST.json")
    mpath.write_text(json.dumps(man, indent=1, ensure_ascii=False))
    print(json.dumps(man["stats"], indent=1))
    print(f"→ {out.relative_to(REPO)} ({'FROZEN' if args.freeze else 'staging only, not a set'})")


if __name__ == "__main__":
    main()
