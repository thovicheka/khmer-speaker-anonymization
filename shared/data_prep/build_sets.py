"""Build the shared Khmer sets: demo_v1 + eval_v1 (+ the speaker role map).

Inputs (downloaded once into data/raw/, gitignored):
  data/raw/slr42_hf/   HF mirror of OpenSLR 42   (huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr)
  data/raw/iany/       iAny Khmer Voice          (huggingface.co/datasets/sengtha/iany-khmer-voice)
  data/raw/ddd/speaker_metadata.xlsx            (Digital-Divide-Data/khmer-speech-dataset; role map only)

Outputs:
  data/khm/clips/<utt_id>.wav          16 kHz mono, trimmed, loudness-normalized (shared.io conventions)
  shared/sets/demo_v1.csv              ~20 clips for listening (website)
  shared/sets/eval_v1/utts.csv         every utterance a system must anonymize for evaluation
  shared/sets/eval_v1/speakers.csv     evaluation speakers (split dev/test)
  shared/sets/eval_v1/trials_{dev,test}.csv   ASV trials (enrollment speaker × trial utterance)
  shared/sets/eval_v1/cer_{dev,test}.csv      utterances scored for CER (= trial utterances)
  shared/sets/roles.csv                every known Khmer speaker and its role (roles are disjoint)

Run (from repo root):  .venvs/eval/bin/python -m shared.data_prep.build_sets
Deterministic: fixed SEED; rerunning gives identical files.
"""

from __future__ import annotations

import glob
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from shared.io import REPO, SETS, SR, load_audio, save_audio

SEED = 2026
RAW = REPO / "data" / "raw"
CLIPS = REPO / "data" / "khm" / "clips"
N_ENROLL, N_TRIAL = 3, 10
MIN_DUR, MAX_DUR = 2.0, 15.0          # DR-2: >= 2 s; very long clips slow every system down
DEMO_MIN, DEMO_MAX = 3.0, 8.0
DEV_FRACTION = 1 / 3
DEMO_SLR42 = ["7548", "3154"]         # continuity with the first demo (notebooks/examples/first_week_demo/outputs, research/03)
N_DEMO_SLR42, N_DEMO_IANY_F, N_DEMO_IANY_M = 3, 5, 2


def process(src, utt_id: str) -> float:
    """Convert one source clip to the shared format; return its duration (s). Cached on disk."""
    out = CLIPS / f"{utt_id}.wav"
    if not out.exists():
        wav = load_audio(src, trim=True, normalize=True)
        save_audio(out, wav)
        return len(wav) / SR
    import soundfile as sf
    return sf.info(str(out)).duration


# ------------------------------------------------------------------ sources

def slr42_table() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW / "slr42_hf" / "data" / "*.parquet")))
    t = pq.read_table(files, columns=["filename", "speaker", "khmer"]).to_pandas()
    t["utt_id"] = "slr42_" + t.filename.str.replace(r"^khm_|\.flac$", "", regex=True)
    t["speaker"] = "slr42-" + t.speaker
    t["gender"] = "male"   # OpenSLR 42 ships only km_kh_male.zip (openslr.org/42)
    t["age_band"] = "adult"
    t["dataset"] = "slr42"
    t["text"] = t.khmer
    t["sentence_id"] = ""
    return t[["utt_id", "speaker", "gender", "age_band", "dataset", "text", "sentence_id", "filename"]]


def slr42_audio_bytes(filenames: set[str]) -> dict[str, bytes]:
    out = {}
    for f in sorted(glob.glob(str(RAW / "slr42_hf" / "data" / "*.parquet"))):
        t = pq.read_table(f, columns=["filename", "audio"]).to_pylist()
        for r in t:
            if r["filename"] in filenames:
                out[r["filename"]] = r["audio"]["bytes"]
    return out


def iany_table() -> pd.DataFrame:
    m = pd.read_csv(RAW / "iany" / "metadata.csv")
    m["utt_id"] = ("iany_" + m.speaker.str.removeprefix("s-") + "_"
                   + m.file_name.str.extract(r"/([0-9a-f]{8})[^/]*\.wav$")[0])
    assert m.utt_id.is_unique
    m["speaker"] = "iany-" + m.speaker
    m["dataset"] = "iany"
    m["text"] = m.sentence
    m["filename"] = m.file_name
    m["gender"] = m.gender.fillna("unknown")
    m["age_band"] = m.age_band.fillna("unknown")
    return m[["utt_id", "speaker", "gender", "age_band", "dataset", "text", "sentence_id", "filename"]]


# ------------------------------------------------------------------ main

def main():
    rng = random.Random(SEED)
    CLIPS.mkdir(parents=True, exist_ok=True)
    (SETS / "eval_v1").mkdir(parents=True, exist_ok=True)

    slr, ian = slr42_table(), iany_table()
    roles = []

    # ---- iAny eligibility: labelled adults only (minors/unknown age held until the advisor decides, TASKS H3)
    ian_spk = ian.groupby("speaker").agg(gender=("gender", "first"), age_band=("age_band", "first"),
                                         n=("utt_id", "size"))
    eligible_ian = ian_spk[(ian_spk.age_band == "adult") & (ian_spk.gender.isin(["male", "female"]))
                           & (ian_spk.n >= N_ENROLL + N_TRIAL)].index.tolist()
    for spk, r in ian_spk.iterrows():
        if spk in eligible_ian:
            continue
        if r.age_band != "adult":
            role, why = "held_pending_advisor", f"age_band={r.age_band} (minors / unknown age, TASKS H3)"
        elif r.gender not in ("male", "female"):
            role, why = "held_pending_advisor", "gender unknown"
        else:
            role, why = "unused", f"only {r.n} clips (< {N_ENROLL + N_TRIAL})"
        roles.append(dict(speaker=spk, dataset="iany", gender=r.gender, age_band=r.age_band,
                          role=role, note=why))

    # ---- iAny: one global, seeded sentence order → every full speaker gets the SAME enrollment
    #      sentences and the SAME trial sentences (text-controlled trials), plus 2 shared demo sentences
    sent_order = sorted(ian.sentence_id.unique())
    rng.shuffle(sent_order)

    # ---- process candidate clips (only what we may need, so this stays fast)
    def pick_valid(rows: pd.DataFrame, k: int, exclude: set[str]) -> list[str]:
        chosen = []
        for _, r in rows.iterrows():
            if r.utt_id in exclude:
                continue
            src = RAW / "iany" / r.filename if r.dataset == "iany" else io.BytesIO(slr_bytes[r.filename])
            d = process(src, r.utt_id)
            if MIN_DUR <= d <= MAX_DUR:
                chosen.append(r.utt_id)
                durs[r.utt_id] = d
            if len(chosen) == k:
                break
        return chosen

    durs: dict[str, float] = {}
    # SLR42: seeded shuffle per speaker; ~40 candidates per speaker are enough
    slr = slr.sample(frac=1.0, random_state=SEED)
    slr_cand = slr.groupby("speaker").head(40)
    slr_bytes = slr42_audio_bytes(set(slr_cand.filename))

    per_spk: dict[str, dict[str, list[str]]] = {}
    for spk, rows in slr_cand.groupby("speaker", sort=True):
        ids = pick_valid(rows, N_ENROLL + N_TRIAL, set())
        per_spk[spk] = {"enroll": ids[:N_ENROLL], "trial": ids[N_ENROLL:]}
    rank = {s: i for i, s in enumerate(sent_order)}
    for spk in sorted(eligible_ian):
        rows = ian[ian.speaker == spk].copy()
        rows["rank"] = rows.sentence_id.map(rank)
        rows = rows.sort_values("rank")
        ids = pick_valid(rows, N_ENROLL + N_TRIAL, set())
        per_spk[spk] = {"enroll": ids[:N_ENROLL], "trial": ids[N_ENROLL:]}

    meta = pd.concat([slr, ian]).set_index("utt_id")
    eval_spk = [s for s, v in per_spk.items() if len(v["trial"]) == N_TRIAL]
    for s in set(per_spk) - set(eval_spk):
        roles.append(dict(speaker=s, dataset=s.split("-")[0], gender=meta[meta.speaker == s].gender.iloc[0],
                          age_band="adult", role="unused", note="too few clips of 2-15 s after trimming"))

    # ---- demo speakers (taken from the test split so the website shows test speakers)
    spk_gender = {s: meta[meta.speaker == s].gender.iloc[0] for s in eval_spk}
    full_ian = [s for s in eval_spk if s.startswith("iany") and (ian.speaker == s).sum() == 86]
    slr_pool = [s for s in eval_spk if s.startswith("slr42") and s.split("-")[1] not in DEMO_SLR42]
    demo_spk = ([f"slr42-{x}" for x in DEMO_SLR42] + rng.sample(sorted(slr_pool), N_DEMO_SLR42 - len(DEMO_SLR42))
                + rng.sample(sorted(s for s in full_ian if spk_gender[s] == "female"), N_DEMO_IANY_F)
                + rng.sample(sorted(s for s in full_ian if spk_gender[s] == "male"), N_DEMO_IANY_M))

    # ---- dev/test split by speaker, stratified by (dataset, gender); demo speakers forced into test
    split = {s: "test" for s in demo_spk}
    strata: dict[tuple, list[str]] = {}
    for s in sorted(eval_spk):
        if s not in split:
            strata.setdefault((s.split("-")[0], spk_gender[s]), []).append(s)
    for key, ss in sorted(strata.items()):
        rng.shuffle(ss)
        n_total = len(ss) + sum(1 for d in demo_spk if (d.split("-")[0], spk_gender[d]) == key)
        n_dev = min(round(n_total * DEV_FRACTION), len(ss))
        for i, s in enumerate(ss):
            split[s] = "dev" if i < n_dev else "test"

    # ---- utts.csv / speakers.csv
    utt_rows, spk_rows = [], []
    for s in sorted(eval_spk):
        m0 = meta[meta.speaker == s].iloc[0]
        spk_rows.append(dict(speaker=s, dataset=m0.dataset, gender=m0.gender, age_band=m0.age_band,
                             split=split[s], n_enroll=N_ENROLL, n_trial=N_TRIAL))
        roles.append(dict(speaker=s, dataset=m0.dataset, gender=m0.gender, age_band=m0.age_band,
                          role=f"eval_{split[s]}", note="demo_v1 speaker" if s in demo_spk else ""))
        for role in ("enroll", "trial"):
            for u in per_spk[s][role]:
                m = meta.loc[u]
                utt_rows.append(dict(utt_id=u, speaker=s, gender=m.gender, dataset=m.dataset, text=m.text,
                                     path=f"data/khm/clips/{u}.wav", split=split[s], role=role,
                                     sentence_id=m.sentence_id, duration=round(durs[u], 3)))
    utts = pd.DataFrame(utt_rows)
    speakers = pd.DataFrame(spk_rows)

    # ---- demo_v1: 2 clips per demo speaker, NOT used in eval; iAny speakers all read the same 2 sentences
    used = set(utts.utt_id)
    demo_rows = []
    demo_sents = [x for x in sent_order[N_ENROLL + N_TRIAL:]]
    for s in demo_spk:
        if s.startswith("iany"):
            rows = ian[(ian.speaker == s) & ~ian.utt_id.isin(used)].copy()
            rows["rank"] = rows.sentence_id.map({x: i for i, x in enumerate(demo_sents)})
            rows = rows.dropna(subset=["rank"]).sort_values("rank")
        else:
            rows = slr[(slr.speaker == s) & ~slr.utt_id.isin(used)]
            if not set(rows.filename) <= set(slr_bytes):
                slr_bytes.update(slr42_audio_bytes(set(rows.filename)))
        got = []
        for _, r in rows.iterrows():
            src = RAW / "iany" / r.filename if r.dataset == "iany" else io.BytesIO(slr_bytes[r.filename])
            d = process(src, r.utt_id)
            if DEMO_MIN <= d <= DEMO_MAX:
                got.append((r, d))
            if len(got) == 2:
                break
        for r, d in got:
            demo_rows.append(dict(utt_id=r.utt_id, speaker=s, gender=r.gender, dataset=r.dataset, text=r.text,
                                  path=f"data/khm/clips/{r.utt_id}.wav", duration=round(d, 3)))
    demo = pd.DataFrame(demo_rows)
    assert not set(demo.utt_id) & used

    # ---- trials: every trial utterance × every enrollment speaker of the same split
    for sp in ("dev", "test"):
        spk_sp = speakers[speakers.split == sp]
        tr = utts[(utts.split == sp) & (utts.role == "trial")]
        rows = []
        for _, t in tr.iterrows():
            for _, e in spk_sp.iterrows():
                rows.append(dict(enroll_speaker=e.speaker, trial_utt=t.utt_id, trial_speaker=t.speaker,
                                 label="target" if e.speaker == t.speaker else "nontarget",
                                 same_gender=e.gender == t.gender, gender=t.gender if e.gender == t.gender else "mixed"))
        pd.DataFrame(rows).to_csv(SETS / "eval_v1" / f"trials_{sp}.csv", index=False)
        tr[["utt_id", "speaker", "gender", "dataset", "text", "path"]].to_csv(
            SETS / "eval_v1" / f"cer_{sp}.csv", index=False)

    # ---- DDD: all speakers → Khmer target pool (never evaluation, never CER: Qwen3-ASR-Khmer trained on DDD)
    ddd = pd.read_excel(RAW / "ddd" / "speaker_metadata.xlsx")
    for _, r in ddd.iterrows():
        roles.append(dict(speaker=f"ddd-{r['Speaker ID']}", dataset="ddd", gender=r.Gender.lower(),
                          age_band=r["Age group"], role="target_pool_km",
                          note="listed in speaker_metadata.xlsx; presence in the audio shards [verify] in B1"))

    utts.to_csv(SETS / "eval_v1" / "utts.csv", index=False)
    speakers.to_csv(SETS / "eval_v1" / "speakers.csv", index=False)
    demo.to_csv(SETS / "demo_v1.csv", index=False)
    pd.DataFrame(roles).sort_values(["role", "dataset", "speaker"]).to_csv(SETS / "roles.csv", index=False)

    # ---- summary
    print(speakers.groupby(["split", "dataset", "gender"]).size().to_string())
    print(f"eval utts: {len(utts)}  ({utts.duration.sum() / 60:.1f} min)   demo clips: {len(demo)}")
    for sp in ("dev", "test"):
        t = pd.read_csv(SETS / "eval_v1" / f"trials_{sp}.csv")
        sg = t[t.same_gender]
        print(f"trials_{sp}: {len(t)} total, same-gender {len(sg)} "
              f"(target {(sg.label == 'target').sum()}, nontarget {(sg.label == 'nontarget').sum()})")
    print(pd.DataFrame(roles).role.value_counts().to_string())


if __name__ == "__main__":
    main()
