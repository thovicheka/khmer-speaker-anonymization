"""B7: attacker-training set for the semi-informed attacker (VPC 2024 protocol, scaled down).

VPC 2024 trains its attacker on anonymized LibriSpeech train-clean-360 (https://arxiv.org/abs/2404.02677).
We use LibriSpeech **train-clean-100** (CC-BY-4.0, 251 speakers, all disjoint from every Khmer role and from
A2's target pool, which is test-clean): 6 clips per speaker, clips >= 4 s, cropped to 6 s → ~2.5 h.
Small enough that every system can anonymize it on a laptop; the attacker is then FINE-TUNED from the
VoxCeleb ECAPA (shared/eval/attacker.py) rather than trained from scratch.

Why English: every open Khmer speaker with enough audio already has a role (eval, target pool) or is held
for the advisor (iAny minors, TASKS H3). A Khmer attacker set is a v2 option (e.g. COHP pseudo-speakers).

Source: HF parquet mirror openslr/librispeech_asr (clean/train.100), one 100-row group per speaker.
Out: data/attacker/libri100/<utt_id>.wav + shared/sets/attacker_train_v1.csv
Run: .venvs/eval/bin/python -m shared.data_prep.build_attacker_set
"""

import io
import random

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

from shared.io import REPO, SETS, SR, load_audio, save_audio

N_PER_SPK, MIN_S, CROP_S, SEED = 6, 4.0, 6.0, 2026
OUT = REPO / "data" / "attacker" / "libri100"
SPEAKERS_TXT = REPO / "data" / "a_agent" / "LibriSpeech" / "SPEAKERS.TXT"   # AGENT-A's copy, read-only


def genders():
    g = {}
    for line in SPEAKERS_TXT.read_text().splitlines():
        p = [x.strip() for x in line.split("|")]
        if not line.startswith(";") and len(p) >= 3:
            g[p[0]] = {"F": "female", "M": "male"}[p[1]]
    return g


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    g = genders()
    fs = HfFileSystem()
    shards = sorted(fs.glob("datasets/openslr/librispeech_asr/clean/train.100/*.parquet"))
    rows, done_spk = [], set()
    partial, done_file = OUT / "_partial.csv", OUT / "_done_shards.txt"   # resume after network failures
    done_shards = set(done_file.read_text().split()) if done_file.exists() else set()
    if partial.exists() and done_shards:
        prev = pd.read_csv(partial)
        rows = prev.to_dict("records")
        done_spk = {s.removeprefix("libri-") for s, n in prev.speaker.value_counts().items() if n >= N_PER_SPK}
        print(f"resuming: {len(done_shards)} shards, {len(done_spk)} speakers done", flush=True)
    for sh in shards:
        if sh in done_shards:
            continue
        with fs.open(sh, block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.metadata.num_row_groups):
                spk_col = pf.read_row_group(rg, columns=["speaker_id"]).column(0).to_pylist()
                new = [s for s in dict.fromkeys(spk_col) if str(s) not in done_spk]
                if not new:
                    continue
                t = pf.read_row_group(rg, columns=["audio", "text", "speaker_id", "id"]).to_pylist()
                for spk in new:
                    cand = [r for r in t if r["speaker_id"] == spk]
                    rng.shuffle(cand)
                    kept = 0
                    for r in cand:
                        wav = load_audio(io.BytesIO(r["audio"]["bytes"]), trim=True, normalize=False)
                        if len(wav) < MIN_S * SR:
                            continue
                        uid = f"libri_{r['id']}"
                        save_audio(OUT / f"{uid}.wav", load_audio_np(wav[: int(CROP_S * SR)]))
                        rows.append(dict(utt_id=uid, speaker=f"libri-{spk}", gender=g[str(spk)], dataset="librispeech100",
                                         text=r["text"], path=f"data/attacker/libri100/{uid}.wav"))
                        kept += 1
                        if kept == N_PER_SPK:
                            break
                    if kept == N_PER_SPK:
                        done_spk.add(str(spk))
        pd.DataFrame(rows).to_csv(partial, index=False)
        done_shards.add(sh)
        done_file.write_text("\n".join(sorted(done_shards)))
        print(f"{sh.split('/')[-1]}: {len(done_spk)} speakers, {len(rows)} clips", flush=True)
    df = pd.DataFrame(rows)
    df = df[df.speaker.isin({f"libri-{s}" for s in done_spk})]
    df.to_csv(SETS / "attacker_train_v1.csv", index=False)
    print(df.groupby("gender").speaker.nunique().to_dict(), len(df), "clips",
          round(sum(sf.info(str(REPO / p)).duration for p in df.path) / 3600, 2), "h")


def load_audio_np(wav):
    """loudness-normalize an in-memory array the same way shared.io.load_audio does."""
    from shared.io import normalize_loudness
    return normalize_loudness(wav)


if __name__ == "__main__":
    main()
