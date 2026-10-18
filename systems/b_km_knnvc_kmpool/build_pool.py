"""Build the Khmer kNN-VC target pool from Digital-Divide-Data/khmer-speech-dataset (CC-BY-SA-4.0).

Needs data/raw/ddd/shard_index.csv (from `python -m shared.data_prep.ddd_inventory`). Downloads only the
parquet shards needed (greedy: the shard with the most seconds of the speaker that still lacks audio),
then keeps POOL_SECONDS of 3–15 s clips per speaker, in sentence_id order (deterministic).
Output: data/b_agent/ddd_pool/<speaker>/<sentence_id>.wav (16 kHz mono, shared.io format) + pool.json.

Run: .venvs/eval/bin/python systems/b_km_knnvc_kmpool/build_pool.py     (needs pandas + pyarrow)
"""

import io
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.io import load_audio, save_audio  # noqa: E402

DATASET = "Digital-Divide-Data/khmer-speech-dataset"
POOL_SECONDS = 480          # ~8 min, like A2's LibriSpeech test-clean speakers (README: saturates at ~5 min)
MIN_CLIP, MAX_CLIP = 3.0, 15.0
MIN_SPEAKER_SECONDS = 300
OUT = REPO / "data" / "b_agent" / "ddd_pool"
SHARDS = REPO / "data" / "b_agent" / "ddd_shards"


def main():
    idx = pd.read_csv(REPO / "data" / "raw" / "ddd" / "shard_index.csv")
    roles = pd.read_csv(REPO / "shared" / "sets" / "roles.csv")
    pool_roles = roles[roles.role == "target_pool_km"]
    gender = {r.speaker.removeprefix("ddd-"): r.gender for r in pool_roles.itertuples()}
    total = idx.groupby("speaker_id").seconds.sum()
    # DR-3 (research/02): >= 5 min per target speaker. Drops the 3 DDD speakers with only 16 clips (~2 min).
    present = sorted(s for s in set(idx.speaker_id) & set(gender) if total[s] >= MIN_SPEAKER_SECONDS)
    print("excluded (absent or < 5 min):", sorted(set(gender) - set(present)))
    have = {s: 0.0 for s in present}
    clips = {s: [] for s in present}
    done_shards = set()
    OUT.mkdir(parents=True, exist_ok=True)

    while True:
        need = [s for s in present if have[s] < POOL_SECONDS]
        if not need:
            break
        # rarest speaker first; its richest not-yet-used shard
        s = min(need, key=lambda x: idx[idx.speaker_id == x].seconds.sum())
        cand = idx[(idx.speaker_id == s) & ~idx.shard.isin(done_shards)].sort_values("seconds", ascending=False)
        if cand.empty:
            print(f"  {s}: only {have[s]:.0f} s available in total")
            have[s] = POOL_SECONDS
            continue
        shard = cand.shard.iloc[0]
        done_shards.add(shard)
        f = hf_hub_download(DATASET, f"data/{shard}", repo_type="dataset", local_dir=SHARDS)
        t = pq.read_table(f).to_pylist()
        for r in sorted(t, key=lambda r: r["sentence_id"]):
            spk = r["speaker_id"]
            if spk not in have or have[spk] >= POOL_SECONDS or not (MIN_CLIP <= r["duration"] <= MAX_CLIP):
                continue
            wav = load_audio(io.BytesIO(r["audio"]["bytes"]), trim=True, normalize=True)
            p = OUT / spk / f"{r['sentence_id']}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            save_audio(p, wav)
            have[spk] += len(wav) / 16000
            clips[spk].append(p.name)
        Path(f).unlink()                    # keep disk use small: ~100 MB per shard
        print(f"shard {shard}: " + ", ".join(f"{k} {v / 60:.1f}m" for k, v in have.items() if v > 0), flush=True)

    pool = {"dataset": f"https://huggingface.co/datasets/{DATASET}", "license": "CC-BY-SA-4.0",
            "seconds_per_speaker_target": POOL_SECONDS, "shards_used": sorted(done_shards),
            "speakers": {s: gender[s] for s in present if clips[s]},
            "seconds": {s: round(sum(load_audio(OUT / s / c, normalize=False).size for c in clips[s]) / 16000, 1)
                        for s in present if clips[s]},
            "clips": clips}
    (OUT / "pool.json").write_text(json.dumps(pool, indent=1))
    print(json.dumps(pool["seconds"], indent=1))


if __name__ == "__main__":
    main()
