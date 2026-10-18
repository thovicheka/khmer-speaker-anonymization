"""Inventory of Digital-Divide-Data/khmer-speech-dataset WITHOUT downloading audio.

Reads only the speaker_id/duration columns of every parquet shard (HTTP range requests via HfFileSystem)
→ data/raw/ddd/shard_index.csv (shard, speaker_id, n_clips, seconds). ~20 min, network bound.
Run: .venvs/eval/bin/python -m shared.data_prep.ddd_inventory
"""
import pandas as pd
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfFileSystem

from shared.io import REPO

REPO_PATH = "datasets/Digital-Divide-Data/khmer-speech-dataset/data"
OUT = REPO / "data" / "raw" / "ddd" / "shard_index.csv"


def main():
    fs = HfFileSystem()
    files = sorted(fs.ls(REPO_PATH, detail=False))

    def scan(f):
        for attempt in range(4):
            try:
                with fs.open(f, block_size=1 << 20) as fh:
                    c = pq.ParquetFile(fh).read(columns=["speaker_id", "duration"]).to_pandas()
                g = c.groupby("speaker_id").duration.agg(["size", "sum"]).reset_index()
                g.columns = ["speaker_id", "n_clips", "seconds"]
                g.insert(0, "shard", f.split("/")[-1])
                return g
            except Exception as e:  # noqa: BLE001
                err = e
        print("FAILED", f, repr(err)[:200], flush=True)
        return pd.DataFrame()

    out = []
    with ThreadPoolExecutor(16) as ex:
        for i, g in enumerate(ex.map(scan, files), 1):
            out.append(g)
            if i % 250 == 0:
                print(f"{i}/{len(files)}", flush=True)
    df = pd.concat(out)
    df.to_csv(OUT, index=False)
    s = df.groupby("speaker_id").agg(n_clips=("n_clips", "sum"), hours=("seconds", lambda x: x.sum() / 3600),
                                     shards=("shard", "nunique"))
    print(s.round(1).to_string())
    print(f"total {s.n_clips.sum()} clips, {s.hours.sum():.0f} h, {df.shard.nunique()}/{len(files)} shards")


if __name__ == "__main__":
    main()
