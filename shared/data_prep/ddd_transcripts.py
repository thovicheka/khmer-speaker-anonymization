"""Download only the text columns of the full DDD corpus (TASKS D2, leakage audit).

Qwen3-ASR-0.6B-Khmer, our CER model, was fine-tuned on DDD (~700 h; model card
https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer). If an evaluation sentence (iAny / SLR42) also occurs in DDD,
the ASR may have memorized its text, which would make CER on that sentence optimistic. To check, we need every DDD
transcript, but not the 129 GB of audio: pyarrow reads only the `transcript`, `speaker_id`, `sentence_id`, `topic`
column chunks of each parquet shard through HTTP range requests (HfFileSystem).

    nohup caffeinate -i .venvs/eval/bin/python -m shared.data_prep.ddd_transcripts > data/d_agent/logs/ddd_transcripts.log 2>&1 &

Network only, light CPU, no `.gpu.lock` needed. Resumable: one small parquet per shard in
data/d_agent/ddd_transcripts/; existing shards are skipped. At the end all are merged into
data/d_agent/ddd_transcripts.parquet.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "d_agent" / "ddd_transcripts"
MERGED = REPO / "data" / "d_agent" / "ddd_transcripts.parquet"
DS = "datasets/Digital-Divide-Data/khmer-speech-dataset"
COLS = ["transcript", "speaker_id", "sentence_id", "topic"]
WORKERS = 16


def fetch(fs, path: str) -> int:
    import pyarrow.parquet as pq
    dst = OUT / Path(path).name
    if dst.exists():
        return -1
    for attempt in range(5):
        try:
            with fs.open(path, block_size=1 << 20) as f:
                t = pq.read_table(f, columns=COLS)
            tmp = dst.with_suffix(".tmp")
            pq.write_table(t, tmp)
            tmp.replace(dst)
            return t.num_rows
        except Exception as e:  # network hiccups: retry with backoff
            err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{path}: {err}")


def main() -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    OUT.mkdir(parents=True, exist_ok=True)
    shards = sorted(p for p in fs.glob(f"{DS}/data/*.parquet"))
    print(f"{len(shards)} shards", flush=True)
    done = rows = failed = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, fs, s): s for s in shards}
        for fut in as_completed(futs):
            try:
                n = fut.result()
                rows += max(n, 0)
            except Exception as e:
                failed += 1
                print(f"FAILED {e}", flush=True)
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(shards)} shards, {rows} new rows, {failed} failed", flush=True)
    files = sorted(OUT.glob("*.parquet"))
    if len(files) == len(shards):
        tables = []
        for f in files:
            t = pq.read_table(f)
            tables.append(t.append_column("shard", pa.array([f.name] * t.num_rows)))
        merged = pa.concat_tables(tables)
        pq.write_table(merged, MERGED)
        print(f"merged {merged.num_rows} rows from {len(files)} shards → {MERGED}", flush=True)
    else:
        print(f"{len(files)}/{len(shards)} shards present; rerun to fetch the rest", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
