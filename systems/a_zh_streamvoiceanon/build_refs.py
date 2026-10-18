"""A12 step 1: a fixed English (VCTK) reference pool for StreamVoiceAnon's "vctk-4rnd" reference strategy.

The paper (arXiv 2601.13948, §3.3) draws pseudo-speaker references at random from public corpora; its headline
setting "cross-ds-4rnd" mixes one utterance each from VCTK, VoxCeleb1, CREMA-D and ESD. VoxCeleb1 and ESD need
registration, so we use the paper's single-corpus variant "vctk-4rnd" (4 random VCTK utterances, each randomly
cropped to 3 s). To keep runs reproducible and the Colab upload small, the pool is built ONCE here:

  * source: HF dataset `sanchit-gandhi/vctk` (VCTK 0.92 `wav48_silence_trimmed`, 48 kHz, 88,156 utts, sorted by
    speaker), revision 73ef4ee, fetched row by row through the HF datasets-server `/rows` API (no 11.7 GB
    parquet download). VCTK license: CC-BY-4.0 (https://datashare.ed.ac.uk/handle/10283/3443).
  * N_ROWS evenly spaced row indices over the whole dataset → ~6 utterances for every VCTK speaker (both
    genders, all accents), deterministic;
  * leading/trailing silence trimmed with shared.io.trim_silence's rule, kept only if ≥ 3.0 s, written as
    44.1 kHz mono FLAC (the model's sample rate).
Resumable: rows already in refs.jsonl are skipped (network drops are common here).

Out: data/a_agent/streamvoiceanon_refs/<speaker>/<file>.flac + refs.csv (speaker, gender, accent, path, dur, row)
Run: .venvs/eval/bin/python systems/a_zh_streamvoiceanon/build_refs.py
"""

from __future__ import annotations

import csv
import io
import json
import sys
import time
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import shared.io as sio  # noqa: E402

DATASET, REV, N_TOTAL = "sanchit-gandhi/vctk", "73ef4ee7d49a6fed4ea1efd65f82b4c95faeb9de", 88156
ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset=" + DATASET + "&config=default&split=train&offset={o}&length=1"
OUT = REPO / "data" / "a_agent" / "streamvoiceanon_refs"
N_ROWS, MIN_S, SR_OUT = 700, 3.0, 44100


def _get(url, tries=25):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(min(120, 5 * 2 ** k) if "429" in str(e) else min(60, 2 ** k))
            print(f"  retry {k + 1}: {e}", flush=True)


def _resample(w, sr_in, sr_out):
    g = gcd(sr_in, sr_out)
    return scipy.signal.resample_poly(w, sr_out // g, sr_in // g).astype(np.float32)


def trim_bounds(w16):
    """(start, end) sample indices that shared.io.trim_silence keeps (same frames, threshold, margin)."""
    db = sio._frame_db(w16)
    active = np.where(db > db.max() - sio.TRIM_DB)[0]
    if len(active) == 0:
        return 0, len(w16)
    margin = int(0.05 * sio.SR)
    return max(active[0] * sio.HOP - margin, 0), min(active[-1] * sio.HOP + sio.FRAME + margin, len(w16))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "refs.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[r["row"]] = r
    offsets = np.linspace(0, N_TOTAL - 1, N_ROWS).round().astype(int).tolist()
    for i, o in enumerate(offsets, 1):
        if o in done:
            continue
        row = json.loads(_get(ROWS_URL.format(o=o)))["rows"][0]["row"]
        assert REV in row["audio"][0]["src"], "dataset revision changed"
        w, sr = sf.read(io.BytesIO(_get(row["audio"][0]["src"])), dtype="float32", always_2d=True)
        w = w.mean(axis=1)
        a, b = trim_bounds(_resample(w, sr, 16000))
        rec = {"row": o, "speaker": row["speaker_id"], "gender": row["gender"], "accent": row["accent"],
               "dur": round((b - a) / 16000, 2), "path": ""}
        if rec["dur"] >= MIN_S:
            dst = OUT / row["speaker_id"] / (Path(row["file"]).stem + ".flac")
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, _resample(w, sr, SR_OUT)[int(a * SR_OUT / 16000): int(b * SR_OUT / 16000)], SR_OUT)
            rec["path"] = str(dst.relative_to(REPO))
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        done[o] = rec
        time.sleep(1.0)                                          # be gentle with the public API (HTTP 429)
        if i % 50 == 0:
            print(f"{i}/{len(offsets)} rows", flush=True)
    rows = [r for r in done.values() if r["path"]]
    with open(OUT / "refs.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["speaker", "gender", "accent", "path", "dur", "row"])
        wr.writeheader()
        wr.writerows(sorted(rows, key=lambda r: r["row"]))
    g = {r["speaker"]: r["gender"] for r in rows}
    print(f"{len(rows)} refs (≥ {MIN_S} s) from {len(g)} speakers ({sum(v == 'F' for v in g.values())} F) "
          f"→ {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
