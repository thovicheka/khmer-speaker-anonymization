"""Step 3: cut each downloaded video into utterances and compute a voice print (ECAPA embedding) for each one.

    python -m scraping.segment                  # every downloaded video
    python -m scraping.segment --limit 5

Silero VAD finds speech, cut into 2-15 s pieces at pauses. Per piece we store the start/end seconds (no audio copy:
clips are cut from raw/ only at export), the loudness, the share of distorted samples and a 192-d ECAPA embedding
(emb/<key>.npy, one row per piece). Needs models: run on the Mac or Modal, not on the lab server (rule 6).
About 1-2 min of CPU per hour of audio on an M3 Pro [estimate]; measured on the Kali box: ~4.3 min per 75-95 min
video on one core. Several videos run at the same time (one process each, 1 thread each), as many as
config.worker_count() allows; a new video starts only while free RAM stays above SCRAPE_KEEP_RAM_GB.
Workers only compute; the main process writes the database (one writer).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from shared.io import SR, load_audio, normalize_loudness  # noqa: E402


@lru_cache(maxsize=None)
def _vad():
    from silero_vad import load_silero_vad
    return load_silero_vad()


def speech_regions(wav: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) sample pairs of speech, each at most SEG_MAX_S long and at least SEG_MIN_S."""
    import torch
    from silero_vad import get_speech_timestamps
    ts = get_speech_timestamps(torch.from_numpy(wav), _vad(), sampling_rate=SR, min_speech_duration_ms=250,
                               max_speech_duration_s=config.SEG_MAX_S, min_silence_duration_ms=300, speech_pad_ms=100)
    return [(t["start"], t["end"]) for t in ts if (t["end"] - t["start"]) / SR >= config.SEG_MIN_S]


def signal_stats(x: np.ndarray) -> tuple[float, float]:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    return 20 * np.log10(rms), float(np.mean(np.abs(x) >= 0.99))


def embed(pieces: list[np.ndarray]) -> np.ndarray:
    import torch
    from shared.eval.models import _ecapa
    model, out = _ecapa(), []
    with torch.no_grad():
        for x in pieces:
            e = model.encode_batch(torch.from_numpy(normalize_loudness(x)).unsqueeze(0)).squeeze()
            out.append(torch.nn.functional.normalize(e, dim=0).numpy())
    return np.stack(out).astype(np.float32) if out else np.zeros((0, 192), np.float32)


def _init_worker() -> None:
    config.die_with_parent()           # a killed segment.py must not leave its workers running
    import torch
    torch.set_num_threads(1)           # one core per worker; parallelism comes from several workers
    os.nice(5)                         # politer than the recording site


def compute(wav_path: str) -> tuple[list[tuple[int, int]], np.ndarray, list[tuple[float, float]]]:
    """In a worker: find speech pieces, voice-print them, measure them. Nothing is written here."""
    wav = load_audio(config.DATA_DIR / wav_path, normalize=False)
    regions = speech_regions(wav)
    pieces = [wav[s:e] for s, e in regions]
    return regions, embed(pieces), [signal_stats(x) for x in pieces]


def store(con, v, regions, emb, stats) -> tuple[int, float]:
    key = db.safe_key(v["video_key"])
    config.EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.EMB_DIR / f"{key}.npy", emb)
    con.execute("DELETE FROM segments WHERE video_key=?", (v["video_key"],))
    rows = []
    for i, ((s, e), (rms, clip)) in enumerate(zip(regions, stats)):
        rows.append((f"{key}_{i:05d}", v["video_key"], i, s / SR, e / SR, (e - s) / SR, rms, clip,
                     "distorted" if clip > config.CLIP_RATIO_MAX else "pending"))
    con.executemany("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, rms_dbfs, clip_ratio, status)
                       VALUES (?,?,?,?,?,?,?,?,?)""", rows)
    speech = sum(r[5] for r in rows)
    con.execute("UPDATE videos SET status='segmented', speech_s=? WHERE video_key=?", (speech, v["video_key"]))
    return len(rows), speech


def segment_video(con, v) -> tuple[int, float]:
    return store(con, v, *compute(v["wav_path"]))


def report(con, v, n, speech) -> None:
    dur = v["duration_s"] or 1
    db.say(con, "segment", f"{v['video_key']}: {n} pieces, {speech / 60:.1f} min speech "
                           f"({100 * speech / dur:.0f} % of the video)", v["speaker_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speaker", action="append")
    ap.add_argument("--workers", type=int, default=0, help="0 = automatic (config.worker_count)")
    a = ap.parse_args()
    with db.connect() as con:
        q = "SELECT * FROM videos WHERE status='downloaded'"
        args = []
        if a.speaker:
            q += f" AND speaker_id IN ({','.join('?' * len(a.speaker))})"
            args = a.speaker
        todo = list(con.execute(q + " ORDER BY speaker_id, position", args).fetchall()[: a.limit or None])
        n_work = min(a.workers or config.worker_count(), max(len(todo), 1))
        if n_work <= 1:
            for v in todo:
                report(con, v, *segment_video(con, v))
            return
        db.say(con, "segment", f"{len(todo)} videos, {n_work} at a time "
                               f"(free RAM {config.mem_available_gb():.1f} GB, keeping {config.KEEP_RAM_GB:g} GB)")
        running = {}
        with ProcessPoolExecutor(n_work, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker) as pool:
            while todo or running:
                while todo and len(running) < n_work:
                    if running and config.mem_available_gb() < config.KEEP_RAM_GB + config.WORKER_RAM_GB:
                        break                              # wait for a worker to finish before starting another
                    v = todo.pop(0)
                    running[pool.submit(compute, v["wav_path"])] = v
                if not running:                            # RAM is low and nothing runs: wait, then try again
                    time.sleep(10)
                    continue
                done, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED)
                for f in done:
                    v = running.pop(f)
                    try:
                        report(con, v, *store(con, v, *f.result()))
                    except Exception as e:                 # one bad file must not stop the others
                        con.execute("UPDATE videos SET status='error', status_note=? WHERE video_key=?",
                                    (f"segment: {e}"[:300], v["video_key"]))
                        db.say(con, "segment", f"{v['video_key']}: failed ({e})", v["speaker_id"])


if __name__ == "__main__":
    main()
