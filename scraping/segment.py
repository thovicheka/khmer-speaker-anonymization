"""Step 3: cut each downloaded video into utterances and compute a voice print (ECAPA embedding) for each one.

    python -m scraping.segment                  # every downloaded video
    python -m scraping.segment --limit 5

Silero VAD finds speech, cut into 2-15 s pieces at pauses. Per piece we store the start/end seconds (no audio copy:
clips are cut from raw/ only at export), the loudness, the share of distorted samples and a 192-d ECAPA embedding
(emb/<key>.npy, one row per piece). Needs models: run on the Mac or Modal, not on the lab server (rule 6).
About 1-2 min of CPU per hour of audio on an M3 Pro [estimate].
"""
from __future__ import annotations

import argparse
import sys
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


def segment_video(con, v) -> tuple[int, float]:
    wav = load_audio(config.DATA_DIR / v["wav_path"], normalize=False)
    regions = speech_regions(wav)
    pieces = [wav[s:e] for s, e in regions]
    emb = embed(pieces)
    key = db.safe_key(v["video_key"])
    config.EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.EMB_DIR / f"{key}.npy", emb)
    con.execute("DELETE FROM segments WHERE video_key=?", (v["video_key"],))
    rows = []
    for i, ((s, e), x) in enumerate(zip(regions, pieces)):
        rms, clip = signal_stats(x)
        rows.append((f"{key}_{i:05d}", v["video_key"], i, s / SR, e / SR, (e - s) / SR, rms, clip,
                     "distorted" if clip > config.CLIP_RATIO_MAX else "pending"))
    con.executemany("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, rms_dbfs, clip_ratio, status)
                       VALUES (?,?,?,?,?,?,?,?,?)""", rows)
    speech = sum(r[5] for r in rows)
    con.execute("UPDATE videos SET status='segmented', speech_s=? WHERE video_key=?", (speech, v["video_key"]))
    return len(rows), speech


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--speaker", action="append")
    a = ap.parse_args()
    with db.connect() as con:
        q = "SELECT * FROM videos WHERE status='downloaded'"
        args = []
        if a.speaker:
            q += f" AND speaker_id IN ({','.join('?' * len(a.speaker))})"
            args = a.speaker
        todo = con.execute(q + " ORDER BY speaker_id, position", args).fetchall()
        for v in todo[: a.limit or None]:
            n, speech = segment_video(con, v)
            dur = v["duration_s"] or 1
            db.say(con, "segment", f"{v['video_key']}: {n} pieces, {speech / 60:.1f} min speech "
                                   f"({100 * speech / dur:.0f} % of the video)", v["speaker_id"])


if __name__ == "__main__":
    main()
