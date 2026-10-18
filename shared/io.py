"""Shared audio I/O: every agent loads and writes audio the same way.

Deliberately light (numpy + scipy + soundfile only) so it works inside every system's own venv.

    from shared.io import load_audio, save_audio, read_manifest
    wav = load_audio("data/khm/clips/slr42_7548_0018883571.wav")   # float32, 16 kHz mono
    save_audio("out.wav", wav)

Processing conventions (research/02 DR-4):
  * resample to 16 kHz with scipy.signal.resample_poly (polyphase, exact for 48k/24k/22.05k/44.1k)
  * mono = mean of channels
  * loudness normalization = RMS of the *active* frames (frames within 40 dB of the loudest frame)
    set to TARGET_DBFS, then a peak limit at PEAK so nothing clips. Simple, deterministic, no extra deps.
  * silence trim = drop leading/trailing frames more than TRIM_DB below the loudest frame (+ 50 ms margin)
"""

from __future__ import annotations

import csv
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

SR = 16000
TARGET_DBFS = -25.0
PEAK = 0.95
TRIM_DB = 40.0
FRAME = 400   # 25 ms at 16 kHz
HOP = 160     # 10 ms at 16 kHz

REPO = Path(__file__).resolve().parent.parent
SETS = REPO / "shared" / "sets"
RESULTS = REPO / "results"


# ------------------------------------------------------------------ core helpers

def resample(wav: np.ndarray, orig_sr: int, sr: int = SR) -> np.ndarray:
    if orig_sr == sr:
        return wav.astype(np.float32)
    g = gcd(int(orig_sr), int(sr))
    return scipy.signal.resample_poly(wav, sr // g, orig_sr // g).astype(np.float32)


def _frame_db(wav: np.ndarray) -> np.ndarray:
    if len(wav) < FRAME:
        return np.array([20 * np.log10(np.sqrt(np.mean(wav ** 2)) + 1e-10)])
    n = 1 + (len(wav) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(wav[idx] ** 2, axis=1))
    return 20 * np.log10(rms + 1e-10)


def trim_silence(wav: np.ndarray, top_db: float = TRIM_DB, margin_s: float = 0.05) -> np.ndarray:
    db = _frame_db(wav)
    active = np.where(db > db.max() - top_db)[0]
    if len(active) == 0:
        return wav
    margin = int(margin_s * SR)
    start = max(active[0] * HOP - margin, 0)
    end = min(active[-1] * HOP + FRAME + margin, len(wav))
    return wav[start:end]


def normalize_loudness(wav: np.ndarray, target_dbfs: float = TARGET_DBFS, peak: float = PEAK) -> np.ndarray:
    db = _frame_db(wav)
    active_db = db[db > db.max() - 40.0]
    # mean power of active frames, in dB
    level = 10 * np.log10(np.mean(10 ** (active_db / 10)) + 1e-12)
    out = wav * 10 ** ((target_dbfs - level) / 20)
    m = np.abs(out).max()
    if m > peak:
        out = out * (peak / m)
    return out.astype(np.float32)


# ------------------------------------------------------------------ public API

def load_audio(path, sr: int = SR, normalize: bool = True, trim: bool = False) -> np.ndarray:
    """Read any soundfile-readable file (wav/flac/ogg, or a file-like object) → float32 mono at `sr`."""
    wav, orig_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    wav = resample(wav, orig_sr, sr)
    if trim:
        wav = trim_silence(wav)
    if normalize and np.abs(wav).max() > 0:
        wav = normalize_loudness(wav)
    return wav


def save_audio(path, wav: np.ndarray, sr: int = SR) -> None:
    """Write 16-bit PCM WAV (the format every results/<id>/audio file must have)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    sf.write(str(path), wav, sr, subtype="PCM_16")


def read_manifest(name_or_path) -> list[dict]:
    """Read a set manifest. `name_or_path` = 'demo_v1', 'eval_v1' (= eval_v1/utts.csv) or a CSV path.

    Each row has at least utt_id, speaker, gender, dataset, text, path (path is relative to the repo root).
    """
    p = Path(name_or_path)
    if not p.suffix:
        p = SETS / f"{name_or_path}.csv"
        if not p.exists():
            p = SETS / str(name_or_path) / "utts.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def abspath(rel: str) -> Path:
    """Manifest paths are relative to the repo root."""
    return REPO / rel
