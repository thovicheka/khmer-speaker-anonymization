"""Validate and preprocess uploaded audio exactly like the evaluation pipeline.

Preprocessing reuses shared/io.py (16 kHz mono, trim leading/trailing silence, -25 dBFS active RMS),
so what visitors hear is produced under the same conditions as the measured results.
"""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from shared.io import SR, normalize_loudness, resample, trim_silence


class AudioError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def decode(data: bytes, max_seconds: float, min_seconds: float) -> np.ndarray:
    """Bytes of a WAV/FLAC/OGG file -> float32 mono 16 kHz, trimmed and loudness-normalized."""
    if not data:
        raise AudioError("empty upload")
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:
        raise AudioError("unsupported or corrupt audio: send WAV, FLAC or OGG") from None
    if wav.shape[0] == 0 or sr <= 0:
        raise AudioError("the file contains no audio")
    if wav.shape[0] / sr > max_seconds:
        raise AudioError(f"recording longer than {max_seconds:g} s", status=413)
    wav = resample(wav.mean(axis=1), sr, SR)
    if not np.isfinite(wav).all():
        raise AudioError("the audio contains invalid samples")
    if np.abs(wav).max() < 1e-4:
        raise AudioError("the recording is silent")
    wav = trim_silence(wav)
    if len(wav) / SR < min_seconds:
        raise AudioError(f"less than {min_seconds:g} s of speech")
    return normalize_loudness(wav)


def encode_wav(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0), sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def read_output(path) -> bytes:
    """A system's output file -> 16 kHz mono 16-bit WAV bytes (systems may write other rates)."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = resample(wav.mean(axis=1), sr, SR)
    return encode_wav(wav)
