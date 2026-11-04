"""Instant signal checks on an uploaded take. Cheap (numpy only), so the speaker gets an answer in < 1 s.

They catch the mechanical problems: nothing recorded, cut off, clipped, far too quiet, mostly silence, very noisy.
Whether the *words* are right is the QC worker's job (Qwen ASR CER, see worker/qc_worker.py).
Thresholds are deliberately loose: a false "retry" annoys a volunteer, and we keep every take anyway.
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import numpy as np
import soundfile as sf

SECONDS_PER_CHAR = 0.10      # iAny: median 2.9-3.1 s for ~30 Khmer characters (own_recording_sentences.csv)
MIN_SECONDS = 0.8
MAX_SECONDS = 30.0
MIN_PEAK = 0.03              # ≈ -30 dBFS peak: the mic is basically off
MIN_RMS_DBFS = -42.0         # active-frame RMS
MIN_SPEECH_RATIO = 0.15      # share of frames within 40 dB of the loudest
MIN_SNR_DB = 8.0             # active RMS over the noise floor (quietest 10 % of frames)
MAX_CLIP_RATIO = 0.002       # share of samples at |x| >= 0.99
FRAME_S, HOP_S = 0.025, 0.010


@dataclass
class CheckResult:
    sr: int
    duration_s: float
    peak: float
    rms_dbfs: float
    speech_ratio: float
    snr_db: float
    clip_ratio: float
    status: str          # 'accepted' | 'retry'
    reasons: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def _frames(x: np.ndarray, sr: int) -> np.ndarray:
    n, h = int(FRAME_S * sr), int(HOP_S * sr)
    if len(x) < n:
        return np.array([x])
    idx = np.arange(0, len(x) - n + 1, h)
    return np.stack([x[i:i + n] for i in idx])


def _db(v: float) -> float:
    return float(20 * np.log10(max(v, 1e-9)))


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def check(x: np.ndarray, sr: int, text: str = "") -> CheckResult:
    dur = len(x) / sr
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    clip_ratio = float(np.mean(np.abs(x) >= 0.99)) if len(x) else 0.0
    fr = _frames(x, sr)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms)
    top = float(rms_db.max())
    active = rms_db > top - 40
    speech_ratio = float(active.mean())
    rms_active = _db(float(np.sqrt(np.mean(rms[active] ** 2)))) if active.any() else -120.0
    floor = _db(float(np.sqrt(np.mean(np.sort(rms)[: max(1, len(rms) // 10)] ** 2))))
    snr = rms_active - floor

    reasons = []
    if dur < MIN_SECONDS:
        reasons.append("too_short")
    if dur > MAX_SECONDS:
        reasons.append("too_long")
    expected = SECONDS_PER_CHAR * len(text.replace(" ", "")) if text else 0
    if expected and dur < 0.35 * expected:
        reasons.append("shorter_than_text")       # probably stopped before the end
    if expected and dur > 6 * expected + 5:
        reasons.append("longer_than_text")        # long silence or a second attempt in the same take
    if peak < MIN_PEAK or rms_active < MIN_RMS_DBFS:
        reasons.append("too_quiet")
    if clip_ratio > MAX_CLIP_RATIO:
        reasons.append("clipping")
    if speech_ratio < MIN_SPEECH_RATIO:
        reasons.append("mostly_silence")
    if snr < MIN_SNR_DB and "too_quiet" not in reasons:
        reasons.append("noisy")
    return CheckResult(sr, round(dur, 3), round(peak, 4), round(rms_active, 1), round(speech_ratio, 3),
                       round(snr, 1), round(clip_ratio, 5), "retry" if reasons else "accepted", reasons)
