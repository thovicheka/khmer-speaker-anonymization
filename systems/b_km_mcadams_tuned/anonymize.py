"""b_km_mcadams_tuned (B5): A1's McAdams anonymizer with the coefficient distribution chosen for Khmer on dev.

Baseline = A1 `a_en_mcadams` (VPC 2024 B2: alpha ~ U(0.5, 0.9) per utterance, chosen for English). The ONLY
change is the distribution alpha is drawn from: alpha ~ U(alpha_low, alpha_high) per utterance (alpha_low ==
alpha_high = one fixed alpha). Which range is used is decided by the pre-registered dev-split sweep
(`sweep.py`, README.md, research/06 §B5); the chosen values are passed as params (system.json run_params).

The algorithm is NOT copied: A1's file systems/a_en_mcadams/anonymize.py (official VPC 2024 `anonym_v2`,
verbatim, GPL-3.0) is loaded read-only by file path and its own `anonymize(..., mcadams=alpha)` does all the
work (load with shared.io conventions, LPC order 20, 20/10 ms frames, peak-normalized 16 kHz PCM16 output).
The per-utterance draw uses A1's seed: rng = default_rng(stable_seed(utt_id)), alpha = rng.uniform(low, high).
So (low, high) = (0.5, 0.9) reproduces A1's coefficient (and output) for every utterance, and all grid points
share the same uniform variate per utterance (common random numbers → paired comparisons along the grid).
Without an utt_id (live demo) the seed comes from the audio, as in A1.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
A1_FILE = REPO / "systems" / "a_en_mcadams" / "anonymize.py"
A1_DEFAULT = (0.5, 0.9)          # VPC 2024 B2 (configs/anon_mcadams.yaml: mc_coeff_min/max)

_a1 = None


def a1():
    """A1's module, loaded once by file path under a unique name (no clash with other `anonymize` modules)."""
    global _a1
    if _a1 is None:
        spec = importlib.util.spec_from_file_location("a_en_mcadams_anonymize__b5", A1_FILE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _a1 = mod
    return _a1


def pick_alpha(alpha_low: float, alpha_high: float, utt_id: str | None = None, wav=None) -> float:
    if not 0.0 < alpha_low <= alpha_high <= 1.0:
        raise ValueError(f"need 0 < alpha_low <= alpha_high <= 1, got ({alpha_low}, {alpha_high})")
    if alpha_low == alpha_high:
        return float(alpha_low)
    m = a1()
    seed = m.stable_seed(utt_id) if utt_id else m.audio_seed(wav)
    return float(np.random.default_rng(seed).uniform(alpha_low, alpha_high))


def anonymize(in_wav: str, out_wav: str, alpha_low: float = A1_DEFAULT[0], alpha_high: float = A1_DEFAULT[1],
              utt: dict | None = None) -> dict:
    """Any sample rate / channels in, 16 kHz mono PCM16 out (A1's I/O). Defaults = A1's U(0.5, 0.9); the tuned
    system passes the range chosen on dev (results/b_km_mcadams_tuned/system.json → params.run_params)."""
    m = a1()
    utt_id = (utt or {}).get("utt_id")
    wav = None if utt_id else m.load_16k_mono(in_wav)
    alpha = pick_alpha(float(alpha_low), float(alpha_high), utt_id, wav)
    m.anonymize(in_wav, out_wav, mcadams=alpha)
    return {"mcadams": round(alpha, 4)}
