"""Shared fixtures for the Track A unit tests (AGENT-A).

No network, no model weights and no `data/` are needed: every test writes its own synthetic audio into
pytest's tmp_path. Only committed files are read (shared/sets/*.csv, results/a_*/run_log.json).

Venv (own env, never another agent's): A1's pinned requirements + pandas + pytest; torch only for the tests
that import torch-based modules (they are skipped without it; no weights are ever loaded):
    uv venv -p 3.12 .venvs/a_tests
    uv pip install -p .venvs/a_tests/bin/python -r systems/a_en_mcadams/requirements.txt pandas pytest
    uv pip install -p .venvs/a_tests/bin/python torch==2.8.0 torchaudio==2.8.0      # optional
Run from the repo root:
    OMP_NUM_THREADS=2 .venvs/a_tests/bin/python -m pytest systems/a_common/tests -q
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[3]
SYSTEMS = REPO / "systems"
for p in (str(REPO), str(SYSTEMS)):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_module(name: str, relpath: str):
    """Import a system file by path under a unique module name (every system has an `anonymize.py`)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def synth_speech(sr: int, seconds: float, f0: float = 140.0, seed: int = 0) -> np.ndarray:
    """Voice-like test signal: harmonic tone with vibrato + syllable-rate amplitude envelope + a little noise."""
    t = np.arange(int(round(seconds * sr))) / sr
    inst_f0 = f0 * (1 + 0.08 * np.sin(2 * np.pi * 1.5 * t))
    phase = 2 * np.pi * np.cumsum(inst_f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 15) if k * f0 < sr / 2)
    x = x * (0.3 + 0.7 * np.sin(2 * np.pi * 2.0 * t) ** 2)
    x = 0.3 * x / np.abs(x).max()
    x = x + 0.003 * np.random.default_rng(seed).standard_normal(len(t))
    return x.astype(np.float32)


@pytest.fixture
def make_wav(tmp_path):
    """make_wav(sr, seconds, channels=1, name=None, f0=140, seed=0) -> Path of a synthetic WAV in tmp_path."""
    def _make(sr: int, seconds: float, channels: int = 1, name: str | None = None, f0: float = 140.0,
              seed: int = 0) -> Path:
        x = synth_speech(sr, seconds, f0, seed)
        if channels == 2:   # different content per channel, so a downmix is observable
            x = np.stack([x, 0.5 * synth_speech(sr, seconds, f0 * 1.3, seed + 1)], axis=1)
        path = tmp_path / (name or f"in_{sr}_{channels}ch_{seconds}s_{seed}.wav")
        sf.write(path, x, sr, subtype="PCM_16")
        return path
    return _make
