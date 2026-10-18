"""Live anonymization for the Try-it tab (W4).

A system is offered live when its system.json has `"live_demo": true` and an `entrypoint`
"path/to/file.py:function" (TASKS.md §1.3). The function is the system's own code with the
contract signature anonymize(in_wav, out_wav, **params) -> dict | None, imported from the repo
(or from the Space build, which copies it). If the import fails, the system is listed as
unavailable with the reason, never hidden.

Speaker similarity uses the same attacker model as shared/eval: SpeechBrain ECAPA-TDNN (VoxCeleb).
Torch/SpeechBrain are imported lazily, so the rest of the site works without them.

Privacy: inputs and outputs are temporary files. Ours are deleted after MAX_AGE_S; Gradio's own
upload cache is cleared by Blocks(delete_cache=...) in app.py. Nothing is logged or kept.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np

import loader

SR = 16000
MAX_SECONDS = 20.0
MIN_SECONDS = 1.0
MAX_AGE_S = 600
TMP = Path(tempfile.gettempdir()) / "kvp_live"
ECAPA_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
ECAPA_DIR = Path(os.environ.get("ECAPA_DIR", Path.home() / ".cache" / "kvp_ecapa"))


@dataclass
class LiveSystem:
    system: loader.System
    fn: object = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.fn is not None


def _import_entrypoint(entrypoint: str, root: Path):
    """'systems/x/anonymize.py:anonymize' → the function. Raises with a readable message."""
    file_part, _, func = entrypoint.partition(":")
    path = (root / file_part).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"entrypoint outside the project: {file_part}")
    if not path.is_file():
        raise FileNotFoundError(f"{file_part} not found")
    name = "kvp_live_" + "".join(c if c.isalnum() else "_" for c in file_part)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, func or "anonymize", None)
    if not callable(fn):
        raise AttributeError(f"{file_part} has no function '{func or 'anonymize'}'")
    return fn


def discover(data: loader.Data, root: Path = loader.REPO_DIR) -> list[LiveSystem]:
    out = []
    for s in data.systems:
        if not s.is_live:
            continue
        try:
            out.append(LiveSystem(s, fn=_import_entrypoint(str(s.card["entrypoint"]), root)))
        except Exception as e:  # any import problem → shown as "unavailable", app keeps working
            out.append(LiveSystem(s, error=f"{type(e).__name__}: {e}"))
    return out


# ------------------------------------------------------------------ audio

def _cleanup_tmp():
    TMP.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for p in TMP.iterdir():
        try:
            if now - p.stat().st_mtime > MAX_AGE_S:
                p.unlink()
        except OSError:
            pass


def _tmp_wav(tag: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)   # $TMPDIR/kvp_live is gone after a reboot / macOS temp cleanup
    fd, name = tempfile.mkstemp(prefix=f"{tag}_", suffix=".wav", dir=TMP)
    os.close(fd)
    return Path(name)


def _read_any(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    try:
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        return wav.mean(axis=1), sr
    except Exception:
        import librosa  # handles more containers (via audioread/ffmpeg) when soundfile can't
        wav, sr = librosa.load(path, sr=None, mono=True)
        return wav.astype(np.float32), sr


def _shared_io():
    """shared/io.py (AGENT-B): the trim + loudness rules every eval clip went through. None if absent."""
    if not (loader.REPO_DIR / "shared" / "io.py").is_file():
        return None
    if str(loader.REPO_DIR) not in sys.path:
        sys.path.insert(0, str(loader.REPO_DIR))
    try:
        import shared.io as sio
        return sio
    except Exception:
        return None


def prepare_input(path: str) -> tuple[Path, float, bool]:
    """Any audio file → 16 kHz mono wav (first MAX_SECONDS), trimmed and loudness-normalized like the
    eval clips (shared/io.py), so live systems get the same kind of input they were evaluated on.
    Returns (path, seconds, was_cut)."""
    import scipy.signal
    import soundfile as sf
    wav, sr = _read_any(path)
    if sr != SR:
        g = gcd(int(sr), SR)
        wav = scipy.signal.resample_poly(wav, SR // g, int(sr) // g).astype(np.float32)
    if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
        raise ValueError("The recording is silent. Check that the microphone is allowed and working.")
    if sio := _shared_io():
        wav = sio.normalize_loudness(sio.trim_silence(wav)).astype(np.float32)
    cut = len(wav) > MAX_SECONDS * SR
    wav = wav[: int(MAX_SECONDS * SR)]
    seconds = len(wav) / SR
    if seconds < MIN_SECONDS:
        raise ValueError(f"The recording is only {seconds:.1f} s. Please record at least {MIN_SECONDS:.0f} s of speech.")
    if not np.isfinite(wav).all() or np.abs(wav).max() < 1e-4:
        raise ValueError("The recording is silent. Check that the microphone is allowed and working.")
    out = _tmp_wav("in")
    sf.write(str(out), wav, SR, subtype="PCM_16")
    return out, seconds, cut


# ------------------------------------------------------------------ attacker model (ECAPA)

_ecapa = None
_ecapa_lock = threading.Lock()


def ecapa():
    """Load ECAPA once (thread-safe). Returns None if torch/speechbrain are missing or loading fails."""
    global _ecapa
    with _ecapa_lock:
        if _ecapa is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier
                _ecapa = EncoderClassifier.from_hparams(source=ECAPA_SOURCE, savedir=str(ECAPA_DIR),
                                                        run_opts={"device": "cpu"})
            except Exception as e:
                print(f"[live] ECAPA unavailable: {e}", flush=True)
                _ecapa = False
        return _ecapa or None


def similarity(a: Path, b: Path):
    """ECAPA cosine similarity between two wav files, or None if the model is unavailable."""
    model = ecapa()
    if model is None:
        return None
    import soundfile as sf
    import torch
    embs = []
    for p in (a, b):
        wav, _ = sf.read(str(p), dtype="float32")
        with torch.no_grad():
            e = model.encode_batch(torch.from_numpy(wav).unsqueeze(0)).squeeze()
        embs.append(torch.nn.functional.normalize(e, dim=0))
    return float((embs[0] * embs[1]).sum())


# ------------------------------------------------------------------ run

def run(live: LiveSystem, in_path: str) -> dict:
    """Anonymize one recording. Returns dict(input, output, seconds, cut, params, similarity, runtime)."""
    if not live.ok:
        raise RuntimeError(f"{live.system.name} is not available on this server: {live.error}")
    _cleanup_tmp()
    clean_in, seconds, cut = prepare_input(in_path)
    out = _tmp_wav("anon")
    t = time.time()
    params = live.fn(str(clean_in), str(out)) or {}
    runtime = time.time() - t
    return {"input": clean_in, "output": out, "seconds": seconds, "cut": cut,
            "params": params if isinstance(params, dict) else {}, "runtime": runtime,
            "similarity": similarity(clean_in, out)}


def warmup(lives: list[LiveSystem]):
    """Run each live system once on a short synthetic signal and load ECAPA, in the background.

    The first McAdams call compiles numba code inside librosa (~1 min on a cold machine);
    doing it at startup means the first visitor doesn't wait for it.
    """
    def _work():
        import soundfile as sf
        _cleanup_tmp()
        t = np.arange(int(1.5 * SR)) / SR
        tone = (0.3 * np.sin(2 * np.pi * 140 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
        tone += 0.01 * np.random.default_rng(0).standard_normal(len(t)).astype(np.float32)
        src = _tmp_wav("warm")
        sf.write(str(src), tone, SR)
        for lv in lives:
            if lv.ok:
                try:
                    lv.fn(str(src), str(_tmp_wav("warm")))
                except Exception as e:
                    print(f"[live] warm-up failed for {lv.system.id}: {e}", flush=True)
        ecapa()
        print("[live] warm-up done", flush=True)
    threading.Thread(target=_work, daemon=True).start()
