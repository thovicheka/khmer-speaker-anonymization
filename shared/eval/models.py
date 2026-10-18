"""Evaluation models, each loaded lazily (only when that metric is requested).

ASV  : SpeechBrain ECAPA-TDNN (VoxCeleb) https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
ASR  : Qwen3-ASR-0.6B-Khmer              https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer
MOS  : UTMOSv2 (fusion_stage3, fold 0)    https://github.com/sarulab-speech/UTMOSv2  (English-trained → proxy)
F0   : WORLD DIO + StoneMask (pyworld)    https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder

Device notes measured on an Apple M3 Pro (2026-10-02):
  * Qwen3-ASR on MPS/float16 returned garbage ("!") for batched clips → ASR runs on CPU/float32 (~1.2 s/clip).
  * UTMOSv2 ~3.5 s/clip on CPU vs ~0.95 s/clip on MPS → MPS when available. It crops frames at random,
    so we seed torch before every call; scores still differ slightly between devices (keep one device per study).
"""

from __future__ import annotations

import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from shared.io import SR, load_audio, save_audio

ASR_MODEL = "seanghay/Qwen3-ASR-0.6B-Khmer"
ASV_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
# Independent second ASR (opt-in metric `cer_alt`). Trained on OpenSLR (= SLR42!), FLEURS and km-speech-corpus
# (model card), so it is only used on iAny clips, which none of the Khmer ASRs saw.
ALT_ASR_MODEL = "seanghay/whisper-small-khmer-v2"
ALT_ASR_REVISION = "1072fe2cbb1d239f7fd5df6d59f96c3ea8122ac6"


@lru_cache(maxsize=None)
def _ecapa():
    from speechbrain.inference.speaker import EncoderClassifier
    return EncoderClassifier.from_hparams(source=ASV_MODEL, savedir=str(Path.home() / ".cache/speechbrain_ecapa"),
                                          run_opts={"device": "cpu"})


def ecapa_embed(paths: list[str]) -> np.ndarray:
    """L2-normalized 192-d ECAPA embeddings, one per file."""
    model, out = _ecapa(), []
    with torch.no_grad():
        for p in paths:
            e = model.encode_batch(torch.from_numpy(load_audio(p)).unsqueeze(0)).squeeze()
            out.append(torch.nn.functional.normalize(e, dim=0).numpy())
    return np.stack(out)


@lru_cache(maxsize=None)
def _asr():
    from qwen_asr import Qwen3ASRModel
    return Qwen3ASRModel.from_pretrained(ASR_MODEL, dtype=torch.float32, device_map="cpu",
                                         max_inference_batch_size=8, max_new_tokens=256)


def transcribe(paths: list[str], batch: int = 8) -> list[str]:
    model, out = _asr(), []
    for i in range(0, len(paths), batch):
        res = model.transcribe(audio=[(load_audio(p), SR) for p in paths[i:i + batch]])
        out += [r.text.strip() for r in res]
    return out


@lru_cache(maxsize=None)
def _alt_asr():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(ALT_ASR_MODEL, revision=ALT_ASR_REVISION)
    from transformers import GenerationConfig
    model = WhisperForConditionalGeneration.from_pretrained(ALT_ASR_MODEL, revision=ALT_ASR_REVISION).eval()
    # its 2023 generation config predates `language=`; the fix from transformers issue #25084
    model.generation_config = GenerationConfig.from_pretrained("openai/whisper-small")
    return proc, model


def transcribe_alt(paths: list[str], batch: int = 8) -> list[str]:
    proc, model, out = *_alt_asr(), []
    for i in range(0, len(paths), batch):
        wavs = [load_audio(p) for p in paths[i:i + batch]]
        feats = proc(wavs, sampling_rate=SR, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(feats.input_features, language="km", task="transcribe", max_new_tokens=200)
        out += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
    return out


@lru_cache(maxsize=None)
def _utmos(device: str):
    import utmosv2
    ckpt = Path.home() / ".cache/utmosv2/models/fusion_stage3/fold0_s42_best_model.pth"
    if not ckpt.exists():   # UTMOSv2 downloads with `wget`, which macOS lacks
        from huggingface_hub import hf_hub_download
        hf_hub_download("sarulab-speech/UTMOSv2", ckpt.name, local_dir=ckpt.parent)
    return utmosv2.create_model(pretrained=True, device=device)


def mos_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def utmos(paths: list[str], device: str | None = None) -> list[float]:
    """UTMOSv2 on loudness-normalized 16 kHz copies (so a quiet system isn't penalized for level)."""
    device = device or mos_device()
    model = _utmos(device)
    tmp = Path(tempfile.mkdtemp(prefix="utmos_"))
    try:
        names = []
        for i, p in enumerate(paths):
            n = f"{i:05d}.wav"
            save_audio(tmp / n, load_audio(p))
            names.append(n)
        torch.manual_seed(0)
        np.random.seed(0)   # UTMOSv2 crops frames with np.random (utmosv2/dataset/_utils.py)
        res = model.predict(input_dir=tmp, device=device, batch_size=16, verbose=False)
        by_name = {Path(r["file_path"]).name: r["predicted_mos"] for r in res}
        return [float(by_name[n]) for n in names]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ F0

def f0_track(path: str) -> np.ndarray:
    import pyworld
    x = load_audio(path).astype(np.float64)
    f0, t = pyworld.dio(x, SR, f0_floor=50.0, f0_ceil=600.0, frame_period=10.0)
    return pyworld.stonemask(x, f0, t, SR)


def mfcc(path: str) -> np.ndarray:
    import librosa
    return librosa.feature.mfcc(y=load_audio(path), sr=SR, n_mfcc=20, n_fft=400, hop_length=160)


def rho_f0(orig_path: str, anon_path: str) -> tuple[float, bool]:
    """Pearson correlation of F0 over frames voiced in both signals. Returns (rho, used_dtw).

    Same length (±5 %): frames are compared one-to-one (VPC 2022 style). Otherwise (duration-changing
    systems, e.g. Private kNN-VC) frames are aligned with DTW on MFCCs first.
    """
    a, b = f0_track(orig_path), f0_track(anon_path)
    used_dtw = abs(len(a) - len(b)) > 0.05 * max(len(a), len(b))
    if used_dtw:
        import librosa
        _, wp = librosa.sequence.dtw(X=mfcc(orig_path), Y=mfcc(anon_path), metric="euclidean")
        wp = wp[::-1]
        ia = np.clip(wp[:, 0], 0, len(a) - 1)
        ib = np.clip(wp[:, 1], 0, len(b) - 1)
        a, b = a[ia], b[ib]
    else:
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    v = (a > 0) & (b > 0)
    if v.sum() < 10 or np.std(a[v]) == 0 or np.std(b[v]) == 0:
        return float("nan"), used_dtw
    return float(np.corrcoef(a[v], b[v])[0, 1]), used_dtw
