"""a_zh_streamvoiceanon: StreamVoiceAnon (Kuzmin, Liu, Lee, Chng; ICASSP 2026), run as released.

Paper: https://arxiv.org/abs/2601.13948. Code: https://github.com/Plachtaa/StreamVoiceAnon @ 2017051 (Apache-2.0),
weights: HF Plachta/StreamVoiceAnon @ 3684dff (MIT). Model: a causal content tokenizer (ConvNeXt mel encoder
distilled from an ASR model, 8192 codes) → a dual autoregressive codec LM that continues a REFERENCE voice prompt
→ Firefly-GAN codec decoder, 44.1 kHz. Anonymization = (1) the reference prompt is a mix of random other
people's speech, and (2) the speaker embeddings (CAM++ style vector, Spark-TTS timbre latents) are mixed with
Gaussian noise: emb' = alpha·emb + (1 − alpha)·noise.

Settings = the paper's main configuration (§3.3, Table 1): alpha = 0.9, decoder delay d = 2 frames, references
= 4 random utterances, each randomly cropped to 3 s. The paper's headline reference set "cross-ds-4rnd" draws
one utterance each from VCTK, VoxCeleb1, CREMA-D and ESD; we use its VCTK-only variant "vctk-4rnd" (VoxCeleb1 and
ESD need registration), from a fixed VCTK pool (build_refs.py). Offline (whole-utterance) inference with the
released `InferenceWrapper.infer`; sampling = the released defaults. A fresh pseudo-speaker per utterance: the
4 reference speakers, crop offsets and torch RNG (noise + sampling) are all seeded with hash(utt_id).

Inference needs CUDA (the release hard-codes cuda autocast and bf16 KV caches): run it on Colab/Kaggle with
systems/a_zh_streamvoiceanon/colab_streamvoiceanon.ipynb.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

SVA_DIR = REPO / "data" / "a_agent" / "StreamVoiceAnon"
REFS_CSV = REPO / "data" / "a_agent" / "streamvoiceanon_refs" / "refs.csv"
SVA_COMMIT = "201705182c045298225071481e7cd59d537e935e"
HF_REV = "3684dff8e8706b306e6d1f0217a1f79968bbb966"
CONFIG = "configs/config_firefly_arvcasr_8192_delay0_8.yaml"
CKPT = "pretrained_checkpoints/dual_ar_delay_0_8.pth"
ALPHA, DELAY, N_REFS, CROP_S = 0.9, 2, 4, 3.0
MODEL_SR = 44100

_wrapper = None
_refs: list[dict] = []


def wrapper(sva_dir=None, compile_ar=False):
    """Load the released InferenceWrapper once (config paths are relative to the repo root)."""
    global _wrapper, SVA_DIR
    if _wrapper is None:
        if sva_dir:
            SVA_DIR = Path(sva_dir)
        sys.path.insert(0, str(SVA_DIR))
        sys.path.insert(0, str(SVA_DIR / "evaluations"))
        cwd = os.getcwd()
        os.chdir(SVA_DIR)
        try:
            from infer_arvc import InferenceWrapper
            _wrapper = InferenceWrapper(CONFIG, CKPT, compile_ar=compile_ar)
        finally:
            os.chdir(cwd)
        assert _wrapper.sr == MODEL_SR, _wrapper.sr
    return _wrapper


def refs(refs_csv=None) -> list[dict]:
    if not _refs:
        with open(refs_csv or REFS_CSV, newline="") as f:
            for r in csv.DictReader(f):
                p = Path(r["path"])
                r["path"] = str(p if p.is_absolute() else REPO / p)
                _refs.append(r)
    return _refs


def _resample(w, sr_in, sr_out):
    g = gcd(sr_in, sr_out)
    return scipy.signal.resample_poly(w, sr_out // g, sr_in // g).astype(np.float32)


def pick_refs(seed: int, pool: list[dict]):
    """vctk-4rnd: 4 different random speakers, one random utterance each, random 3 s crop."""
    rng = np.random.default_rng(seed)
    speakers = sorted({r["speaker"] for r in pool})
    chosen = []
    for spk in rng.choice(speakers, size=N_REFS, replace=False):
        utts = [r for r in pool if r["speaker"] == spk]
        r = utts[int(rng.integers(len(utts)))]
        n = sf.info(r["path"]).frames
        crop = int(CROP_S * MODEL_SR)
        start = int(rng.integers(0, max(1, n - crop + 1)))
        chosen.append((r, start, crop))
    return chosen


def anonymize(in_wav: str, out_wav: str, utt_id: str | None = None, item: dict | None = None,
              alpha: float = ALPHA, delay: int = DELAY, sva_dir: str | None = None, refs_csv: str | None = None,
              **_) -> dict:
    """Any sample rate / channels in, 16 kHz mono out. Needs a CUDA GPU."""
    import torch
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    w = wrapper(sva_dir)
    chosen = pick_refs(seed, refs(refs_csv))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.wav"
        sf.write(src, wav, 16000, subtype="FLOAT")              # the wrapper resamples to 44.1 kHz (librosa)
        ref_paths = []
        for i, (r, start, crop) in enumerate(chosen):
            seg, _ = sf.read(r["path"], start=start, frames=crop, dtype="float32")
            ref_paths.append(str(Path(tmp) / f"ref{i}.wav"))
            sf.write(ref_paths[-1], seg, MODEL_SR, subtype="FLOAT")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        y = w.infer(str(src), ref_paths, output_path=str(Path(tmp) / "out.wav"), delay=delay, alpha=alpha,
                    save_result=False)
    y = _resample(np.asarray(y, dtype=np.float32).squeeze(), MODEL_SR, 16000)
    write_16k(out_wav, y, mode="limit")
    return {"refs": [f"{r['speaker']}/{Path(r['path']).stem}@{s / MODEL_SR:.2f}s" for r, s, _ in chosen],
            "ref_genders": "".join(r["gender"][:1].upper() for r, _, _ in chosen)}
