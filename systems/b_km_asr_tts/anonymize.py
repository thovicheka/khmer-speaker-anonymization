"""b_km_asr_tts: ASR → TTS cascade, the maximum-privacy baseline (research/03 §3, VPC 2024 B3 idea).

Khmer speech → text with Qwen3-ASR-0.6B-Khmer (https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer,
Apache-2.0, trained on DDD only) → speech with MMS-TTS-khm (https://huggingface.co/facebook/mms-tts-khm,
VITS, CC-BY-NC-4.0, ONE voice). Only the words survive: voice, pitch contour, rhythm and emotion of the
speaker are all discarded and every output has the same synthetic voice.

Why it is "Khmer-adapted": both components are Khmer models; nothing English is in the loop.
Caveats (stated in the README and system card):
  * Qwen3-ASR is ALSO the evaluation ASR, so the harness CER is partly circular (the system's own ASR
    errors are re-read by the same model). Report `cer_alt` (independent Whisper-Khmer, iAny clips only).
  * VITS is stochastic: the noise is seeded per utterance (sha256(utt_id)) for reproducibility.
  * MMS-TTS is CC-BY-NC-4.0: research use only; fine for the demo site, not for a product.
"""

from __future__ import annotations

import hashlib

import numpy as np
import soundfile as sf
import torch

ASR_ID = "seanghay/Qwen3-ASR-0.6B-Khmer"
TTS_ID = "facebook/mms-tts-khm"
SR = 16000
_asr = _tts = _tok = None


def models():
    global _asr, _tts, _tok
    if _asr is None:
        from qwen_asr import Qwen3ASRModel
        from transformers import AutoTokenizer, VitsModel
        # CPU/fp32: on MPS/fp16 Qwen3-ASR returned "!" for batched clips (shared/eval/models.py)
        _asr = Qwen3ASRModel.from_pretrained(ASR_ID, dtype=torch.float32, device_map="cpu",
                                             max_inference_batch_size=1, max_new_tokens=256)
        _tts = VitsModel.from_pretrained(TTS_ID).eval()
        _tok = AutoTokenizer.from_pretrained(TTS_ID)
    return _asr, _tts, _tok


def synthesize(text: str, seed: int) -> np.ndarray:
    _, tts, tok = models()
    ids = tok(text, return_tensors="pt")
    if ids["input_ids"].shape[1] <= 1:          # nothing pronounceable → 0.3 s of silence
        return np.zeros(int(0.3 * SR), dtype=np.float32)
    torch.manual_seed(seed)
    with torch.no_grad():
        wav = tts(**ids).waveform[0].numpy()
    assert tts.config.sampling_rate == SR
    return wav


def anonymize(in_wav: str, out_wav: str, utt: dict | None = None) -> dict:
    asr, _, _ = models()
    wav, sr = sf.read(in_wav, dtype="float32")
    text = asr.transcribe(audio=(wav, sr))[0].text.strip()
    seed_text = (utt or {}).get("utt_id") or hashlib.sha256(wav.tobytes()).hexdigest()
    out = synthesize(text, int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16))
    m = np.abs(out).max()
    if m > 0:
        out = 0.9 * out / m
    sf.write(out_wav, out.astype(np.float32), SR, subtype="PCM_16")
    return {"asr_text": text}
