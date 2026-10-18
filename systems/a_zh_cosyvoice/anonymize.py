"""a_zh_cosyvoice: CosyVoice 1.0 (CosyVoice-300M, Alibaba Tongyi; Du et al. 2024) voice-conversion mode, run as released.

STATUS: code ready, UNTESTED WITH WEIGHTS (written in a cloud session where HF and ModelScope are blocked). Run on the Mac.

Code: https://github.com/FunAudioLLM/CosyVoice (Apache-2.0; github.com/QwenAudio/CosyVoice serves the same repo), pinned to
the release tag v2.0 = 8555549e882236e6541748b1042d95693caa82ba (2025-07-07), cloned with its submodule
third_party/Matcha-TTS @ dd9105b34bf2be2230f4aa1e4769fb586a3c824e into data/a_agent/CosyVoice.
Weights: CosyVoice-300M (HF FunAudioLLM/CosyVoice-300M or ModelScope iic/CosyVoice-300M) in
data/a_agent/CosyVoice/pretrained_models/CosyVoice-300M (cosyvoice.yaml, llm.pt, flow.pt, hift.pt, campplus.onnx,
speech_tokenizer_v1.onnx).

Why v2.0 and not main: the README lists VC only for CosyVoice-300M ("25hz CosyVoice-300M voice conversion function") and
v2.0's README shows it as `cosyvoice.inference_vc(source_speech_16k, prompt_speech_16k, stream=False)`. On main, commit
622a3a1 (2025-12-08, "use wav file rather than tensor") made `_extract_speech_feat` load the prompt at a fixed 24 kHz,
while CosyVoice-300M works at 22.05 kHz (v2.0 resamples the prompt to the model's own rate). That looks like a
regression for the 300M model's VC/zero-shot path [inferred from the code, not run], so we pin the last release.

How VC works in this release (cosyvoice/cli/frontend.py frontend_vc + model.py tts): the source is turned into
supervised speech tokens (speech_tokenizer_v1, 25 Hz, trained for ASR-like content), the LLM is skipped (the source tokens
are used directly), and the flow-matching decoder generates a mel spectrogram from those tokens conditioned on the
PROMPT's speech tokens, mel features and CAM++ speaker embedding; the HiFT vocoder outputs 22.05 kHz audio.
Settings: release defaults (stream=False, speed 1.0, load_jit/load_trt/fp16 False; CPU unless CUDA).
Anonymization choices (CosyVoice is a VC/TTS tool and does not define them), shared with A2, Seed-VC v1 and A7 OpenVoice
(systems/a_common/targets.py): the prompt is a random LibriSpeech test-clean speaker per utterance (seeded with
hash(utt_id); the same target speaker as in those systems) and that speaker's first ~20 s of speech.
Randomness: torch seeded per utterance (the flow decoder samples noise).
Only I/O changes: source = shared.io-loaded 16 kHz mono tensor (what the release's load_wav(path, 16000) returns for a
16 kHz file), output resampled from 22.05 kHz to 16 kHz.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from a_common import targets  # noqa: E402
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

COSYVOICE_DIR = REPO / "data" / "a_agent" / "CosyVoice"        # git clone --recursive @ COSYVOICE_COMMIT
COSYVOICE_COMMIT = "8555549e882236e6541748b1042d95693caa82ba"  # tag v2.0
MATCHA_COMMIT = "dd9105b34bf2be2230f4aa1e4769fb586a3c824e"     # third_party/Matcha-TTS at v2.0
MODEL = "pretrained_models/CosyVoice-300M"                     # relative to COSYVOICE_DIR
LIBRI = targets.LIBRI
REF_DIR = REPO / "data" / "a_agent" / "cosyvoice_refs"
MAX_S = 30.0                                                    # speech tokenizer: "do not support ... longer than 30s"

_model = None


def configure(cosyvoice_dir=None, librispeech_dir=None, ref_dir=None):
    """Override locations (defaults under data/a_agent/, sizes in the README)."""
    global COSYVOICE_DIR, LIBRI, REF_DIR
    if cosyvoice_dir and _model is None:
        COSYVOICE_DIR = Path(cosyvoice_dir)
    if librispeech_dir:
        LIBRI = Path(librispeech_dir)
    if ref_dir:
        REF_DIR = Path(ref_dir)


def _wetext_cache_first():
    """Environment fix only. The frontend builds wetext text normalizers (used for TTS text input, never by inference_vc),
    and wetext calls ModelScope snapshot_download("pengzhendong/wetext") on every load. Since 2026-10 the anonymous
    revisions query returns HTTP 403 ("Authentication token does not exist") with modelscope 1.20, even when the FSTs are
    cached. Use the local cache first, fall back to the network when nothing is cached (first run)."""
    import wetext.wetext as wt
    if getattr(wt.snapshot_download, "_cache_first", False):
        return
    online = wt.snapshot_download

    def cache_first(model_id, **kw):
        try:
            return online(model_id, local_files_only=True, **kw)
        except Exception:
            return online(model_id, **kw)
    cache_first._cache_first = True
    wt.snapshot_download = cache_first


def model():
    """The released CosyVoice('pretrained_models/CosyVoice-300M') object, loaded once (lazy)."""
    global _model
    if _model is None:
        for p in (COSYVOICE_DIR, COSYVOICE_DIR / "third_party" / "Matcha-TTS"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        _wetext_cache_first()
        from cosyvoice.cli.cosyvoice import CosyVoice             # authors' code
        _model = CosyVoice(str(COSYVOICE_DIR / MODEL), load_jit=False, load_trt=False, fp16=False)
    return _model


def _load_prompt(path) -> "torch.Tensor":  # noqa: F821
    """The release's own loader, as in the README example (load_wav(path, 16000))."""
    from cosyvoice.utils.file_utils import load_wav
    return load_wav(str(path), 16000)


def _to_16k(audio, sr: int) -> np.ndarray:
    sys.path.insert(0, str(REPO))
    from shared.io import resample
    return resample(np.asarray(audio, dtype=np.float32).squeeze(), sr, 16000)


def anonymize(in_wav: str, out_wav: str, target: str = None, utt_id: str = None, item: dict = None,
              cosyvoice_dir: str = None, librispeech_dir: str = None, ref_dir: str = None, **_) -> dict:
    """Any sample rate / channels in (≤ 30 s), 16 kHz mono out.

    target=None draws a LibriSpeech test-clean speaker per utterance (seeded by utt_id, or by the audio content when no
    utt_id is given, e.g. in the live demo). Path params override the defaults: cosyvoice_dir (code + CosyVoice-300M
    weights, size [verify]), librispeech_dir (test-clean, 357 MB), ref_dir (cached 20 s prompts, ~25 MB for 40 speakers).
    """
    import torch
    configure(cosyvoice_dir, librispeech_dir, ref_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    if len(wav) > MAX_S * 16000:
        raise ValueError(f"CosyVoice's speech tokenizer accepts at most {MAX_S:.0f} s; got {len(wav) / 16000:.1f} s")
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    target = target or targets.pick_target(utt_id, wav, LIBRI)
    m = model()
    prompt = _load_prompt(targets.reference(target, REF_DIR, LIBRI))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    chunks = [o["tts_speech"] for o in m.inference_vc(torch.from_numpy(wav)[None], prompt, stream=False)]
    y = torch.cat(chunks, dim=1).squeeze(0).cpu().numpy()
    out = _to_16k(y, m.sample_rate)
    write_16k(out_wav, out, mode="limit")
    return {"target": target, "target_gender": targets.pool_speakers(LIBRI)[target],
            "out_dur_ratio": round(len(out) / len(wav), 3)}
