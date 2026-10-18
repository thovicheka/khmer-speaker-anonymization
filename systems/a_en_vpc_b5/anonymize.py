"""a_en_vpc_b5: VoicePrivacy 2024 baseline B5 (ASR bottleneck + vector quantization + HiFi-GAN), run as released.

STATUS: code ready, UNTESTED WITH WEIGHTS (written in a cloud session where GitHub release downloads are blocked). Run on
the Mac.

System: Champion et al., "Anonymizing speech: evaluating and designing speaker anonymization techniques" (thesis) /
arXiv 2308.04455, as packaged in VPC 2024 `configs/anon_asrbn.yaml` + `anonymization/modules/asrbn/anonymise_dir.py`
(https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024, GPL-3.0). VPC 2026 Track 1 reuses it unchanged
(`configs/track1/anon_asrbn.yaml`; the module differs only in `exit_if_new_version=False`).
  model_tag_version "hifigan_bn_tdnnf_wav2vec2_vq_48_v1" = B5 ("hifigan_bn_tdnnf_600h_vq_48_v1" = B6), loaded by
  torch.hub.load("deep-privacy/SA-toolkit", "anonymization", tag_version=...) → hubconf._load →
  satools.infer_helper.load_model("https://github.com/deep-privacy/SA-toolkit/releases/download/<tag>/final.pt").
  Pipeline: F0 (YAAPT, unchanged) + ASR bottleneck features (wav2vec2-large + TDNN-F trained for English ASR, VQ with
  48 codes) + ONE-HOT target speaker → HiFi-GAN, 16 kHz.
  Target choice for evaluation data: `anon_level_random_per_utt`, i.e. `random.choice(model.spk)` per utterance over the
  model's own training speakers (one-hot classes).
Here: the same calls (model.get_f0 → model.set_f0 → model.convert(audio, target=[spk])), one utterance per batch.
Deviations, I/O only: (1) SA-toolkit is loaded from a pinned clone (data/a_agent/SA-toolkit @ SA_COMMIT) through the same
`load_model(url)` call hubconf makes, instead of torch.hub's moving master; (2) the per-utterance target is drawn with a
Random seeded by hash(utt_id) instead of Python's unseeded global `random` (same uniform choice, but reproducible);
(3) batch size 1 instead of 8 (no zero-padding inside a batch); (4) device CPU unless CUDA (the config says "cuda", the
module's default is "cpu"); (5) input = shared.io-loaded 16 kHz mono; output trimmed to the input length (as the module
does) and written as 16 kHz PCM16.
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

SA_DIR = REPO / "data" / "a_agent" / "SA-toolkit"          # git clone https://github.com/deep-privacy/SA-toolkit
SA_COMMIT = "22c298edfa3ef92accf347053cd00826702a2c0d"     # master on 2026-10-03 (2025-09-18); VPC 2026 results 2026-08-31
TAG_B5 = "hifigan_bn_tdnnf_wav2vec2_vq_48_v1"              # VPC 2024 / 2026 configs: "This is B5"
TAG_B6 = "hifigan_bn_tdnnf_600h_vq_48_v1"                  # "This is B6" (not run here)
RELEASE_URL = "https://github.com/deep-privacy/SA-toolkit/releases/download/{tag}/final.pt"

_models: dict = {}


class _Wav:
    """The VPC module's `Wav` wrapper (anonymise_dir.py: "for f0 extraction")."""

    def __init__(self, w):
        self.wav = w


def configure(sa_dir=None):
    global SA_DIR
    if sa_dir and not _models:
        SA_DIR = Path(sa_dir)


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def model(tag: str = TAG_B5, weights: str | None = None):
    """The released anonymization model, loaded once per tag (lazy). weights: local final.pt instead of the release URL."""
    key = (tag, str(weights or ""))
    if key not in _models:
        os.environ.setdefault("SA_JIT_TWEAK", "true")                  # set by hubconf._init
        p = str(SA_DIR / "satools")
        if p not in sys.path:
            sys.path.insert(0, p)
        from satools.infer_helper import load_model                    # authors' code (= hubconf._load)
        m = load_model(str(weights) if weights else RELEASE_URL.format(tag=tag), option_args={})
        m.to(device())
        m.eval()
        _models[key] = m
    return _models[key]


def pick_target(seed: int, speakers) -> str:
    """anon_level_random_per_utt: one of the model's training speakers, uniformly, seeded per utterance."""
    return random.Random(seed).choice(list(speakers))


def anonymize(in_wav: str, out_wav: str, target: str = None, utt_id: str = None, item: dict = None,
              tag: str = TAG_B5, weights: str = None, sa_dir: str = None, **_) -> dict:
    """Any sample rate / channels in, 16 kHz mono out.

    target=None draws one of the model's one-hot training speakers per utterance (seeded by utt_id, or by the audio
    content when no utt_id is given, e.g. in the live demo). tag selects the release (B5 default, B6 = TAG_B6);
    weights = a local final.pt (default: the GitHub release, cached by torch.hub); sa_dir = the SA-toolkit clone.
    """
    import torch
    configure(sa_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    m = model(tag, weights)
    target = str(target) if target else pick_target(seed, m.spk)
    audio = torch.from_numpy(wav)[None]                                # (1, N), like the module's collate_fn
    torch.manual_seed(seed)
    with torch.no_grad():
        f0 = m.get_f0(_Wav(audio))                                     # computed on CPU, as in the module's Dataset
        m.set_f0(f0.reshape(1, -1).to(device()))
        y = m.convert(audio.to(device()), target=[target])
    y = y.detach().cpu().reshape(-1)[: len(wav)].numpy()                # module: wav[:, :original_len]
    write_16k(out_wav, y, mode="limit")
    return {"target": target, "n_targets": len(m.spk)}
