"""B4: SSL-SAS (NII, Miao et al. 2022, https://arxiv.org/abs/2202.13097) with a KHMER pseudo-speaker pool.

Pipeline (released "HuBERT-soft" model, github.com/nii-yamagishilab/SSL-SAS @ 07e51d3, weights
https://zenodo.org/records/6529898, code CC-BY-NC-4.0, weights CC-BY-4.0):
  content   HuBERT-base (LibriSpeech) → 200 "soft unit" logits per 20 ms
  pitch     YAAPT F0 (10 ms), the ORIGINAL contour (SSL-SAS keeps F0)
  speaker   a pseudo x-vector (systems/b_km_sslsas/build_pseudo.py: average of farthest same-gender pool voices)
  vocoder   HiFi-GAN conditioned on [soft units ⊕ F0 ⊕ pseudo x-vector] (393 dims)

This is a fairseq-free INFERENCE PORT (the release pins torch 1.8 + CUDA + fairseq + Python 3.8, which do not
install on Apple Silicon): HuBERT is loaded into torchaudio's identical HuBERT-base with torchaudio's own
fairseq key converter; everything after it reproduces `latentGenerator.gen_vpc` and `latentDataset` line by
line, including their quirks (input peak-normalized to 0.95 and cut to a multiple of 320 samples;
F.normalize on dim=1; layer_norm over the whole tensor; output peak-normalized).

Variants (params):
  pool    "km" (17 Khmer DDD speakers) | "en" (A2's 40 LibriSpeech test-clean speakers)
          | "libritts500" (the released 1,160-voice LibriTTS-500 pool, released WORLD/REGION 200/100)
Speakers in the sets get their precomputed speaker-level pseudo-voice. An unseen speaker (website live demo:
no speaker id) gets one from THIS clip's NII x-vector with the same rule (gender from `utt` if given,
else the whole pool), seeded by the audio, so the same recording always gets the same voice.
  vocoder "libritts" (English LibriTTS-100 HiFi-GAN, the demo default) | "multilan" (Multilingual LibriSpeech)
  labels  "eval_v1" (default; the tables of the 2026-10-03/07 runs) | "eval_v2" (SLR42 relabelled female, LEAD
          2026-10-07 22:30): which speaker-gender labels the pseudo-voice table was built with
          (build_pseudo.py --labels). Speakers whose label did not change get the SAME pseudo-voice in both tables.
          If a manifest row's gender disagrees with the table's, anonymize() refuses (wrong table for this set).
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
SSLSAS = REPO / "data" / "b_agent" / "SSL-SAS"
PRE = SSLSAS / "pretrained_models_anon_xv"
PSEUDO = REPO / "data" / "b_agent" / "sslsas"
SSLSAS_COMMIT = "07e51d369f2b8e592fb9b02949d59592cf08222a"
VOCODERS = {"libritts": "libri_tts_clean_100_fbank_xv_ssl_freeze/g_00100000",
            "multilan": "multilan_fbank_xv_ssl_freeze/g_00160000"}
SR = 16000

_models: dict = {}
_pseudo: dict = {}
_live: dict = {}


def _import_released():
    """Import the released Generator / YAAPT code without fairseq (only used to load HuBERT there)."""
    for name in ("fairseq",):
        sys.modules.setdefault(name, types.ModuleType(name))
    for p in (SSLSAS, SSLSAS / "adapted_from_facebookresearch"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import dataset_test
    import models_test
    from utils import AttrDict
    return models_test, dataset_test, AttrDict


class SoftHubert(torch.nn.Module):
    """= models_test.SoftPredictor with torchaudio's HuBERT-base instead of fairseq's."""

    def __init__(self, gen_state: dict):
        super().__init__()
        import torchaudio
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict
        self.ssl = torchaudio.models.hubert_base()
        sd = {k[len("latent_encoder.ssl_model."):]: v for k, v in gen_state.items()
              if k.startswith("latent_encoder.ssl_model.")}
        missing, unexpected = self.ssl.load_state_dict(_convert_state_dict(sd), strict=False)
        assert not missing, f"HuBERT keys missing after conversion: {missing[:5]}"
        self.W = torch.nn.Parameter(gen_state["latent_encoder.W"].clone())

    def forward(self, wav):                      # wav: (B, T)
        x, _ = self.ssl(wav)                     # final transformer layer = fairseq features_only['x']
        x = F.normalize(x)                       # NB: dim=1 (time), as in the released code
        return F.linear(x, F.normalize(self.W))  # (B, frames, 200)


def model(vocoder: str):
    if vocoder in _models:
        return _models[vocoder]
    models_test, dataset_test, AttrDict = _import_released()
    ck = PRE / "HiFi-GAN" / VOCODERS[vocoder]
    h = AttrDict(json.loads((ck.parent / "config.json").read_text()))
    state = torch.load(ck, map_location="cpu", weights_only=False)["generator"]
    gen = models_test.Generator(h)                      # the HiFi-GAN part of latentGenerator
    gsd = {k: v for k, v in state.items() if not k.startswith(("latent_encoder.", "xv_model.", "fbank.", "mean_var_norm."))}
    missing, unexpected = gen.load_state_dict(gsd, strict=False)
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    gen.eval()
    gen.remove_weight_norm()
    soft = SoftHubert(state).eval()
    _models[vocoder] = (gen, soft, models_test.latentGenerator._upsample, dataset_test.get_yaapt_f0)
    return _models[vocoder]


def pseudo_file(pool: str, labels: str = "eval_v1") -> Path:
    if labels not in ("eval_v1", "eval_v2"):
        raise ValueError(f"labels must be eval_v1 or eval_v2, got {labels!r}")
    return PSEUDO / (f"pseudo_{pool}.json" if labels == "eval_v1" else f"pseudo_{pool}_{labels}.json")


def pseudo(pool: str, labels: str = "eval_v1") -> dict:
    if (pool, labels) not in _pseudo:
        _pseudo[(pool, labels)] = json.loads(pseudo_file(pool, labels).read_text())["speakers"]
    return _pseudo[(pool, labels)]


@torch.no_grad()
def convert(wav: np.ndarray, xv: np.ndarray, vocoder: str) -> np.ndarray:
    gen, soft, upsample, yaapt = model(vocoder)
    # latentDataset.__getitem__: audio / 32768 → librosa.util.normalize(audio) * 0.95 → crop to k*320
    audio = 0.95 * wav / (np.abs(wav).max() + 1e-9)
    audio = torch.FloatTensor(audio[: (len(audio) // 320) * 320])[None]          # (1, T)
    try:
        f0 = yaapt(audio.numpy(), rate=SR, interp=False)                       # (1, 1, n)
    except Exception:  # same fallback as the released dataset code
        f0 = np.zeros((1, 1, audio.shape[-1] // 160))
    f0 = torch.FloatTensor(f0)
    # latentGenerator.gen_vpc (hubert_soft branch)
    x = soft(audio)                                                            # (1, frames, 200)
    xvt = torch.FloatTensor(xv)[None, None]                                    # (1, 1, 192) as read_raw_mat+unsqueeze
    x = F.layer_norm(x, x.shape)
    xvt = F.layer_norm(xvt, xvt.shape)
    x = x.transpose(2, 1)
    xvt = xvt.transpose(2, 1)
    x = F.pad(x, (0, 1), "replicate")
    if x.shape[-1] < f0.shape[-1]:
        x = upsample(x, f0.shape[-1])
    else:
        f0 = upsample(f0, x.shape[-1])
    x = torch.cat([x, f0], dim=1)
    xvt = upsample(xvt, x.shape[-1])
    x = torch.cat([x, xvt], dim=1)
    y = gen(x).squeeze().numpy()
    return y / (np.abs(y).max() + 1e-9)                                       # librosa.util.normalize


def live_pseudo(wav: np.ndarray, pool: str, gender: str | None) -> dict:
    """Pseudo-voice for a speaker outside the sets (build_pseudo.pseudo_vector on this clip's x-vector)."""
    import hashlib
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_pseudo as bp
    if "ecapa" not in _live:
        _live["ecapa"] = bp.NiiEcapa()
    if pool not in _live:
        _live[pool] = bp.pool_vectors(None, pool)        # cached speaker vectors, written by build_pseudo.py
    v = _live["ecapa"](wav)
    key = "live:" + hashlib.sha256(wav.tobytes()).hexdigest()[:16]
    return bp.pseudo_vector(v, gender if gender in ("female", "male") else None, _live[pool], pool, key)


def anonymize(in_wav: str, out_wav: str, pool: str = "km", vocoder: str = "libritts",
              labels: str = "eval_v1", utt: dict | None = None) -> dict:
    wav, sr = sf.read(in_wav, dtype="float32")
    if wav.ndim > 1 or sr != SR:
        sys.path.insert(0, str(REPO))
        from shared.io import load_audio
        wav = load_audio(in_wav)
    info = utt or {}
    spk = info.get("speaker")
    p = pseudo(pool, labels)
    if spk in p and info.get("gender") in ("female", "male") and info["gender"] != p[spk]["gender"]:
        raise ValueError(f"{spk}: the manifest says {info['gender']}, the {labels} pseudo table says "
                         f"{p[spk]['gender']}: use the table built with this set's labels (labels=...)")
    ps = p[spk] if spk in p else live_pseudo(wav, pool, info.get("gender"))
    y = convert(wav, np.asarray(ps["xv"], dtype=np.float32), vocoder)
    sf.write(out_wav, (0.95 * y).astype(np.float32), SR, subtype="PCM_16")
    return {"pseudo_from": ps["chosen"], "pseudo_live": spk not in p}
