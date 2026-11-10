"""b_km_knnvc_vocft (B6): B1's kNN-VC with a Khmer fine-tuned prematched HiFi-GAN (RQ3c).

Baseline = B1 `b_km_knnvc_kmpool` (17-voice Khmer DDD pool, random target per utterance seeded with sha256(utt_id),
WavLM-Large layer 6, k = 4, kNN-VC @ c616845). ONLY the vocoder changes: the released prematched HiFi-GAN
(trained on English LibriSpeech) is replaced by the one fine-tuned on Khmer prematched features of the same 17
pool voices (pack_bundle.py → prematch.py → finetune.py on a GPU; best_g.pt).

B1's code is not copied: systems/b_km_knnvc_kmpool/anonymize.py is loaded read-only by file path under its own
module name, so B6 gets a private kNN-VC instance; its `hifigan` is swapped for the fine-tuned generator and
B1's own anonymize() does the rest (same pool, k, target choice, output level). B1 in the same process is
not affected.

    anonymize(in_wav, out_wav, checkpoint="data/b_agent/vocft/best_g.pt", utt=None)
checkpoint: a {"generator": state_dict} file (upstream g_*.pt format). Path relative to the repo root or absolute.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
B1_FILE = REPO / "systems" / "b_km_knnvc_kmpool" / "anonymize.py"
DEFAULT_CKPT = "data/b_agent/vocft/best_g.pt"          # 66 MB (16.5 M params, with weight norm), from the Colab run

_b1 = None
_vocoder = {}


def b1():
    global _b1
    if _b1 is None:
        spec = importlib.util.spec_from_file_location("b_km_knnvc_kmpool_anonymize__b6", B1_FILE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _b1 = mod
    return _b1


def load_generator(checkpoint, generator_cls, h, device="cpu"):
    """Upstream hubconf.hifigan_wavlm loading, with our weights: build, load ['generator'], eval, remove weight norm."""
    g = generator_cls(h).to(device)
    g.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["generator"])
    g.eval()
    g.remove_weight_norm()
    return g


def swap_vocoder(knn, checkpoint) -> None:
    """Replace knn.hifigan (once per checkpoint) by the generator in `checkpoint`; same class and config."""
    key = (id(knn), str(checkpoint))
    if key not in _vocoder:
        _vocoder[key] = load_generator(checkpoint, type(knn.hifigan), knn.h, device=getattr(knn, "device", "cpu"))  # B1's device (CPU unless KSA_KNNVC_DEVICE)
    knn.hifigan = _vocoder[key]


def anonymize(in_wav: str, out_wav: str, checkpoint: str = DEFAULT_CKPT, utt: dict | None = None) -> dict:
    ck = Path(checkpoint)
    ck = ck if ck.is_absolute() else REPO / ck
    if not ck.exists():
        raise FileNotFoundError(f"{ck}: fine-tuned vocoder missing (Colab run, systems/b_km_knnvc_vocft/README.md)")
    m = b1()
    swap_vocoder(m.model(), ck)
    ret = m.anonymize(in_wav, out_wav, pool="km", selection="random", utt=utt)
    return {**ret, "vocoder": ck.name}
