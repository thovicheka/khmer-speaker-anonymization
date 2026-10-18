"""a_en_private_knnvc: Private kNN-VC (Franzreb et al., Interspeech 2025), run as released.

Code: the authors' self-contained `demo_model.Converter` from
https://github.com/carlosfranzreb/private_knnvc (commit 39e7570834534ab7ee3e30a15047ee6ba67a9e9e, cloned to
data/a_agent/private_knnvc), with the release v1.0.0 assets `checkpoints.zip` (WavLM-Large, phone
predictor, duration predictor, HiFi-GAN) and `target_feats.zip` (phone-segmented WavLM features of 4
LibriTTS speakers: 0 = 7585 F, 1 = 6967 F, 2 = 6077 M, 3 = 517 M).

Settings = the authors' VPC 2024 reproduction config `vpc2024/spane_cfg.yaml`:
  duration_prediction_weight 0.7, n_phone_clusters 16, random target per utterance
  (consistent_targets: false) of the SAME gender as the source (gender_conversion: same), seed 0.
Note: `private_knnvc/config.yaml` in the same repo says n_phone_clusters 8; we follow the newer,
explicit reproduction config (see README).

The phone and duration predictors were trained on ENGLISH (LibriSpeech phone labels), so on Khmer
the "phones" whose durations are anonymized are English phone guesses. That is the point of the Track A
baseline: Track B (B3) replaces them with Khmer phones.
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

PKNNVC_DIR = REPO / "data" / "a_agent" / "private_knnvc"
PKNNVC_COMMIT = "39e7570834534ab7ee3e30a15047ee6ba67a9e9e"
DUR_W = 0.7
N_CLUSTERS = 16
SEED = 0
TARGETS = {0: ("7585", "female"), 1: ("6967", "female"), 2: ("6077", "male"), 3: ("517", "male")}

_conv = None


@contextmanager
def _in_repo():
    """demo_model.py uses paths relative to the repo root (./checkpoints, ./target_feats)."""
    old = os.getcwd()
    os.chdir(PKNNVC_DIR)
    try:
        yield
    finally:
        os.chdir(old)


def converter():
    global _conv
    if _conv is None:
        sys.path.insert(0, str(PKNNVC_DIR))
        from demo_model import Converter  # noqa: E402 (authors' code)
        np.random.seed(SEED)  # KMeans(random_state=None) draws from NumPy's global RNG
        torch.manual_seed(SEED)
        with _in_repo():
            _conv = Converter("cpu", DUR_W, N_CLUSTERS)
    return _conv


def pick_target(utt_id=None, gender=None, wav=None):
    """Same-gender random target per utterance (spane_cfg.yaml); any of the 4 if gender is unknown."""
    pool = [i for i, (_, g) in TARGETS.items() if g == gender] or list(TARGETS)
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    return pool[int(np.random.default_rng(seed).integers(len(pool)))]


def anonymize(in_wav: str, out_wav: str, target: int = None, utt_id: str = None,
              item: dict = None, gender: str = None, pknnvc_dir: str = None, **_) -> dict:
    """Anonymize one file (any sample rate / channels in; 16 kHz mono out).

    target=None draws a same-gender LibriTTS target per utterance (gender from `item` or `gender`;
    any of the 4 targets if unknown, e.g. in the live demo). pknnvc_dir overrides the location of the
    authors' repo + release assets (default data/a_agent/private_knnvc, ~2.3 GB incl. WavLM-Large).
    Note: model loading changes the working directory briefly (the authors' code uses relative paths),
    so do not load it from several threads at once.
    """
    global PKNNVC_DIR
    if pknnvc_dir and _conv is None:
        PKNNVC_DIR = Path(pknnvc_dir)
    item = dict(item or {})
    if gender and not item.get("gender"):
        item["gender"] = gender
    utt_id = utt_id or item.get("utt_id")
    wav = load_16k_mono(in_wav)
    target = pick_target(utt_id, item.get("gender"), wav) if target is None else int(target)
    with torch.inference_mode():
        out = converter().run(torch.from_numpy(wav)[None], target)
    write_16k(out_wav, out.cpu().numpy(), mode="peak")
    return {"target": TARGETS[target][0], "target_gender": TARGETS[target][1],
            "out_dur_ratio": round(len(out) / len(wav), 3)}
