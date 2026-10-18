"""a_zh_salt: SALT (Lv et al., ASRU 2023), kNN-VC speaker mixing, run as released.

Code: https://github.com/BakerBunker/SALT pinned to commit 4616f3af3dc55e4175ceaf821639e76399593c8e (cloned
to data/a_agent/SALT). Setup = the README quick start / web demo:
  * `torch.hub.load(..., 'salt', pretrained=True, base=True)`: WavLM-Base + the authors' prematched HiFi-GAN
    for WavLM-Base (release 1.0.0);
  * pool = the authors' prebuilt LibriSpeech speaker packs (`librispeech-pack.zip`, release 1.0.0);
  * pseudo-speaker = `get_random_speaker()` defaults: 4 random pool speakers, weights = softmax(randn),
    preservation_factor 0 (no source voice kept), then `interpolate(..., topk=4)` without chunking.
A fresh pseudo-speaker is drawn per utterance (Python `random` + torch seeded with hash(utt_id)).
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

SALT_DIR = REPO / "data" / "a_agent" / "SALT"
SALT_COMMIT = "4616f3af3dc55e4175ceaf821639e76399593c8e"
N_SPEAKERS = 4
TOPK = 4

_anon = None


def anonymizer():
    global _anon
    if _anon is None:
        _anon = torch.hub.load(str(SALT_DIR), "salt", source="local", pretrained=True, base=True,
                               device="cpu")
        for pack in sorted((SALT_DIR / "assets").glob("*.pack")):
            _anon.add_speaker(name=pack.stem, preprocessed_file=pack)
    return _anon


def anonymize(in_wav: str, out_wav: str, utt_id: str = None, item: dict = None, salt_dir: str = None,
              **_) -> dict:
    """Mix 4 random LibriSpeech pool speakers (random weights) into a pseudo-speaker for this utterance.

    salt_dir overrides the SALT repo location; its assets/ holds the 20 speaker packs (1.7 GB).
    """
    global SALT_DIR
    if salt_dir and _anon is None:
        SALT_DIR = Path(salt_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    anon = anonymizer()
    random.seed(seed)
    torch.manual_seed(seed)
    mix = anon.get_random_speaker(speakers=N_SPEAKERS, preservation_factor=0)
    with torch.inference_mode():
        out = anon.interpolate(torch.from_numpy(wav), mix, topk=TOPK)  # -16 dB loudness inside
    out = np.asarray(out.cpu()).squeeze()
    write_16k(out_wav, out, mode="limit")
    return {"mix": {r.speaker: round(float(r.weight), 3) for r in mix.itertuples()}}
