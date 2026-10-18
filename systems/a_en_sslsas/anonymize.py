"""a_en_sslsas: NII SSL-SAS (Miao et al., Odyssey 2022), run as released with its English pseudo-speaker pool.

Model: the released "HuBERT-soft" system (github.com/nii-yamagishilab/SSL-SAS @ 07e51d3, weights
https://zenodo.org/records/6529898, HiFi-GAN `libri_tts_clean_100_fbank_xv_ssl_freeze`):
  content  HuBERT-base soft units (200 per 20 ms)   pitch  original YAAPT F0
  speaker  pseudo x-vector                          vocoder HiFi-GAN on [units ⊕ F0 ⊕ x-vector]
Inference uses AGENT-B's fairseq-free port (`systems/b_km_sslsas/anonymize.py:convert`, imported read-only),
because the release pins torch 1.8 + CUDA + fairseq + Python 3.8. The port reproduces gen_vpc/latentDataset
line by line (see systems/b_km_sslsas/README.md).
Pseudo-speaker: the OFFICIAL selection-based anonymizer on the OFFICIAL pool (`build_pool.py`): LibriTTS
train-other-500 x-vectors published by the authors, same gender, 200 farthest → 100 random averaged,
speaker level, seed "2020". This is the only difference from B4's `b_en_sslsas`, which uses a scaled rule on
A2's 40 LibriSpeech voices.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from a_common.runner import REPO, audio_seed, load_16k_mono, write_16k  # noqa: E402

PSEUDO = REPO / "data" / "a_agent" / "sslsas_pool" / "pseudo_libritts500.json"
VOCODER = "libritts"
_pseudo: dict = {}
_live: dict = {}


def _port():
    p = str(REPO / "systems" / "b_km_sslsas")
    if p not in sys.path:
        sys.path.insert(0, p)
    import importlib.util
    spec = importlib.util.spec_from_file_location("b_km_sslsas_port", REPO / "systems/b_km_sslsas/anonymize.py")
    if "b_km_sslsas_port" not in sys.modules:   # load by file path: several `anonymize` modules may coexist
        mod = importlib.util.module_from_spec(spec)
        sys.modules["b_km_sslsas_port"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["b_km_sslsas_port"]


def pseudo_table(path=None) -> dict:
    """{speaker: {"xv", "gender", "chosen"}} from a pseudo-voice JSON, cached per file (default: PSEUDO)."""
    key = str(Path(path or PSEUDO).resolve())
    if key not in _pseudo:
        _pseudo[key] = json.loads(Path(key).read_text())["speakers"]
    return _pseudo[key]


def live_pseudo(wav: np.ndarray, gender: str | None) -> dict:
    """Same selection for a voice outside the sets: x-vector of this clip, RNG seeded from the audio.

    Without a gender, the pool gender whose mean vector is closer (cosine) to the clip is used.
    """
    sys.path.insert(0, str(HERE))
    import build_pool as bp
    if "pool" not in _live:
        _live["pool"], _live["pg"] = bp.pool_speaker_vectors()
        _live["ecapa"] = bp.nii_ecapa()
    pool, pg = _live["pool"], _live["pg"]
    v = np.asarray(_live["ecapa"](wav), dtype=np.float64)
    g = {"female": "F", "male": "M"}.get(gender or "")
    if g is None:
        cent = {x: np.mean([pool[p] for p in pool if pg.get(p) == x], axis=0) for x in "FM"}
        g = max("FM", key=lambda x: float(v @ cent[x] / (np.linalg.norm(v) * np.linalg.norm(cent[x]))))
    xv, chosen = bp.pseudo_vector(v, g, pool, pg, random.Random(audio_seed(wav)))
    return {"xv": xv, "chosen": chosen, "gender": g}


def anonymize(in_wav: str, out_wav: str, utt: dict | None = None, item: dict | None = None,
              pseudo_path: str | None = None, args=None, **_) -> dict:
    """Any sample rate / channels in, 16 kHz mono out. Speakers in the sets use their precomputed pseudo-voice
    (speaker level, as released); unknown voices (live demo) get one from this clip."""
    info = utt or item or {}
    wav = load_16k_mono(in_wav)
    table = pseudo_table(pseudo_path or getattr(args, "pseudo_path", None))   # run.py --pseudo-path (A11)
    spk = str(info.get("speaker", ""))
    ps = table[spk] if spk in table else live_pseudo(wav, info.get("gender"))
    y = _port().convert(wav, np.asarray(ps["xv"], dtype=np.float32), VOCODER)
    write_16k(out_wav, y, peak=0.95, mode="peak")             # gen_vpc: librosa.util.normalize, then ×0.95
    return {"pseudo_live": spk not in table, "pseudo_n": len(ps["chosen"])}
