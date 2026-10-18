"""a_en_knnvc: kNN-VC (Baas et al., Interspeech 2023) with an ENGLISH target pool, run as released.

Model: official code + weights via torch.hub from https://github.com/bshall/knn-vc, pinned to commit
c616845c4e309e24d5927f15adbdf277a3d65358 (cloned to data/a_agent/knn-vc, see README). Defaults from
the README: WavLM-Large layer 6, prematched HiFi-GAN, topk=4, matching-set VAD trigger level 7,
output loudness -16 dB (all kNN-VC defaults, unchanged).

Anonymization choices (kNN-VC itself is a voice-conversion tool and does not define them):
  * target pool: the 40 speakers of LibriSpeech test-clean (20 F / 20 M, CC-BY-4.0), each speaker's
    full test-clean speech as matching set (~8 min per speaker; README: quality saturates beyond 5 min);
  * target selection: one target speaker drawn uniformly at random PER UTTERANCE (any gender), with an
    RNG seeded by hash(utt_id). Mirrors VPC 2024's utterance-level random pseudo-speakers on evaluation
    data (B2 `anon_level_utt`, B5 `anon_level_random_per_utt`) and our A1 setup. Same-gender selection
    is a Track B experiment (B1).
"""

import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

KNNVC_DIR = REPO / "data" / "a_agent" / "knn-vc"          # git clone @ c616845 (gitignored)
KNNVC_COMMIT = "c616845c4e309e24d5927f15adbdf277a3d65358"
LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"           # test-clean from openslr.org/12
POOL_CACHE = REPO / "data" / "a_agent" / "knnvc_pool_testclean"
TOPK = 4

_model = None
_pool_ram = OrderedDict()  # small LRU of matching sets (each ~100 MB)


def pool_speakers():
    """{speaker_id: gender} for LibriSpeech test-clean, from SPEAKERS.TXT."""
    spk = {}
    for line in (LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            spk[parts[0]] = parts[1]
    return dict(sorted(spk.items()))


def model():
    global _model
    if _model is None:
        _model = torch.hub.load(str(KNNVC_DIR), "knn_vc", source="local", prematched=True,
                                pretrained=True, device="cpu")
    return _model


def matching_set(spk):
    """WavLM layer-6 features of all test-clean utterances of `spk` (cached on disk)."""
    if spk in _pool_ram:
        _pool_ram.move_to_end(spk)
        return _pool_ram[spk]
    path = POOL_CACHE / f"{spk}.pt"
    if path.exists():
        feats = torch.load(path)
    else:
        files = sorted((LIBRI / "test-clean" / spk).glob("*/*.flac"))
        wavs = [torch.from_numpy(sf.read(f, dtype="float32")[0])[None] for f in files]
        feats = model().get_matching_set(wavs)  # default vad_trigger_level=7, as released
        POOL_CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(feats, path)
    _pool_ram[spk] = feats
    if len(_pool_ram) > 4:
        _pool_ram.popitem(last=False)
    return feats


def pick_target(utt_id=None, wav=None):
    spks = list(pool_speakers())
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    return spks[int(np.random.default_rng(seed).integers(len(spks)))]


def build_pool():
    """Precompute all 40 matching sets (~10 min on an M3 Pro CPU)."""
    for i, spk in enumerate(pool_speakers(), 1):
        if not (POOL_CACHE / f"{spk}.pt").exists():
            n = matching_set(spk).shape[0]
            print(f"  pool {i}/40 speaker {spk}: {n} frames ({n / 50 / 60:.1f} min)", flush=True)


def configure(librispeech_dir=None, pool_dir=None, knnvc_dir=None):
    """Override data/model locations (defaults under data/a_agent/, see README for sizes)."""
    global LIBRI, POOL_CACHE, KNNVC_DIR
    if librispeech_dir:
        LIBRI = Path(librispeech_dir)
    if pool_dir and Path(pool_dir) != POOL_CACHE:
        POOL_CACHE = Path(pool_dir)
        _pool_ram.clear()
    if knnvc_dir:
        KNNVC_DIR = Path(knnvc_dir)


def anonymize(in_wav: str, out_wav: str, target: str = None, utt_id: str = None,
              item: dict = None, librispeech_dir: str = None, pool_dir: str = None, **_) -> dict:
    """Anonymize one file (any sample rate / channels in; 16 kHz mono out).

    target=None draws a LibriSpeech test-clean speaker per utterance (seeded by utt_id, or by the audio
    content when no utt_id is given, e.g. in the live demo). librispeech_dir / pool_dir override the
    default locations of LibriSpeech (357 MB) and the cached matching sets (3.4 GB for all 40 speakers).
    """
    configure(librispeech_dir, pool_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    target = target or pick_target(utt_id, wav)
    knn = model()
    query = knn.get_features(torch.from_numpy(wav))
    out = knn.match(query, matching_set(target), topk=TOPK)  # loudness-normalized to -16 dB inside
    write_16k(out_wav, out.numpy(), mode="limit")
    return {"target": target, "target_gender": pool_speakers()[target]}
