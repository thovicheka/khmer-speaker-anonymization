"""b_km_knnvc_kmpool: kNN-VC with a KHMER target pool (RQ3a). Baseline = A2 `a_en_knnvc` (English pool).

Everything except the target pool is identical to A2 (systems/a_en_knnvc): official kNN-VC
(github.com/bshall/knn-vc @ c616845c), WavLM-Large layer 6, prematched HiFi-GAN, topk=4, matching-set VAD
trigger 7, ~8 min of speech per target speaker, one target per UTTERANCE seeded with sha256(utt_id),
output written at kNN-VC's own level (only limited to 0.95 peak), CPU.
Device: CPU unless the environment variable KSA_KNNVC_DEVICE says otherwise (e.g. "cuda" on Colab, added
2026-11-10 for the attacker-set runs). Every headline eval output so far was made on CPU; GPU outputs differ in
the last float digits, so keep one device per comparison (shared/eval/models.py says the same for the harness).

The Khmer change: target speakers are Khmer speakers from Digital-Divide-Data/khmer-speech-dataset
(roles.csv: target_pool_km, never evaluation speakers), so the "new voice" speaks with Khmer phones
and the nearest-neighbour search finds Khmer frames for every Khmer input frame.

Variants (selected with params; each is its own system id, see README):
  pool="km" | "en"                   Khmer DDD pool | A2's English LibriSpeech test-clean pool (control)
  selection="random" | "same_gender" any pool speaker | a pool speaker of the input speaker's gender
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
KNNVC_DIR = REPO / "data" / "b_agent" / "knn-vc"            # git clone @ c616845c (gitignored)
KNNVC_COMMIT = "c616845c4e309e24d5927f15adbdf277a3d65358"
KM_POOL_DIR = REPO / "data" / "b_agent" / "ddd_pool"         # built by build_pool.py
KM_CACHE = REPO / "data" / "b_agent" / "knnvc_pool_ddd"
EN_LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"          # AGENT-A's data, read-only (control only)
EN_CACHE = REPO / "data" / "a_agent" / "knnvc_pool_testclean"  # AGENT-A's matching sets, read-only
TOPK = 4
SR = 16000
DEVICE = os.environ.get("KSA_KNNVC_DEVICE", "cpu")

_model = None
_ram = OrderedDict()


def model():
    global _model
    if _model is None:
        _model = torch.hub.load(str(KNNVC_DIR), "knn_vc", source="local", prematched=True,
                                pretrained=True, device=DEVICE)
    return _model


def pool_speakers(pool: str) -> dict[str, str]:
    """{speaker: 'male'|'female'}."""
    if pool == "km":
        return json.loads((KM_POOL_DIR / "pool.json").read_text())["speakers"]
    spk = {}
    for line in (EN_LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if not line.startswith(";") and len(parts) >= 3 and parts[2] == "test-clean":
            spk[parts[0]] = {"F": "female", "M": "male"}[parts[1]]
    return dict(sorted(spk.items()))


def matching_set(pool: str, spk: str):
    key = (pool, spk)
    if key in _ram:
        _ram.move_to_end(key)
        return _ram[key]
    if pool == "en":
        feats = torch.load(EN_CACHE / f"{spk}.pt")     # built by AGENT-A with the same model + defaults
    else:
        path = KM_CACHE / f"{spk}.pt"
        if path.exists():
            feats = torch.load(path)
        else:
            # = knn.get_matching_set(wavs) (default vad_trigger_level=7), clip by clip, except that a clip
            # the VAD trims to nothing (happened for some f-adt1-0002 clips) is used untrimmed. The pool
            # clips are already silence-trimmed by shared.io, so this keeps speech that VAD(7) misses.
            files = sorted((KM_POOL_DIR / spk).glob("*.wav"))
            parts, fallback = [], 0
            for f in files:
                x = torch.from_numpy(sf.read(f, dtype="float32")[0])[None]
                try:
                    parts.append(model().get_features(x, vad_trigger_level=7))
                except RuntimeError:
                    parts.append(model().get_features(x, vad_trigger_level=0))
                    fallback += 1
            feats = torch.concat(parts, dim=0).cpu()
            if fallback:
                print(f"  matching set {spk}: VAD(7) emptied {fallback}/{len(files)} clips → used untrimmed")
            KM_CACHE.mkdir(parents=True, exist_ok=True)
            torch.save(feats, path)
    _ram[key] = feats
    if len(_ram) > 4:
        _ram.popitem(last=False)
    return feats


def stable_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def pick_target(pool: str, selection: str, seed_text: str, gender: str | None) -> str:
    spks = pool_speakers(pool)
    cands = sorted(spks)
    if selection == "same_gender" and gender in ("male", "female"):
        cands = [s for s in cands if spks[s] == gender]
    return cands[int(np.random.default_rng(stable_seed(seed_text)).integers(len(cands)))]


def anonymize(in_wav: str, out_wav: str, pool: str = "km", selection: str = "random",
              target: str | None = None, utt: dict | None = None) -> dict:
    wav, sr = sf.read(in_wav, dtype="float32")
    assert sr == SR and wav.ndim == 1, "expects 16 kHz mono (shared.io format)"
    seed_text = (utt or {}).get("utt_id") or hashlib.sha256(wav.tobytes()).hexdigest()
    target = target or pick_target(pool, selection, seed_text, (utt or {}).get("gender"))
    knn = model()
    out = knn.match(knn.get_features(torch.from_numpy(wav)), matching_set(pool, target), topk=TOPK).numpy()
    m = np.abs(out).max()
    if m > 0.95:                                         # same as A2's write_16k(mode="limit")
        out = out * (0.95 / m)
    sf.write(out_wav, out.astype(np.float32), SR, subtype="PCM_16")
    return {"target": target, "target_gender": pool_speakers(pool)[target]}
