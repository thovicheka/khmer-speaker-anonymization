"""B4 step 1: pseudo-speaker vectors for SSL-SAS (selection-based anonymizer, Miao et al. / VPC 2020 B1 idea).

Re-implements selec_anon/compute_anon_spk_vector/gen_pseudo_xvecs.py (SSL-SAS @ 07e51d3) with its
settings rand_level=spk, cross_gender=false, distance=cosine, proximity=farthest:
  for each SOURCE speaker: affinity = cosine(source speaker vector, every same-gender pool speaker vector),
  take the WORLD farthest, pick REGION of them at random, pseudo-vector = their mean.
Released values: WORLD=200, REGION=100 out of the LibriTTS-500 pool (~1,160 speakers, ~580 per gender).
Our pools are much smaller, so both are scaled with the SAME rule for every pool:
  WORLD = ceil(n_same_gender / 2), REGION = ceil(WORLD / 2)
  → English pool (A2's 40 LibriSpeech test-clean speakers, 20 per gender): 10 → 5
  → Khmer pool (17 DDD speakers, 7 F / 10 M): F 4 → 2, M 5 → 3
Exception, pool "libritts500": the RELEASED pool, i.e. NII's own utterance x-vectors of LibriTTS train-other-500
(GitHub release asset `provided_xvector`, 205,044 utts, referenced by selec_anon/compute_ori_spk_vector/
00_extract_emb_fbank.sh) averaged per speaker (speaker_xvector.py), with the RELEASED WORLD=200, REGION=100.
Speaker gender from LibriSpeech SPEAKERS.TXT (LibriTTS keeps the LibriSpeech speaker IDs).
Seed: the release seeds `random` once (2020) and walks the source speakers in file order; we seed per speaker
(sha256 of pool:speaker) so that adding speakers never changes existing pseudo-voices.
Speaker vectors = mean of NII's ECAPA x-vectors (pretrained_models_anon_xv/ECAPA-TDNN, NOT the harness ECAPA)
over the speaker's utterances. Source speakers = every speaker in demo_v1, eval_v1 and attacker_train_v1
(if present), so every utterance of a speaker gets the same pseudo-voice (speaker-level, as released).

Out: data/b_agent/sslsas/pseudo_<pool>.json  {speaker: {"xv": [192], "gender", "chosen": [pool spk]}}
     (--labels eval_v2: pseudo_<pool>_eval_v2.json, from demo_v2 + eval_v2 labels; SLR42 relabelled female, LEAD
     2026-10-07 22:30. Per-speaker seeding means every speaker whose label is unchanged keeps the same pseudo-voice.)
Run: .venvs/b_km_sslsas/bin/python systems/b_km_sslsas/build_pseudo.py [--pools km en libritts500] [--labels eval_v2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.io import load_audio  # noqa: E402

SSLSAS = REPO / "data" / "b_agent" / "SSL-SAS"
OUT = REPO / "data" / "b_agent" / "sslsas"
KM_POOL = REPO / "data" / "b_agent" / "ddd_pool"
EN_LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"     # AGENT-A's copy, read-only
MAX_POOL_UTTS = 30
LIBRITTS_XV = SSLSAS / "selec_anon/output_ori_spk_vector/libritts_train_other_500"
RELEASED_WORLD, RELEASED_REGION = 200, 100


class NiiEcapa:
    def __init__(self):
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization
        self.fbank = Fbank(n_mels=80)
        self.norm = InputNormalization(norm_type="sentence", std_norm=False)
        self.model = ECAPA_TDNN(80, channels=[512, 512, 512, 512, 1536], kernel_sizes=[5, 3, 3, 3, 1],
                                dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
        sd = torch.load(SSLSAS / "pretrained_models_anon_xv/ECAPA-TDNN/embedding_model.ckpt", map_location="cpu")
        self.model.load_state_dict(sd)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(wav)[None]
        f = self.norm(self.fbank(x), torch.ones(1))
        return self.model(f, torch.ones(1)).squeeze().numpy()


def libri_genders(subset: str) -> dict[str, str]:
    genders = {}
    for line in (EN_LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        p = [x.strip() for x in line.split("|")]
        if not line.startswith(";") and len(p) >= 3 and p[2] == subset:
            genders[p[0]] = {"F": "female", "M": "male"}[p[1]]
    return genders


def read_kaldi_vec(f, offset: int) -> np.ndarray:
    """One entry of a binary Kaldi ark: '\\0B' + 'FM ' or 'FV ' + int32 sizes + float32 data."""
    f.seek(offset)
    head = f.read(5)
    assert head[:2] == b"\0B" and head[2:5] in (b"FM ", b"FV "), head
    if head[2:5] == b"FM ":
        _, rows, _, cols = np.frombuffer(f.read(10), dtype="<u1,<i4,<u1,<i4")[0]
    else:
        _, cols = np.frombuffer(f.read(5), dtype="<u1,<i4")[0]
        rows = 1
    return np.frombuffer(f.read(4 * rows * cols), dtype="<f4").reshape(-1).astype(np.float64)


def libritts500_vectors() -> dict[str, tuple[np.ndarray, str]]:
    cache_p = OUT / "pool_libritts500_spk.npz"
    if not cache_p.exists():
        sums, counts = {}, {}
        with open(LIBRITTS_XV / "xvector.ark", "rb") as f:
            for line in (LIBRITTS_XV / "xvector.scp").read_text().splitlines():
                utt, loc = line.split()
                spk = utt.split("_")[0]
                v = read_kaldi_vec(f, int(loc.rsplit(":", 1)[1]))
                sums[spk] = sums.get(spk, 0) + v
                counts[spk] = counts.get(spk, 0) + 1
        np.savez(cache_p, **{s: sums[s] / counts[s] for s in sums})
    genders = libri_genders("train-other-500")
    vecs = dict(np.load(cache_p))
    missing = sorted(set(vecs) - set(genders))
    if missing:
        print(f"libritts500: {len(missing)} speakers without gender dropped: {missing[:5]}")
    return {s: (v, genders[s]) for s, v in sorted(vecs.items()) if s in genders}


def pool_vectors(ecapa, pool: str) -> dict[str, tuple[np.ndarray, str]]:
    out = {}
    if pool == "libritts500":
        return libritts500_vectors()
    cache_p = OUT / f"pool_{pool}_spk.npz"           # also read by anonymize.py for unseen (live) speakers
    if cache_p.exists():
        meta = json.loads((OUT / f"pseudo_{pool}.json").read_text())["meta"]["pool_genders"]
        return {s: (v, meta[s]) for s, v in sorted(np.load(cache_p).items())}
    if pool == "km":
        spk = json.loads((KM_POOL / "pool.json").read_text())["speakers"]
        for s, g in sorted(spk.items()):
            files = sorted((KM_POOL / s).glob("*.wav"))[:MAX_POOL_UTTS]
            out[s] = (np.mean([ecapa(load_audio(f)) for f in files], axis=0), g)
    else:
        for s, g in sorted(libri_genders("test-clean").items()):
            files = sorted((EN_LIBRI / "test-clean" / s).glob("*/*.flac"))[:MAX_POOL_UTTS]
            out[s] = (np.mean([ecapa(load_audio(f)) for f in files], axis=0), g)
    np.savez(cache_p, **{s: v for s, (v, _) in out.items()})
    return out


def pseudo_vector(v: np.ndarray, gender: str | None, pv: dict, pool: str, seed_key: str) -> dict:
    """The selection rule for ONE source speaker vector `v` (shared by main() and anonymize.py's live path)."""
    same = {p: x for p, (x, g) in pv.items() if g == gender} or {p: x for p, (x, _) in pv.items()}
    if pool == "libritts500":
        world, region = RELEASED_WORLD, RELEASED_REGION
    else:
        world = math.ceil(len(same) / 2)
        region = math.ceil(world / 2)
    farthest = sorted(same, key=lambda p: cos(v, same[p]))[:world]     # lowest cosine = farthest
    rng = random.Random(int(hashlib.sha256(f"{pool}:{seed_key}".encode()).hexdigest()[:8], 16))
    chosen = sorted(rng.sample(farthest, region))
    return {"xv": np.mean([same[p] for p in chosen], axis=0).tolist(), "gender": gender,
            "chosen": chosen, "world": world, "region": region}


def source_speakers(labels: str = "eval_v1") -> pd.DataFrame:
    sets = REPO / "shared" / "sets"
    v = labels.split("_")[-1]                                   # eval_v1 → v1: demo_v1 + eval_v1
    dfs = [pd.read_csv(sets / f"demo_{v}.csv"), pd.read_csv(sets / labels / "utts.csv")]
    if (sets / "attacker_train_v1.csv").exists():
        dfs.append(pd.read_csv(sets / "attacker_train_v1.csv"))
    return pd.concat(dfs)[["utt_id", "speaker", "gender", "path"]].drop_duplicates("utt_id")


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["km", "en", "libritts500"],
                    choices=["km", "en", "libritts500"])
    ap.add_argument("--labels", default="eval_v1", choices=["eval_v1", "eval_v2"],
                    help="gender labels of the eval/demo speakers (eval_v2 → pseudo_<pool>_eval_v2.json)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ecapa = NiiEcapa()
    src = source_speakers(args.labels)
    genders = src.groupby("speaker").gender.nunique()
    if (genders > 1).any():
        raise SystemExit(f"speakers with two genders across the sets: {list(genders[genders > 1].index)[:5]}")
    cache_p = OUT / "source_xvectors.npz"
    cache = dict(np.load(cache_p)) if cache_p.exists() else {}
    for r in src.itertuples():
        if r.utt_id not in cache:
            cache[r.utt_id] = ecapa(load_audio(REPO / r.path))
    np.savez(cache_p, **cache)
    spk_vec = {s: np.mean([cache[u] for u in g.utt_id], axis=0) for s, g in src.groupby("speaker")}
    spk_gender = dict(zip(src.speaker, src.gender))

    for pool in args.pools:
        pv = pool_vectors(ecapa, pool)
        res = {}
        for s, v in spk_vec.items():
            res[s] = pseudo_vector(v, spk_gender[s], pv, pool, s)
        rule = ("released WORLD=200, REGION=100" if pool == "libritts500"
                else "WORLD=ceil(n_same_gender/2), REGION=ceil(WORLD/2)")
        meta = {"pool": pool, "n_pool": len(pv), "pool_genders": {p: g for p, (_, g) in pv.items()},
                "rule": rule + "; farthest by cosine; speaker-level"}
        meta["labels"] = args.labels
        name = f"pseudo_{pool}.json" if args.labels == "eval_v1" else f"pseudo_{pool}_{args.labels}.json"
        (OUT / name).write_text(json.dumps({"meta": meta, "speakers": res}))
        print(pool, len(pv), "pool speakers →", len(res), "source speakers;",
              {g: (r["world"], r["region"]) for g, r in {v["gender"]: v for v in res.values()}.items()})


if __name__ == "__main__":
    main()
