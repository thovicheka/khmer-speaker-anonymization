"""A3 step 1: official SSL-SAS pseudo-speakers from the released LibriTTS-500 pool.

Reproduces selec_anon/compute_anon_spk_vector/01_run.sh of SSL-SAS @ 07e51d3 with its settings
(xvec_dim=192, rand_level=spk, cross_gender=false, distance=cosine, proximity=farthest, rand_seed="2020"):
  1. speaker_xvector.py:          pool / source speaker vector = mean of its utterance x-vectors
  2. compute_spk_pool_cosine.py:  affinity = -cosine_distance(source, pool speaker)
  3. gen_pseudo_xvecs.py:         keep same-gender pool speakers, sort by affinity ascending (farthest first),
                                  WORLD=200 farthest, random.sample(range(200), 100), pseudo = their mean.
                                  random.seed("2020") once, then speakers in spk2gender order (sorted ids).
Pool x-vectors: the authors' published file (GitHub release `provided_xvector`,
libritts_train_other_500_xvector.tar.gz, 205,044 utterances), pool spk2utt / spk2gender from the repo's
data/libritts_train_other_500/. Source x-vectors: NII's released ECAPA (pretrained_models_anon_xv/ECAPA-TDNN)
with the release's extraction config (Fbank 80, sentence mean norm, no std norm) = AGENT-B's `NiiEcapa`.

Out: data/a_agent/sslsas_pool/pseudo_libritts500.json {"meta", "speakers": {spk: {"xv", "gender", "chosen"}}}
     data/a_agent/sslsas_pool/pool_spk_xvectors.npz  (speaker-level pool vectors, for live use)
Run: .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py
     Other source speakers (e.g. the A11 LibriSpeech sanity set), same rule, separate output file:
     .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py --set data/a_agent/sanity_libri/utts.csv \
         --out data/a_agent/sslsas_pool/pseudo_libritts500_sanity_libri.json
     E1 attacker set (AGENT-E, semi-informed attacker; LEAD 22:30: attacker_train_v2 for all systems):
     .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py --set shared/sets/attacker_train_v2.csv \
         --out data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.io import load_audio  # noqa: E402

SSLSAS = REPO / "data" / "a_agent" / "SSL-SAS"            # own clone @ 07e51d3 (pool metadata)
POOL_DIR = REPO / "data" / "a_agent" / "sslsas_pool"
POOL_SCP = POOL_DIR / "selec_anon/output_ori_spk_vector/libritts_train_other_500/xvector.scp"
POOL_META = SSLSAS / "data" / "libritts_train_other_500"
OUT = POOL_DIR / "pseudo_libritts500.json"
POOL_NPZ = POOL_DIR / "pool_spk_xvectors.npz"
WORLD, REGION, SEED = 200, 100, "2020"
POOL_URL = ("https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/"
            "libritts_train_other_500_xvector.tar.gz")


def nii_ecapa():
    sys.path.insert(0, str(REPO / "systems" / "b_km_sslsas"))   # AGENT-B's code, read-only
    from build_pseudo import NiiEcapa
    return NiiEcapa()


def _kv(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p:
            out[p[0]] = p[1:]
    return out


def pool_speaker_vectors() -> tuple[dict, dict]:
    """speaker_xvector.py on the released pool: {spk: mean x-vector}, {spk: 'F'|'M'}."""
    if POOL_NPZ.exists():
        z = np.load(POOL_NPZ, allow_pickle=False)
        vecs = {k: z[k] for k in z.files}
    else:
        import kaldiio
        utt = {}
        cwd = Path.cwd()
        import os
        os.chdir(POOL_DIR)                                 # scp paths are relative to the archive root
        try:
            for k, v in kaldiio.load_scp_sequential(str(POOL_SCP)):
                utt[k] = np.asarray(v, dtype=np.float64).squeeze()
        finally:
            os.chdir(cwd)
        vecs = {}
        for spk, utts in _kv(POOL_META / "spk2utt").items():
            buf = [utt[u] for u in utts if u in utt]
            if not buf:
                continue
            ave = np.zeros_like(buf[0])
            for i, x in enumerate(buf):                    # same online mean as speaker_xvector.py
                ave = ave + (x - ave) / (i + 1)
            vecs[spk] = ave
        np.savez(POOL_NPZ, **vecs)
    gender = {k: v[0].upper() for k, v in _kv(POOL_META / "spk2gender").items()}
    return vecs, gender


def cosine_affinity(src: np.ndarray, pool: dict) -> dict:
    """-scipy.spatial.distance.cosine, as compute_spk_pool_cosine.py."""
    s = src / np.linalg.norm(src)
    return {p: -(1.0 - float(s @ (v / np.linalg.norm(v)))) for p, v in pool.items()}


def pseudo_vector(src_vec, gender: str, pool: dict, pool_gender: dict, rng: random.Random) -> tuple:
    """gen_pseudo_xvecs.get_top_K + select_random_xvec for one speaker."""
    aff = cosine_affinity(src_vec, {p: v for p, v in pool.items() if pool_gender.get(p) == gender})
    top = sorted(aff.items(), key=lambda kv: kv[1])[:WORLD]
    mask = rng.sample(range(WORLD), REGION)
    chosen = [spk for i, (spk, _) in enumerate(top) if i in mask]
    return np.mean([pool[c] for c in chosen], axis=0), chosen


def source_utts(set_csvs=None) -> pd.DataFrame:
    if set_csvs:                                            # explicit source sets (e.g. A11 sanity set)
        return pd.concat([pd.read_csv(REPO / c) for c in set_csvs])[["utt_id", "speaker", "gender", "path"]] \
            .drop_duplicates("utt_id")
    # Default = the 64 demo/eval speakers only, exactly the source set of the 2026-10-03 table that A3 was evaluated
    # with. Never add speakers here: one RNG walks the speakers in sorted order, so any extra speaker changes the
    # eval speakers' pseudo-voices. Other speaker sets (attacker set, A11) get their own file via --set/--out, like the
    # release, which runs gen_pseudo_xvecs.py once per data set.
    sets = REPO / "shared" / "sets"
    dfs = [pd.read_csv(sets / "demo_v1.csv"), pd.read_csv(sets / "eval_v1" / "utts.csv")]
    return pd.concat(dfs)[["utt_id", "speaker", "gender", "path"]].drop_duplicates("utt_id")


def main(set_csvs=None, out=OUT):
    if not POOL_SCP.exists():
        sys.exit(f"pool x-vectors missing: curl -L {POOL_URL} | tar xz -C {POOL_DIR}")
    pool, pool_gender = pool_speaker_vectors()
    print(f"pool: {len(pool)} speakers ({sum(g == 'F' for p, g in pool_gender.items() if p in pool)} F)")

    src = source_utts(set_csvs)
    cache_p = POOL_DIR / "source_xvectors_nii.npz"
    cache = dict(np.load(cache_p)) if cache_p.exists() else {}
    todo = [r for r in src.itertuples() if r.utt_id not in cache]
    if todo:
        ecapa = nii_ecapa()
        for i, r in enumerate(todo, 1):
            cache[r.utt_id] = ecapa(load_audio(REPO / r.path))
            if i % 200 == 0:
                print(f"  x-vectors {i}/{len(todo)}", flush=True)
        np.savez(cache_p, **cache)

    spk_gender = dict(zip(src.speaker.astype(str), src.gender))
    rng = random.Random()
    rng.seed(SEED)                                          # random.seed(rand_seed) with the string "2020"
    res = {}
    for spk in sorted(spk_gender):                          # spk2gender order
        utts = src.utt_id[src.speaker.astype(str) == spk]
        buf = [np.asarray(cache[u], dtype=np.float64) for u in utts]
        ave = np.zeros_like(buf[0])
        for i, x in enumerate(buf):
            ave = ave + (x - ave) / (i + 1)
        g = {"female": "F", "male": "M"}[spk_gender[spk]]
        xv, chosen = pseudo_vector(ave, g, pool, pool_gender, rng)
        res[spk] = {"xv": xv.tolist(), "gender": spk_gender[spk], "chosen": chosen}
    meta = {"pool": "LibriTTS train-other-500 (released x-vectors)", "pool_url": POOL_URL,
            "n_pool": len(pool), "world": WORLD, "region": REGION, "seed": SEED,
            "rule": "gen_pseudo_xvecs.py @ 07e51d3: same gender, farthest by cosine, speaker level"}
    if set_csvs:
        meta["source_sets"] = list(set_csvs)
    out = Path(out)
    out.write_text(json.dumps({"meta": meta, "speakers": res}))
    print(f"{len(res)} source speakers → {out.resolve().relative_to(REPO)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", dest="sets", help="source set CSV (default: demo_v1 + eval_v1, the 64 speakers A3 was evaluated with)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    main(a.sets, a.out)
