"""B3 step 1: Khmer training data for the phone + duration predictors of Private kNN-VC.

1. Download a few DDD shards (Digital-Divide-Data/khmer-speech-dataset, CC-BY-SA-4.0; target-pool
   speakers only, never evaluation speakers) and keep 2-20 s clips with their transcripts.
2. Forced-align every clip with kfa (github.com/seanghay/kfa @ da7dbfb: wav2vec2-CTC over Khmer phoneme
   symbols from a Phonetisaurus G2P, 20 ms frames). kfa itself only returns WORD timings; we take its
   CTC trellis path, which assigns every 20 ms frame to one phoneme token → frame-level Khmer phone labels.
   Label set (32): 0 = SIL (kfa word separator "|" incl. leading/trailing silence), 1 = "." (kfa syllable
   separator), 2..31 = the 30 kfa phoneme symbols. Index 0 doubles as padding, as in the authors' code.
3. WavLM-Large layer-24 features (exactly what Private kNN-VC's phone predictor reads), float16.

Output: data/b_agent/pknn_train/{meta.csv, labels/<id>.npy (int8), feats24/<id>.npy (float16)}
Run:    .venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/prepare_data.py [--shards 6]
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from scipy.special import log_softmax
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.io import load_audio  # noqa: E402

DATASET = "Digital-Divide-Data/khmer-speech-dataset"
OUT = REPO / "data" / "b_agent" / "pknn_train"
PKNN = REPO / "data" / "b_agent" / "private_knnvc"
SR = 16000
MIN_HOURS = 5.0

KFA_SYMBOLS = list("acefghijklmnoprstuwz") + ["ŋ", "ɑ", "ɓ", "ɔ", "ɗ", "ə",
                                                "ɛ", "ɨ", "ɲ", "ʔ"]
LEXICON = ["SIL", "."] + KFA_SYMBOLS          # 32 classes
assert len(LEXICON) == 32


# ------------------------------------------------------------------ kfa frame labels

def kfa_frame_labels(y: np.ndarray, text: str, session) -> np.ndarray | None:
    """Frame-level (20 ms) phone labels from kfa's CTC forced alignment. None if alignment impossible."""
    from kfa.text_normalize import tokenize_phonemize
    from kfa.utils import backtrack, get_trellis, intersperse, vocabs
    emission = log_softmax(session.run(None, {"input": [y]})[0][0], axis=-1)
    seq = [c for line in text.split("\n") if line.strip() for c in tokenize_phonemize(line.strip())]
    words = [item[2] for item in seq if len(item) == 3]     # phoneme ids per word (non-Khmer tokens dropped)
    if not words:
        return None
    tokens = [t for w in intersperse(words, [vocabs["|"]]) for t in w]
    if len(tokens) >= emission.shape[0]:
        return None
    trellis = get_trellis(emission, tokens, blank_id=vocabs["[PAD]"])
    path = backtrack(trellis, emission, tokens, blank_id=vocabs["[PAD]"])
    inv = {v: k for k, v in vocabs.items()}
    lab = np.zeros(emission.shape[0], dtype=np.int8)
    for p in path:
        sym = inv[tokens[p.token_index]]
        lab[p.time_index] = 0 if sym == "|" else LEXICON.index(sym)
    return lab


# ------------------------------------------------------------------ WavLM layer 24

def load_wavlm(device):
    sys.path.insert(0, str(PKNN))
    from wavlm.wavlm_model import WavLM, WavLMConfig
    ck = torch.load(PKNN / "checkpoints" / "WavLM-Large.pt", map_location="cpu", weights_only=False)
    m = WavLM(WavLMConfig(ck["cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval().to(device)


@torch.inference_mode()
def wavlm_layers(model, y: np.ndarray, device, layers=(24,)):
    """Same call as demo_model.Converter.run: extract_features(ret_layer_results, output_layer=24)."""
    _, all_f = model.extract_features(torch.from_numpy(y)[None].to(device), ret_layer_results=True,
                                      output_layer=max(layers))[0]
    return [all_f[l][0].transpose(0, 1)[0].float().cpu().numpy() for l in layers]


# ------------------------------------------------------------------ main

def pick_shards(n: int) -> list[str]:
    """Shards with the most distinct pool speakers (diversity), excluding none: deterministic."""
    idx = pd.read_csv(REPO / "data" / "raw" / "ddd" / "shard_index.csv")
    pool = set(pd.read_json(REPO / "data" / "b_agent" / "ddd_pool" / "pool.json", typ="series")["speakers"])
    idx = idx[idx.speaker_id.isin(pool)]
    g = idx.groupby("shard").agg(nspk=("speaker_id", "nunique"), sec=("seconds", "sum")).reset_index()
    chosen, covered = [], set()
    secs = lambda: idx[idx.shard.isin(chosen)].seconds.sum()  # noqa: E731
    # greedy: most new speakers, then most seconds. n is a minimum: continue until every pool speaker
    # is covered (the held-out test speakers must be present) and there are >= MIN_HOURS of speech.
    while len(chosen) < n or covered != pool or secs() < MIN_HOURS * 3600:
        g["new"] = g.shard.map(lambda s: len(set(idx[idx.shard == s].speaker_id) - covered))
        best = g[~g.shard.isin(chosen)].sort_values(["new", "nspk", "sec"], ascending=False).iloc[0]
        chosen.append(best.shard)
        covered |= set(idx[idx.shard == best.shard].speaker_id)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    for d in ("labels", "feats24"):
        (OUT / d).mkdir(parents=True, exist_ok=True)

    from kfa.forced_alignment import create_session
    session = create_session()
    wavlm = load_wavlm(args.device)
    rows = []
    shards = pick_shards(args.shards)
    print("shards:", shards, flush=True)
    for shard in shards:
        f = hf_hub_download(DATASET, f"data/{shard}", repo_type="dataset", local_dir=REPO / "data" / "b_agent" / "ddd_shards")
        for r in tqdm(pq.read_table(f).to_pylist(), desc=shard):
            if not (2.0 <= r["duration"] <= 20.0):
                continue
            cid = f"{r['speaker_id']}_{r['sentence_id']}"
            if (OUT / "feats24" / f"{cid}.npy").exists():
                rows.append(dict(id=cid, speaker=r["speaker_id"], text=r["transcript"], shard=shard,
                                 n_frames=len(np.load(OUT / "labels" / f"{cid}.npy"))))
                continue
            y = load_audio(io.BytesIO(r["audio"]["bytes"]), normalize=True)   # no trim: keep the silences
            lab = kfa_frame_labels(y, r["transcript"], session)
            if lab is None:
                continue
            (f24,) = wavlm_layers(wavlm, y, args.device)
            n = min(len(lab), len(f24))
            if abs(len(lab) - len(f24)) > 2:
                continue
            np.save(OUT / "labels" / f"{cid}.npy", lab[:n])
            np.save(OUT / "feats24" / f"{cid}.npy", f24[:n].astype(np.float16))
            rows.append(dict(id=cid, speaker=r["speaker_id"], text=r["transcript"], shard=shard, n_frames=n))
        Path(f).unlink()
        pd.DataFrame(rows).to_csv(OUT / "meta.csv", index=False)
    m = pd.DataFrame(rows)
    print(m.groupby("speaker").n_frames.agg(["size", "sum"]).assign(minutes=lambda d: d["sum"] / 50 / 60).round(1))
    print(f"total {len(m)} clips, {m.n_frames.sum() / 50 / 3600:.2f} h")
    (OUT / "lexicon.txt").write_text("\n".join(LEXICON) + "\n")


if __name__ == "__main__":
    main()
