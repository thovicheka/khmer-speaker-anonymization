"""B6 step 2 (Colab GPU): prematched WavLM-Large layer-6 features for the Khmer vocoder data.

Same computation as kNN-VC's prematch_dataset.py (github.com/bshall/knn-vc @ c616845, the script that made the
training data of the released prematched HiFi-GAN), on our layout instead of LibriSpeech folders:
  * waveform padded with n_pad = 320 − (len % 320) zeros at the end ("This does [work] i.t.o the hifigan
    training", prematch_dataset.py:84-88)
  * WavLM-Large layer 6 (matching = synthesis layer = 6). We read it with extract_features(output_layer=6), the
    fast path matcher.get_features uses at inference; it returns the 6th transformer layer's output, i.e. the
    same tensor as layer_results[6] that prematch_dataset.py selects with a one-hot weighting (WavLM.py:595-606)
  * every frame → mean of its k = 4 nearest frames (cosine, upstream fast_cosine_dist) in the matching pool =
    all OTHER utterances of the same speaker (upstream: the other files in the same LibriSpeech folder)
  * saved as float16 (seq_len, 1024) .pt, one per clip
Run: python systems/b_km_knnvc_vocft/prematch.py --knnvc_dir <knn-vc clone> --data_dir data/b_agent/vocft \
         --out_dir <feature dir> [--device cuda]          (resumable per speaker)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F

HOP, LAYER, TOPK = 320, 6, 4


def pad_to_hop(x: torch.Tensor) -> torch.Tensor:
    """prematch_dataset.get_full_features: always pads, a full hop when len is already a multiple of 320."""
    return F.pad(x, (0, HOP - (x.shape[-1] % HOP)), value=0)


def fast_cosine_dist(source_feats: torch.Tensor, matching_pool: torch.Tensor) -> torch.Tensor:
    """Verbatim formula of prematch_dataset.fast_cosine_dist."""
    source_norms = torch.norm(source_feats, p=2, dim=-1)
    matching_norms = torch.norm(matching_pool, p=2, dim=-1)
    dotprod = -torch.cdist(source_feats[None], matching_pool[None], p=2)[0] ** 2 + source_norms[:, None] ** 2 + matching_norms[None] ** 2
    dotprod /= 2
    return 1 - (dotprod / (source_norms[:, None] * matching_norms[None]))


@torch.inference_mode()
def layer6(wavlm, wav: torch.Tensor) -> torch.Tensor:
    """(T,) waveform → (frames, 1024) layer-6 features; frames = padded_len/320 − 1."""
    x = pad_to_hop(wav[None].float()).to(next(wavlm.parameters()).device)
    return wavlm.extract_features(x, output_layer=LAYER, ret_layer_results=False)[0][0]


@torch.inference_mode()
def prematch_speaker(feats: dict[str, torch.Tensor], topk: int = TOPK) -> dict[str, torch.Tensor]:
    """feats: clip_id → (T_i, D) of ONE speaker. Each clip is matched against the concatenation of the speaker's
    other clips (its own frames are masked out), as upstream path2pools does."""
    ids = sorted(feats)
    if len(ids) < 2:
        raise ValueError(f"need >= 2 clips per speaker to prematch, got {ids}")
    pool = torch.cat([feats[i].float() for i in ids])
    bounds, start = {}, 0
    for i in ids:
        bounds[i] = (start, start + len(feats[i]))
        start += len(feats[i])
    out = {}
    for i in ids:
        d = fast_cosine_dist(feats[i].float(), pool)
        a, b = bounds[i]
        d[:, a:b] = float("inf")                       # exclude the clip itself
        best = d.topk(k=topk, largest=False, dim=-1)
        out[i] = pool[best.indices].mean(dim=1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knnvc_dir", required=True)
    ap.add_argument("--data_dir", required=True, help="folder with manifest.csv and clips/")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    sys.path.insert(0, args.knnvc_dir)
    from hubconf import wavlm_large                    # downloads WavLM-Large.pt (release v0.1) via torch.hub
    data, out = Path(args.data_dir), Path(args.out_dir)
    m = pd.read_csv(data / "manifest.csv")
    wavlm = None
    t0, n_frames = time.time(), 0
    for spk, g in m.groupby("speaker"):
        targets = {c: out / p for c, p in zip(g.clip_id, g.feat_path)}
        if all(t.exists() for t in targets.values()):
            continue
        if wavlm is None:
            wavlm = wavlm_large(pretrained=True, progress=True, device=args.device)
        feats = {}
        for c, p in zip(g.clip_id, g.audio_path):
            wav, sr = sf.read(str(data / "clips" / p), dtype="float32")
            assert sr == 16000 and wav.ndim == 1, (p, sr, wav.shape)
            feats[c] = layer6(wavlm, torch.from_numpy(wav))
        for c, f in prematch_speaker(feats).items():
            targets[c].parent.mkdir(parents=True, exist_ok=True)
            torch.save(f.cpu().half(), targets[c])
            n_frames += len(f)
        print(f"{spk}: {len(g)} clips, {sum(len(f) for f in feats.values())} frames, {time.time() - t0:.0f} s", flush=True)
    info = {"clips": len(m), "seconds": round(float(m.seconds.sum()), 1), "frames_written_this_run": n_frames,
            "layer": LAYER, "topk": TOPK, "pool": "other clips of the same speaker",
            "torch": torch.__version__, "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (out / "prematch_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
