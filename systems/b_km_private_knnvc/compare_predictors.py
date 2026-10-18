"""B3 step 2b: English vs. Khmer predictors on HELD-OUT Khmer speakers (train_predictors.TEST_SPEAKERS).

The two phone sets differ (English 41 classes, Khmer 32), so phone accuracy cannot be compared directly.
These measures are language-neutral and use what the converter actually does (demo_model.convert_vecs):
  segmentation   the phone predictor's frame argmax → segments (unique_consecutive). Compared with the kfa
                 alignment: boundary precision / recall / F1 with ±1 frame (20 ms) tolerance, segments per second.
  duration       the duration predictor on the predictor's OWN segments vs. their actual length (frames):
                 MAE, and the timing change the converter applies with dur_w = 0.7
                 (|interpolated − actual| / actual, and total length ratio = speaking-rate change).
Smaller duration error ≠ more privacy. The point is whether the English predictors produce a sensible
Khmer segmentation and plausible Khmer durations at all, which the English-predictor ablation depends on.

Run: .venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/compare_predictors.py
Out: data/b_agent/private_knnvc_km/predictor_comparison.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_predictors as tp  # noqa: E402  (paths, TEST_SPEAKERS, N_CLASSES)
from anonymize import DUR_W  # noqa: E402

sys.path.insert(0, str(tp.PKNN))
from private_knnvc.conv_decoder import load_model  # noqa: E402

TOL = 1   # frames


def predictors(which: str):
    if which == "en":
        import os
        old = os.getcwd(); os.chdir(tp.PKNN)
        try:
            import demo_model
            pm = load_model(demo_model.PHONE_DECODER_CKPT, "cpu")
            dm = load_model(demo_model.DURATION_DECODER_CKPT, "cpu")
        finally:
            os.chdir(old)
        return pm, dm
    pm = load_model(str(tp.OUT / "phone_decoder_km.pt"), "cpu")
    dm = load_model(str(tp.OUT / "duration_decoder_km.pt"), "cpu")
    return (lambda x: pm(x)[..., :tp.N_CLASSES]), dm


def boundaries(seq: np.ndarray) -> np.ndarray:
    return np.flatnonzero(seq[1:] != seq[:-1]) + 1


def match(pred: np.ndarray, ref: np.ndarray) -> int:
    """Greedy one-to-one matching of boundaries within ±TOL frames."""
    used, hits = set(), 0
    for b in pred:
        for r in ref[np.abs(ref - b) <= TOL]:
            if r not in used:
                used.add(r); hits += 1
                break
    return hits


@torch.inference_mode()
def evaluate(which: str, clips: pd.DataFrame) -> dict:
    pm, dm = predictors(which)
    hits = n_pred = n_ref = 0
    frames = 0
    abs_err, actual_all, interp_all = [], [], []
    for cid in clips.id:
        x = torch.from_numpy(np.load(tp.DATA / "feats24" / f"{cid}.npy").astype(np.float32))[None]
        ref = np.load(tp.DATA / "labels" / f"{cid}.npy")
        ph = pm(x).argmax(-1)[0][: len(ref)]
        p = ph.numpy()
        pb, rb = boundaries(p), boundaries(ref)
        hits += match(pb, rb); n_pred += len(pb); n_ref += len(rb); frames += len(ref)
        uniq, counts = torch.unique_consecutive(ph, return_counts=True)
        pred_d = dm(uniq[None])[0].float()
        actual = counts.float()
        interp = torch.clamp(torch.round(DUR_W * pred_d + (1 - DUR_W) * actual), min=1)
        abs_err.append((pred_d - actual).abs()); actual_all.append(actual); interp_all.append(interp)
    err, act, itp = torch.cat(abs_err), torch.cat(actual_all), torch.cat(interp_all)
    prec, rec = hits / max(n_pred, 1), hits / max(n_ref, 1)
    sec = frames / 50
    return {"boundary_precision": round(prec, 3), "boundary_recall": round(rec, 3),
            "boundary_f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
            "segments_per_s": round((n_pred + len(clips)) / sec, 2),
            "dur_mae_frames": round(err.mean().item(), 3),
            "mean_actual_segment_frames": round(act.mean().item(), 3),
            "timing_change_rel": round(((itp - act).abs() / act).mean().item(), 3),
            "total_length_ratio": round((itp.sum() / act.sum()).item(), 3)}


def main():
    meta = pd.read_csv(tp.DATA / "meta.csv")
    clips = meta[meta.speaker.isin(tp.TEST_SPEAKERS)]
    rb_total = sum(len(boundaries(np.load(tp.DATA / "labels" / f"{c}.npy"))) for c in clips.id)
    frames = sum(len(np.load(tp.DATA / "labels" / f"{c}.npy")) for c in clips.id)
    out = {"test_speakers": tp.TEST_SPEAKERS, "n_clips": len(clips), "minutes": round(frames / 50 / 60, 1),
           "tolerance_frames": TOL, "dur_w": DUR_W,
           "kfa_reference": {"segments_per_s": round((rb_total + len(clips)) / (frames / 50), 2)}}
    for which in ("en", "km"):
        if which == "km" and not (tp.OUT / "duration_decoder_km.pt").exists():
            out[which] = "not trained yet"
            continue
        out[which] = evaluate(which, clips)
        print(which, out[which], flush=True)
    tp.OUT.mkdir(parents=True, exist_ok=True)
    (tp.OUT / "predictor_comparison.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
