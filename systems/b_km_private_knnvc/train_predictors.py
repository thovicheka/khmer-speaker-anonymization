"""B3 step 2: train the KHMER phone predictor and duration predictor for Private kNN-VC.

Same architecture and losses as the authors (data/b_agent/private_knnvc/train_predictors/):
  phone predictor    ConvDecoder(1024 → 256 → n_classes+1): WavLM layer-24 frame → phone, CE + CTC
                     (authors: lr 1e-4, LibriSpeech-100 h with SUPERB alignments, 15 epochs)
  duration predictor ConvDecoder(emb n_classes → 256 → 1): phone sequence → frames per phone, MSE
                     (authors: lr 1e-3, LJSpeech durations, 100 epochs)
Differences: Khmer data (DDD, kfa alignments, see prepare_data.py), 32 classes, CTC blank = the extra
class 32 (the authors' code leaves torch's default blank=0, which is also their SIL index;
they pad CTC targets with len(phone_map) = 41),
and a held-out-SPEAKER test split (1 F + 1 M) to check that the predictors generalise to unseen voices.

Run: .venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/train_predictors.py
Out: data/b_agent/private_knnvc_km/{phone_decoder_km.pt, duration_decoder_km.pt, train_report.json}
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy, ctc_loss, mse_loss
from torch.nn.utils.rnn import pad_sequence

REPO = Path(__file__).resolve().parents[2]
PKNN = REPO / "data" / "b_agent" / "private_knnvc"
DATA = REPO / "data" / "b_agent" / "pknn_train"
OUT = REPO / "data" / "b_agent" / "private_knnvc_km"
sys.path.insert(0, str(PKNN))
from private_knnvc.conv_decoder import ConvDecoder  # noqa: E402 (authors' architecture)

SEED = 42
N_CLASSES = 32
BLANK = N_CLASSES
PHONE_EPOCHS, DUR_EPOCHS = 15, 100   # the authors' values
TEST_SPEAKERS = ["f-adt3-0001", "m-adt4-0002"]   # held out: an older F and an older M speaker
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


class Trainable(ConvDecoder):
    """The released forward() is wrapped in @torch.inference_mode(), which blocks training."""

    def forward(self, x):
        return ConvDecoder.forward.__wrapped__(self, x)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def collapse(seq):
    """Phone sequence without repeats and without SIL (for PER)."""
    out = []
    for s in seq:
        if (not out or out[-1] != s) and s != 0:
            out.append(int(s))
    return out


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "meta.csv")
    test = meta[meta.speaker.isin(TEST_SPEAKERS)]
    rest = meta[~meta.speaker.isin(TEST_SPEAKERS)].sample(frac=1.0, random_state=SEED)
    n_val = int(0.1 * len(rest))
    split = {"train": rest.iloc[n_val:], "val": rest.iloc[:n_val], "test": test}
    load = lambda ids, d, dt: [torch.from_numpy(np.load(DATA / d / f"{i}.npy").astype(dt)) for i in ids]  # noqa: E731
    X = {k: load(v.id, "feats24", np.float32) for k, v in split.items()}
    Y = {k: load(v.id, "labels", np.int64) for k, v in split.items()}
    report = {"n_clips": {k: len(v) for k, v in split.items()},
              "hours": {k: round(sum(len(y) for y in Y[k]) / 50 / 3600, 2) for k in Y},
              "test_speakers": TEST_SPEAKERS, "device": DEVICE}
    print(report, flush=True)

    # ---------------------------------------------------------------- phone predictor
    pm = Trainable(encoder_embed_dim=1024, output_dim=N_CLASSES + 1).to(DEVICE)
    opt = torch.optim.Adam(pm.parameters(), lr=1e-4)

    def batches(k, bs, shuffle):
        idx = list(range(len(X[k])))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            yield (pad_sequence([X[k][j] for j in b], batch_first=True).to(DEVICE),
                   [Y[k][j] for j in b])

    def phone_epoch(k, train):
        pm.train(train)
        tot, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for x, ys in batches(k, 16, train):
                lp = pm(x)                                        # B x T x 33 log-probs
                lens = torch.tensor([len(y) for y in ys])
                flat = torch.cat([lp[i, :l] for i, l in enumerate(lens)])
                ce = cross_entropy(flat, torch.cat(ys).to(DEVICE))
                tgt = [torch.unique_consecutive(y) for y in ys]
                ctc = ctc_loss(lp.transpose(0, 1).cpu(), pad_sequence(tgt, batch_first=True, padding_value=BLANK),
                               lens, torch.tensor([len(t) for t in tgt]), blank=BLANK, zero_infinity=True)
                loss = ce + ctc.to(DEVICE)
                if train:
                    opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item(); n += 1
        return tot / max(n, 1)

    def phone_metrics(k):
        pm.eval()
        corr = tot = ed = ref_len = 0
        with torch.no_grad():
            for x, ys in batches(k, 16, False):
                pred = pm(x)[..., :N_CLASSES].argmax(-1).cpu()   # never predict the CTC blank
                for i, y in enumerate(ys):
                    p = pred[i, :len(y)]
                    corr += (p == y).sum().item(); tot += len(y)
                    r, h = collapse(y.tolist()), collapse(p.tolist())
                    ed += edit_distance(r, h); ref_len += len(r)
        return {"frame_acc": round(corr / tot, 4), "per": round(ed / max(ref_len, 1), 4)}

    best, hist = 1e9, []
    for ep in range(PHONE_EPOCHS):
        tr = phone_epoch("train", True)
        va = phone_epoch("val", False)
        hist.append({"epoch": ep, "train": round(tr, 4), "val": round(va, 4)})
        print(f"phone ep {ep}: train {tr:.3f} val {va:.3f}", flush=True)
        if va < best:
            best = va
            torch.save({k: v.cpu() for k, v in pm.state_dict().items()}, OUT / "phone_decoder_km.pt")
    pm.load_state_dict(torch.load(OUT / "phone_decoder_km.pt"))
    report["phone"] = {"history": hist, "val": phone_metrics("val"), "test_unseen_speakers": phone_metrics("test")}
    print("phone predictor:", report["phone"]["val"], report["phone"]["test_unseen_speakers"], flush=True)

    # ---------------------------------------------------------------- duration predictor
    def seqs(k):
        out = []
        for y in Y[k]:
            u, c = torch.unique_consecutive(y, return_counts=True)
            out.append(torch.stack([u.float(), c.float()], dim=1))
        return pad_sequence(out, batch_first=True)   # pad = (0, 0): SIL index 0 doubles as padding
    D = {k: seqs(k).to(DEVICE) for k in Y}
    dm = Trainable(emb_dim=N_CLASSES).to(DEVICE)
    dopt = torch.optim.Adam(dm.parameters(), lr=1e-3)

    def dur_epoch(k, train):
        dm.train(train)
        data = D[k][torch.randperm(len(D[k]))] if train else D[k]
        tot, n = 0.0, 0
        with torch.set_grad_enabled(train):
            for i in range(0, len(data), 512):
                b = data[i:i + 512]
                ph, du = b[..., 0].long(), b[..., 1]
                mask = ph != 0
                loss = mse_loss(dm(ph)[mask], du[mask])
                if train:
                    dopt.zero_grad(); loss.backward(); dopt.step()
                tot += loss.item(); n += 1
        return tot / max(n, 1)

    best, dhist = 1e9, []
    for ep in range(DUR_EPOCHS):
        tr, va = dur_epoch("train", True), dur_epoch("val", False)
        if ep % 10 == 0 or ep == DUR_EPOCHS - 1:
            dhist.append({"epoch": ep, "train_mse": round(tr, 3), "val_mse": round(va, 3)})
            print(f"dur ep {ep}: train {tr:.3f} val {va:.3f}", flush=True)
        if va < best:
            best = va
            torch.save({k: v.cpu() for k, v in dm.state_dict().items()}, OUT / "duration_decoder_km.pt")
    dm.load_state_dict(torch.load(OUT / "duration_decoder_km.pt"))
    dm.eval()
    with torch.no_grad():
        ph, du = D["test"][..., 0].long(), D["test"][..., 1]
        mask = ph != 0
        pred = dm(ph)[mask]
        tr_ph = D["train"][..., 0].long(); tr_du = D["train"][..., 1]
        # baseline: each phone's mean training duration (what a lookup table would predict)
        means = torch.zeros(N_CLASSES, device=DEVICE)
        for c in range(1, N_CLASSES):
            m = tr_ph == c
            means[c] = tr_du[m].mean() if m.any() else 0
        report["duration"] = {"history": dhist,
                              "test_mae_frames": round((pred - du[mask]).abs().mean().item(), 3),
                              "test_mae_phone_mean_baseline": round((means[ph[mask]] - du[mask]).abs().mean().item(), 3),
                              "test_mean_true_duration": round(du[mask].mean().item(), 3)}
    print("duration predictor:", {k: v for k, v in report["duration"].items() if k != "history"})
    (OUT / "train_report.json").write_text(json.dumps(report, indent=1))
    (OUT / "lexicon_km.txt").write_text((DATA / "lexicon.txt").read_text())


if __name__ == "__main__":
    main()
