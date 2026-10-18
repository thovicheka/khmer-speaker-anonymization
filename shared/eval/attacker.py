"""B7: semi-informed attacker (VPC 2024 "semi-informed"; research/02 §2) → eer_semi in metrics.json.

The attacker knows WHICH anonymization system was used and has anonymized speech of other, labelled
speakers. It fine-tunes its speaker encoder on that speech, then compares anonymized enrollment with
anonymized trials (both produced by the same system).

Protocol (identical for every system, incl. `original` = attacker fine-tuned on unmodified speech):
  training data  shared/sets/attacker_train_v2.csv (LibriSpeech train-clean-100 minus SALT's 20 target-pool
                 speakers: 231 speakers, 1,405 clips; LEAD 2026-10-07 22:30. v1 = all 251, used only by slot ③),
                 anonymized by the system → data/attacker/anon/<system_id>/<utt_id>.wav
                 (python -m shared.batch --system <id> --sets attacker_train_v1 ...)
  model          SpeechBrain ECAPA-TDNN pretrained on VoxCeleb (same as the ignorant/lazy attacker),
                 + new AAM-softmax head (margin 0.2, scale 30) over the training speakers
  training       10 epochs, random 3 s crops, batch 32, Adam (encoder 1e-4, head 1e-3), seed 0
  scoring        cosine; enrollment model = mean of the 3 anonymized enrollment utts; same-gender trials
VPC trains its attacker from scratch on 360 h; ours is fine-tuned on 2.5 h, so it is a cheaper, likely
weaker version of the VPC attacker — but strictly stronger information than lazy-informed.

    .venvs/eval/bin/python -m shared.eval.attacker --system b_km_knnvc_kmpool [--epochs 10]
    .venvs/eval/bin/python -m shared.eval.attacker --system original --smoke     # tiny-data check (E1)
Writes results/<id>/eval_cache/asv_semi.pt (fine-tuned encoder), eval_cache/semi_emb_<split>.json (per-utterance
embeddings tied to the checkpoint and the eval outputs, so shared.eval.compare can bootstrap paired ΔEER-semi) and
adds eer_semi (+ CI, per gender) to EVERY eval set's metrics file that exists (metrics.json = eval_v2 headline,
metrics_eval_v1.json = reference; same utterances, different same-gender flags). --rescore redoes only that scoring
from the cached embeddings (no model), e.g. after a metrics file for another eval set appears. A checkpoint trained elsewhere (Colab, shared/eval/colab_e1_attacker.ipynb) is used as is when it
is placed at eval_cache/asv_semi.pt: only the scoring then runs here.
--smoke: SMOKE_SPEAKERS training speakers, 1 epoch, dev split, checkpoint asv_semi_smoke.pt; prints timing and
the dev EER and writes nothing to metrics.json. It checks the pipeline end to end, not the attacker's strength.
--train-only: train and save eval_cache/asv_semi.pt, then stop (no eval outputs needed). Used by the Colab notebook;
the Mac then scores with the same command without --train-only. The checkpoint records the training manifest's
sha256, the device and the torch version, and scoring refuses a checkpoint whose manifest hash does not match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared.eval import evalsets, models
from shared.eval.run import _r, _round_tree, eer_block, find_output, score_trials, speaker_models
from shared.io import REPO, RESULTS, SETS, load_audio

SR = 16000
CROP = 3 * SR
SMOKE_SPEAKERS = 20


def anon_train_dir(system: str) -> Path:
    return REPO / "data" / "attacker" / ("libri100" if system == "original" else f"anon/{system}")


def forward(enc, wavs: torch.Tensor) -> torch.Tensor:
    """ECAPA embedding with gradients (EncoderClassifier.encode_batch without no_grad)."""
    lens = torch.ones(wavs.shape[0], device=wavs.device)
    feats = enc.mods.compute_features(wavs)
    feats = enc.mods.mean_var_norm(feats, lens)
    return enc.mods.embedding_model(feats, lens).squeeze(1)


def manifest_sha(train_set: str) -> str:
    return hashlib.sha256((SETS / f"{train_set}.csv").read_bytes()).hexdigest()


def audio_sig(paths) -> str:
    """Fingerprint of the eval outputs (name, size, mtime): cached semi embeddings are only reused for these files."""
    h = hashlib.sha256()
    for p in paths:
        st = Path(p).stat()
        h.update(f"{Path(p).name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


def score(emb: dict, eval_set: str, split: str) -> dict:
    sd = evalsets.set_dir(eval_set)
    utts = pd.read_csv(sd / "utts.csv")
    utts = utts[utts.split == split]
    trials = pd.read_csv(sd / f"trials_{split}.csv")
    return eer_block(trials, score_trials(trials, speaker_models(emb, utts), emb), ci=True)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


DEFAULT_TRAIN_SET = "attacker_train_v2"


def train(system: str, epochs: int, device: str, max_speakers: int | None = None, ck_name: str = "asv_semi.pt",
          train_set: str = DEFAULT_TRAIN_SET) -> Path:
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.lobes.models.ECAPA_TDNN import Classifier
    from speechbrain.nnet.losses import AdditiveAngularMargin, LogSoftmaxWrapper
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    tr = pd.read_csv(SETS / f"{train_set}.csv")         # later versions are speaker subsets of v1: same audio files
    if max_speakers:                                  # smoke test: the first speakers in sorted order
        tr = tr[tr.speaker.isin(sorted(tr.speaker.unique())[:max_speakers])]
    d = anon_train_dir(system)
    paths = [d / Path(p).name for p in tr.path]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)}/{len(paths)} anonymized attacker-training files missing in {d}")
    spk_ids = {s: i for i, s in enumerate(sorted(tr.speaker.unique()))}
    y_all = [spk_ids[s] for s in tr.speaker]
    wavs = [torch.from_numpy(load_audio(str(p))) for p in paths]

    # freeze_params=False: SpeechBrain's inference interface otherwise sets requires_grad=False on every module,
    # which would silently train only the new head (bug found before the first run, 2026-10-03).
    enc = EncoderClassifier.from_hparams(source=models.ASV_MODEL, savedir=str(Path.home() / ".cache/speechbrain_ecapa"),
                                         run_opts={"device": device}, freeze_params=False)
    emb_model = enc.mods.embedding_model
    for p in emb_model.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in emb_model.parameters() if p.requires_grad)
    print(f"  attacker: {len(wavs)} clips, {len(spk_ids)} speakers, {n_train:,} trainable encoder params, device {device}", flush=True)
    head = Classifier(input_size=192, out_neurons=len(spk_ids)).to(device)
    loss_fn = LogSoftmaxWrapper(AdditiveAngularMargin(margin=0.2, scale=30))
    opt = torch.optim.Adam([{"params": emb_model.parameters(), "lr": 1e-4},
                            {"params": head.parameters(), "lr": 1e-3}])
    emb_model.train(); head.train()
    idx = list(range(len(wavs)))
    log = []
    t0 = time.time()
    for ep in range(epochs):
        random.shuffle(idx)
        tot, n, correct = 0.0, 0, 0
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            crops = []
            for j in b:
                w = wavs[j]
                if len(w) < CROP:
                    w = torch.cat([w] * (CROP // len(w) + 1))
                s = random.randint(0, len(w) - CROP)
                crops.append(w[s:s + CROP])
            x = torch.stack(crops).to(device)
            y = torch.tensor([y_all[j] for j in b], device=device)
            out = head(forward(enc, x).unsqueeze(1))                 # B x 1 x n_spk (cosine)
            loss = loss_fn(out, y.unsqueeze(1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b); n += len(b)
            correct += (out.squeeze(1).argmax(-1) == y).sum().item()
        log.append({"epoch": ep, "loss": round(tot / n, 3), "train_acc": round(correct / n, 3)})
        print(f"  attacker epoch {ep}: loss {tot / n:.3f}, train acc {correct / n:.3f}", flush=True)
    ck = RESULTS / system / "eval_cache" / ck_name
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"embedding_model": {k: v.cpu() for k, v in emb_model.state_dict().items()}, "log": log,
                "n_speakers": len(spk_ids), "n_clips": len(wavs), "epochs": epochs,
                "train_seconds": round(time.time() - t0, 1), "device": device, "train_set": train_set,
                "train_set_sha256": manifest_sha(train_set), "torch": str(torch.__version__),
                "max_speakers": max_speakers}, ck)
    return ck


@torch.no_grad()
def embed(enc, paths, device):
    enc.mods.embedding_model.eval()
    out = []
    for p in paths:
        e = forward(enc, torch.from_numpy(load_audio(str(p)))[None].to(device))[0]
        out.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--train-set", default=DEFAULT_TRAIN_SET, help="manifest in shared/sets/ (LEAD decision)")
    ap.add_argument("--smoke", action="store_true", help=f"tiny-data check: {SMOKE_SPEAKERS} speakers, 1 epoch, "
                    "dev split, nothing written to metrics.json")
    ap.add_argument("--train-only", action="store_true", help="train + save the checkpoint, no scoring (Colab)")
    ap.add_argument("--rescore", action="store_true", help="no model: re-score every eval set from the cached "
                    "embeddings (eval_cache/semi_emb_<split>.json), e.g. after a new eval set is frozen")
    ap.add_argument("--eval-set", default=evalsets.HEADLINE, choices=evalsets.EVAL_SETS,
                    help="set scored by --smoke (normal runs write every eval set that has a metrics file)")
    args = ap.parse_args()
    sysdir = RESULTS / args.system
    if args.smoke:
        args.epochs, args.split, args.retrain = 1, "dev", True
    ck = sysdir / "eval_cache" / ("asv_semi_smoke.pt" if args.smoke else "asv_semi.pt")
    if not args.retrain and ck.exists() and torch.load(ck).get("train_set", "attacker_train_v1") != args.train_set:
        args.retrain = True                            # checkpoint was trained on another attacker set
    if args.rescore:
        args.retrain = False
        if not ck.exists():
            raise SystemExit(f"{ck} missing: nothing to re-score")
    elif args.retrain or not ck.exists():
        train(args.system, args.epochs, args.device, SMOKE_SPEAKERS if args.smoke else None, ck.name, args.train_set)
    state = torch.load(ck)
    train_set = state.get("train_set", "attacker_train_v1")
    if "train_set_sha256" in state and state["train_set_sha256"] != manifest_sha(train_set):
        raise SystemExit(f"{ck} was trained on a different {train_set}.csv (sha256 mismatch): retrain or fix the set")
    if args.train_only:
        print(json.dumps({"system": args.system, "checkpoint": str(ck), "train_set": train_set,
                          "train_seconds": state.get("train_seconds"), "device": state.get("device"),
                          "train_log": state["log"]}))
        return

    # the eval utterances are the same in every eval set (shared/eval/evalsets.py): embed once, score per set
    utts_all = pd.read_csv(evalsets.set_dir(evalsets.HEADLINE) / "utts.csv")
    utts_all = utts_all[utts_all.split == args.split]
    paths = [REPO / p if args.system == "original" else find_output(sysdir, u)
             for u, p in zip(utts_all.utt_id, utts_all.path)]
    ck_sig = f"{ck.stat().st_size}:{ck.stat().st_mtime_ns}"
    a_sig = audio_sig(paths)
    cache = sysdir / "eval_cache" / f"semi_emb_{args.split}.json"
    t0 = time.time()
    if args.rescore:
        c = json.loads(cache.read_text()) if cache.exists() else {}
        if c.get("checkpoint_sig") != ck_sig or c.get("audio_sig", a_sig) != a_sig:
            raise SystemExit(f"{cache} does not match the checkpoint / eval audio: run without --rescore")
        emb = {u: np.asarray(v) for u, v in c["emb"].items()}
    else:
        from speechbrain.inference.speaker import EncoderClassifier
        enc = EncoderClassifier.from_hparams(source=models.ASV_MODEL, savedir=str(Path.home() / ".cache/speechbrain_ecapa"),
                                             run_opts={"device": args.device})
        enc.mods.embedding_model.load_state_dict(state["embedding_model"])
        emb = dict(zip(utts_all.utt_id, embed(enc, paths, args.device)))
    score_seconds = round(time.time() - t0, 1)

    if args.smoke:
        blk = score(emb, args.eval_set, args.split)
        print(json.dumps({"smoke": True, "n_speakers": state["n_speakers"], "n_clips": state["n_clips"],
                          "train_log": state["log"], "system": args.system, "eval_set": args.eval_set,
                          "split": args.split, "eer_semi": _r(blk["eer"]), "ci95": blk["ci95"],
                          "male": _r(blk["eer_male"]), "female": _r(blk["eer_female"]),
                          "train_seconds": state.get("train_seconds"), "score_seconds": score_seconds}))
        return
    if not args.rescore:
        # per-utterance embeddings for paired bootstrap (shared.eval.compare) and re-scoring, tied to this
        # checkpoint and to the eval outputs they were computed from
        cache.write_text(json.dumps({"checkpoint_sig": ck_sig, "audio_sig": a_sig,
                                     "emb": {u: [float(x) for x in v] for u, v in emb.items()}}))

    files = evalsets.all_metrics(args.system)
    if not files:
        raise SystemExit(f"no metrics file in {sysdir}: run shared.eval.run first")
    for eval_set, mpath in files.items():
        m = json.loads(mpath.read_text())
        if m.get("eval_set") != evalsets.label(eval_set):     # e.g. a pre-1.1 metrics.json still holding eval_v1
            print(f"  SKIP {mpath.name}: holds {m.get('eval_set')}, expected {evalsets.label(eval_set)} "
                  f"(run shared.eval.run --system {args.system} first; it migrates the file)", flush=True)
            continue
        blk = score(emb, eval_set, args.split)
        # details are stored already rounded the way run.py rounds `details` (_round_tree), so a later harness
        # rerun keeps them byte-identical (tested in shared/tests/test_attacker.py)
        m.setdefault("details", {}).setdefault(args.split, {}).setdefault("asv", {})["semi"] = _round_tree({
            **{k: _r(v) if isinstance(v, float) else v for k, v in blk.items()},
            "attacker": {"train_set": train_set, "n_train_speakers": state["n_speakers"], "n_train_clips": state["n_clips"],
                         "init": models.ASV_MODEL, "epochs": state["epochs"], "train_log": state["log"],
                         "train_seconds": state.get("train_seconds"), "train_device": state.get("device")}})
        if args.split == "test":       # headline keys are test-split numbers, as in run.py
            m["eer_semi"] = _r(blk["eer"])
            m.setdefault("eer_ci95", {})["eer_semi"] = blk["ci95"]
            note = " eer_semi = ECAPA fine-tuned on this system's anonymized LibriSpeech-100 subset (shared/eval/attacker.py)."
            notes = m.get("notes", "").replace(" eer_semi pending task B7.", "")
            m["notes"] = notes if note.strip() in notes else notes + note      # no duplicate on a rerun
        mpath.write_text(json.dumps(m, ensure_ascii=False, indent=2))
        print(json.dumps({"system": args.system, "eval_set": eval_set, "split": args.split, "train_set": train_set,
                          "eer_semi": _r(blk["eer"]), "ci95": blk["ci95"], "male": _r(blk["eer_male"]),
                          "female": _r(blk["eer_female"]), "train_seconds": state.get("train_seconds"),
                          "score_seconds": score_seconds, "file": mpath.name}))


if __name__ == "__main__":
    main()
