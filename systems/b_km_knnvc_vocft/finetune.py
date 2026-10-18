"""B6 step 3 (Colab GPU): fine-tune kNN-VC's released prematched HiFi-GAN on Khmer prematched features.

Upstream code, imported unchanged from github.com/bshall/knn-vc @ c616845 (`--knnvc_dir`): Generator,
MultiPeriodDiscriminator, MultiScaleDiscriminator, discriminator/generator/feature losses (hifigan/models.py),
MelDataset + LogMelSpectrogram (hifigan/meldataset.py), the config hifigan/config_v1_wavlm.json (batch 16,
segment 7040 samples = 22 frames, AdamW lr 2e-4 betas 0.8/0.99, lr ×0.999 per epoch, seed 1234).
One update = hifigan/train.py:147-197 with fp16 off and USE_ALT_MELCALC = True (its default): discriminator
step on the detached output, then generator step with 45 × mel-L1 + adversarial + feature-matching losses.

Why not hifigan/train.py itself: it has no step limit, resumes only from g_*/do_* files in its checkpoint folder
(each do_ file holds both discriminators + both optimizers, written every interval), and parses `--fp16` with
type=bool, so the README's `--fp16 False` turns fp16 ON. This driver keeps the update identical and adds:
  * init = the released prematched generator (prematch_g_02500000.pt). Discriminators + optimizer states from the
    released full training checkpoint if given (--released_do; the README says it is released, file name
    [verify]); otherwise fresh discriminators and fresh AdamW at the config lr (recorded as "fresh")
  * --max_steps, a rolling resume file last.pt (atomic replace) and train_log.jsonl
  * pre-registered checkpoint choice: validation mel-L1 (= train.py's validation metric) on the held-out DDD
    clips at step 0 (the released vocoder itself) and every --eval_every steps; best_g.pt = lowest value.
    If step 0 stays best, fine-tuning did not help and B6 is not run.
Run: python systems/b_km_knnvc_vocft/finetune.py --knnvc_dir K --data_dir data/b_agent/vocft --feat_dir F \
         --ckpt_dir C --released_g prematch_g_02500000.pt [--released_do D] [--max_steps 20000]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

FRAME_RATE = 50                       # WavLM frames per second (hop 320 at 16 kHz)


def upstream(knnvc_dir):
    sys.path.insert(0, str(knnvc_dir))
    from hifigan import meldataset, models, utils
    h = utils.AttrDict(json.loads((Path(knnvc_dir) / "hifigan" / "config_v1_wavlm.json").read_text()))
    return models, meldataset, h


def sha256(path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


def datasets(meldataset, h, data_dir, feat_dir, min_frames):
    m = pd.read_csv(Path(data_dir) / "manifest.csv")
    m = m[m.seconds * FRAME_RATE >= min_frames]          # MelDataset's random crop needs > 22 frames
    kw = dict(segment_size=h.segment_size, n_fft=h.n_fft, num_mels=h.num_mels, hop_size=h.hop_size,
              win_size=h.win_size, sampling_rate=h.sampling_rate, fmin=h.fmin, fmax=h.fmax, n_cache_reuse=0,
              fmax_loss=h.fmax_for_loss, fine_tuning=True, audio_root_path=Path(data_dir) / "clips",
              feat_root_path=feat_dir, use_alt_melcalc=True)
    train = meldataset.MelDataset(m[m.split == "train"][["audio_path", "feat_path"]].reset_index(drop=True),
                                  split=True, shuffle=True, **kw)
    val = meldataset.MelDataset(m[m.split == "val"][["audio_path", "feat_path"]].reset_index(drop=True),
                                split=False, shuffle=False, **kw)
    return train, val, m


def build(models, h, device, released_g, released_do=None):
    torch.manual_seed(h.seed)
    G = models.Generator(h).to(device)
    mpd, msd = models.MultiPeriodDiscriminator().to(device), models.MultiScaleDiscriminator().to(device)
    G.load_state_dict(torch.load(released_g, map_location=device, weights_only=False)["generator"])
    optim_g = torch.optim.AdamW(G.parameters(), h.learning_rate, betas=[h.adam_b1, h.adam_b2])
    optim_d = torch.optim.AdamW(itertools.chain(msd.parameters(), mpd.parameters()), h.learning_rate,
                                betas=[h.adam_b1, h.adam_b2])      # same parameter order as train.py:71
    disc = "fresh"
    if released_do:
        st = torch.load(released_do, map_location=device, weights_only=False)
        mpd.load_state_dict(st["mpd"]), msd.load_state_dict(st["msd"])
        optim_g.load_state_dict(st["optim_g"]), optim_d.load_state_dict(st["optim_d"])
        disc = f"released (upstream steps {st.get('steps')}, epoch {st.get('epoch')})"
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=h.lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=h.lr_decay)
    return {"G": G, "mpd": mpd, "msd": msd, "optim_g": optim_g, "optim_d": optim_d,
            "sched_g": sched_g, "sched_d": sched_d}, disc


def update(n, models, melspec, x, y, y_mel):
    """One hifigan/train.py update (fp32, alt mel). Returns (gen total, mel L1, disc total)."""
    y = y.unsqueeze(1)
    y_g_hat = n["G"](x)
    y_g_hat_mel = melspec(y_g_hat.squeeze(1))
    n["optim_d"].zero_grad()
    y_df_hat_r, y_df_hat_g, _, _ = n["mpd"](y, y_g_hat.detach())
    loss_disc_f, _, _ = models.discriminator_loss(y_df_hat_r, y_df_hat_g)
    y_ds_hat_r, y_ds_hat_g, _, _ = n["msd"](y, y_g_hat.detach())
    loss_disc_s, _, _ = models.discriminator_loss(y_ds_hat_r, y_ds_hat_g)
    loss_disc_all = loss_disc_s + loss_disc_f
    loss_disc_all.backward()
    n["optim_d"].step()
    n["optim_g"].zero_grad()
    loss_mel = F.l1_loss(y_mel, y_g_hat_mel) * 45
    y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = n["mpd"](y, y_g_hat)
    y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = n["msd"](y, y_g_hat)
    loss_fm_f, loss_fm_s = models.feature_loss(fmap_f_r, fmap_f_g), models.feature_loss(fmap_s_r, fmap_s_g)
    loss_gen_f, _ = models.generator_loss(y_df_hat_g)
    loss_gen_s, _ = models.generator_loss(y_ds_hat_g)
    loss_gen_all = loss_gen_s + loss_gen_f + loss_fm_s + loss_fm_f + loss_mel
    loss_gen_all.backward()
    n["optim_g"].step()
    return loss_gen_all.item(), loss_mel.item() / 45, loss_disc_all.item()


@torch.no_grad()
def validate(G, loader, melspec, device, hop) -> float:
    """train.py:233-271 validation: mean mel-L1 over the validation clips (whole clips, batch 1)."""
    G.eval()
    tot, n = 0.0, 0
    for x, _, _, y_mel in loader:
        y_g_hat = G(x.to(device))
        y_g_hat_mel = melspec(y_g_hat.squeeze(1))
        if y_g_hat_mel.shape[-1] != y_mel.shape[-1]:
            y_g_hat_mel = melspec(F.pad(y_g_hat, (hop // 2, hop - hop // 2)).squeeze(1))
        tot += F.l1_loss(y_mel.to(device), y_g_hat_mel).item()
        n += 1
    G.train()
    return tot / max(n, 1)


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knnvc_dir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--released_g", required=True)
    ap.add_argument("--released_do", default=None)
    ap.add_argument("--max_steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=25)          # train.py --stdout_interval in the README
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=None, help="default: config (16)")
    ap.add_argument("--num_workers", type=int, default=None, help="default: config (4)")
    a = ap.parse_args(argv)
    models, meldataset, h = upstream(a.knnvc_dir)
    device = torch.device(a.device)
    random.seed(h.seed)
    ck = Path(a.ckpt_dir)
    ck.mkdir(parents=True, exist_ok=True)
    frames_per_seg = -(-h.segment_size // h.hop_size)
    train_set, val_set, man = datasets(meldataset, h, a.data_dir, a.feat_dir, frames_per_seg + 2)
    bs = a.batch_size or h.batch_size
    nw = h.num_workers if a.num_workers is None else a.num_workers
    train_loader = DataLoader(train_set, batch_size=bs, shuffle=False, num_workers=nw, drop_last=True,
                              pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=min(nw, 1))
    melspec = meldataset.LogMelSpectrogram(h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size,
                                           h.fmin, h.fmax).to(device)
    nets, disc = build(models, h, device, a.released_g, a.released_do)
    last, logf = ck / "last.pt", ck / "train_log.jsonl"
    rep_path = ck / "finetune_report.json"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        for k in nets:
            nets[k].load_state_dict(st[k])
        step, epoch, hist, disc = st["step"], st["epoch"], st["history"], st["disc_init"]
        print(f"resumed at step {step} (epoch {epoch})", flush=True)
    else:
        step, epoch = 0, 0
        hist = {"0": validate(nets["G"], val_loader, melspec, device, h.hop_size)}   # the released vocoder
        save_atomic({"generator": nets["G"].state_dict(), "step": 0, "val_mel_l1": hist["0"]}, ck / "best_g.pt")
        print(f"step 0 (released vocoder): validation mel-L1 {hist['0']:.4f}", flush=True)
    report = {"upstream": "github.com/bshall/knn-vc @ c616845 (hifigan/models.py, meldataset.py, config_v1_wavlm.json)",
              "init_generator": {"file": Path(a.released_g).name, "sha256": sha256(a.released_g)},
              "init_discriminators": disc, "released_do_sha256": sha256(a.released_do) if a.released_do else None,
              "data": {"train_clips": len(train_set), "val_clips": len(val_set),
                       "train_hours": round(float(man[man.split == "train"].seconds.sum()) / 3600, 3),
                       "val_hours": round(float(man[man.split == "val"].seconds.sum()) / 3600, 3),
                       "speakers": int(man.speaker.nunique())},
              "batch_size": bs, "segment_size": h.segment_size, "max_steps": a.max_steps, "eval_every": a.eval_every,
              "selection": "lowest validation mel-L1 among step 0 (released) and every eval_every steps",
              "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device)}
    t0, n_t = time.time(), 0
    while step < a.max_steps:
        for x, y, _, y_mel in train_loader:
            g, mel, d = update(nets, models, melspec, x.to(device), y.to(device), y_mel.to(device))
            step += 1
            n_t += 1
            if step % a.log_every == 0 or step == a.max_steps:
                rec = {"step": step, "epoch": epoch, "gen_total": round(g, 4), "mel_l1": round(mel, 4),
                       "disc_total": round(d, 4), "lr": nets["optim_g"].param_groups[0]["lr"],
                       "sec_per_step": round((time.time() - t0) / n_t, 3)}
                with open(logf, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
            if step % a.eval_every == 0 or step == a.max_steps:
                v = validate(nets["G"], val_loader, melspec, device, h.hop_size)
                hist[str(step)] = v
                best = min(hist, key=lambda s: (hist[s], int(s)))
                if best == str(step):
                    save_atomic({"generator": nets["G"].state_dict(), "step": step, "val_mel_l1": v}, ck / "best_g.pt")
                save_atomic({**{k: nets[k].state_dict() for k in nets}, "step": step, "epoch": epoch,
                             "history": hist, "disc_init": disc}, last)
                report.update(steps_done=step, history=hist, best_step=int(best), best_val_mel_l1=hist[best],
                              val_mel_l1_step0=hist.get("0"))
                rep_path.write_text(json.dumps(report, indent=1))
                print(f"step {step}: validation mel-L1 {v:.4f} (best: step {best}, {hist[best]:.4f})", flush=True)
            if step >= a.max_steps:
                break
        else:
            nets["sched_g"].step(), nets["sched_d"].step()      # per epoch, as train.py:283-284
            epoch += 1
    best = min(hist, key=lambda s: (hist[s], int(s)))
    report.update(steps_done=step, history=hist, best_step=int(best), best_val_mel_l1=hist[best],
                  val_mel_l1_step0=hist.get("0"))
    rep_path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report.get(k) for k in ("steps_done", "best_step", "best_val_mel_l1", "val_mel_l1_step0")}))
    return report


if __name__ == "__main__":
    main()
