"""B6 v2 on Modal: fine-tune kNN-VC's prematched HiFi-GAN on more Khmer voices (exploratory follow-up to B6).

What changes vs. B6 (2026-10-08, Colab T4): only the training data. B6 = 5.02 h of the 17 DDD target-pool voices
(1,792 train / 95 val clips). B6 v2 = the same rows (same 95 validation clips, so the checkpoint choice is directly
comparable) + 15.75 h of Tier A clips from scraped_auto_v1 (49 speakers of its TRAIN split, ~20 min each, spread
over their videos; its dev/test speakers stay unseen). Same code (prematch.py, finetune.py = upstream kNN-VC @
c616845, unchanged update), same init (released generator + released discriminators/optimizers), same config,
same 20,000-step budget, same selection rule (lowest validation mel-L1, step 0 = the released vocoder).
Not pre-registered: reported as an exploratory experiment (research/06 §4.6).

Data folder (built on Kali 2026-11-13): /srv/storage/ksa-data/b6v2_data/{manifest.csv,clips/} (2.0 GB, 20.51 h train).

Run from the repo root on Kali (a paid job: the team leader approved an L4 run, about $6-7 [estimate]):
    M=~/.venvs/modal/bin/modal; J=systems/b_km_knnvc_vocft/modal_b6v2.py
    $M run $J --upload                # $0 GPU: data + released checkpoints -> volume ksa-b6v2
    $M run $J --prematch              # WavLM-Large layer-6 prematched features for every clip (~20 min L4)
    $M run $J --smoke                 # 60 updates: measures seconds per step, prints the estimate for 20,000
    $M run --detach $J --full --confirm   # the training (resumable: rerun continues from last.pt)
    $M run $J --fetch                 # best_g.pt + report + log -> /srv/storage/ksa-data/b6v2_ck/
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

GPU = os.environ.get("KSA_B6V2_GPU", "L4")
CPU, MEMORY_MB = 6.0, 24 * 1024
GPU_PRICE = {"T4": 0.000164, "L4": 0.000222, "A10G": 0.000306, "A100": 0.000583}
PER_SECOND = GPU_PRICE.get(GPU, 0.000583) + CPU * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
KNNVC_URL, KNNVC_COMMIT = "https://github.com/bshall/knn-vc", "c616845c4e309e24d5927f15adbdf277a3d65358"
VOL = "/vol"
STEPS = 20000
LOCAL_DATA = Path("/srv/storage/ksa-data/b6v2_data")
LOCAL_RELEASED = Path("/srv/storage/ksa-data/b6_from_drive/released")
LOCAL_OUT = Path("/srv/storage/ksa-data/b6v2_ck")

HERE = Path(__file__).resolve().parent if modal.is_local() else Path("/b6")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    .uv_pip_install("torch==2.5.1", "torchaudio==2.5.1", "numpy==2.5.3", "pandas==3.0.6", "scipy==1.18.1",
                    "soundfile==0.14.0", "librosa==1.0.0")
    .run_commands(f"git clone -q {KNNVC_URL} /knnvc && git -C /knnvc checkout -q {KNNVC_COMMIT}")
    .env({"TORCH_HOME": f"{VOL}/torch", "PYTHONUNBUFFERED": "1"})
    .add_local_file(HERE / "prematch.py", "/b6/prematch.py")
    .add_local_file(HERE / "finetune.py", "/b6/finetune.py")
)
app = modal.App("ksa-b6v2")
vol = modal.Volume.from_name("ksa-b6v2", create_if_missing=True)
KW = dict(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, volumes={VOL: vol}, retries=0)


def _run(cmd: list[str], commit_every: int = 600) -> int:
    """Run in the container, stream output, commit the volume every 10 min (checkpoints survive a stop)."""
    stop = threading.Event()

    def committer():
        while not stop.wait(commit_every):
            try:
                vol.commit()
            except Exception as e:
                print("volume commit failed:", e, flush=True)
    threading.Thread(target=committer, daemon=True).start()
    print("$", " ".join(cmd), flush=True)
    try:
        return subprocess.run(cmd).returncode
    finally:
        stop.set()
        vol.commit()


@app.function(timeout=3 * 3600, **KW)
def run_prematch() -> int:
    return _run(["python", "/b6/prematch.py", "--knnvc_dir", "/knnvc", "--data_dir", f"{VOL}/data",
                 "--out_dir", f"{VOL}/feats", "--device", "cuda"])


@app.function(timeout=14 * 3600, **KW)
def train(max_steps: int, tag: str) -> dict:
    ck = f"{VOL}/ckpt/{tag}"
    rc = _run(["python", "/b6/finetune.py", "--knnvc_dir", "/knnvc", "--data_dir", f"{VOL}/data",
               "--feat_dir", f"{VOL}/feats", "--ckpt_dir", ck,
               "--released_g", f"{VOL}/released/prematch_g_02500000.pt",
               "--released_do", f"{VOL}/released/prematch_do_02500000.pt",
               "--max_steps", str(max_steps), "--eval_every", "1000" if max_steps >= 1000 else str(max_steps)])
    log = Path(ck, "train_log.jsonl")
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    sps = [r["sec_per_step"] for r in rows if "sec_per_step" in r][2:] or [r["sec_per_step"] for r in rows if "sec_per_step" in r]
    return {"rc": rc, "steps_logged": len(rows), "sec_per_step": round(sum(sps) / len(sps), 3) if sps else None,
            "gpu": GPU}


def _upload():
    with vol.batch_upload(force=True) as b:
        b.put_directory(str(LOCAL_DATA), "data")
        for f in ("prematch_g_02500000.pt", "prematch_do_02500000.pt"):
            b.put_file(str(LOCAL_RELEASED / f), f"released/{f}")
    print("uploaded data + released checkpoints to volume ksa-b6v2")


def _fetch(tag: str = "full"):
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    for name in ("best_g.pt", "finetune_report.json", "train_log.jsonl"):
        try:
            data = b"".join(vol.read_file(f"ckpt/{tag}/{name}"))
        except Exception as e:
            print("missing", name, e)
            continue
        (LOCAL_OUT / name).write_bytes(data)
        print(f"{name}: {len(data):,} bytes -> {LOCAL_OUT}")
    try:
        (LOCAL_OUT / "prematch_info.json").write_bytes(b"".join(vol.read_file("feats/prematch_info.json")))
    except Exception:
        pass


@app.local_entrypoint()
def main(upload: bool = False, prematch: bool = False, smoke: bool = False, full: bool = False,
         confirm: bool = False, fetch: bool = False):
    if upload:
        _upload()
    if prematch:
        print("prematch exit", run_prematch.remote())
    if smoke:
        r = train.remote(60, "smoke")
        print(json.dumps(r))
        if r["sec_per_step"]:
            sec = r["sec_per_step"] * STEPS
            print(f"Estimate for {STEPS} steps on 1 x {GPU}: {sec / 3600:.1f} h, about ${sec * PER_SECOND:.2f} "
                  f"(${PER_SECOND * 3600:.2f}/h) [estimate from the smoke test]")
    if full:
        if not confirm:
            print("Not started: add --confirm (and --detach after `modal run`).")
        else:
            print(json.dumps(train.remote(STEPS, "full")))
    if fetch:
        _fetch()
