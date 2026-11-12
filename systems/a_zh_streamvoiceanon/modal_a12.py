"""A12 StreamVoiceAnon on Modal GPUs: anonymize the eval sets + the attacker set (inference only).

Why Modal: the released inference needs CUDA (README "Why Colab/Kaggle"); Kali has no NVIDIA GPU and Colab's free
GPU kept refusing (2026-11-11). Scoring (shared.eval.run) and the semi-informed attacker (shared.eval.attacker) run
afterwards on Kali's CPU, like B6 (systems/b_km_knnvc_vocft/kali_b6_eval.sh).

Run from the repo root on Kali (a paid job: the team leader starts every GPU step, never an agent):

    M=~/.venvs/modal/bin/modal
    $M run systems/a_zh_streamvoiceanon/modal_a12.py --upload        # $0 GPU: copy clips + refs to the volume
    $M run systems/a_zh_streamvoiceanon/modal_a12.py --smoke         # ~$0.10: 3 demo clips on 1 GPU, measures RTF
    $M run systems/a_zh_streamvoiceanon/modal_a12.py --full          # prints the cost estimate from the smoke RTF, stops
    $M run --detach systems/a_zh_streamvoiceanon/modal_a12.py --full --confirm   # the paid run (2 GPUs in parallel)
    $M run systems/a_zh_streamvoiceanon/modal_a12.py --fetch         # $0 GPU: outputs → results/ + data/attacker/anon/

What runs where (volume `ksa-a12`, mounted as the repo's data/):
  GPU 1  systems/a_zh_streamvoiceanon/run.py (demo_v1 + eval_v1 dev,test = 852 clips)   → out/results/<id>/
  GPU 2  shared.batch --sets attacker_train_v2 (1,405 LibriSpeech clips, = shared.eval.e1_anon_sets) → attacker/anon/<id>/
Both skip outputs that already exist, so a rerun after a stop or timeout continues and never pays twice.
Same code, settings and seeds as the Colab notebook: StreamVoiceAnon @ 2017051, weights @ 3684dff, alpha 0.9,
delay 2, vctk-4rnd references from build_refs.py, everything seeded by hash(utt_id).

Settings (environment variables on Kali): KSA_A12_GPU = L4 (default) | T4 | A10G.
Prices (modal.com/pricing, per second) [verify]: T4 0.000164, L4 0.000222, A10G 0.000306; CPU 0.0000131 per core,
memory 0.00000222 per GiB (same table as scraping/modal_asr.py).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import threading
import time
import wave
from pathlib import Path

import modal

SID = "a_zh_streamvoiceanon"
GPU = os.environ.get("KSA_A12_GPU", "L4")
CPU, MEMORY_MB = 4.0, 16 * 1024
GPU_PRICE = {"T4": 0.000164, "L4": 0.000222, "A10G": 0.000306}
PER_SECOND = GPU_PRICE.get(GPU, 0.000306) + CPU * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
TIMEOUT = 6 * 3600            # hard stop per GPU: caps one container at ~6 h (~$5.30 on an L4)
STARTUP_S = 180               # model load + warm-up per container [estimate]
SVA_URL = "https://github.com/Plachtaa/StreamVoiceAnon"
SVA_COMMIT = "201705182c045298225071481e7cd59d537e935e"
HF_REPO, HF_REV = "Plachta/StreamVoiceAnon", "3684dff8e8706b306e6d1f0217a1f79968bbb966"
VOL_NAME = "ksa-a12"
DATA = "/repo/data"           # the volume, mounted where the repo code expects data/
SMOKE_FILE = "smoke.json"     # the smoke test's measured timing, read by --full

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # A12's requirements.txt pins + what the release imports that Colab preinstalls (transformers at the release's
    # pin, tqdm, packaging). torch 2.5.1 from PyPI is the CUDA 12.4 build.
    .uv_pip_install("torch==2.5.1", "torchaudio==2.5.1", "einops==0.8.0", "einx==0.4.3", "huggingface_hub>=0.28.1,<1.0",
                    "hydra-core==1.3.2", "librosa==1.0.0", "matplotlib==3.11.2", "munch==4.0.0", "numpy==2.5.3",
                    "omegaconf==2.3.1", "PyYAML==6.0.3", "scipy==1.18.1", "soundfile==0.14.0",
                    "vector-quantize-pytorch==1.14.24", "transformers==4.46.3", "tqdm", "packaging")
    .run_commands(f"git clone -q {SVA_URL} /sva && git -C /sva checkout -q {SVA_COMMIT}")
    .run_commands("python -c \"from huggingface_hub import snapshot_download; "
                  f"snapshot_download('{HF_REPO}', revision='{HF_REV}', local_dir='/sva/pretrained_checkpoints')\"")
    .env({"HF_HOME": "/cache/hf", "PYTHONPATH": "/repo", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(REPO / "shared", "/repo/shared", ignore=["**/__pycache__", "eval/reports", "tests"])
    .add_local_dir(REPO / "systems/a_common", "/repo/systems/a_common", ignore=["**/__pycache__", "tests"])
    .add_local_dir(REPO / f"systems/{SID}", f"/repo/systems/{SID}", ignore=["**/__pycache__", "*.ipynb"])
)
app = modal.App("ksa-a12")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("ksa-hf-cache", create_if_missing=True)


def _prepare():
    """Point the code's default StreamVoiceAnon folder (data/a_agent/StreamVoiceAnon) at the copy in the image."""
    link = Path(DATA, "a_agent", "StreamVoiceAnon")
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        try:
            link.symlink_to("/sva")
        except FileExistsError:
            pass


def _run(cmd: list[str]) -> int:
    """Run a command in /repo, stream its output, commit the volume every 5 min so finished clips survive a stop."""
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            try:
                vol.commit()
            except Exception as e:  # a failed background commit is retried 5 min later
                print("volume commit failed:", e, flush=True)

    t = threading.Thread(target=committer, daemon=True)
    t.start()
    print("$", " ".join(cmd), flush=True)
    try:
        rc = subprocess.run(cmd, cwd="/repo").returncode
    finally:
        stop.set()
        vol.commit()
    return rc


GPU_KW = dict(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=TIMEOUT, retries=0,
              volumes={DATA: vol, "/cache": hf_cache})


@app.function(**GPU_KW)
def smoke_run(n: int = 3) -> dict:
    """3 demo clips into a scratch folder: checks the install and measures speed (RTF) for the estimate."""
    import torch
    _prepare()
    out = f"{DATA}/smoke"
    t0 = time.time()
    rc = _run(["python", f"systems/{SID}/run.py", "--set", "demo_v1", "--limit", str(n), "--out", out,
               "--overwrite"])
    log = json.loads(Path(out, "run_log.json").read_text()) if Path(out, "run_log.json").exists() else []
    audio = sum(r["duration_s"] for r in log)
    proc = sum(r["proc_s"] for r in log)
    res = {"rc": rc, "gpu": torch.cuda.get_device_name(0), "clips": len(log), "audio_s": round(audio, 2),
           "proc_s": round(proc, 2), "rtf": round(proc / audio, 3) if audio else None,
           "wall_s": round(time.time() - t0, 1)}
    Path(DATA, SMOKE_FILE).write_text(json.dumps(res))
    vol.commit()
    return res


@app.function(**GPU_KW)
def run_eval() -> int:
    """GPU 1: demo_v1 + eval_v1 (dev, test) with the system's own runner, as in the Colab notebook."""
    _prepare()
    return _run(["python", f"systems/{SID}/run.py", "--splits", "dev,test", "--out", f"{DATA}/out/results/{SID}"])


@app.function(**GPU_KW)
def run_attacker() -> int:
    """GPU 2: the semi-informed attacker's training set, the command shared.eval.e1_anon_sets builds for A12."""
    _prepare()
    return _run(["python", "-m", "shared.batch", "--system", SID, "--entrypoint",
                 f"systems/{SID}/anonymize.py:anonymize", "--params", "{}", "--sets", "attacker_train_v2"])


# ---------------------------------------------------------------- local side (Kali): upload, estimate, fetch
LOCAL_DIRS = ["khm/clips", "attacker/libri100", "a_agent/streamvoiceanon_refs"]   # under the repo's data/


def _wav_seconds(p: Path) -> float:
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def _workload() -> dict:
    """Seconds of input audio per GPU job, from the manifests (+ the WAV headers where the manifest has no duration)."""
    def secs(rows):
        return sum(_wav_seconds(REPO / r["path"]) for r in rows)
    demo = list(csv.DictReader(open(REPO / "shared/sets/demo_v1.csv")))
    ev = [r for r in csv.DictReader(open(REPO / "shared/sets/eval_v1/utts.csv")) if r["split"] in ("dev", "test")]
    att = list(csv.DictReader(open(REPO / "shared/sets/attacker_train_v2.csv")))
    return {"eval": {"clips": len(demo) + len(ev), "audio_s": secs(demo) + secs(ev)},
            "attacker": {"clips": len(att), "audio_s": secs(att)}}


def _remote_names(path: str) -> set[str]:
    try:
        return {Path(e.path).name for e in vol.listdir(path)}
    except Exception:
        return set()


def upload_data():
    refs_csv = REPO / "data/a_agent/streamvoiceanon_refs/refs.csv"
    if not refs_csv.exists():
        raise SystemExit("data/a_agent/streamvoiceanon_refs/refs.csv missing: run build_refs.py first")
    with vol.batch_upload(force=True) as b:
        for d in LOCAL_DIRS:
            src = REPO / "data" / d
            have = _remote_names(d)
            files = [p for p in src.rglob("*") if p.is_file() and p.name not in have]
            for p in files:
                b.put_file(str(p), f"{d}/{p.relative_to(src)}")
            print(f"{d}: {len(files)} new files to upload ({len(have)} already there)")
        b.put_file(str(refs_csv), "a_agent/streamvoiceanon_refs/refs.csv")


def _read(path: str) -> bytes:
    return b"".join(vol.read_file(path))


def fetch_outputs():
    """Volume → the repo's results/<id>/ and data/attacker/anon/<id>/ with `modal volume get` (parallel; reading the
    files one by one through the Python API took ~3 s per file on 2026-11-12, `volume get` ~60 s for all 1,405).
    Files already here are kept (cp -n)."""
    import shutil
    import tempfile
    modal_cli = shutil.which("modal") or str(Path(os.sys.executable).with_name("modal"))
    pairs = [(f"out/results/{SID}", REPO / "results" / SID), (f"attacker/anon/{SID}", REPO / "data/attacker/anon" / SID)]
    for remote, local in pairs:
        with tempfile.TemporaryDirectory(dir=REPO / "data") as tmp:
            subprocess.run([modal_cli, "volume", "get", VOL_NAME, remote, tmp], check=True)
            local.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-rn", f"{tmp}/{SID}/.", str(local)], check=True)
        print(f"{remote} → {local}: {sum(1 for _ in local.rglob('*.wav'))} wav files here")


def estimate() -> dict:
    try:
        s = json.loads(_read(SMOKE_FILE))
    except Exception:
        raise SystemExit("no smoke result on the volume: run --smoke first")
    if not s.get("rtf"):
        raise SystemExit(f"smoke test did not produce a timing: {s}")
    w = _workload()
    jobs = {}
    for k, v in w.items():
        sec = v["audio_s"] * s["rtf"] + STARTUP_S
        jobs[k] = {**v, "gpu_s": sec, "usd": sec * PER_SECOND}
    total = sum(j["usd"] for j in jobs.values())
    print(f"Smoke ({s['gpu']}): {s['clips']} clips, {s['audio_s']} s audio in {s['proc_s']} s → RTF {s['rtf']}")
    for k, j in jobs.items():
        print(f"  {k:9s} {j['clips']:5d} clips, {j['audio_s'] / 3600:.2f} h audio → ~{j['gpu_s'] / 3600:.2f} h "
              f"on 1 × {GPU} ≈ ${j['usd']:.2f}")
    worst = 2 * TIMEOUT * PER_SECOND
    print(f"Estimate: ≈ ${total:.2f} in ~{max(j['gpu_s'] for j in jobs.values()) / 3600:.1f} h wall time "
          f"(2 GPUs in parallel) [estimate]. Hard cap: 2 × {TIMEOUT // 3600} h = ${worst:.2f}.")
    if any(j["gpu_s"] > TIMEOUT * 0.9 for j in jobs.values()):
        print("WARNING: a job may hit the timeout; it would stop and a rerun continues where it stopped.")
    return {"usd": total, "jobs": jobs}


@app.local_entrypoint()
def main(upload: bool = False, smoke: bool = False, full: bool = False, confirm: bool = False, fetch: bool = False):
    if upload:
        upload_data()
    if smoke:
        r = smoke_run.remote()
        print(json.dumps(r, indent=1))
        if r["rc"] != 0:
            raise SystemExit("smoke test failed: read the log above")
    if full:
        estimate()
        if not confirm:
            print("Not started. Add --confirm to run (and put --detach after `modal run` so it keeps going if "
                  "this terminal closes).")
            return
        h1, h2 = run_eval.spawn(), run_attacker.spawn()
        print("started: eval", h1.object_id, "| attacker", h2.object_id, flush=True)
        rc1, rc2 = h1.get(), h2.get()
        print("exit codes: eval", rc1, "| attacker", rc2)
    if fetch:
        fetch_outputs()
