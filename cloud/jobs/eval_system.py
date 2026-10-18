"""Run one system on the Khmer eval sets and evaluate it, on a Modal T4 (cloud/README.md §3, step 2).

For one --system it:
  1. downloads r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/khm (the eval + demo clips) and the
     system's own data folders (target pool, checkpoints) from R2 with lab.storage;
  2. runs `shared.batch` in the system's venv (systems/<code>/requirements.txt), then `shared.eval.run`
     in the eval venv (shared/eval/requirements.txt), exactly as on the Mac (shared/README.md steps 1-2);
  3. uploads results/<id>/eval_audio/ to r2:.../runs/<id>/eval_audio/ and returns metrics.json.
The two venvs are separate because their pins clash (torch 2.5.1 for kNN-VC, 2.8.0 for the harness).

Only systems that run through shared.batch (Track B) are listed in SYSTEMS. Track A systems log in
systems/a_common/runner.py's list format, which shared.batch refuses to overwrite. `<id>_v2` entries are
the pending eval_v2-label re-runs of the gender-dependent systems (systems/b_common/v2_reruns.sh), run
from scratch here instead of forked: outputs are seeded by utt_id + gender, so they come out the same.

Before a run (checked by the Prefect flow before it asks for approval, so a refusal costs $0):
  * every R2 folder in the system's `data` must exist. Pools go up per system (SETUP_GUIDE.md §2):
        rclone copy -P data/b_agent/ddd_pool r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/pools/ddd_pool
  * runs/<id>/eval_audio/ must be empty, unless overwrite=True. The 19 headline systems already have
    their Mac outputs there: they are the evidence behind metrics.json in git, so they are never replaced
    by accident.

Known differences from the Mac runs (read before comparing numbers):
  * The harness and the kNN-VC systems run on CPU (shared/eval/models.py, device="cpu"), so the T4 is
    mostly idle; UTMOSv2 runs on CPU here instead of MPS, which moves single clips by ~0.2
    (shared/README.md, known limitations): compare `utmos` only with this run's `utmos_original`.
  * eer_semi is carried over from the metrics.json in git (shared.eval.run keeps it); it was measured on
    the Mac's outputs, not on this run's. `shared.eval.attacker` is not run here.
  * results/original/eval_cache is rebuilt in every run (its keys hold file mtimes, which a download
    changes), which is most of the evaluation time.

Run (on the server, from the repo root, in lab-runtime's venv; needs the Modal secret `r2`):
    ~/projects/lab-runtime/.venv/bin/modal run cloud/jobs/eval_system.py --system b_km_mcadams_tuned_v2
    ... --limit 5            smoke test: 5 utts per set, demo similarity only, nothing uploaded
Normally it runs through the Prefect flow in cloud/flows/eval_system.py, which asks for approval first.

Cost (modal.com/pricing, T4 $0.000164/s ≈ $0.59/h, as in lab.notify): not measured yet. The flow's
estimate assumes Modal's CPUs are half as fast as the M3 Pro; a 0.16-RTF system (B1) ≈ 70 min ≈ $0.70
of GPU time. The 4 CPU cores and 16 GiB reserved below add about half again (cpu_ram_fraction()).
The 4 h timeout caps one run at ~$2.40 of GPU time.
"""

import os
import sys
from pathlib import Path

import modal

PROJECT = "khmer-speaker-anonymization"
GPU = "T4"
CPU = 4.0  # physical cores; the harness and the kNN-VC systems are CPU-bound
MEMORY_MB = 16 * 1024  # eval loads ECAPA + Qwen3-ASR-0.6B (fp32) + UTMOSv2 in one process
TIMEOUT = 4 * 3600  # a hard stop so a hung run can't bill for long
UV_VERSION = "0.13.0"  # the server's uv
BOTO3_VERSION = "1.43.112"
SRC = "/opt/ksa"  # the repo inside the container (code, shared/sets, results/*/metrics.json)
WORK = "/root/ksa"  # writable copy of SRC where the run happens
CACHE = "/cache"  # Modal volume: Hugging Face + torch hub downloads, kept between runs

# Modal per-second CPU and memory prices (modal.com/pricing). [verify] before relying on them.
CPU_PRICE_PER_CORE_SECOND = 0.0000131
MEMORY_PRICE_PER_GIB_SECOND = 0.00000222
GPU_PRICE_PER_SECOND = 0.000164  # T4, same as lab.notify.GPU_PRICE_PER_SECOND

if modal.is_local():
    REPO = Path(__file__).resolve().parents[2]
    # lab.storage / lab.notify live in lab-runtime, which is not a package: put it on the path.
    sys.path.insert(0, os.environ.get("LAB_RUNTIME", str(Path.home() / "projects" / "lab-runtime")))
    from lab.notify import load_env

    load_env(REPO / ".env")  # R2 keys for the pre-checks (lab-runtime's .env is read by lab.notify)
else:
    REPO = Path(SRC)  # image definitions are re-read in the container, but nothing is uploaded from there

# Third-party code that holds no weights: cloned into the image (systems/<code>/README.md pins the commit).
KNNVC = ("https://github.com/bshall/knn-vc", "c616845c4e309e24d5927f15adbdf277a3d65358", "data/b_agent/knn-vc")

# Repo path (as the system's code expects it) → R2 path under <project>/datasets/. A path may be a file.
KM_POOL = {"data/b_agent/ddd_pool": "pools/ddd_pool", "data/b_agent/knnvc_pool_ddd": "pools/knnvc_pool_ddd"}
EN_POOL = {
    "data/a_agent/LibriSpeech/SPEAKERS.TXT": "raw/librispeech/SPEAKERS.TXT",  # the only file the en pool reads
    "data/a_agent/knnvc_pool_testclean": "pools/knnvc_pool_testclean",
}
SSLSAS = {"data/b_agent/SSL-SAS": "pools/SSL-SAS", "data/b_agent/sslsas": "pools/sslsas"}
PRIVATE = {
    "data/b_agent/private_knnvc": "pools/private_knnvc",  # authors' repo + v1.0.0 checkpoints
    "data/b_agent/private_knnvc_km": "pools/private_knnvc_km",
    "data/b_agent/ddd_pool": "pools/ddd_pool",
}

# system id → code folder (= venv), params, data, clones, sets, and the eval_v1 RTF measured on the Mac
# (results/<id>/run_log.json). Params and sets are the ones that produced the current metrics.json.
SYSTEMS = {
    "b_km_knnvc_kmpool": dict(
        code="b_km_knnvc_kmpool", params={"pool": "km", "selection": "random"},
        data=KM_POOL, clones=[KNNVC], rtf=0.16),
    "b_km_knnvc_kmpool_samegender": dict(
        code="b_km_knnvc_kmpool", params={"pool": "km", "selection": "same_gender"},
        data=KM_POOL, clones=[KNNVC], rtf=0.16),
    "b_en_knnvc_samegender": dict(
        code="b_km_knnvc_kmpool", params={"pool": "en", "selection": "same_gender"},
        data=EN_POOL, clones=[KNNVC], rtf=0.14),
    "b_km_sslsas_kmpool": dict(
        code="b_km_sslsas", params={"pool": "km", "vocoder": "libritts"}, data=SSLSAS, rtf=0.12),
    "b_km_sslsas_multilan_kmpool": dict(
        code="b_km_sslsas", params={"pool": "km", "vocoder": "multilan"}, data=SSLSAS, rtf=0.12),
    "b_en_sslsas": dict(
        code="b_km_sslsas", params={"pool": "en", "vocoder": "libritts"}, data=SSLSAS, rtf=0.12),
    "b_km_private_knnvc": dict(
        code="b_km_private_knnvc", params={"predictors": "km"}, data=PRIVATE, rtf=0.24),
    "b_km_private_knnvc_enpred": dict(
        code="b_km_private_knnvc", params={"predictors": "en"}, data=PRIVATE, rtf=0.37),
    "b_km_mcadams_tuned": dict(
        code="b_km_mcadams_tuned", params={"alpha_low": 0.5, "alpha_high": 0.9},
        sets="demo_v2,eval_v2", rtf=0.013),
    "b_km_asr_tts": dict(code="b_km_asr_tts", params={}, rtf=0.86),
}
for _id in ("b_km_knnvc_kmpool_samegender", "b_en_knnvc_samegender", "b_km_private_knnvc",
            "b_km_private_knnvc_enpred", "b_km_sslsas_kmpool", "b_km_sslsas_multilan_kmpool", "b_en_sslsas"):
    _v2 = dict(SYSTEMS[_id], sets="demo_v2,eval_v2")
    if _v2["code"] == "b_km_sslsas":  # SSL-SAS reads its pseudo-speaker file per label set
        _v2["params"] = {**_v2["params"], "labels": "eval_v2"}
    SYSTEMS[f"{_id}_v2"] = _v2
for _spec in SYSTEMS.values():
    _spec.setdefault("data", {})
    _spec.setdefault("clones", [])
    _spec.setdefault("sets", "demo_v1,eval_v1")
    _spec["entrypoint"] = f"systems/{_spec['code']}/anonymize.py:anonymize"


def spec(system: str) -> dict:
    if system not in SYSTEMS:
        raise ValueError(f"{system!r} has no entry in SYSTEMS (cloud/jobs/eval_system.py); known: {sorted(SYSTEMS)}")
    return SYSTEMS[system]


def cpu_ram_fraction() -> float:
    """CPU + memory cost as a fraction of the GPU cost (lab.notify's estimates count the GPU only)."""
    per_second = CPU * CPU_PRICE_PER_CORE_SECOND + MEMORY_MB / 1024 * MEMORY_PRICE_PER_GIB_SECOND
    return per_second / GPU_PRICE_PER_SECOND


# ------------------------------------------------------------------ R2 checks (run on the server, $0)

def dataset_key(*parts: str) -> str:
    from lab import storage

    return storage.r2_key(PROJECT, "datasets", *parts)


def eval_audio_key(system: str, *parts: str) -> str:
    from lab import storage

    return storage.r2_key(PROJECT, "runs", system, "eval_audio", *parts)


def _exists(path: str) -> bool:
    """A non-empty R2 "folder" `path/`, or an object named exactly `path`."""
    from lab import storage

    page = storage.client().list_objects_v2(Bucket=storage.bucket(), Prefix=path + "/", MaxKeys=1)
    return page.get("KeyCount", 0) > 0 or storage.exists(path)


def missing_inputs(system: str) -> list[str]:
    """R2 paths this system needs that don't exist yet (rclone-style, for the error message)."""
    from lab import storage

    keys = [dataset_key("khm")] + [dataset_key(r2) for r2 in spec(system)["data"].values()]
    return [f"r2:{storage.bucket()}/{k}" for k in keys if not _exists(k)]


def has_eval_audio(system: str) -> bool:
    return _exists(eval_audio_key(system))


# ------------------------------------------------------------------ image

def venv_commands(code: str) -> list[str]:
    venv = f"/opt/venvs/{code}"
    return [f'uv venv --python "$(which python)" {venv}',
            f"uv pip install --python {venv}/bin/python -r /opt/req/{code}.txt"]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")  # git: pip installs from git (utmosv2, kfa); gcc: pyworld
    .uv_pip_install(f"boto3=={BOTO3_VERSION}", f"uv=={UV_VERSION}")
    .env({"UV_PYTHON_DOWNLOADS": "never", "UV_LINK_MODE": "copy"})
    .add_local_file(REPO / "shared/eval/requirements.txt", "/opt/req/eval.txt", copy=True)
    .run_commands(*venv_commands("eval"))
)
# One venv per code folder, one layer each, so changing one system's pins rebuilds only its layer.
for _code in sorted({s["code"] for s in SYSTEMS.values()}):
    image = image.add_local_file(
        REPO / "systems" / _code / "requirements.txt", f"/opt/req/{_code}.txt", copy=True
    ).run_commands(*venv_commands(_code))
for _url, _commit, _dest in sorted({c for s in SYSTEMS.values() for c in s["clones"]}):
    _name = Path(_dest).name
    image = image.run_commands(f"git clone {_url} /opt/clones/{_name} && git -C /opt/clones/{_name} checkout {_commit}")
image = (
    image.env({
        "HF_HOME": f"{CACHE}/hf",
        "TORCH_HOME": f"{CACHE}/torch",
        "OMP_NUM_THREADS": str(int(CPU)),  # torch would otherwise use every host core
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_python_source("lab")
    # Code, sets and metrics only. Never the heavy or secret files.
    .add_local_dir(
        REPO,
        SRC,
        ignore=[".git", ".env", ".venv", ".venvs", "data", "results/*/eval_audio", "results/*/eval_cache",
                "results/*/sweep", "results/a_sanity_libri", "**/__pycache__", "**/.DS_Store", "wandb"],
    )
)

app = modal.App("ksa-eval")
hf_cache = modal.Volume.from_name("ksa-hf-cache", create_if_missing=True)


# retries=0: a failed run stops and bills once. The human runs it again (with a new approval);
# the model downloads are kept in the volume, everything else is redone.
@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MB,
    secrets=[modal.Secret.from_name("r2")],
    volumes={CACHE: hf_cache},
    timeout=TIMEOUT,
    retries=0,
)
def eval_system(system: str, overwrite: bool = False, limit: int = 0) -> dict:
    import json
    import shutil
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    from lab import storage

    s = spec(system)
    if not limit and not overwrite and has_eval_audio(system):  # the flow checked too; this covers `modal run`
        raise RuntimeError(f"r2:{storage.bucket()}/{eval_audio_key(system)}/ exists; pass overwrite=True to replace it")
    t = {"start": time.time()}

    # Writable copy of the repo, with results/ cut down to this system + the reference row.
    def only_needed_results(folder, names):
        return [n for n in names if n not in (system, "original")] if Path(folder) == Path(SRC, "results") else []

    work = Path(WORK)
    shutil.copytree(SRC, work, ignore=only_needed_results, dirs_exist_ok=True)

    def download_tree(prefix: str, dest: Path) -> int:
        keys = [k for k in storage.list_keys(prefix) if k == prefix or k.startswith(prefix + "/")]
        if not keys:
            raise FileNotFoundError(f"nothing in r2:{storage.bucket()}/{prefix}")
        targets = [dest if k == prefix else dest / k.removeprefix(prefix + "/") for k in keys]
        with ThreadPoolExecutor(16) as pool:  # boto3 clients are thread-safe
            list(pool.map(storage.download, keys, targets))
        return len(keys)

    n = download_tree(dataset_key("khm"), work / "data" / "khm")
    print(f"datasets/khm: {n} files")
    for local, r2 in s["data"].items():
        n = download_tree(dataset_key(r2), work / local)
        print(f"datasets/{r2}: {n} files → {local}")
    for _, _, dest in s["clones"]:
        (work / dest).parent.mkdir(parents=True, exist_ok=True)
        (work / dest).symlink_to(f"/opt/clones/{Path(dest).name}")
    t["downloaded"] = time.time()

    def run(cmd: list[str]) -> None:
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=work, check=True)

    batch = [f"/opt/venvs/{s['code']}/bin/python", "-m", "shared.batch", "--system", system,
             "--entrypoint", s["entrypoint"], "--params", json.dumps(s["params"]), "--sets", s["sets"]]
    run(batch + (["--limit", str(limit)] if limit else []))
    t["batch"] = time.time()
    evaluate = ["/opt/venvs/eval/bin/python", "-m", "shared.eval.run", "--system", system]
    run(evaluate + (["--metrics", "demo", "--allow-partial"] if limit else []))  # smoke: ECAPA only
    t["eval"] = time.time()
    hf_cache.commit()  # keep the model downloads for the next run

    out = work / "results" / system
    eval_audio = f"r2:{storage.bucket()}/{eval_audio_key(system)}/"
    files = sorted((out / "eval_audio").glob("*.wav"))
    if limit:
        eval_audio, uploaded = None, 0  # a smoke test never writes to R2
    else:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda f: storage.upload(f, eval_audio_key(system, f.name)), files))
        uploaded = len(files)
    t["uploaded"] = time.time()

    run_log = json.loads((out / "run_log.json").read_text())
    # Plain Python types only: the result is unpickled on the server, which has no torch.
    return {
        "system": system,
        "metrics": json.loads((out / "metrics.json").read_text()),
        "run_log": run_log,
        "failed_utts": {k: v.get("failed", 0) for k, v in run_log["sets"].items()},
        "eval_audio": eval_audio,
        "eval_audio_files": uploaded,
        "seconds": {k: round(t[k] - t[p]) for p, k in zip(t, list(t)[1:])},
    }


def summary(result: dict) -> str:
    """One line of headline numbers for Telegram and the flow log."""
    m = result["metrics"]
    line = (f"EER ignorant {m.get('eer_ignorant')} / lazy {m.get('eer_lazy')} / semi {m.get('eer_semi')} (kept), "
            f"CER {m.get('cer')} (orig {m.get('cer_original')}), UTMOS {m.get('utmos')} (orig {m.get('utmos_original')})")
    failed = sum(result["failed_utts"].values())
    return line + (f"\n{failed} utts failed (run_log.json)" if failed else "") + f"\n{result['eval_audio'] or 'not uploaded (smoke test)'}"


@app.local_entrypoint()
def main(system: str, overwrite: bool = False, limit: int = 0):
    import json

    from lab.notify import notify_job  # here, not at the top: containers don't need it

    if missing := missing_inputs(system):
        sys.exit("missing in R2 (upload first, cloud/SETUP_GUIDE.md §2):\n  " + "\n  ".join(missing))
    with notify_job(f"eval {system}" + (f" (smoke, {limit} utts)" if limit else ""), gpu=GPU) as job:
        result = eval_system.remote(system=system, overwrite=overwrite, limit=limit)
        job.note = summary(result)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(summary(result), result["seconds"], sep="\n")
