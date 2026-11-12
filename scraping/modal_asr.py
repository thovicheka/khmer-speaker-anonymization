"""Transcribe the packed pieces (scraping/asr_pack.py) on Modal GPUs with the same model and settings as Kali.

Run from Kali, in tmux (a paid job: the team leader starts it, never an agent):

    M=~/.venvs/modal/bin/modal
    $M run scraping/modal_asr.py --run 2026-11-06 --check            # ~$0.001: R2 keys found? packs there?
    $M run scraping/modal_asr.py --run 2026-11-06                    # smoke test: pack 0 only (500 pieces)
    $M run scraping/modal_asr.py --run 2026-11-06 --packs all        # prints the cost estimate and stops
    $M run --detach scraping/modal_asr.py --run 2026-11-06 --packs all --confirm   # the full run

What it does per pack: download <prefix>/asr/<run>/packs/pack_NNNNN.tar from our R2 bucket, decode the FLAC pieces,
run Qwen3-ASR-0.6B-Khmer (float32, greedy, max 256 new tokens: the settings in shared/eval/models.py), write
<prefix>/asr/<run>/out/pack_NNNNN.csv (clip_id, text) and .json (timings). A pack whose .csv exists is skipped, so a
rerun never pays twice. Audio only lives in the container's temporary disk and is gone when it stops.

Then on Kali: `python -m scraping.asr_import --run 2026-11-06` (compares with Kali's text, then fills the database).

Settings (environment variables on Kali when you start it):
    KSA_ASR_GPU      L4 (default; ~3.7x the float32 speed of a T4 for ~1.35x the price [estimate]) | T4 | A10G
    KSA_ASR_GPUS     how many GPUs at once (default 8; the free plan's limit applies [verify])
    KSA_MODAL_R2     name of the Modal secret holding the R2 keys (default r2)
Prices (modal.com/pricing, per second) [verify before relying on them]: T4 0.000164, L4 0.000222, A10G 0.000306;
CPU 0.0000131 per core, memory 0.00000222 per GiB.
"""
from __future__ import annotations

import json
import os
import time

import modal

GPU = os.environ.get("KSA_ASR_GPU", "L4")
MAX_GPUS = int(os.environ.get("KSA_ASR_GPUS", "8"))
R2_SECRET = os.environ.get("KSA_MODAL_R2", "r2")
CPU, MEMORY_MB = 2.0, 8 * 1024
GPU_PRICE = {"T4": 0.000164, "L4": 0.000222, "A10G": 0.000306}
PER_SECOND = GPU_PRICE.get(GPU, 0.000306) + CPU * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
PREFIX = os.environ.get("KSA_ASR_PREFIX", "khmer-speaker-anonymization/datasets/scraped_v1/asr")   # chosen_v1: .../chosen_v1/asr
ASR_MODEL = "seanghay/Qwen3-ASR-0.6B-Khmer"   # = shared.eval.models.ASR_MODEL
BATCH = 32
PACK_TIMEOUT = 45 * 60      # one pack (~2,000 pieces, ~4 h of speech) should take minutes; a hung one stops here

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "qwen-asr==0.0.6", "transformers==4.57.6", "accelerate==1.12.0",
                    "soundfile==0.14.0", "numpy<2.4", "boto3==1.43.112")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
)
image = image.env({"KSA_ASR_PREFIX": PREFIX})   # the same folder inside the GPU containers
app = modal.App("ksa-scraped-asr")
hf_cache = modal.Volume.from_name("ksa-hf-cache", create_if_missing=True)


def r2():
    """boto3 client for R2 from the Modal secret. Accepts the key names of our .env and the usual S3 names."""
    import boto3
    env = os.environ

    def first(*names):
        return next((env[n] for n in names if env.get(n)), None)
    endpoint = first("R2_ENDPOINT_URL", "R2_ENDPOINT", "S3_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL")
    account = first("R2_ACCOUNT_ID", "CLOUDFLARE_ACCOUNT_ID")
    if not endpoint and account:
        endpoint = f"https://{account}.r2.cloudflarestorage.com"
    key = first("R2_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID")
    secret = first("R2_SECRET_ACCESS_KEY", "AWS_SECRET_ACCESS_KEY")
    bucket = first("R2_BUCKET", "R2_BUCKET_NAME", "BUCKET") or "cloud-ai-lab"
    if not (endpoint and key and secret):
        names = sorted(n for n in env if any(t in n for t in ("R2", "AWS", "S3", "BUCKET")))
        raise RuntimeError(f"R2 keys not found in the Modal secret '{R2_SECRET}'; key names present: {names}")
    client = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=key, aws_secret_access_key=secret,
                          region_name="auto")
    return client, bucket


def _exists(client, bucket, key) -> bool:
    return client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1).get("KeyCount", 0) > 0


@app.function(image=image, secrets=[modal.Secret.from_name(R2_SECRET)], cpu=1.0, memory=1024, timeout=300)
def list_packs(run: str) -> dict:
    """Packs uploaded for this run, which already have text, and the timings of finished packs."""
    client, bucket = r2()
    found: dict[str, dict] = {}
    for kind in ("packs", "out"):
        token = None
        while True:
            kw = {"Bucket": bucket, "Prefix": f"{PREFIX}/{run}/{kind}/"}
            if token:
                kw["ContinuationToken"] = token
            page = client.list_objects_v2(**kw)
            for o in page.get("Contents", []):
                name = o["Key"].rsplit("/", 1)[1]
                stem, ext = name.rsplit(".", 1)
                found.setdefault(stem, {})[f"{kind}.{ext}"] = o["Size"]
            if not page.get("IsTruncated"):
                break
            token = page["NextContinuationToken"]
    stats = {}
    for stem, f in found.items():
        if "out.json" in f:
            stats[stem] = json.loads(client.get_object(Bucket=bucket, Key=f"{PREFIX}/{run}/out/{stem}.json")["Body"].read())
    return {"packs": sorted(s for s, f in found.items() if "packs.tar" in f),
            "done": sorted(s for s, f in found.items() if "out.csv" in f), "stats": stats,
            "sizes": {s: f["packs.tar"] for s, f in found.items() if "packs.tar" in f}}


@app.cls(image=image, gpu=GPU, cpu=CPU, memory=MEMORY_MB, timeout=PACK_TIMEOUT, max_containers=MAX_GPUS,
         secrets=[modal.Secret.from_name(R2_SECRET)], volumes={"/cache": hf_cache}, scaledown_window=60)
class Transcriber:
    @modal.enter()
    def load(self):
        import torch
        from qwen_asr import Qwen3ASRModel
        t0 = time.time()
        self.model = Qwen3ASRModel.from_pretrained(ASR_MODEL, dtype=torch.float32, device_map="cuda",
                                                   max_inference_batch_size=BATCH, max_new_tokens=256)
        self.load_s = time.time() - t0
        self.device = torch.cuda.get_device_name(0)
        hf_cache.commit()                         # keep the downloaded weights for the next containers

    @modal.method()
    def pack(self, run: str, name: str) -> dict:
        import csv
        import io
        import tarfile

        import soundfile as sf
        import torch
        client, bucket = r2()
        out_key = f"{PREFIX}/{run}/out/{name}"
        if _exists(client, bucket, out_key + ".csv"):
            return {"pack": name, "skipped": True}
        t0 = time.time()
        body = client.get_object(Bucket=bucket, Key=f"{PREFIX}/{run}/packs/{name}.tar")["Body"].read()
        pieces = []
        with tarfile.open(fileobj=io.BytesIO(body)) as tar:
            for m in tar.getmembers():
                wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                pieces.append((m.name.removesuffix(".flac"), wav, sr))
        t1 = time.time()
        pieces.sort(key=lambda p: len(p[1]))          # similar lengths per batch: less padding, faster
        rows = []
        for i in range(0, len(pieces), BATCH):
            batch = pieces[i:i + BATCH]
            torch.manual_seed(0)
            res = self.model.transcribe(audio=[(w, sr) for _, w, sr in batch])
            rows += [(cid, r.text.strip()) for (cid, _, _), r in zip(batch, res)]
        t2 = time.time()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["clip_id", "transcript_asr"])
        w.writerows(rows)
        stats = {"pack": name, "pieces": len(rows), "audio_s": round(sum(len(p[1]) / p[2] for p in pieces), 1),
                 "download_decode_s": round(t1 - t0, 1), "asr_s": round(t2 - t1, 1), "model_load_s": round(self.load_s, 1),
                 "gpu": self.device, "batch": BATCH, "model": ASR_MODEL}
        client.put_object(Bucket=bucket, Key=out_key + ".json", Body=json.dumps(stats).encode())
        client.put_object(Bucket=bucket, Key=out_key + ".csv", Body=buf.getvalue().encode("utf-8"))  # last = done
        return stats


def estimate(stats: dict, todo_hours: float) -> str:
    audio = sum(s["audio_s"] for s in stats.values())
    busy = sum(s["asr_s"] + s["download_decode_s"] for s in stats.values())
    if not audio or not busy:
        return "no finished pack yet: run the smoke test first"
    speed = audio / busy                                   # seconds of speech per second of one container
    gpu_h = todo_hours / speed
    cost = gpu_h * 3600 * PER_SECOND
    wall = gpu_h / MAX_GPUS
    return (f"measured {speed:.1f} s of speech per second on one {GPU}; the {todo_hours:.1f} h left need "
            f"~{gpu_h:.1f} {GPU}-hours ≈ ${cost:.2f} (+ ~1 min model loading per container), "
            f"~{wall * 60:.0f} min with {MAX_GPUS} GPUs at once [estimate from the finished packs]")


@app.local_entrypoint()
def main(run: str, packs: str = "smoke", check: bool = False, confirm: bool = False):
    info = list_packs.remote(run)
    print(f"run {run}: {len(info['packs'])} packs in R2, {len(info['done'])} already have text")
    if check:
        print("R2 keys OK (the listing above worked).")
        return
    if packs == "smoke":
        names = ["pack_00000"]
    elif packs == "all":
        names = info["packs"]
    else:
        names = [f"pack_{int(x):05d}" for x in packs.split(",")]
    todo = [n for n in names if n in info["packs"] and n not in info["done"]]
    missing = [n for n in names if n not in info["packs"]]
    if missing:
        print(f"not in R2 (run asr_pack build first): {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    if not todo:
        print("nothing to do")
        return
    if len(todo) > 1:
        # hours left from the pack sizes: FLAC bytes grow with the length of speech (measured on the finished packs)
        st = info["stats"]
        bytes_per_s = (sum(info["sizes"][n] for n in st) / sum(x["audio_s"] for x in st.values())) if st else 17800.0
        todo_h = sum(info["sizes"][n] for n in todo) / bytes_per_s / 3600
        print(f"{len(todo)} packs, ~{todo_h:.1f} h of speech to transcribe. " + estimate(st, todo_h))
        if not confirm:
            print("Nothing started. Add --confirm to start (a paid run).")
            return
    t0 = time.time()
    total_audio = 0.0
    for r in Transcriber().pack.map([run] * len(todo), todo, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"FAILED: {r}")
            continue
        if r.get("skipped"):
            print(f"{r['pack']}: already done, skipped")
            continue
        total_audio += r["audio_s"]
        print(f"{r['pack']}: {r['pieces']} pieces, {r['audio_s'] / 3600:.2f} h of speech, ASR {r['asr_s']:.0f} s "
              f"({r['audio_s'] / max(r['asr_s'], 1):.1f}x real time), on {r['gpu']}", flush=True)
    mins = (time.time() - t0) / 60
    print(f"DONE: {total_audio / 3600:.2f} h of speech in {mins:.1f} min. "
          f"Next on Kali: python -m scraping.asr_import --run {run}")
