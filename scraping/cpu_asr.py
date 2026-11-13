"""Transcribe ASR packs on a CPU (e.g. the team leader's Mac overnight), exactly like modal_asr.py does on a GPU.

Why (2026-11-13): Modal's spend limit stopped chosen_v1's GPU run at 23 of 30 packs. Same model and settings as
modal_asr.py (Qwen3-ASR-0.6B-Khmer, float32, max 256 new tokens, batches of 32 similar-length pieces, seed 0); CPU
float32 because the model gives garbage on Apple MPS/fp16 (PROGRESS 2026-10). Reads <prefix>/<run>/packs/*.tar from R2,
writes <prefix>/<run>/out/<pack>.json + .csv (the CSV last = done), skips packs that already have text. Then on Kali:
`python -m scraping.asr_import --run <run>` (tags these transcripts "@cpu-<machine>").

    KSA_ASR_PREFIX=khmer-speaker-anonymization/datasets/chosen_v1/asr python scraping/cpu_asr.py --run chosen-2026-11-13
Needs: rclone + R2 keys in the environment (RCLONE_CONFIG_R2_*), torch 2.8.0, qwen-asr 0.0.6, transformers 4.57.6.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

ASR_MODEL = "seanghay/Qwen3-ASR-0.6B-Khmer"
BATCH = 32
PREFIX = os.environ.get("KSA_ASR_PREFIX", "khmer-speaker-anonymization/datasets/scraped_v1/asr")


def rc(*args: str, capture: bool = False) -> str:
    p = subprocess.run(["rclone", *args], check=True, capture_output=capture, text=True)
    return p.stdout if capture else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--machine", default=os.environ.get("KSA_CPU_NAME", f"{platform.node()} CPU"))
    a = ap.parse_args()
    base = f"r2:{os.environ['R2_BUCKET']}/{PREFIX}/{a.run}"
    packs = sorted(x.removesuffix(".tar") for x in rc("lsf", f"{base}/packs/", capture=True).split() if x.endswith(".tar"))
    done = {x.removesuffix(".csv") for x in rc("lsf", f"{base}/out/", capture=True).split() if x.endswith(".csv")}
    todo = [p for p in packs if p not in done]
    print(f"{len(packs)} packs, {len(done)} with text, {len(todo)} to transcribe on {a.machine}", flush=True)
    if not todo:
        return
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel
    t0 = time.time()
    model = Qwen3ASRModel.from_pretrained(ASR_MODEL, dtype=torch.float32, device_map="cpu",
                                          max_inference_batch_size=BATCH, max_new_tokens=256)
    load_s = time.time() - t0
    for name in todo:
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            rc("copy", f"{base}/packs/{name}.tar", tmp)
            pieces = []
            with tarfile.open(Path(tmp) / f"{name}.tar") as tar:
                for m in tar.getmembers():
                    wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                    pieces.append((m.name.removesuffix(".flac"), wav, sr))
            t1 = time.time()
            pieces.sort(key=lambda p: len(p[1]))
            rows = []
            for i in range(0, len(pieces), BATCH):
                batch = pieces[i:i + BATCH]
                torch.manual_seed(0)
                res = model.transcribe(audio=[(w, sr) for _, w, sr in batch])
                rows += [(cid, r.text.strip()) for (cid, _, _), r in zip(batch, res)]
                if (i // BATCH) % 10 == 0:
                    print(f"  {name}: {i + len(batch)}/{len(pieces)} pieces, {time.time() - t1:.0f} s", flush=True)
            t2 = time.time()
            audio = round(sum(len(p[1]) / p[2] for p in pieces), 1)
            stats = {"pack": name, "pieces": len(rows), "audio_s": audio, "download_decode_s": round(t1 - t0, 1),
                     "asr_s": round(t2 - t1, 1), "model_load_s": round(load_s, 1), "gpu": a.machine,
                     "batch": BATCH, "model": ASR_MODEL}
            (Path(tmp) / f"{name}.json").write_text(json.dumps(stats))
            with open(Path(tmp) / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["clip_id", "transcript_asr"])
                w.writerows(rows)
            rc("copyto", str(Path(tmp) / f"{name}.json"), f"{base}/out/{name}.json")
            rc("copyto", str(Path(tmp) / f"{name}.csv"), f"{base}/out/{name}.csv")     # last = done
            print(f"{name}: {len(rows)} pieces, {audio / 3600:.2f} h, ASR {t2 - t1:.0f} s "
                  f"({audio / max(t2 - t1, 1):.1f}x real time) on {a.machine}", flush=True)


if __name__ == "__main__":
    main()
