"""Automatic quality check (QC) of the scraped clips: one row of scores per clip, from independent open models.

Step 1 of the automated dataset `scraped_auto_v1` (step 2 = scraping/build_auto_dataset.py, which turns the scores
into tiers, splits and a dataset card). Nothing here changes the scraping database or the exported clips.

Judges (all CPU, all open, downloaded once):
  language   SpeechBrain VoxLingua107 ECAPA language ID       -> lid_km (P(Khmer)), lid_top (best language)
  quality    Microsoft DNSMOS P.835 (ONNX)                     -> dnsmos_sig / dnsmos_bak / dnsmos_ovrl (1-5)
  sound type PANNs CNN14 AudioSet tagger                      -> p_speech, p_music, p_singing
  speaker    WavLM-Base-Plus x-vector (microsoft/wavlm-base-plus-sv): a second voice model, independent of the
             ECAPA that picked the clips -> 512-d embedding per clip (saved; cosine to the speaker centre in step 2)
  pitch      WORLD (pyworld dio + stonemask)                   -> f0_median (Hz), voiced_frac
  text       rules on the Qwen3-ASR transcript                 -> n_chars, khmer_frac, chars_per_s, max_repeat

Run (Kali, inside tmux; resumable: a speaker whose CSV exists is skipped):
    ~/.venvs/ksa-qc/bin/python -m scraping.auto_qc --workers 4 [--speakers S0001,S0002] [--limit 50]
In:  /srv/storage/ksa-data/scraped_v1/clips.csv + clips/   Out: /srv/storage/ksa-data/scraped_auto_v1/qc/<speaker>.{csv,npy}
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

SRC = Path(os.environ.get("KSA_SCRAPED", "/srv/storage/ksa-data/scraped_v1"))
OUT = Path(os.environ.get("KSA_AUTO_OUT", "/srv/storage/ksa-data/scraped_auto_v1")) / "qc"
MODELS = Path(os.environ.get("KSA_QC_MODELS", Path.home() / ".cache" / "ksa-qc"))
DNSMOS_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
SR = 16000
TIMES: dict[str, float] = {}   # seconds spent per judge (speed test: KSA_QC_TIMES=1)
FIELDS = ["clip_id", "duration_s", "lid_km", "lid_top", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl",
          "p_speech", "p_music", "p_singing", "f0_median", "voiced_frac",
          "n_chars", "khmer_frac", "chars_per_s", "max_repeat", "rms_dbfs", "peak", "clip_frac", "snr_p90_p10"]


# ------------------------------------------------------------------ text rules (no model)
def text_scores(text: str, dur: float) -> dict:
    t = "".join(ch for ch in (text or "") if not ch.isspace())
    n = len(t)
    khmer = sum(1 for ch in t if "ក" <= ch <= "៿" or "᧠" <= ch <= "᧿")
    letters = sum(1 for ch in t if unicodedata.category(ch)[0] in "LM")
    # longest run of one repeated 1-6 character unit (ASR loops like "ហើយហើយហើយ...")
    rep = 1
    for k in range(1, 7):
        i = 0
        while i + 2 * k <= n:
            unit, j, r = t[i:i + k], i + k, 1
            while t[j:j + k] == unit:
                r, j = r + 1, j + k
            rep = max(rep, r if k > 1 else (r if r >= 4 else 1))
            i += 1
    return {"n_chars": n, "khmer_frac": round(khmer / letters, 3) if letters else 0.0,
            "chars_per_s": round(n / dur, 2) if dur else 0.0, "max_repeat": rep}


# ------------------------------------------------------------------ models
class Judges:
    def __init__(self, threads: int):
        import torch
        torch.set_num_threads(threads)
        MODELS.mkdir(parents=True, exist_ok=True)
        from speechbrain.inference.classifiers import EncoderClassifier
        self.torch = torch
        self.lid = EncoderClassifier.from_hparams("speechbrain/lang-id-voxlingua107-ecapa",
                                                  savedir=str(MODELS / "lid"), run_opts={"device": "cpu"})
        self.km_index = self.lid.hparams.label_encoder.encode_label("km: Central Khmer")
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.sv_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
        import onnxruntime as ort
        onnx = MODELS / "dnsmos_sig_bak_ovr.onnx"
        if not onnx.exists():
            import requests
            onnx.write_bytes(requests.get(DNSMOS_URL, timeout=120).content)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.dns = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        from panns_inference import AudioTagging, labels
        self.pann = AudioTagging(checkpoint_path=None, device="cpu")
        self.pann_idx = {k: labels.index(k) for k in ("Speech", "Music", "Singing")}

    def lid_scores(self, w):
        out = self.lid.classify_batch(self.torch.from_numpy(w)[None])
        prob = self.torch.softmax(out[0][0], -1)
        return {"lid_km": round(float(prob[self.km_index]), 4), "lid_top": out[3][0].split(":")[0]}

    def dnsmos(self, w):
        # Microsoft DNSMOS P.835 (dnsmos_local.py): 9.01 s windows, 1 s hop, short clips repeated; polyfit calibration
        need = int(9.01 * SR)
        while len(w) < need:
            w = np.concatenate([w, w])
        hops = int(np.floor(len(w) / SR) - 9.01) + 1
        rows = []
        for i in range(max(hops, 1)):
            seg = w[i * SR: i * SR + need]
            if len(seg) < need:
                break
            rows.append(self.dns.run(None, {"input_1": seg.astype(np.float32)[None]})[0][0])
        sig, bak, ovr = np.mean(rows, axis=0)
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return {"dnsmos_sig": round(float(p_sig(sig)), 3), "dnsmos_bak": round(float(p_bak(bak)), 3),
                "dnsmos_ovrl": round(float(p_ovr(ovr)), 3)}

    def tags(self, w):
        import librosa
        w32 = librosa.resample(w, orig_sr=SR, target_sr=32000)
        clip, _ = self.pann.inference(w32[None].astype(np.float32))
        return {f"p_{k.lower()}": round(float(clip[0][i]), 4) for k, i in self.pann_idx.items()}

    def embed(self, w):
        with self.torch.no_grad():
            x = self.sv_fe(w, sampling_rate=SR, return_tensors="pt")
            e = self.sv(**x).embeddings[0]
        return self.torch.nn.functional.normalize(e, dim=-1).numpy().astype(np.float32)


def pitch(w):
    import pyworld
    x = w.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=10.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    v = f0[f0 > 0]
    return {"f0_median": round(float(np.median(v)), 1) if len(v) else 0.0,
            "voiced_frac": round(len(v) / max(len(f0), 1), 3)}


def signal_scores(w) -> dict:
    """Model-free checks: loudness, clipping, and an energy-percentile SNR (90th vs 10th percentile of 25 ms frame
    energies, in dB): a rough noise-floor estimate, not a calibrated SNR."""
    peak = float(np.max(np.abs(w))) if len(w) else 0.0
    rms = float(np.sqrt(np.mean(w ** 2))) if len(w) else 0.0
    n = 400
    fr = w[: len(w) // n * n].reshape(-1, n) if len(w) >= n else w[None]
    e = np.mean(fr ** 2, axis=1) + 1e-12
    snr = 10 * np.log10(np.percentile(e, 90) / np.percentile(e, 10))
    return {"rms_dbfs": round(20 * np.log10(rms + 1e-12), 2), "peak": round(peak, 4),
            "clip_frac": round(float(np.mean(np.abs(w) >= 0.99)), 5), "snr_p90_p10": round(float(snr), 2)}


FAST_FIELDS = ["clip_id", "duration_s", "rms_dbfs", "peak", "clip_frac", "snr_p90_p10", "f0_median", "voiced_frac",
               "n_chars", "khmer_frac", "chars_per_s", "max_repeat"]


def sample_rows(spk: str, rows: list[dict], n: int) -> list[dict]:
    """n clips spread over all of the speaker's videos (round robin, order fixed by a hash of the speaker id)."""
    import hashlib
    import random
    rng = random.Random(int(hashlib.sha256(spk.encode()).hexdigest()[:8], 16))
    by_vid: dict[str, list[dict]] = {}
    for r in rows:
        by_vid.setdefault(r["video_id"], []).append(r)
    queues = []
    for v in sorted(by_vid):
        q = by_vid[v][:]
        rng.shuffle(q)
        queues.append(q)
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop())
    return out


# ------------------------------------------------------------------ per speaker
def run_speaker(spk: str, rows: list[dict], threads: int, limit: int | None, sample: int | None = None,
                fast: bool = False, out: Path | None = None) -> str:
    # `out` is passed explicitly: worker processes are spawned fresh and do not see main()'s change of OUT
    # (bug 2026-11-13: stage 2 wrote nothing because its workers looked in qc/ and skipped every speaker)
    import soundfile as sf
    out = Path(out) if out else OUT
    out_csv, out_npy = out / f"{spk}.csv", out / f"{spk}.npy"
    if out_csv.exists():
        return f"{spk}: exists, skipped"
    rows = sample_rows(spk, rows, sample) if sample else rows
    rows = rows[:limit] if limit else rows
    if fast:
        return run_fast(spk, rows, out_csv)
    j = Judges(threads)
    res, embs, t0 = [], [], time.time()
    for r in rows:
        w, sr = sf.read(SRC / r["path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        assert sr == SR, (r["path"], sr)
        dur = len(w) / SR
        rec = {"clip_id": r["clip_id"], "duration_s": round(dur, 3)}
        for name, fn in (("language", j.lid_scores), ("quality", j.dnsmos), ("music", j.tags), ("pitch", pitch)):
            t1 = time.perf_counter()
            rec.update(fn(w))
            TIMES[name] = TIMES.get(name, 0.0) + time.perf_counter() - t1
        rec.update(text_scores(r.get("transcript_asr", ""), dur))
        rec.update(signal_scores(w))
        t1 = time.perf_counter()
        embs.append(j.embed(w))
        TIMES["speaker"] = TIMES.get("speaker", 0.0) + time.perf_counter() - t1
        res.append(rec)
    tmp = out_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(res)
    np.save(out_npy, np.stack(embs))
    tmp.replace(out_csv)                       # the CSV appears last: its presence means "speaker done"
    audio = sum(x["duration_s"] for x in res)
    if os.environ.get("KSA_QC_TIMES"):
        print("seconds per clip by judge: " + ", ".join(f"{k} {v / len(res):.3f}" for k, v in TIMES.items()), flush=True)
    return f"{spk}:{len(res)} clips, {audio / 3600:.2f} h in {(time.time() - t0) / 60:.1f} min (RTF {(time.time() - t0) / max(audio, 1):.3f})"


def run_fast(spk: str, rows: list[dict], out_csv: Path) -> str:
    """Stage 2: model-free checks on every clip (loudness, clipping, noise floor, pitch, transcript rules)."""
    import soundfile as sf
    res, t0 = [], time.time()
    for r in rows:
        w, sr = sf.read(SRC / r["path"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        dur = len(w) / sr
        rec = {"clip_id": r["clip_id"], "duration_s": round(dur, 3)}
        rec.update(signal_scores(w)); rec.update(pitch(w)); rec.update(text_scores(r.get("transcript_asr", ""), dur))
        res.append(rec)
    tmp = out_csv.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FAST_FIELDS)
        wr.writeheader()
        wr.writerows(res)
    tmp.replace(out_csv)
    return f"{spk}: {len(res)} clips (fast) in {(time.time() - t0) / 60:.1f} min"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speakers", default="")
    ap.add_argument("--limit", type=int, default=None, help="first N clips per speaker (speed test)")
    ap.add_argument("--out", default=None, help="override the output folder (speed tests)")
    ap.add_argument("--sample", type=int, default=None, help="stage 1: N clips per speaker, spread over its videos")
    ap.add_argument("--fast", action="store_true", help="stage 2: model-free checks on every clip -> qc_fast/")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    elif a.fast:
        OUT = OUT.parent / "qc_fast"
    OUT.mkdir(parents=True, exist_ok=True)
    by: dict[str, list[dict]] = {}
    with open(SRC / "clips.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["speaker_id"], []).append(r)
    spks = [s for s in (a.speakers.split(",") if a.speakers else sorted(by)) if s]
    threads = max(1, (os.cpu_count() or 4) // a.workers)
    print(f"{len(spks)} speakers, {sum(len(by[s]) for s in spks)} clips, {a.workers} workers x {threads} threads -> {OUT}",
          flush=True)
    if a.workers == 1:
        for s in spks:
            print(run_speaker(s, by[s], threads, a.limit, a.sample, a.fast, OUT), flush=True)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(run_speaker, s, by[s], threads, a.limit, a.sample, a.fast, OUT): s for s in spks}
        for fu in as_completed(futs):
            try:
                print(time.strftime("[%F %T] ") + fu.result(), flush=True)
            except Exception as e:  # one broken speaker must not stop the others; rerun picks it up
                print(f"[{time.strftime('%F %T')}] {futs[fu]}: FAILED {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
