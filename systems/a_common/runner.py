"""Shared helpers for Track A systems (AGENT-A): audio I/O, input-set discovery, batch runner.

Every Track A system exposes `anonymize(in_wav, out_wav, **params)` and calls `run_cli(...)`
from its own `run.py`. The runner:
  1. reads the input sets: by default AGENT-B's `shared/sets/demo_v1.csv` (listening) and
     `shared/sets/eval_v1/utts.csv` (EER/CER), TASKS.md §1.5. Falls back to the 4 interim SLR42
     clips in `notebooks/examples/first_week_demo/outputs/orig_*.wav` only if `shared/sets/` does not exist;
  2. anonymizes every utterance (16 kHz mono) into the layout of AGENT-B's `shared/batch.py`:
     `results/<system_id>/audio/<utt_id>.wav` for demo sets (website) and
     `results/<system_id>/eval_audio/<utt_id>.wav` for eval sets (read by `shared.eval.run`);
  3. measures the real-time factor (RTF) and writes `results/<system_id>/system.json` + `run_log.json`
     (the log is merged across runs, keyed by utt_id).

Input audio is loaded with AGENT-B's `shared.io.load_audio` (16 kHz mono, loudness-normalized), so
all systems see identical input. The local fallback is only used when `shared/io.py` is absent.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
SR = 16000
SETS = REPO / "shared" / "sets"
DEFAULT_SETS = ["demo_v1", "eval_v1"]
INTERIM_DIR = REPO / "notebooks" / "examples" / "first_week_demo" / "outputs"

if (REPO / "shared" / "io.py").exists():
    sys.path.insert(0, str(REPO))
    from shared.io import load_audio as _shared_load  # noqa: E402
else:
    _shared_load = None


# ---------------------------------------------------------------- audio I/O

def load_16k_mono(path):
    """Load audio as float32 mono at 16 kHz with the shared conventions (shared/io.py, AGENT-B)."""
    if _shared_load is not None:
        return np.asarray(_shared_load(str(path)), dtype=np.float32)
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        wav = scipy.signal.resample_poly(wav, SR // g, sr // g)
    return wav.astype(np.float32)


def write_16k(path, wav, peak=0.95, mode="peak"):
    """Write 16-bit PCM, 16 kHz mono.

    mode="peak":  scale so the maximum is exactly `peak` (what the VPC 2024 B2 script does).
    mode="limit": keep the system's own output level, only scale down if it would exceed `peak`.
    """
    wav = np.asarray(wav, dtype=np.float64).squeeze()
    m = np.abs(wav).max() + 1e-9
    if mode == "peak" or m > peak:
        wav = peak * wav / m
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.astype(np.float32), SR, subtype="PCM_16")


def stable_seed(text):
    """Deterministic 32-bit seed from a string (same as VPC 2024 `hash_textstring`)."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def audio_seed(wav):
    """Deterministic seed from audio content: used when no utt/speaker id is given (live demo)."""
    return int(hashlib.sha256(np.asarray(wav, dtype=np.float32).tobytes()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- input sets

def _set_csv(name):
    """'demo_v1' → shared/sets/demo_v1.csv, 'eval_v1' → shared/sets/eval_v1/utts.csv, or a CSV path."""
    p = Path(name)
    if p.suffix == ".csv":
        return p if p.is_absolute() else (Path.cwd() / p).resolve()
    for cand in (SETS / f"{name}.csv", SETS / name / "utts.csv"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"input set '{name}' not found under {SETS}")


def load_items(set_names=None, splits=None):
    """Return (rows, set_labels). Each row has at least utt_id, path (absolute), speaker, gender.

    splits: optional list like ["test"]: keep only eval rows whose `split` column is in it (demo rows,
    which have no split column, are always kept).
    """
    if set_names is None:
        set_names = DEFAULT_SETS if SETS.exists() else []
    rows, labels, seen = [], [], set()
    for name in set_names:
        csv_path = _set_csv(name)
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["utt_id"] in seen or (splits and "split" in r and r["split"] not in splits):
                    continue
                seen.add(r["utt_id"])
                p = Path(r["path"])
                r["path"] = str(p if p.is_absolute() else REPO / p)
                r["_subdir"] = "audio" if csv_path.stem.startswith("demo") else "eval_audio"
                rows.append(r)
        labels.append(str(csv_path.relative_to(REPO)) if csv_path.is_relative_to(REPO) else str(csv_path))
    if rows:
        return rows, labels
    # interim set (before AGENT-B's B0a): the 4 anonymized SLR42 trial clips of the demo
    stems = sorted({p.name.split("_", 1)[1] for p in INTERIM_DIR.glob("knnvc_*.wav")})
    for stem in stems:  # e.g. khm_7548_0018883571.wav
        rows.append({"utt_id": Path(stem).stem, "path": str(INTERIM_DIR / f"orig_{stem}"),
                     "speaker": stem.split("_")[1], "gender": "", "dataset": "slr42", "_subdir": "audio"})
    return rows, ["interim: notebooks/examples/first_week_demo/outputs/orig_* (SLR42, 4 clips)"]


# ---------------------------------------------------------------- batch runner

def run_cli(system_card, anonymize, setup=None, extra_args=None):
    """Batch-anonymize the input sets and write results/<id>/{audio/, system.json, run_log.json}.

    system_card: dict following TASKS.md §1.3 (rtf / device_tested / input_sets are filled in here)
    anonymize:   callable(in_wav, out_wav, item=dict, args=Namespace) -> dict of per-utt info
    setup:       optional callable(args) -> None, run once before the loop (e.g. load models)
    extra_args:  optional callable(argparse.ArgumentParser) -> None
    """
    ap = argparse.ArgumentParser(description=f"Run {system_card['id']} on Khmer sets")
    ap.add_argument("--set", action="append", dest="sets",
                    help="set name (demo_v1, eval_v1) or CSV path; repeatable (default: demo_v1 + eval_v1)")
    ap.add_argument("--splits", default="dev,test",
                    help="eval_v1 splits to process (default dev,test; the headline metrics use test)")
    ap.add_argument("--out", default=str(REPO / "results" / system_card["id"]))
    ap.add_argument("--limit", type=int, default=None, help="only the first N utterances")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--prune", action="store_true",
                    help="delete audio/<utt>.wav files whose utt_id is in none of the given sets")
    if extra_args:
        extra_args(ap)
    args = ap.parse_args()

    items, set_labels = load_items(args.sets, args.splits.split(","))
    out = Path(args.out)

    def dst_of(it):
        return out / it["_subdir"] / f"{it['utt_id']}.wav"

    if args.prune:
        keep = {dst_of(it) for it in items}
        stale = [p for d in ("audio", "eval_audio") for p in (out / d).glob("*.wav") if p not in keep]
        for p in stale:
            p.unlink()
        print(f"pruned {len(stale)} stale files")
    if args.limit:
        items = items[: args.limit]
    todo = [it for it in items if args.overwrite or not dst_of(it).exists()]
    print(f"{len(items)} utterances in {set_labels}, {len(todo)} to process")

    if todo and setup:
        setup(args)
    if todo:  # untimed warm-up (JIT compilation, model caches) so RTF reflects steady state
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            anonymize(todo[0]["path"], str(Path(tmp) / "warmup.wav"), item=todo[0], args=args)

    log_path = out / "run_log.json"
    log = {}
    if log_path.exists() and not args.prune:
        log = {r["utt_id"]: r for r in json.loads(log_path.read_text())}
    elif log_path.exists():
        keep = {it["utt_id"] for it in items}
        log = {r["utt_id"]: r for r in json.loads(log_path.read_text()) if r["utt_id"] in keep}
    total_audio, total_proc = 0.0, 0.0
    for i, item in enumerate(todo, 1):
        dst = dst_of(item)
        dst.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        info = anonymize(item["path"], str(dst), item=item, args=args) or {}
        dt = time.perf_counter() - t0
        dur = sf.info(item["path"]).duration
        total_audio, total_proc = total_audio + dur, total_proc + dt
        log[item["utt_id"]] = {"utt_id": item["utt_id"], "speaker": item.get("speaker", ""),
                               "duration_s": round(dur, 3), "proc_s": round(dt, 3), **info}
        if i % 25 == 0 or i == len(todo) or len(todo) <= 30:
            print(f"[{i}/{len(todo)}] {item['utt_id']}  {dur:.1f}s audio in {dt:.2f}s  {info}", flush=True)

    card = dict(system_card)
    old = out / "system.json"
    prev = json.loads(old.read_text()) if old.exists() else {}
    if total_audio > 0:
        card["rtf"] = round(total_proc / total_audio, 3)
        card["device_tested"] = card.get("device_tested") or f"{platform.machine()} {platform.system()} (CPU)"
    else:  # nothing new was processed: keep the measured RTF (and device, unless the card names one)
        card["rtf"] = prev.get("rtf")
        card["device_tested"] = card.get("device_tested") or prev.get("device_tested")
    card["input_sets"] = set_labels
    card["eval_splits"] = args.splits.split(",")
    card["n_outputs"] = {d: len(list((out / d).glob("*.wav"))) for d in ("audio", "eval_audio")}
    card["date_run"] = time.strftime("%Y-%m-%d") if total_audio > 0 else prev.get("date_run")
    card.pop("input_set", None)
    old.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    log_path.write_text(json.dumps(sorted(log.values(), key=lambda r: r["utt_id"]),
                                   ensure_ascii=False, indent=2) + "\n")
    print(f"Done: {len(todo)} new files in {out}  RTF={card.get('rtf')}  total={card['n_outputs']}")
