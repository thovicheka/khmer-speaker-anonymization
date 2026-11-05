"""Send the transcription backlog to a GPU on Modal (step 5 on a GPU, team leader 2026-11-06).

Kali's CPU writes about 170 transcripts an hour (measured 2026-11-05, shared with the other lanes), which is weeks for
the ~90,000 pieces waiting. This file packs those pieces so `scraping/modal_asr.py` can transcribe them on rented GPUs:

    python -m scraping.asr_pack build --run 2026-11-06    # cut the pieces, pack them, upload the packs to R2
    python -m scraping.asr_pack status --run 2026-11-06   # what is packed, uploaded, transcribed, imported

Each pack is a .tar of FLAC files named <clip_id>.flac (16 kHz, 16-bit, loudness-normalised exactly like
transcribe.cut does on Kali), about 2,000 pieces. Pack 0 is the smoke test: 500 pieces, 100 of which Kali has already
transcribed, so the GPU's text can be compared with Kali's before the full run is paid for.

Files (in SCRAPE_DATA_DIR, never in git; the audio goes only to our own R2 bucket):
    asr/<run>/clips.csv            which piece is in which pack (written once, then reused, so a rerun resumes)
    asr/<run>/packs/pack_NNNNN.tar the packs (safe to delete after the import; R2 keeps a copy)
    asr/<run>/IMPORTED             written by asr_import when every pack's text is in the database
R2: <prefix>/asr/<run>/packs/*.tar, and modal_asr.py writes <prefix>/asr/<run>/out/pack_NNNNN.csv (+ .json stats).

While a run is packed but not imported, `transcribe` on Kali skips its pieces (sent_to_modal), so nothing is done twice.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

ASR_DIR = config.DATA_DIR / "asr"
SMOKE_SIZE = 500          # pack 0
SMOKE_CHECK = 100         # pieces in pack 0 that Kali already transcribed (for the comparison)
PACK_SIZE = 2000
CLIP_COLUMNS = ["clip_id", "pack", "dur_s", "check"]


def run_dir(run: str) -> Path:
    return ASR_DIR / run


def pack_name(i: int) -> str:
    return f"pack_{i:05d}"


def remote(run: str, *parts: str) -> str:
    from scraping.backup_r2 import dest
    return "/".join([dest(), "asr", run, *parts])


def plan(con, seed: int = 0) -> list[dict]:
    """Which pieces go into which pack. Pack 0 = smoke test (SMOKE_CHECK already transcribed by Kali + new ones);
    then packs of PACK_SIZE in video order, so most videos are opened by one worker only."""
    from scraping.transcribe import accepted
    segs = accepted(con)
    todo = [s for s in segs if s["transcript_asr"] is None]
    done = [s for s in segs if s["transcript_asr"] is not None]
    rng = random.Random(seed)
    check = rng.sample(done, min(SMOKE_CHECK, len(done)))
    first = rng.sample(todo, min(SMOKE_SIZE - len(check), len(todo)))
    first_ids = {s["clip_id"] for s in first}
    rows = [{"clip_id": s["clip_id"], "pack": pack_name(0), "dur_s": f"{s['dur_s']:.3f}", "check": 1} for s in check]
    rows += [{"clip_id": s["clip_id"], "pack": pack_name(0), "dur_s": f"{s['dur_s']:.3f}", "check": 0} for s in first]
    rest = [s for s in todo if s["clip_id"] not in first_ids]           # accepted() is sorted by video already
    for i, s in enumerate(rest):
        rows.append({"clip_id": s["clip_id"], "pack": pack_name(1 + i // PACK_SIZE), "dur_s": f"{s['dur_s']:.3f}",
                     "check": 0})
    return rows


def read_clips(run: str) -> list[dict]:
    path = run_dir(run) / "clips.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_clips(run: str, rows: list[dict]) -> None:
    path = run_dir(run) / "clips.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CLIP_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def sent_to_modal() -> set[str]:
    """Pieces packed for a Modal run that is not imported yet. `transcribe` on Kali leaves these to the GPU."""
    out: set[str] = set()
    if not ASR_DIR.is_dir():
        return out
    for d in ASR_DIR.iterdir():
        if d.is_dir() and not (d / "IMPORTED").exists():
            out |= {r["clip_id"] for r in read_clips(d.name)}
    return out


def flac_bytes(wav) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, wav, 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def build_pack(out: str, clips: list[tuple[str, str, float, float]]) -> tuple[str, int, float]:
    """Write one .tar of FLAC pieces. `clips` = (clip_id, wav_path relative to DATA_DIR, start_s, end_s).
    Reads only each piece's samples from the long video WAV, so a 3-hour video never sits in memory."""
    import soundfile as sf
    from shared.io import normalize_loudness
    config.die_with_parent()
    out_path = Path(out)
    tmp = out_path.with_suffix(".part")
    seconds = 0.0
    with tarfile.open(tmp, "w") as tar:
        for clip_id, wav_path, start_s, end_s in clips:
            path = config.DATA_DIR / wav_path
            with sf.SoundFile(path) as f:
                if f.samplerate != 16000:
                    raise ValueError(f"{wav_path}: {f.samplerate} Hz, expected 16000")
                f.seek(int(start_s * 16000))
                wav = f.read(int(end_s * 16000) - int(start_s * 16000), dtype="float32", always_2d=True).mean(axis=1)
            data = flac_bytes(normalize_loudness(wav))            # the same cut + normalisation as transcribe.cut
            info = tarfile.TarInfo(f"{clip_id}.flac")
            info.size, info.mtime = len(data), int(time.time())
            tar.addfile(info, io.BytesIO(data))
            seconds += len(wav) / 16000
    tmp.replace(out_path)
    return out_path.name, len(clips), seconds


def build(run: str, workers: int, upload: bool, limit_packs: int = 0) -> None:
    from scraping.backup_r2 import rclone, rclone_env
    if upload:
        rclone_env()                       # stop early with a clear message if an R2 key is missing
    with db.connect() as con:
        rows = read_clips(run)
        if rows:
            print(f"reusing {run_dir(run) / 'clips.csv'} ({len(rows)} pieces)")
        else:
            rows = plan(con)
            if not rows:
                print("nothing to transcribe")
                return
            write_clips(run, rows)
            db.say(con, "asr_pack", f"run {run}: {len(rows)} pieces planned in "
                                    f"{len({r['pack'] for r in rows})} packs for the GPU")
        info = {r["clip_id"]: r for r in con.execute(
            """SELECT s.clip_id, s.start_s, s.end_s, v.wav_path FROM segments s JOIN videos v ON v.video_key=s.video_key
               WHERE s.clip_id IN (SELECT value FROM json_each(?))""",
            (json.dumps([r["clip_id"] for r in rows]),))}
    packs: dict[str, list] = {}
    for r in rows:
        s = info[r["clip_id"]]
        packs.setdefault(r["pack"], []).append((s["clip_id"], s["wav_path"], s["start_s"], s["end_s"]))
    names = sorted(packs)[: limit_packs or None]
    pack_dir = run_dir(run) / "packs"
    pack_dir.mkdir(parents=True, exist_ok=True)
    t0, sent_gb = time.time(), 0.0
    with ProcessPoolExecutor(max(1, workers)) as pool:
        futs = {n: pool.submit(build_pack, str(pack_dir / f"{n}.tar"), packs[n])
                for n in names if not (pack_dir / f"{n}.tar").exists()}
        for i, n in enumerate(names, 1):           # in order, so pack 0 (the smoke test) is uploaded first
            if n in futs:
                _, count, secs = futs[n].result()
                msg = f"{n}: {count} pieces, {secs / 3600:.2f} h packed"
            else:
                msg = f"{n}: already packed"
            path = pack_dir / f"{n}.tar"
            if upload:
                rclone("copyto", str(path), remote(run, "packs", path.name))
                sent_gb += path.stat().st_size / 1e9
                msg += ", uploaded"
            print(f"[{i}/{len(names)}] {msg} ({(time.time() - t0) / 60:.1f} min, {sent_gb:.2f} GB sent)", flush=True)
    if upload:
        rclone("copyto", str(run_dir(run) / "clips.csv"), remote(run, "clips.csv"))
    with db.connect() as con:
        db.say(con, "asr_pack", f"run {run}: {len(names)} packs ready{' in R2' if upload else ''} "
                                f"in {(time.time() - t0) / 60:.0f} min")


def status(run: str) -> None:
    rows = read_clips(run)
    if not rows:
        print(f"no run {run} (nothing in {run_dir(run)})")
        return
    names = sorted({r["pack"] for r in rows})
    hours = sum(float(r["dur_s"]) for r in rows) / 3600
    packed = [n for n in names if (run_dir(run) / "packs" / f"{n}.tar").exists()]
    out = [n for n in names if (run_dir(run) / "out" / f"{n}.csv").exists()]
    print(f"run {run}: {len(rows)} pieces, {hours:.1f} h, {len(names)} packs; packed here {len(packed)}, "
          f"text downloaded {len(out)}; imported: {(run_dir(run) / 'IMPORTED').exists()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "status"])
    ap.add_argument("--run", default=time.strftime("%Y-%m-%d"), help="name of this batch (default: today)")
    ap.add_argument("--workers", type=int, default=3, help="processes cutting pieces (the loop keeps the rest)")
    ap.add_argument("--no-upload", action="store_true", help="pack only, do not copy to R2")
    ap.add_argument("--packs", type=int, default=0, help="only the first N packs (0 = all)")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.run, a.workers, not a.no_upload, a.packs)
    else:
        status(a.run)


if __name__ == "__main__":
    main()
