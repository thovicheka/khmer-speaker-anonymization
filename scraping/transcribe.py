"""Step 5: write a transcript for every accepted segment, then let teammates correct a sample by hand.

    python -m scraping.transcribe                              # Qwen3-ASR on accepted segments without a transcript
    python -m scraping.transcribe --speaker S0001 --limit 200
    python -m scraping.transcribe --sheet-out 300 --by dara    # 300 random clips -> review/sheet_dara.csv + wavs
    python -m scraping.transcribe --sheet-in data/scraped_v1/review/sheet_dara.csv

The ASR text is stored in `transcript_asr` with the model name; a teammate's correction goes to `transcript_human`.
Never measure CER on ASR-made transcripts with the same ASR (it would grade its own answers): CER experiments on
scraped audio use only clips with `transcript_human`. Qwen3-ASR on CPU is ~1.2 s per clip (M3 Pro, research/08),
so ~100 CPU hours for 400 h of audio: run it on Modal (CUDA) for the full set.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from shared.io import SR, load_audio, normalize_loudness, save_audio  # noqa: E402

BATCH = 8
SHEET_COLUMNS = ["clip_id", "audio", "speaker_id", "source_url_at", "transcript_asr", "transcript_human"]


def accepted(con, speakers=None):
    """Kept pieces that will go into the dataset: per speaker at most SCRAPE_KEPT_MAX_HOURS, spread over the videos
    (db.spread, the same pick as export_manifest), so no CPU is spent on speech that would be cut away.
    The similarity cut-off is checked here too, so a raised SCRAPE_SIM_THRESHOLD counts before `link` has re-judged
    every speaker (link sets the status; a piece below the new cut-off would still say 'accepted' until then)."""
    q = """SELECT s.*, v.wav_path, v.speaker_id, v.url, v.platform, v.position FROM segments s
           JOIN videos v ON v.video_key=s.video_key JOIN speakers p ON p.speaker_id=v.speaker_id
           WHERE s.status='accepted' AND COALESCE(p.verified, 1)=1 AND COALESCE(s.human_ok, 1)=1
             AND COALESCE(s.sim, 1) >= COALESCE(p.sim_threshold, ?)"""
    args = [config.SIM_THRESHOLD]
    if speakers:
        q += f" AND v.speaker_id IN ({','.join('?' * len(speakers))})"
        args += list(speakers)
    rows = con.execute(q + " ORDER BY v.speaker_id, v.position, s.video_key, s.idx", args).fetchall()
    out, by_spk = [], {}
    for r in rows:
        by_spk.setdefault(r["speaker_id"], []).append(r)
    for segs in by_spk.values():
        out += db.spread(segs, config.KEPT_MAX_HOURS * 3600)
    return sorted(out, key=lambda s: (s["video_key"], s["idx"]))


def cut(wav, seg):
    return normalize_loudness(wav[int(seg["start_s"] * SR):int(seg["end_s"] * SR)])


def run_asr(con, segs) -> int:
    from shared.eval.models import ASR_MODEL, _asr
    model, done, by_video = _asr(), 0, {}
    for s in segs:
        by_video.setdefault(s["wav_path"], []).append(s)
    for wav_path, group in by_video.items():
        wav = load_audio(config.DATA_DIR / wav_path, normalize=False)
        for i in range(0, len(group), BATCH):
            batch = group[i:i + BATCH]
            res = model.transcribe(audio=[(cut(wav, s), SR) for s in batch])
            con.executemany("UPDATE segments SET transcript_asr=?, asr_model=? WHERE clip_id=?",
                            [(r.text.strip(), ASR_MODEL, s["clip_id"]) for r, s in zip(res, batch)])
            done += len(batch)
        db.say(con, "transcribe", f"{group[0]['video_key']}: {len(group)} pieces transcribed ({done} so far)",
               group[0]["speaker_id"])
    return done


def url_at(url: str, platform: str, start_s: float) -> str:
    """Link that opens the video at the segment (YouTube only; other sites get the plain URL)."""
    if platform == "youtube":
        return f"{url}{'&' if '?' in url else '?'}t={int(start_s)}s"
    return url


def sheet_out(con, n: int, by: str, seed: int = 0) -> Path:
    segs = [s for s in accepted(con) if s["transcript_human"] is None]
    pick = random.Random(seed).sample(segs, min(n, len(segs)))
    out_dir = config.REVIEW_DIR / f"sheet_{by}"
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = {}
    with (config.REVIEW_DIR / f"sheet_{by}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SHEET_COLUMNS)
        w.writeheader()
        for s in sorted(pick, key=lambda s: s["clip_id"]):
            if s["wav_path"] not in loaded:
                loaded = {s["wav_path"]: load_audio(config.DATA_DIR / s["wav_path"], normalize=False)}
            save_audio(out_dir / f"{s['clip_id']}.wav", cut(loaded[s["wav_path"]], s))
            w.writerow({"clip_id": s["clip_id"], "audio": f"sheet_{by}/{s['clip_id']}.wav", "speaker_id": s["speaker_id"],
                        "source_url_at": url_at(s["url"], s["platform"], s["start_s"]),
                        "transcript_asr": s["transcript_asr"] or "", "transcript_human": ""})
    return config.REVIEW_DIR / f"sheet_{by}.csv"


def sheet_in(con, path: Path, by: str) -> int:
    n = 0
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            text = (r.get("transcript_human") or "").strip()
            if text:
                n += con.execute("UPDATE segments SET transcript_human=?, human_by=? WHERE clip_id=?",
                                 (text, by, r["clip_id"])).rowcount
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sheet-out", type=int, metavar="N", help="write N random clips for a teammate to correct")
    ap.add_argument("--sheet-in", type=Path, help="read back a corrected sheet")
    ap.add_argument("--by", default="team", help="who corrects the sheet (stored with each human transcript)")
    a = ap.parse_args()
    with db.connect() as con:
        if a.sheet_out:
            print("wrote", sheet_out(con, a.sheet_out, a.by))
        elif a.sheet_in:
            print(f"{sheet_in(con, a.sheet_in, a.by)} human transcripts saved")
        else:
            config.use_cpus()
            from scraping.asr_pack import sent_to_modal
            sent = sent_to_modal()   # packed for a Modal run that is not imported yet: the GPU does those
            todo = [s for s in accepted(con, a.speaker) if s["transcript_asr"] is None and s["clip_id"] not in sent]
            print(f"{run_asr(con, todo[: a.limit or None])} segments transcribed")


if __name__ == "__main__":
    main()
