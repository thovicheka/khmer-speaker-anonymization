"""Step 2: download the audio of discovered videos, speaker by speaker, until each speaker has enough raw audio.

    python -m scraping.download                      # every speaker
    python -m scraping.download --speaker S0001 --max-videos 3
    python -m scraping.download --dry-run            # show what would be downloaded

Budget per speaker (db.progress): SCRAPE_TARGET_HOURS x SCRAPE_RAW_FACTOR of raw audio until `link` has measured how
much of it is the speaker, then just enough raw audio for SCRAPE_TARGET_HOURS; never more than SCRAPE_RAW_MAX_HOURS
(3 h, a hard cap: a video that would go over it is skipped for a shorter one, and then the speaker gets no more).
Speakers that are complete or rejected are skipped. After `link`, run this again: speakers who are short get more.
Each video -> raw/<platform>/<key>.wav (16 kHz mono) + <key>.json (URL, channel, upload date, licence, ...).
Light (yt-dlp + ffmpeg, no models): runs on the lab server. ~115 MB per hour of audio.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.discover import YTDLP, now  # noqa: E402

# kept from yt-dlp's info.json; the rest (formats, thumbnails, ...) is dropped
PROVENANCE_KEYS = ["webpage_url", "extractor_key", "id", "title", "channel", "channel_id", "channel_url", "uploader",
                   "uploader_id", "uploader_url", "upload_date", "timestamp", "license", "duration", "language",
                   "categories", "tags", "was_live", "availability"]


def match_filter(cc_only: bool) -> str:
    f = f"duration>={config.MIN_VIDEO_S} & duration<={config.MAX_VIDEO_S} & !is_live"
    return f + " & license~='(?i)creative commons'" if cc_only else f


def fetch(url: str, out_base: Path, cc_only: bool) -> Path | None:
    """Download the best audio stream to out_base.<ext>; returns the file, or None if the filter rejected it."""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    cmd = [*YTDLP, "-f", "bestaudio/best", "--no-playlist", "--write-info-json", "--no-simulate", "--no-warnings",
           "--match-filters", match_filter(cc_only), "--retries", "3",
           "--sleep-requests", "1", "--sleep-interval", str(config.SLEEP_S), "--max-sleep-interval", str(2 * config.SLEEP_S),
           "-o", f"{out_base}.%(ext)s", "--print", "after_move:filepath", url]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3 * 3600)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"yt-dlp exit {p.returncode}")
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    return Path(lines[-1]) if lines else None


def to_wav(src: Path, dst: Path) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                    "-c:a", "pcm_s16le", str(dst)], check=True, timeout=3600)


def slim_info(info_path: Path, dst: Path) -> dict:
    info = json.loads(info_path.read_text(encoding="utf-8"))
    keep = {k: info.get(k) for k in PROVENANCE_KEYS}
    keep["downloaded_at"] = now()
    dst.write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    info_path.unlink()
    return keep


# errors that mean "our own file vanished" (another downloader deleted it), not "YouTube refused"
FILE_ERRORS = ("status_note LIKE '%No such file or directory%' OR status_note LIKE '%Unable to rename file%'"
               " OR status_note LIKE 'Command ''[''ffmpeg''%'")


def download_video(con, v, cc_only: bool) -> str:
    base = config.RAW_DIR / v["platform"] / db.safe_key(v["video_key"])
    got = fetch(v["url"], base, cc_only)
    if got is None:
        con.execute("UPDATE videos SET status='skipped', status_note=? WHERE video_key=?",
                    ("rejected by filter: " + ("length, live or not Creative Commons" if cc_only else "length or live"),
                     v["video_key"]))
        for f in base.parent.glob(base.name + ".*"):
            f.unlink()
        return "skipped"
    wav, meta = base.with_suffix(".wav"), base.with_suffix(".json")
    if got == wav:   # the site served WAV: convert from a renamed copy
        got = got.rename(base.with_suffix(".orig.wav"))
    to_wav(got, wav)
    if got != wav:
        got.unlink()
    info = slim_info(base.with_suffix(".info.json"), meta)
    con.execute("""UPDATE videos SET status='downloaded', status_note=NULL, wav_path=?, info_path=?, downloaded_at=?,
                     url=COALESCE(?, url), title=?, channel=?, channel_url=?, uploader=?, upload_date=?, license=?,
                     duration_s=? WHERE video_key=?""",
                (str(wav.relative_to(config.DATA_DIR)), str(meta.relative_to(config.DATA_DIR)), info["downloaded_at"],
                 info["webpage_url"], info["title"], info["channel"] or info["uploader"], info["channel_url"],
                 info["uploader"], info["upload_date"], info["license"], info["duration"], v["video_key"]))
    return "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append", help="only these speaker IDs (repeatable)")
    ap.add_argument("--max-videos", type=int, default=0, help="at most this many download attempts per speaker in this run")
    ap.add_argument("--retry-errors", action="store_true", help="try videos that failed before again (e.g. after a yt-dlp update)")
    ap.add_argument("--retry-file-errors", action="store_true",
                    help="try again only videos that failed on a missing local file (two downloaders racing, 2026-11-04)")
    ap.add_argument("--raw-factor", type=float, default=config.RAW_FACTOR)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with db.connect() as con:
        if a.retry_errors:
            con.execute("UPDATE videos SET status='new', status_note=NULL WHERE status='error'")
        if a.retry_file_errors:
            n = con.execute(f"UPDATE videos SET status='new', status_note=NULL WHERE status='error' AND ({FILE_ERRORS})").rowcount
            print(f"{n} videos that failed on a missing local file are back in the queue", flush=True)
        speakers = [r[0] for r in con.execute("SELECT speaker_id FROM speakers ORDER BY speaker_id")]
        for spk in a.speaker or speakers:
            p = db.progress(con, spk)
            have, acc = p["raw_h"] * 3600, p["accepted_h"]
            budget_s = p["budget_h"] * 3600 if a.raw_factor == config.RAW_FACTOR else \
                min(config.TARGET_HOURS * a.raw_factor, config.RAW_MAX_HOURS) * 3600
            if acc >= config.TARGET_HOURS or con.execute("SELECT verified FROM speakers WHERE speaker_id=?",
                                                         (spk,)).fetchone()[0] == 0:
                continue
            queue = con.execute("""SELECT v.*, s.cc_only FROM videos v JOIN sources s ON s.source_id=v.source_id
                                   WHERE v.speaker_id=? AND v.status='new' ORDER BY v.position, v.video_key""",
                                (spk,)).fetchall()
            n = 0
            for v in queue:
                if have >= budget_s and v["position"] >= 0:
                    break
                if have + (v["duration_s"] or 0) > budget_s and v["position"] >= 0:
                    continue                       # would go over the cap: try a shorter video
                if a.max_videos and n >= a.max_videos:
                    break
                if a.dry_run:
                    print(f"{spk}: would download {v['url']} ({(v['duration_s'] or 0) / 60:.0f} min)")
                    have += v["duration_s"] or 0
                    continue
                n += 1
                try:
                    status = download_video(con, v, bool(v["cc_only"]))
                except Exception as e:  # noqa: BLE001 (record and go on with the next video)
                    base = config.RAW_DIR / v["platform"] / db.safe_key(v["video_key"])
                    for f in base.parent.glob(base.name + ".*"):
                        f.unlink()
                    con.execute("UPDATE videos SET status='error', status_note=? WHERE video_key=?",
                                (str(e)[:500], v["video_key"]))
                    db.say(con, "download", f"ERROR {v['url']}: {e}", spk)
                    continue
                if status == "downloaded":
                    have += con.execute("SELECT duration_s FROM videos WHERE video_key=?",
                                        (v["video_key"],)).fetchone()[0] or 0
                db.say(con, "download", f"{status} {v['url']} (raw {have / 3600:.2f} / {budget_s / 3600:.1f} h)", spk)
            if not queue:
                db.say(con, "download", f"no videos left ({have / 3600:.2f} h raw, {acc:.2f} h accepted)", spk)


if __name__ == "__main__":
    main()
