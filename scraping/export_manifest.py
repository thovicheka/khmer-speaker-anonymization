"""Step 7: cut the accepted clips out of the raw audio and write the dataset tables.

    python -m scraping.export_manifest                     # verified speakers with >= SCRAPE_MIN_HOURS
    python -m scraping.export_manifest --include-unverified --cap-hours 0

Writes (all under data/scraped_v1/, not in git):
  clips/<speaker_id>/<clip_id>.wav   16 kHz mono, loudness-normalized like shared/io.py
  clips.csv     one row per clip: speaker, gender, transcripts, AND where it came from (URL, URL at the second,
                channel, upload date, licence, start/end seconds inside the video)
  speakers.csv  one row per speaker: gender, hours, clips, videos, channels, who verified it
  videos.csv    one row per video used: URL, channel, upload date, licence, when we downloaded it
`--cap-hours` (default SCRAPE_KEPT_MAX_HOURS = 2.5) keeps at most that much per speaker, so no voice dominates; the
pieces are taken in turn from every video (db.spread), so a speaker's clips cover as many sessions as possible.
The audio stays private (R2 only); what may be published is clips.csv without the `path` column.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.transcribe import cut, url_at  # noqa: E402
from shared.io import load_audio, save_audio  # noqa: E402

CLIP_COLUMNS = ["clip_id", "speaker_id", "gender", "path", "duration_s", "transcript_asr", "asr_model",
                "transcript_human", "human_by", "human_ok", "sim", "source_url", "source_url_at", "platform", "video_id", "channel",
                "channel_url", "upload_date", "license", "start_s", "end_s"]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-unverified", action="store_true")
    ap.add_argument("--cap-hours", type=float, default=config.KEPT_MAX_HOURS, help="0 = no cap")
    ap.add_argument("--no-audio", action="store_true", help="tables only (fast; e.g. to check counts)")
    a = ap.parse_args()
    clips, speakers, videos = [], [], {}
    with db.connect() as con:
        cond = "COALESCE(verified, 1)=1" if a.include_unverified else "verified=1"
        for spk in con.execute(f"SELECT * FROM speakers WHERE {cond} ORDER BY speaker_id").fetchall():
            sid = spk["speaker_id"]
            if db.accepted_hours(con, sid) < config.MIN_HOURS:
                continue
            segs = con.execute("""SELECT s.*, v.wav_path, v.url, v.platform, v.video_id, v.channel, v.channel_url,
                                         v.upload_date, v.license, v.downloaded_at, v.title FROM segments s
                                  JOIN videos v ON v.video_key=s.video_key
                                  WHERE v.speaker_id=? AND s.status='accepted' AND COALESCE(s.human_ok, 1)=1
                                  ORDER BY v.position, s.video_key, s.idx""",
                               (sid,)).fetchall()
            segs = db.spread(segs, a.cap_hours * 3600)
            cache = {}
            for s in segs:
                rel = Path("clips") / sid / f"{s['clip_id']}.wav"
                if not a.no_audio and not (config.DATA_DIR / rel).exists():
                    if s["wav_path"] not in cache:
                        cache = {s["wav_path"]: load_audio(config.DATA_DIR / s["wav_path"], normalize=False)}
                    (config.DATA_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
                    save_audio(config.DATA_DIR / rel, cut(cache[s["wav_path"]], s))
                clips.append({**dict(s), "speaker_id": sid, "gender": spk["gender"], "path": str(rel),
                              "duration_s": round(s["dur_s"], 3), "sim": round(s["sim"], 4), "source_url": s["url"],
                              "source_url_at": url_at(s["url"], s["platform"], s["start_s"]),
                              "start_s": round(s["start_s"], 3), "end_s": round(s["end_s"], 3)})
                videos[s["video_key"]] = {"video_key": s["video_key"], "speaker_id": sid, "url": s["url"],
                                          "title": s["title"], "channel": s["channel"], "channel_url": s["channel_url"],
                                          "upload_date": s["upload_date"], "license": s["license"],
                                          "downloaded_at": s["downloaded_at"]}
            speakers.append({"speaker_id": sid, "gender": spk["gender"],
                             "hours": round(sum(s["dur_s"] for s in segs) / 3600, 3), "n_clips": len(segs),
                             "n_videos": len({s["video_key"] for s in segs}),
                             "n_channels": len({s["channel_url"] or s["channel"] for s in segs}),
                             "voice_print": spk["method"], "verified_by": spk["verified_by"],
                             **{k: spk[k] for k in ("age_group", "accent", "style", "audio_quality")}})
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(config.DATA_DIR / "clips.csv", clips, CLIP_COLUMNS)
    write_csv(config.DATA_DIR / "speakers.csv", speakers, list(speakers[0]) if speakers else ["speaker_id"])
    write_csv(config.DATA_DIR / "videos.csv", list(videos.values()),
              ["video_key", "speaker_id", "url", "title", "channel", "channel_url", "upload_date", "license", "downloaded_at"])
    g = Counter(s["gender"] for s in speakers)
    lic = Counter((v["license"] or "standard / unknown") for v in videos.values())
    hours = sum(s["hours"] for s in speakers)
    human = sum(1 for c in clips if c["transcript_human"])
    print(f"{len(speakers)} speakers (f {g['f']}, m {g['m']}), {hours:.1f} h, {len(clips)} clips "
          f"({human} with a human transcript), {len(videos)} videos -> {config.DATA_DIR}")
    print("licences:", dict(lic))


if __name__ == "__main__":
    main()
