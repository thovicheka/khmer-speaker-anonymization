"""Register audio downloaded on another machine (when YouTube blocks this one) exactly as `discover` + `download` would.

Why (2026-11-13): YouTube answered "Sign in to confirm you're not a bot" to every request from the Kali box, so the
chosen_v1 videos were downloaded on the team leader's Mac with yt-dlp (audio + .info.json, no conversion) and copied
here. This step does the rest of discover + download on Kali, with the same code paths:
  * speakers + sources from sources.csv (as discover does);
  * each <id>.info.json -> the video row of the source whose URL names it (a watch?v= URL) or its playlist;
  * length rule (config.MIN_VIDEO_S..MAX_VIDEO_S) as discover's skip_reason;
  * audio -> raw/<platform>/<key>.wav, 16 kHz mono (download.to_wav), provenance -> <key>.json (download.slim_info);
  * status 'downloaded' with the same columns download.py fills.
The incoming files are left in place (delete them after checking). A video already downloaded is skipped.

    python -m scraping.import_external <folder with the Mac's files>
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.discover import now, read_sources, skip_reason, video_row  # noqa: E402
from scraping.download import slim_info, to_wav  # noqa: E402


def source_maps(sources: list[dict]) -> tuple[dict, dict]:
    by_video, by_playlist = {}, {}
    for s in sources:
        m = re.search(r"[?&]v=([\w-]{11})", s["url"]) or re.search(r"youtu\.be/([\w-]{11})", s["url"])
        if m:
            by_video.setdefault(m.group(1), s)
        m = re.search(r"[?&]list=([\w-]+)", s["url"])
        if m and "watch" not in s["url"]:
            by_playlist[m.group(1)] = s
    return by_video, by_playlist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    with config.SOURCES_CSV.open(encoding="utf-8-sig") as f:
        sources, errors = read_sources(csv.DictReader(f))
    if errors:
        sys.exit("\n".join(errors))
    by_video, by_playlist = source_maps(sources)
    counts = {"downloaded": 0, "skipped": 0, "already": 0, "unmatched": 0, "no_audio": 0}
    with db.connect() as con:
        for s in sources:      # as discover: speakers + sources (no YouTube call)
            con.execute("""INSERT INTO speakers (speaker_id, gender) VALUES (?, ?)
                           ON CONFLICT(speaker_id) DO UPDATE SET gender=excluded.gender""", (s["speaker_id"], s["gender"]))
            con.execute("""INSERT INTO sources (source_id, speaker_id, url, cc_only, max_videos, enroll_url, enroll_start_s,
                                                enroll_end_s, notes) VALUES (?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(source_id) DO UPDATE SET speaker_id=excluded.speaker_id, url=excluded.url,
                             notes=excluded.notes""",
                        (s["source_id"], s["speaker_id"], s["url"], s["cc_only"], s["max_videos"], s["enroll_url"],
                         s["enroll_start_s"], s["enroll_end_s"], s["notes"]))
        for info_path in sorted(a.folder.glob("*.info.json")):
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("_type") == "playlist":
                continue
            vid = str(info.get("id"))
            src = by_video.get(vid) or by_playlist.get(str(info.get("playlist_id") or ""))
            if not src:
                counts["unmatched"] += 1
                print(f"no source row for {vid} ({info.get('title')!r})")
                continue
            v = video_row(info)
            row = con.execute("SELECT status FROM videos WHERE video_key=?", (v["video_key"],)).fetchone()
            if row and row["status"] in ("downloaded", "segmented"):
                counts["already"] += 1
                continue
            reason = skip_reason(v)
            con.execute("""INSERT OR IGNORE INTO videos (video_key, source_id, speaker_id, url, platform, video_id, title,
                             channel, channel_url, uploader, upload_date, license, duration_s, position, status, status_note)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (v["video_key"], src["source_id"], src["speaker_id"], v["url"], v["platform"], v["video_id"],
                         v["title"], v["channel"], v["channel_url"], v["uploader"], v["upload_date"], v["license"],
                         v["duration_s"], info.get("playlist_index") or 0, "new", None))
            if reason:
                con.execute("UPDATE videos SET status='skipped', status_note=? WHERE video_key=?", (reason, v["video_key"]))
                counts["skipped"] += 1
                continue
            audio = [p for p in a.folder.glob(f"{vid}.*") if not p.name.endswith(".json") and not p.name.endswith(".part")]
            if not audio:
                counts["no_audio"] += 1
                print(f"{vid}: info but no audio file (download not finished?)")
                continue
            base = config.RAW_DIR / v["platform"] / db.safe_key(v["video_key"])
            base.parent.mkdir(parents=True, exist_ok=True)
            wav, meta = base.with_suffix(".wav"), base.with_suffix(".json")
            to_wav(audio[0], wav)
            tmp_info = base.with_suffix(".info.json")
            shutil.copyfile(info_path, tmp_info)
            keep = slim_info(tmp_info, meta)          # writes <key>.json and removes the temporary copy
            con.execute("""UPDATE videos SET status='downloaded', status_note=?, wav_path=?, info_path=?, downloaded_at=?,
                             url=COALESCE(?, url), title=?, channel=?, channel_url=?, uploader=?, upload_date=?, license=?,
                             duration_s=? WHERE video_key=?""",
                        ("downloaded on another machine (YouTube blocked this one), imported by import_external",
                         str(wav.relative_to(config.DATA_DIR)), str(meta.relative_to(config.DATA_DIR)), keep["downloaded_at"],
                         keep["webpage_url"], keep["title"], keep["channel"] or keep["uploader"], keep["channel_url"],
                         keep["uploader"], keep["upload_date"], keep["license"], keep["duration"], v["video_key"]))
            con.execute("UPDATE sources SET discovered_at=COALESCE(discovered_at, ?) WHERE source_id=?", (now(), src["source_id"]))
            counts["downloaded"] += 1
            con.commit()
        db.say(con, "download", f"import_external {a.folder.name}: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    print(counts)


if __name__ == "__main__":
    main()
