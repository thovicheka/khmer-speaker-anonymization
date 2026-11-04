"""Step 1: read sources.csv and list the videos of every source (no audio is downloaded here).

    python -m scraping.discover                 # new sources only
    python -m scraping.discover --refresh       # list every source again (new uploads are added, nothing is removed)

One CSV row = one channel, playlist or single video chosen for ONE person (speaker_id). A person can have several rows.
Uses `yt-dlp --flat-playlist -J`, which works for YouTube, TikTok, Facebook and most other sites, without logging in.
Videos shorter than 2 min or longer than 3 h are recorded as skipped. Light: runs on the lab server.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

# the venv's yt-dlp (pinned in requirements.txt): YouTube breaks old releases every few months, `pip install -U yt-dlp`
def _js_runtime_args() -> list[str]:
    """YouTube needs a JavaScript runtime. yt-dlp looks only for deno by default; on the Kali box there is node
    (under nvm, not on systemd's PATH), so pass its full path. Override with SCRAPE_JS_RUNTIMES, e.g. 'node:/usr/bin/node'."""
    import shutil
    v = os.environ.get("SCRAPE_JS_RUNTIMES")
    if v:
        return ["--js-runtimes", v]
    if shutil.which("deno"):
        return []
    node = shutil.which("node")
    return ["--js-runtimes", f"node:{node}"] if node else []


YTDLP = [sys.executable, "-m", "yt_dlp", *_js_runtime_args()]
COLUMNS = ["source_id", "speaker_id", "gender", "url", "cc_only", "max_videos",
           "enroll_url", "enroll_start_s", "enroll_end_s", "notes"]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_sources(rows) -> tuple[list[dict], list[str]]:
    """Validate sources.csv rows. Returns (clean rows, error messages)."""
    out, errors, gender_of, seen = [], [], {}, set()
    for i, r in enumerate(rows, 2):
        r = {k: (r.get(k) or "").strip() for k in COLUMNS}
        if not r["source_id"] and not r["url"]:
            continue
        where = f"sources.csv line {i}"
        if not r["source_id"] or not r["speaker_id"] or not r["url"]:
            errors.append(f"{where}: source_id, speaker_id and url are required")
            continue
        if r["source_id"] in seen:
            errors.append(f"{where}: duplicate source_id {r['source_id']}")
            continue
        g = r["gender"].lower()[:1]
        if g not in ("f", "m"):
            errors.append(f"{where}: gender must be f or m")
            continue
        if gender_of.setdefault(r["speaker_id"], g) != g:
            errors.append(f"{where}: {r['speaker_id']} has both genders in sources.csv")
            continue
        try:
            row = {**r, "gender": g, "cc_only": int(r["cc_only"] in ("1", "yes", "true")),
                   "max_videos": int(r["max_videos"]) if r["max_videos"] else None,
                   "enroll_start_s": float(r["enroll_start_s"]) if r["enroll_start_s"] else None,
                   "enroll_end_s": float(r["enroll_end_s"]) if r["enroll_end_s"] else None}
        except ValueError as e:
            errors.append(f"{where}: {e}")
            continue
        if row["enroll_url"] and (row["enroll_start_s"] is None or row["enroll_end_s"] is None
                                  or row["enroll_end_s"] - row["enroll_start_s"] < 10):
            errors.append(f"{where}: an enrolment clip needs enroll_start_s and enroll_end_s at least 10 s apart")
            continue
        seen.add(r["source_id"])
        out.append(row)
    return out, errors


def ytdlp_json(url: str) -> dict:
    p = subprocess.run([*YTDLP, "--flat-playlist", "-J", "--no-warnings", url],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"yt-dlp exit {p.returncode}")
    return json.loads(p.stdout)


def flatten(info: dict, fetch=ytdlp_json, depth: int = 0) -> list[dict]:
    """Video entries of a yt-dlp listing, in order. A YouTube channel root lists tabs (Videos, Live, Shorts):
    those are opened one level down, Shorts are left out."""
    if "entries" not in info:
        return [info]
    out = []
    for e in info.get("entries") or []:
        if not e:
            continue
        url = e.get("url") or e.get("webpage_url") or ""
        if "/shorts" in url:
            continue
        nested = e.get("_type") == "playlist" or (e.get("ie_key") or "").endswith("Tab")
        if nested and depth < 2:
            out += flatten(e if "entries" in e else fetch(url), fetch, depth + 1)
        elif not nested:
            out.append(e)
    return out


def video_row(e: dict) -> dict:
    platform = (e.get("ie_key") or e.get("extractor_key") or e.get("extractor") or "web").lower()
    vid = str(e.get("id"))
    url = e.get("webpage_url") or e.get("url") or ""
    if platform == "youtube" and not url.startswith("http"):
        url = f"https://www.youtube.com/watch?v={vid}"
    return {"video_key": f"{platform}:{vid}", "platform": platform, "video_id": vid, "url": url,
            "title": e.get("title"), "channel": e.get("channel") or e.get("uploader"),
            "channel_url": e.get("channel_url") or e.get("uploader_url"), "uploader": e.get("uploader"),
            "upload_date": e.get("upload_date"), "license": e.get("license"), "duration_s": e.get("duration")}


def skip_reason(v: dict) -> str | None:
    d = v["duration_s"]
    if d is None:
        return None          # unknown until download (TikTok, Facebook listings often omit it)
    if d < config.MIN_VIDEO_S:
        return f"too short ({d:.0f} s)"
    if d > config.MAX_VIDEO_S:
        return f"too long ({d / 3600:.1f} h)"
    return None


def add_videos(con, src: dict, entries: list[dict], start: int = 0) -> tuple[int, int]:
    new = skipped = 0
    entries = entries[: src["max_videos"]] if src["max_videos"] else entries
    for pos, e in enumerate(entries, start):
        v = video_row(e)
        reason = skip_reason(v)
        cur = con.execute("""INSERT OR IGNORE INTO videos (video_key, source_id, speaker_id, url, platform, video_id, title,
                               channel, channel_url, uploader, upload_date, license, duration_s, position, status, status_note)
                             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                          (v["video_key"], src["source_id"], src["speaker_id"], v["url"], v["platform"], v["video_id"],
                           v["title"], v["channel"], v["channel_url"], v["uploader"], v["upload_date"], v["license"],
                           v["duration_s"], pos, "skipped" if reason else "new", reason))
        if cur.rowcount:
            skipped += bool(reason)
            new += not reason
    return new, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="list sources that were already discovered again")
    a = ap.parse_args()
    if not config.SOURCES_CSV.exists():
        sys.exit(f"{config.SOURCES_CSV} not found: copy scraping/sources.example.csv to it (or let find_sources.py fill it) and fill it in")
    with config.SOURCES_CSV.open(encoding="utf-8-sig") as f:
        sources, errors = read_sources(csv.DictReader(f))
    for e in errors:
        print("ERROR", e)
    if errors:
        sys.exit(1)
    with db.connect() as con:
        for s in sources:
            con.execute("""INSERT INTO speakers (speaker_id, gender) VALUES (?, ?)
                           ON CONFLICT(speaker_id) DO UPDATE SET gender=excluded.gender""", (s["speaker_id"], s["gender"]))
            con.execute("""INSERT INTO sources (source_id, speaker_id, url, cc_only, max_videos, enroll_url, enroll_start_s,
                                                enroll_end_s, notes) VALUES (?,?,?,?,?,?,?,?,?)
                           ON CONFLICT(source_id) DO UPDATE SET speaker_id=excluded.speaker_id, url=excluded.url,
                             cc_only=excluded.cc_only, max_videos=excluded.max_videos, enroll_url=excluded.enroll_url,
                             enroll_start_s=excluded.enroll_start_s, enroll_end_s=excluded.enroll_end_s, notes=excluded.notes""",
                        (s["source_id"], s["speaker_id"], s["url"], s["cc_only"], s["max_videos"], s["enroll_url"],
                         s["enroll_start_s"], s["enroll_end_s"], s["notes"]))
            done = con.execute("SELECT discovered_at FROM sources WHERE source_id=?", (s["source_id"],)).fetchone()[0]
            if done and not a.refresh:
                continue
            try:
                if s["enroll_url"]:   # the enrolment video goes first (position -1) so its voice print exists early
                    add_videos(con, {**s, "max_videos": None}, flatten(ytdlp_json(s["enroll_url"])), start=-1)
                new, skipped = add_videos(con, s, flatten(ytdlp_json(s["url"])))
            except Exception as e:  # noqa: BLE001 (one bad URL must not stop the others)
                db.say(con, "discover", f"{s['source_id']}: listing FAILED {e}", s["speaker_id"])
                continue
            con.execute("UPDATE sources SET discovered_at=? WHERE source_id=?", (now(), s["source_id"]))
            db.say(con, "discover", f"{s['source_id']}: {new} new videos, {skipped} skipped by length", s["speaker_id"])


if __name__ == "__main__":
    main()
