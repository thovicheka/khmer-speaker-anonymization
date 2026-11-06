"""SQLite schema and helpers for `data/scraped_v1/scraped.sqlite`.

One row per source (a channel, playlist or video the team chose for one person), per video, and per speech segment.
Every segment can be traced back to its video's URL and the exact seconds inside it; that is the provenance we publish.
Speakers are pseudonymous IDs from `sources.csv` (S0001 ...); no real names are stored.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  source_id TEXT PRIMARY KEY,
  speaker_id TEXT NOT NULL,
  url TEXT NOT NULL,
  cc_only INTEGER NOT NULL DEFAULT 0,
  max_videos INTEGER,
  enroll_url TEXT, enroll_start_s REAL, enroll_end_s REAL,
  notes TEXT,
  discovered_at TEXT
);
CREATE TABLE IF NOT EXISTS speakers (
  speaker_id TEXT PRIMARY KEY,
  gender TEXT NOT NULL CHECK (gender IN ('f','m')),
  method TEXT,                 -- 'enroll' (a teammate marked a clip of this person) or 'auto' (main voice across videos)
  centroid BLOB,               -- float32 ECAPA voice print, L2-normalized
  n_videos_voted INTEGER,
  sim_threshold REAL,          -- per-speaker override of SCRAPE_SIM_THRESHOLD, set after listening
  verified INTEGER,            -- NULL = not reviewed, 1 = a teammate confirmed one person + gender, 0 = rejected
  verified_by TEXT, verified_at TEXT, review_note TEXT,
  age_group TEXT, accent TEXT, style TEXT, audio_quality TEXT   -- written by a teammate on the Evaluate page
);
CREATE TABLE IF NOT EXISTS videos (
  video_key TEXT PRIMARY KEY,  -- '<platform>:<id>', e.g. 'youtube:dQw4w9WgXcQ'
  source_id TEXT NOT NULL REFERENCES sources(source_id),
  speaker_id TEXT NOT NULL,
  url TEXT NOT NULL,
  platform TEXT NOT NULL, video_id TEXT NOT NULL,
  title TEXT, channel TEXT, channel_url TEXT, uploader TEXT, upload_date TEXT, license TEXT,
  duration_s REAL,
  position INTEGER,            -- order inside the source listing (newest first on YouTube channels)
  status TEXT NOT NULL DEFAULT 'new'
    CHECK (status IN ('new','downloaded','segmented','skipped','error')),
  status_note TEXT,
  wav_path TEXT, info_path TEXT, downloaded_at TEXT,
  speech_s REAL, main_share REAL
);
CREATE TABLE IF NOT EXISTS segments (
  clip_id TEXT PRIMARY KEY,    -- '<platform>_<id>_<idx:05d>'
  video_key TEXT NOT NULL REFERENCES videos(video_key),
  idx INTEGER NOT NULL,        -- row in emb/<video_key>.npy
  start_s REAL NOT NULL, end_s REAL NOT NULL, dur_s REAL NOT NULL,
  rms_dbfs REAL, clip_ratio REAL,
  cluster INTEGER, sim REAL,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','accepted','other_voice','distorted')),
  transcript_asr TEXT, asr_model TEXT,
  transcript_human TEXT, human_by TEXT,
  human_ok INTEGER,            -- Evaluate page, clip by clip: NULL = no person listened yet, 1 = usable, 0 = rejected
  human_ok_by TEXT, human_ok_at TEXT, human_note TEXT
);
CREATE TABLE IF NOT EXISTS candidates (    -- channels found automatically by find_sources.py
  channel_id TEXT PRIMARY KEY,
  channel TEXT, channel_url TEXT NOT NULL,
  found_by TEXT, hits INTEGER NOT NULL DEFAULT 1,
  khmer_titles REAL, eligible_videos INTEGER, eligible_hours REAL,
  probed_videos TEXT,          -- JSON list of the video URLs that were sampled
  main_share REAL,             -- median share of speech held by each sampled video's main voice
  consistent INTEGER,          -- sampled videos whose main voice is the same person
  khmer_lid REAL,              -- share of sampled speech that VoxLingua107 labels Khmer
  f0_median REAL, gender TEXT, centroid BLOB,
  status TEXT NOT NULL DEFAULT 'new'
    CHECK (status IN ('new','sized','too_small','accepted','rejected','added','error')),
  reason TEXT, checked_at TEXT, speaker_id TEXT
);
CREATE TABLE IF NOT EXISTS events (       -- what the pipeline is doing, shown live on the dashboard
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  step TEXT NOT NULL, speaker_id TEXT, message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (    -- totals after each step of auto.py, for the dashboard's chart
  at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  f INTEGER, m INTEGER, f_done INTEGER, m_done INTEGER,
  accepted_h REAL, raw_h REAL, videos INTEGER, channels_checked INTEGER
);
CREATE INDEX IF NOT EXISTS videos_speaker ON videos(speaker_id, status, position);
CREATE INDEX IF NOT EXISTS segments_video ON segments(video_key, idx);
CREATE INDEX IF NOT EXISTS segments_status ON segments(status);
"""


# Columns added after the first database was made (CREATE TABLE IF NOT EXISTS does not add them to an old table).
ADDED_COLUMNS = {"segments": ("human_ok INTEGER", "human_ok_by TEXT", "human_ok_at TEXT", "human_note TEXT"),
                 "speakers": ("age_group TEXT", "accent TEXT", "style TEXT", "audio_quality TEXT")}


def _add_columns(con) -> None:
    for table, cols in ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col in cols:
            if col.split()[0] not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col}")


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    _add_columns(con)
    return con


@contextmanager
def connect():
    con = _connect(config.DB_PATH)
    try:
        yield con
    finally:
        con.close()


def safe_key(video_key: str) -> str:
    """'youtube:abc-_1' -> 'youtube_abc-_1' (file names and clip IDs)."""
    return video_key.replace(":", "_").replace("/", "_").replace(".", "_")


def say(con, step: str, message: str, speaker_id: str | None = None) -> None:
    """Print a progress line and keep it in `events` for the dashboard."""
    print(f"{speaker_id}: {message}" if speaker_id else message, flush=True)
    con.execute("INSERT INTO events (step, speaker_id, message) VALUES (?,?,?)", (step, speaker_id, message))


def accepted_hours(con, speaker_id: str) -> float:
    # "+s.status" stops SQLite from using the status index here: it would read every kept piece of every speaker
    # (~135,000) for each call; through videos_speaker + segments_video it reads only this speaker's pieces.
    # Measured on the live DB (2026-11-06): dashboard /api/speakers 8.6 s -> 0.22 s, /api/summary 17.6 s -> 0.43 s.
    row = con.execute("""SELECT COALESCE(SUM(s.dur_s), 0) FROM segments s JOIN videos v ON v.video_key=s.video_key
                         WHERE v.speaker_id=? AND +s.status='accepted'""", (speaker_id,)).fetchone()
    return row[0] / 3600


def progress(con, speaker_id: str) -> dict:
    """Where one speaker stands. `budget_h` = raw hours we are willing to download: TARGET x RAW_FACTOR until the
    first videos are linked, then what the measured yield says is needed (+10 %); never more than RAW_MAX_HOURS
    (hard cap, 3 h). `fits` = videos still to download that fit in what is left of the budget."""
    acc = accepted_hours(con, speaker_id)
    r = con.execute("""SELECT
          COALESCE(SUM(CASE WHEN status IN ('downloaded','segmented') THEN duration_s END), 0) / 3600.0 AS raw_h,
          COALESCE(SUM(CASE WHEN status='segmented' THEN duration_s END), 0) / 3600.0 AS seg_h,
          SUM(status='segmented') AS seg_n, SUM(status='downloaded') AS unseg_n, SUM(status='new') AS new_n,
          SUM(status IN ('error','skipped')) AS bad_n, COUNT(*) AS all_n
        FROM videos WHERE speaker_id=?""", (speaker_id,)).fetchone()
    budget = config.TARGET_HOURS * config.RAW_FACTOR
    if r["seg_h"] > 0 and acc > 0:
        budget = config.TARGET_HOURS / (acc / r["seg_h"]) * 1.1
    budget = min(budget, config.RAW_MAX_HOURS)
    room_s = (budget - r["raw_h"]) * 3600
    fits = con.execute("SELECT COUNT(*) FROM videos WHERE speaker_id=? AND status='new' AND COALESCE(duration_s, 0) <= ?",
                       (speaker_id, room_s)).fetchone()[0] if room_s > 0 else 0
    return {"accepted_h": acc, "raw_h": r["raw_h"], "segmented_h": r["seg_h"], "segmented": r["seg_n"] or 0,
            "unsegmented": r["unseg_n"] or 0, "new": r["new_n"] or 0, "failed": r["bad_n"] or 0,
            "videos": r["all_n"] or 0, "budget_h": budget, "fits": fits}


def spread(segs, cap_s: float) -> list:
    """Pick at most cap_s seconds of one speaker's kept pieces, taking one piece from each video in turn (videos in
    the order given), so the dataset covers as many recording sessions as possible. cap_s <= 0 = keep all."""
    if cap_s <= 0:
        return list(segs)
    by_video: dict = {}
    for s in segs:
        by_video.setdefault(s["video_key"], []).append(s)
    queues, out, total, i = list(by_video.values()), [], 0.0, 0
    while queues:
        q = queues[i % len(queues)]
        s = q.pop(0)
        if total + s["dur_s"] > cap_s:
            break
        out.append(s)
        total += s["dur_s"]
        if not q:
            queues.remove(q)
        else:
            i += 1
    order = {id(s): n for n, s in enumerate(segs)}
    return sorted(out, key=lambda s: order[id(s)])        # back to video / time order


def used_hours(accepted_h: float) -> float:
    """Kept speech that goes into the dataset (KEPT_MAX_HOURS cap)."""
    return min(accepted_h, config.KEPT_MAX_HOURS)


def speaker_state(p: dict) -> str:
    """complete | enough (1-2 h, nothing left to try) | collecting | dropped-worthy ('short')."""
    if p["accepted_h"] >= config.TARGET_HOURS:
        return "complete"
    exhausted = p["unsegmented"] == 0 and p.get("fits", 0) == 0    # budget used up, or no remaining video fits it
    if p["segmented"] >= 4 and p["accepted_h"] < 0.05 * p["segmented_h"]:
        return "short"            # 4+ videos and under 5 % is the speaker: wrong voice print or wrong channel
    if exhausted:
        return "enough" if p["accepted_h"] >= config.MIN_HOURS else "short"
    return "collecting"


def snapshot(con) -> None:
    """Write today's totals (active speakers only) into `snapshots`; auto.py calls it after every step."""
    spk = con.execute("SELECT speaker_id, gender FROM speakers WHERE COALESCE(verified, 1)=1").fetchall()
    done = {"f": 0, "m": 0}
    acc = 0.0
    for r in spk:
        p = progress(con, r["speaker_id"])
        acc += p["accepted_h"]
        if speaker_state(p) in ("complete", "enough"):
            done[r["gender"]] += 1
    raw = con.execute("SELECT COALESCE(SUM(duration_s),0)/3600.0 FROM videos WHERE status IN ('downloaded','segmented')"
                      ).fetchone()[0]
    vids = con.execute("SELECT COUNT(*) FROM videos WHERE status IN ('downloaded','segmented')").fetchone()[0]
    ch = con.execute("SELECT COUNT(*) FROM candidates WHERE checked_at IS NOT NULL").fetchone()[0]
    con.execute("INSERT INTO snapshots (f, m, f_done, m_done, accepted_h, raw_h, videos, channels_checked) "
                "VALUES (?,?,?,?,?,?,?,?)", (sum(r["gender"] == "f" for r in spk), sum(r["gender"] == "m" for r in spk),
                                             done["f"], done["m"], round(acc, 4), round(raw, 4), vids, ch))
