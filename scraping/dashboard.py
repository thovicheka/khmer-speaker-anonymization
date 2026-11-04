"""Progress website for the scraping pipeline: watch speakers, hours and the live log, and listen to clips.

    .venvs/scraping/bin/uvicorn scraping.dashboard:app --host 127.0.0.1 --port 8766

Private: it plays real people's voices. Keep it on the tailnet (never Funnel) and behind the token: the first visit
asks for SCRAPE_DASHBOARD_TOKEN (generated into DATA_DIR/dashboard_token if unset) and remembers it in a cookie.
Read-only: it never changes the database; it only cuts clips out of raw/ to play them.
"""
from __future__ import annotations

import hmac
import os
import secrets
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

STATIC = Path(__file__).parent / "static"
COOKIE = "ksa_scrape"


def token() -> str:
    v = os.environ.get("SCRAPE_DASHBOARD_TOKEN")
    if v:
        return v
    f = config.DATA_DIR / "dashboard_token"
    if not f.exists():
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(secrets.token_urlsafe(18))
        f.chmod(0o600)
    return f.read_text().strip()


def authed(request: Request) -> None:
    if not hmac.compare_digest(request.cookies.get(COOKIE, ""), token()):
        raise HTTPException(401, "log in first")


app = FastAPI(title="KSA scraping dashboard", docs_url=None, redoc_url=None)

LOGIN = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Scraping dashboard</title><style>body{font-family:system-ui;max-width:360px;margin:15vh auto;padding:0 16px}
input,button{font:inherit;padding:8px;width:100%;box-sizing:border-box;margin-top:8px}</style>
<h2>Scraping dashboard</h2><form method=post action=login><input name=token type=password placeholder="token" autofocus>
<button>Open</button></form><p style="color:#888">The token is in SCRAPE_DASHBOARD_TOKEN or data/scraped_v1/dashboard_token.</p>"""


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    if not hmac.compare_digest(request.cookies.get(COOKIE, ""), token()):
        return HTMLResponse(LOGIN)
    return FileResponse(STATIC / "dashboard.html")


@app.post("/login")
def login(token_: str = Form(alias="token")):
    r = RedirectResponse("./", status_code=303)
    if hmac.compare_digest(token_, token()):
        r.set_cookie(COOKIE, token_, httponly=True, samesite="strict", max_age=30 * 24 * 3600)
    return r


@app.get("/api/summary", dependencies=[Depends(authed)])
def summary():
    with db.connect() as con:
        spk = con.execute("SELECT speaker_id, gender, verified FROM speakers").fetchall()
        active = [s for s in spk if s["verified"] != 0]
        states = {s["speaker_id"]: db.speaker_state(db.progress(con, s["speaker_id"])) for s in active}
        done = {g: sum(1 for s in active if s["gender"] == g and states[s["speaker_id"]] in ("complete", "enough"))
                for g in "fm"}
        last = con.execute("SELECT at, message FROM events WHERE step='auto' ORDER BY id DESC LIMIT 1").fetchone()
        latest = con.execute("SELECT at FROM events ORDER BY id DESC LIMIT 1").fetchone()
        return {
            "goal": {"f": config.WOMEN, "m": config.MEN, "hours_each": config.TARGET_HOURS, "min_hours": config.MIN_HOURS},
            "speakers": {g: sum(1 for s in active if s["gender"] == g) for g in "fm"},
            "complete": done, "dropped": sum(1 for s in spk if s["verified"] == 0),
            "accepted_hours": round(sum(db.accepted_hours(con, s["speaker_id"]) for s in active), 2),
            "transcribed": con.execute("SELECT COUNT(*) FROM segments WHERE status='accepted' AND transcript_asr IS NOT NULL"
                                       ).fetchone()[0],
            "accepted_clips": con.execute("SELECT COUNT(*) FROM segments WHERE status='accepted'").fetchone()[0],
            "raw_hours": round((con.execute("""SELECT COALESCE(SUM(duration_s),0) FROM videos
                                               WHERE status IN ('downloaded','segmented')""").fetchone()[0]) / 3600, 2),
            "videos": dict(con.execute("SELECT status, COUNT(*) FROM videos GROUP BY status").fetchall()),
            "candidates": dict(con.execute("SELECT status, COUNT(*) FROM candidates GROUP BY status").fetchall()),
            "activity": dict(last) if last else None, "last_event_at": latest["at"] if latest else None,
            "stop_requested": (config.DATA_DIR / "STOP").exists(),
        }


@app.get("/api/speakers", dependencies=[Depends(authed)])
def speakers():
    out = []
    with db.connect() as con:
        for s in con.execute("SELECT * FROM speakers ORDER BY speaker_id").fetchall():
            p = db.progress(con, s["speaker_id"])
            src = con.execute("SELECT url, notes FROM sources WHERE speaker_id=? ORDER BY source_id LIMIT 1",
                              (s["speaker_id"],)).fetchone()
            ch = con.execute("SELECT channel FROM videos WHERE speaker_id=? AND channel IS NOT NULL LIMIT 1",
                             (s["speaker_id"],)).fetchone()
            last = con.execute("SELECT at, message FROM events WHERE speaker_id=? ORDER BY id DESC LIMIT 1",
                               (s["speaker_id"],)).fetchone()
            state = "rejected" if s["verified"] == 0 else db.speaker_state(p)
            out.append({"speaker_id": s["speaker_id"], "gender": s["gender"], "state": state,
                        "verified": s["verified"], "note": s["review_note"], "voice_print": s["method"],
                        "channel": ch["channel"] if ch else None, "source_url": src["url"] if src else None,
                        "accepted_h": round(p["accepted_h"], 3), "raw_h": round(p["raw_h"], 2),
                        "budget_h": round(p["budget_h"], 1), "videos_done": p["segmented"],
                        "videos_waiting": p["unsegmented"], "videos_left": p["new"],
                        "last": dict(last) if last else None})
    return out


@app.get("/api/events", dependencies=[Depends(authed)])
def events(after: int = 0, limit: int = 150):
    with db.connect() as con:
        rows = con.execute("SELECT * FROM events WHERE id>? ORDER BY id DESC LIMIT ?", (after, min(limit, 500))).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/candidates", dependencies=[Depends(authed)])
def candidates(limit: int = 60):
    with db.connect() as con:
        rows = con.execute("""SELECT channel, channel_url, found_by, status, reason, gender, f0_median, khmer_lid, main_share,
                                     eligible_hours, speaker_id, checked_at FROM candidates
                              WHERE checked_at IS NOT NULL ORDER BY checked_at DESC LIMIT ?""", (min(limit, 300),)).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/speakers/{speaker_id}/clips", dependencies=[Depends(authed)])
def clips(speaker_id: str, n: int = 8, which: str = "accepted"):
    if which not in ("accepted", "other_voice"):
        raise HTTPException(400, "which = accepted | other_voice")
    with db.connect() as con:
        rows = con.execute("""SELECT s.clip_id, s.start_s, s.end_s, s.dur_s, s.sim, s.transcript_asr, v.url, v.platform,
                                     v.title FROM segments s JOIN videos v ON v.video_key=s.video_key
                              WHERE v.speaker_id=? AND s.status=? ORDER BY RANDOM() LIMIT ?""",
                           (speaker_id, which, min(n, 30))).fetchall()
    from scraping.transcribe import url_at
    return [{**dict(r), "source_url_at": url_at(r["url"], r["platform"], r["start_s"])} for r in rows]


@app.get("/api/clip/{clip_id}.wav", dependencies=[Depends(authed)])
def clip_audio(clip_id: str):
    with db.connect() as con:
        r = con.execute("""SELECT s.start_s, s.end_s, v.wav_path FROM segments s JOIN videos v ON v.video_key=s.video_key
                           WHERE s.clip_id=?""", (clip_id,)).fetchone()
    if not r or not r["wav_path"] or not (config.DATA_DIR / r["wav_path"]).exists():
        raise HTTPException(404, "audio not on this machine")
    path = config.DATA_DIR / r["wav_path"]
    sr = sf.info(path).samplerate
    x, _ = sf.read(path, start=int(r["start_s"] * sr), stop=int(r["end_s"] * sr), dtype="float32")
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak > 0:
        x = x * min(0.9 / peak, 10.0)    # louder for listening; the stored audio is not changed
    import io
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return Response(buf.getvalue(), media_type="audio/wav", headers={"Cache-Control": "private, max-age=3600"})
