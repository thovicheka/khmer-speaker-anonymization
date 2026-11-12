"""Progress website for the scraping pipeline: watch speakers, hours and the live log, and listen to clips.

    .venvs/scraping/bin/uvicorn scraping.dashboard:app --host 127.0.0.1 --port 8766

Who sees what (team leader, 2026-11-06):
  - from the tailnet (a Tailscale device talking to Kali directly): everything, no login (SCRAPE_TAILNET_NO_LOGIN=0
    turns this off);
  - from anywhere else, e.g. the public Funnel link (Tailscale's proxy connects from Kali itself): the numbers-only
    pages (PUBLIC_PAGES: no audio, no channel names, no log text) are open; the pages that play real voices, show
    channel names or change data ask once for the token SCRAPE_DASHBOARD_TOKEN (generated into
    DATA_DIR/dashboard_token if unset), kept in a cookie for 30 days. The audio is never served without one of the two.
Read-only except the Evaluate page (/evaluate): teammates confirm or reject speakers, edit what we know about a speaker
(gender, age group, accent, style, audio quality, note) and go through a confirmed speaker's clips one by one (fix the
transcript, mark the clip usable or not). Those edits change only those speakers columns and segments.transcript_human
/ human_by / human_ok*, and
each one is logged in `events` (step 'evaluate') with the editor's name. Open to anyone with the dashboard token for
now; set SCRAPE_EDIT_PASSWORD to require a second password for edits (team leader, 2026-11-06).
"""
from __future__ import annotations

import hmac
import json
import ipaddress
import os
import re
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


_TAILNET = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48")]


def from_tailnet(request: Request) -> bool:
    """True for a Tailscale device connecting straight to the dashboard. False for requests relayed by a proxy on
    this machine (Tailscale Funnel / serve connect from Kali's own address and add forwarding headers), for
    localhost, and for anything outside Tailscale's address ranges."""
    if os.environ.get("SCRAPE_TAILNET_NO_LOGIN", "1") == "0":
        return False
    if any(h in request.headers for h in ("tailscale-funnel-request", "x-forwarded-for", "forwarded")):
        return False
    client = request.client.host if request.client else ""
    server = (request.scope.get("server") or ("",))[0]
    if not client or client == server or client in ("127.0.0.1", "::1"):
        return False
    try:
        ip = ipaddress.ip_address(client)
    except ValueError:
        return False
    return any(ip in n for n in _TAILNET)


def logged_in(request: Request) -> bool:
    return from_tailnet(request) or hmac.compare_digest(request.cookies.get(COOKIE, ""), token())


def authed(request: Request) -> None:
    if not logged_in(request):
        raise HTTPException(401, "log in first")


app = FastAPI(title=f"KSA {config.SITE_NAME or 'scraping'} dashboard", docs_url=None, redoc_url=None)

LOGIN = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Scraping dashboard</title><style>body{font-family:system-ui;max-width:380px;margin:15vh auto;padding:0 16px}
input,button{font:inherit;padding:8px;width:100%;box-sizing:border-box;margin-top:8px}a{color:#1d4ed8}</style>
<h2>Log in once</h2><p>This page plays real people's voices. Type the dashboard password once: this browser then stays logged in for a year, with no other password anywhere.</p>
<form method=post action="{base}login"><input type=hidden name=next value="{next}">
<input name=token type=password placeholder="password" autofocus><button>Open</button></form>
<p><a href="{base}">← back to the overview</a> (open to everyone: numbers, charts, history)</p>"""

# Open to everyone, also through the public link: numbers, charts and diagrams only (no audio, no channel names).
PUBLIC_PAGES = {"/", "/results", "/history", "/architecture", "/timing"}


# One real page per menu entry (each answers one question; common.js draws the same header and menu on all of them).
PAGES = {"/": "dashboard.html", "/speakers": "speakers.html", "/channels": "channels.html",
         "/system": "system.html", "/logs": "logs.html",
         "/results": "results.html", "/history": "history.html", "/architecture": "architecture.html",
         "/timing": "timing.html", "/evaluate": "evaluate.html"}
ASSETS = {"common.css": "text/css", "common.js": "text/javascript",          # shared look + header; no data inside
          "history.css": "text/css", "history-data.js": "text/javascript"}  # facts for Results/History/Architecture/Timing


def login_page(request: Request) -> HTMLResponse:
    path = request.url.path
    base = "../" * max(0, path.count("/") - 1) or "./"
    return HTMLResponse(LOGIN.replace("{base}", base).replace("{next}", path.lstrip("/")), status_code=401)


def _html(file: str):
    """A static page; with SCRAPE_SITE_NAME set (e.g. a second data folder), its name replaces "Scraping"."""
    if not config.SITE_NAME and not config.SITE_MODE:
        return FileResponse(STATIC / file, headers={"Cache-Control": "no-cache"})
    name = (config.SITE_NAME or "Scraping").replace("<", "").replace("&", "")
    text = (STATIC / file).read_text(encoding="utf-8").replace("<title>Scraping", f"<title>{name}")
    js = f"window.SITE_NAME = {json.dumps(name)}; window.SITE_MODE = {json.dumps(config.SITE_MODE)};"
    text = text.replace("</head>", f"<script>{js}</script></head>", 1)
    return HTMLResponse(text, headers={"Cache-Control": "no-cache"})


# pages about the automatic search and its history (history-data.js): meaningless for a team-picked list
CHOSEN_HIDDEN = {"/channels", "/results", "/history", "/architecture", "/timing"}


def _page(path: str, file: str):
    def page(request: Request):
        if config.SITE_MODE == "chosen" and path in CHOSEN_HIDDEN:
            return Response("Not part of Chosen-Channels (the team picked the channels; there is no search history).",
                            status_code=404, media_type="text/plain")
        if path not in PUBLIC_PAGES and not logged_in(request):
            return login_page(request)
        return _html(file)
    return page


for _path, _file in PAGES.items():
    app.add_api_route(_path, _page(_path, _file), methods=["GET"], response_class=HTMLResponse, include_in_schema=False)


@app.get("/static/{name}")
def asset(name: str):
    if name not in ASSETS:
        raise HTTPException(404, "not found")
    return FileResponse(STATIC / name, media_type=ASSETS[name], headers={"Cache-Control": "no-cache"})


LOGS = {"auto": "auto.log", "backup": "backup.log"}          # the only files /api/logs may read
NOISE = ("UserWarning", "available_backends = ", "warnings.warn(")   # torchaudio deprecation lines, ~2 per step


@app.get("/api/logs/{name}", dependencies=[Depends(authed)])
def log_tail(name: str, lines: int = 300, q: str = "", hide_noise: bool = True):
    """The last `lines` lines of one pipeline log (optionally only lines containing `q`, case-insensitive)."""
    if name not in LOGS:
        raise HTTPException(404, "unknown log")
    path = config.DATA_DIR / LOGS[name]
    if not path.exists():
        return {"name": name, "lines": [], "size_mb": 0, "found": False}
    lines = max(1, min(lines, 5000))
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        start = max(0, size - 4_000_000)                       # last ~4 MB is plenty for 5,000 lines
        f.seek(start)
        text = f.read().decode(errors="replace").splitlines()[1 if start else 0:]   # a cut first line is dropped
    if hide_noise:
        text = [ln for ln in text if not any(n in ln for n in NOISE)]
    if q:
        ql = q.lower()
        text = [ln for ln in text if ql in ln.lower()]
    return {"name": name, "lines": text[-lines:], "size_mb": round(size / 1e6, 1), "found": True}


@app.get("/api/me")
def me(request: Request):
    """Lets the menu mark the pages that will ask for the token."""
    return {"logged_in": logged_in(request), "tailnet": from_tailnet(request),
            "public_pages": sorted(p.strip("/") for p in PUBLIC_PAGES)}


@app.post("/login")
def login(token_: str = Form(alias="token"), next_: str = Form("", alias="next")):
    nxt = next_ if ("/" + next_.split("/")[0]) in PAGES or next_.startswith("speaker/") else ""
    r = RedirectResponse("./" + nxt, status_code=303)
    if hmac.compare_digest(token_, token()):
        r.set_cookie(COOKIE, token_, httponly=True, samesite="lax", max_age=365 * 24 * 3600)   # one login per browser
    return r


@app.get("/api/summary")   # public: numbers only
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
            "mode": config.SITE_MODE,
            "goal": {"f": config.WOMEN, "m": config.MEN, "hours_each": config.TARGET_HOURS, "min_hours": config.MIN_HOURS,
                     "kept_max": config.KEPT_MAX_HOURS, "raw_max": config.RAW_MAX_HOURS},
            "speakers": {g: sum(1 for s in active if s["gender"] == g) for g in "fm"},
            "complete": done, "dropped": sum(1 for s in spk if s["verified"] == 0),
            "accepted_hours": round(sum(db.accepted_hours(con, s["speaker_id"]) for s in active), 2),
            "used_hours": round(sum(db.used_hours(db.accepted_hours(con, s["speaker_id"])) for s in active), 2),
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


STEPS = ["find_sources", "discover", "download", "segment", "link", "transcribe", "review", "export_manifest"]


def _procs() -> list[str]:
    """Command lines of this user's running `python -m scraping.*` processes (read from /proc; Linux only)."""
    out = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode(errors="replace") for a in cmd if a]
        if "-m" in args:
            i = args.index("-m")
            if i + 1 < len(args) and args[i + 1].startswith("scraping."):
                out.append(" ".join(args[i + 1:]))
    return out


def _dir_gb(path: Path) -> float:
    total = 0
    if path.exists():
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    return round(total / 1e9, 2)


_size_cache: dict = {"at": 0.0, "val": {}}


@app.get("/api/system")   # public: numbers only
def system():
    """Is the loop alive, which step runs now, and how busy is the machine."""
    import shutil
    import time
    procs = _procs()
    loop = any(p.startswith("scraping.auto") for p in procs)
    steps_now = [p for p in procs if not p.startswith(("scraping.auto", "scraping.dashboard", "scraping.backup_r2"))]
    now = steps_now[0] if steps_now else None
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0]) / 1e6          # kB -> GB
    except OSError:
        pass
    du = shutil.disk_usage(config.DATA_DIR if config.DATA_DIR.exists() else REPO)
    if time.time() - _size_cache["at"] > 120:          # walking raw/ is slow: at most every 2 min
        _size_cache["val"] = {d: _dir_gb(config.DATA_DIR / d) for d in ("raw", "emb", "clips")}
        _size_cache["at"] = time.time()
    with db.connect() as con:
        r = con.execute("SELECT at, message FROM events WHERE step='auto' AND message LIKE '%running:%' "
                        "ORDER BY id DESC LIMIT 1").fetchone()
    running = sorted({p.split()[0].split(".")[1] for p in steps_now})
    return {"loop_running": loop, "current": now, "current_step": running[0] if running else None,
            "running": running, "running_cmds": steps_now,
            "step_started": dict(r) if r else None, "steps": STEPS,
            "load": [round(x, 2) for x in os.getloadavg()], "cpus": os.cpu_count(),
            "mem_used_gb": round(mem.get("MemTotal", 0) - mem.get("MemAvailable", 0), 1),
            "mem_total_gb": round(mem.get("MemTotal", 0), 1),
            "disk_free_gb": round(du.free / 1e9, 1), "disk_total_gb": round(du.total / 1e9, 1),
            "data_gb": _size_cache["val"]}


BACKUP_LOG = "backup.log"
_UNIT = {"B": 1e-9, "KiB": 1024 / 1e9, "MiB": 1024**2 / 1e9, "GiB": 1024**3 / 1e9, "TiB": 1024**4 / 1e9}
# rclone --stats-one-line, e.g. "2026/11/05 14:55:29 INFO  :     2.069 GiB / 23.978 GiB, 9%, 6.208 MiB/s, ETA 1h14s (xfr#1471/3997)"
_STATS = re.compile(r"^(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d) INFO\s+:\s+([\d.]+) (\w+) / ([\d.]+) (\w+), (\d+)%, "
                    r"([\d.]+) (\w+)/s, ETA (\S+)(?: \(xfr#(\d+)/(\d+)\))?")


def _gb(num: str, unit: str) -> float:
    return round(float(num) * _UNIT.get(unit, 0), 3)


def backup_status(log_path: Path, procs: list[str], last_done: dict | None) -> dict:
    """What the R2 backup (scraping/backup_r2.py) is doing, read from the tail of its log: the last run's latest
    rclone progress line and how many errors it printed. Never contacts R2."""
    running = any(p.startswith("scraping.backup_r2 run") for p in procs)
    out = {"running": running, "last_done": last_done, "log_found": log_path.exists(), "progress": None,
           "errors": 0, "files_planned": None}
    if not log_path.exists():
        return out
    with open(log_path, "rb") as f:
        f.seek(max(0, f.seek(0, 2) - 512_000))
        lines = f.read().decode(errors="replace").splitlines()
    start = max((i for i, ln in enumerate(lines) if ln.startswith("backup: ") and " files -> " in ln), default=None)
    if start is None:
        return out
    run = lines[start:]
    out["files_planned"] = int(run[0].split()[1])
    out["errors"] = sum(" ERROR " in ln for ln in run)
    for ln in reversed(run):
        m = _STATS.match(ln)
        if m:
            at, done_n, done_u, tot_n, tot_u, pct, sp_n, sp_u, eta, x, xt = m.groups()
            out["progress"] = {"at": at.replace("/", "-").replace(" ", "T"),     # Kali's local time
                               "done_gb": _gb(done_n, done_u), "total_gb": _gb(tot_n, tot_u), "percent": int(pct),
                               "speed_mb_s": round(float(sp_n) * _UNIT.get(sp_u, 0) * 1000, 2), "eta": eta,
                               "files_done": int(x) if x else None, "files_total": int(xt) if xt else None}
            break
    return out


@app.get("/api/backup")   # public: numbers only
def backup():
    with db.connect() as con:
        r = con.execute("SELECT at, message FROM events WHERE step='backup' ORDER BY id DESC LIMIT 1").fetchone()
    return backup_status(config.DATA_DIR / BACKUP_LOG, _procs(), dict(r) if r else None)


@app.get("/api/history")   # public: numbers only
def history(points: int = 300):
    """Snapshots written by auto.py after each step, thinned to at most `points` rows for the chart."""
    with db.connect() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM snapshots ORDER BY at").fetchall()]
    if len(rows) > points:
        k = len(rows) / points
        rows = [rows[int(i * k)] for i in range(points)] + [rows[-1]]
    return rows


@app.get("/api/funnel")   # public: numbers only
def funnel():
    """How much has passed each step, from channels found to transcribed clips."""
    with db.connect() as con:
        one = lambda q: con.execute(q).fetchone()[0] or 0  # noqa: E731
        return {
            "find_sources": {"found": one("SELECT COUNT(*) FROM candidates"),
                             "sized": one("SELECT COUNT(*) FROM candidates WHERE status<>'new'"),
                             "listened": one("SELECT COUNT(*) FROM candidates WHERE khmer_lid IS NOT NULL OR status IN ('accepted','added')"),
                             "good": one("SELECT COUNT(*) FROM candidates WHERE status IN ('accepted','added')")},
            "discover": {"videos listed": one("SELECT COUNT(*) FROM videos"),
                         "skipped": one("SELECT COUNT(*) FROM videos WHERE status='skipped'")},
            "download": {"downloaded": one("SELECT COUNT(*) FROM videos WHERE status IN ('downloaded','segmented')"),
                         "raw h": round(one("SELECT SUM(duration_s) FROM videos WHERE status IN ('downloaded','segmented')")
                                        / 3600, 1),
                         "failed": one("SELECT COUNT(*) FROM videos WHERE status='error'")},
            "segment": {"videos cut": one("SELECT COUNT(*) FROM videos WHERE status='segmented'"),
                        "pieces": one("SELECT COUNT(*) FROM segments")},
            "link": {"kept": one("SELECT COUNT(*) FROM segments WHERE status='accepted'"),
                     "other voice": one("SELECT COUNT(*) FROM segments WHERE status='other_voice'"),
                     "waiting": one("SELECT COUNT(*) FROM segments WHERE status='pending'")},
            "transcribe": {"done": one("SELECT COUNT(*) FROM segments WHERE status='accepted' AND transcript_asr IS NOT NULL"),
                           "human": one("SELECT COUNT(*) FROM segments WHERE transcript_human IS NOT NULL")},
            "review": {"verified": one("SELECT COUNT(*) FROM speakers WHERE verified=1 AND verified_by<>'auto'"),
                       "dropped": one("SELECT COUNT(*) FROM speakers WHERE verified=0")},
            "export_manifest": {"exported clips": _count_csv(config.DATA_DIR / "clips.csv")},
        }


def _count_csv(p: Path) -> int:
    try:
        with p.open(encoding="utf-8") as f:
            return max(sum(1 for _ in f) - 1, 0)
    except OSError:
        return 0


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
                        "accepted_h": round(p["accepted_h"], 3), "used_h": round(db.used_hours(p["accepted_h"]), 3),
                        "raw_h": round(p["raw_h"], 2),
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


def _reason_kind(reason: str) -> str:
    """'only 0.6 h in 3 long videos' -> 'only N h in N long videos', so the same reason is counted together."""
    r = re.sub(r"\s*\([^)]*\)", "", reason or "")
    r = re.sub(r"\bS\d{4}\b", "one of our speakers", r)
    return re.sub(r"(?<![A-Za-z])\d+(\.\d+)?", "N", r).strip() or "(no reason written)"   # keeps "F0"


@app.get("/api/candidates/reasons", dependencies=[Depends(authed)])
def candidate_reasons(top: int = 12):
    """How many channels were found / listened to / kept, and the most common reasons for a rejection."""
    from collections import Counter
    with db.connect() as con:
        status = dict(con.execute("SELECT status, COUNT(*) FROM candidates GROUP BY status").fetchall())
        good = dict(con.execute("SELECT gender, COUNT(*) FROM candidates WHERE status IN ('accepted','added') "
                                "GROUP BY gender").fetchall())
        checked = con.execute("SELECT COUNT(*) FROM candidates WHERE checked_at IS NOT NULL").fetchone()[0]
        why = Counter(_reason_kind(r[0]) for r in con.execute(
            "SELECT reason FROM candidates WHERE status IN ('rejected','too_small')"))
    return {"total": sum(status.values()), "checked": checked, "status": status, "good_by_gender": good,
            "reasons": [{"reason": k, "n": n} for k, n in why.most_common(max(1, min(top, 50)))]}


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


# ------------------------------------------------------------------ one speaker's page: every judged clip

STATUSES = ("accepted", "other_voice", "distorted", "pending")


def _speaker_or_404(con, speaker_id: str):
    s = con.execute("SELECT * FROM speakers WHERE speaker_id=?", (speaker_id,)).fetchone()
    if not s:
        raise HTTPException(404, "no such speaker")
    return s


def _used(con, speaker_id: str) -> dict[str, float]:
    """The kept clips that go into the dataset (at most SCRAPE_KEPT_MAX_HOURS), the same pick and order as
    transcribe.accepted and export_manifest. A rejected speaker (verified=0) has none; clips a teammate rejected on
    the Evaluate page (human_ok=0) are left out and the next kept clip takes their place."""
    if con.execute("SELECT verified FROM speakers WHERE speaker_id=?", (speaker_id,)).fetchone()["verified"] == 0:
        return {}
    rows = con.execute("""SELECT s.clip_id, s.video_key, s.dur_s FROM segments s JOIN videos v ON v.video_key=s.video_key
                          WHERE v.speaker_id=? AND s.status='accepted' AND COALESCE(s.human_ok, 1)=1
                          ORDER BY v.position, s.video_key, s.idx""",
                       (speaker_id,)).fetchall()
    return {r["clip_id"]: r["dur_s"] for r in db.spread(rows, config.KEPT_MAX_HOURS * 3600)}


@app.get("/speaker/{speaker_id}", response_class=HTMLResponse)
def speaker_page(request: Request, speaker_id: str):
    if not logged_in(request):
        return login_page(request)
    return _html("speaker.html")


@app.get("/api/speakers/{speaker_id}/detail", dependencies=[Depends(authed)])
def speaker_detail(speaker_id: str):
    with db.connect() as con:
        s = _speaker_or_404(con, speaker_id)
        p = db.progress(con, speaker_id)
        counts = {r["status"]: {"n": r["n"], "h": round(r["h"] / 3600, 3)} for r in con.execute(
            """SELECT s.status, COUNT(*) n, SUM(s.dur_s) h FROM segments s JOIN videos v ON v.video_key=s.video_key
               WHERE v.speaker_id=? GROUP BY s.status""", (speaker_id,))}
        used = _used(con, speaker_id)
        used_h = sum(used.values())
        videos = [dict(r) for r in con.execute(
            """SELECT v.video_key, v.title, v.url, v.upload_date, v.duration_s, v.status, v.main_share,
                      SUM(s.status='accepted') kept, SUM(s.status='other_voice') other,
                      SUM(s.status='distorted') distorted, SUM(s.status='pending') pending
               FROM videos v LEFT JOIN segments s ON s.video_key=v.video_key
               WHERE v.speaker_id=? AND v.status IN ('downloaded','segmented')
               GROUP BY v.video_key ORDER BY v.position""", (speaker_id,))]
        src = con.execute("SELECT url FROM sources WHERE speaker_id=? ORDER BY source_id LIMIT 1", (speaker_id,)).fetchone()
        ch = con.execute("SELECT channel FROM videos WHERE speaker_id=? AND channel IS NOT NULL LIMIT 1",
                         (speaker_id,)).fetchone()
        state = "rejected" if s["verified"] == 0 else db.speaker_state(p)
    return {"speaker_id": speaker_id, "gender": s["gender"], "state": state, "verified": s["verified"],
            "verified_by": s["verified_by"], "note": s["review_note"], "voice_print": s["method"],
            "sim_threshold": s["sim_threshold"] or config.SIM_THRESHOLD,
            "channel": ch["channel"] if ch else None, "source_url": src["url"] if src else None,
            "raw_h": round(p["raw_h"], 2), "accepted_h": round(p["accepted_h"], 3),
            "used": {"n": len(used), "h": round(used_h / 3600, 3)}, "kept_max_h": config.KEPT_MAX_HOURS,
            "counts": counts, "videos": videos}


@app.get("/api/speakers/{speaker_id}/all_clips", dependencies=[Depends(authed)])
def speaker_clips(speaker_id: str, status: str = "accepted", video: str = "", sort: str = "time",
                  page: int = 1, per: int = 50):
    """Every judged clip of one speaker, a page at a time. status: accepted | used | other_voice | distorted |
    pending | all. sort: time (video order, then position in the video) | sim_low | sim_high | long."""
    if status not in (*STATUSES, "used", "all"):
        raise HTTPException(400, "status = accepted | used | other_voice | distorted | pending | all")
    order = {"time": "v.position, s.video_key, s.idx", "sim_low": "s.sim IS NULL, s.sim, s.clip_id",
             "sim_high": "s.sim DESC, s.clip_id", "long": "s.dur_s DESC, s.clip_id"}.get(sort)
    if order is None:
        raise HTTPException(400, "sort = time | sim_low | sim_high | long")
    per, page = max(1, min(per, 200)), max(page, 1)
    from scraping.transcribe import url_at
    with db.connect() as con:
        _speaker_or_404(con, speaker_id)
        used = _used(con, speaker_id)
        where, args = ["v.speaker_id=?"], [speaker_id]
        if status in STATUSES:
            where.append("s.status=?"); args.append(status)          # noqa: E702
        elif status == "used":
            where.append("s.status='accepted'")
        if video:
            where.append("s.video_key=?"); args.append(video)        # noqa: E702
        q = f"""SELECT s.clip_id, s.video_key, s.idx, s.start_s, s.end_s, s.dur_s, s.sim, s.status, s.rms_dbfs,
                       s.clip_ratio, s.transcript_asr, s.transcript_human, v.url, v.platform, v.title
                FROM segments s JOIN videos v ON v.video_key=s.video_key WHERE {' AND '.join(where)} ORDER BY {order}"""
        rows = con.execute(q, args).fetchall()
    if status == "used":
        rows = [r for r in rows if r["clip_id"] in used]
    chunk = rows[(page - 1) * per: page * per]
    return {"total": len(rows), "page": page, "per": per, "pages": max(1, -(-len(rows) // per)),
            "rows": [{**{k: r[k] for k in r.keys() if k not in ("url", "platform")}, "used": r["clip_id"] in used,
                      "source_url_at": url_at(r["url"], r["platform"], r["start_s"])} for r in chunk]}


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


# ------------------------------------------------------------------ Evaluate page: human checks (the only writes)

from pydantic import BaseModel  # noqa: E402


def can_edit(request: Request) -> None:
    """Who may change data from the Evaluate page. For now (team leader, 2026-11-06): anyone with the dashboard token.
    When SCRAPE_EDIT_PASSWORD is set, the request must also carry it in the X-Edit-Password header."""
    authed(request)
    pw = os.environ.get("SCRAPE_EDIT_PASSWORD")
    if pw and not hmac.compare_digest(request.headers.get("x-edit-password", ""), pw):
        raise HTTPException(403, "editing needs the edit password")


def _who(by: str) -> str:
    by = re.sub(r"\s+", " ", (by or "")).strip()[:40]
    if not by:
        raise HTTPException(400, "write your name or initials first")
    return by


def _cer_rows(con, speaker_id: str | None = None):
    q = """SELECT s.clip_id, s.transcript_asr, s.transcript_human, v.speaker_id FROM segments s
           JOIN videos v ON v.video_key=s.video_key WHERE s.transcript_human IS NOT NULL AND s.transcript_asr IS NOT NULL"""
    return con.execute(q + (" AND v.speaker_id=?" if speaker_id else ""), (speaker_id,) if speaker_id else ()).fetchall()


def _cer(rows) -> float | None:
    """Corpus CER in % of the ASR text against the human text (the project's Khmer normalisation, shared/eval)."""
    if not rows:
        return None
    from shared.eval.scoring import corpus_cer
    return round(corpus_cer([r["transcript_human"] for r in rows], [r["transcript_asr"] for r in rows]), 2)


@app.get("/api/eval/summary", dependencies=[Depends(authed)])
def eval_summary():
    with db.connect() as con:
        spk = con.execute("SELECT gender, verified, verified_by FROM speakers").fetchall()
        human = [s for s in spk if s["verified_by"] and s["verified_by"] != "auto"]
        rows = _cer_rows(con)
        by_spk: dict = {}
        for r in rows:
            by_spk.setdefault(r["speaker_id"], []).append(r)
        editors = con.execute("SELECT COUNT(DISTINCT human_by) FROM segments WHERE transcript_human IS NOT NULL").fetchone()[0]
    active = [s for s in spk if not (s["verified"] == 0 and s["verified_by"] == "auto")]
    return {"speakers": len(active),
            "checked": {g: sum(1 for s in human if s["gender"] == g and s["verified"] == 1) for g in "fm"},
            "rejected_by_team": sum(1 for s in human if s["verified"] == 0),
            "not_checked": sum(1 for s in active if s["verified"] is None),
            "human_transcripts": len(rows), "transcribers": editors, "cer": _cer(rows),
            "cer_speakers": [{"speaker_id": k, "n": len(v), "cer": _cer(v)} for k, v in sorted(by_spk.items())],
            "edit_password": bool(os.environ.get("SCRAPE_EDIT_PASSWORD"))}


@app.get("/api/eval/speakers", dependencies=[Depends(authed)])
def eval_speakers():
    """Every speaker a teammate could check (not the ones the pipeline itself dropped), with their state."""
    with db.connect() as con:
        rows = con.execute("""SELECT p.speaker_id, p.gender, p.verified, p.verified_by, p.verified_at, p.review_note
                              FROM speakers p WHERE NOT (COALESCE(p.verified, 1)=0 AND p.verified_by='auto')
                              ORDER BY p.speaker_id""").fetchall()
        # one pass over the kept pieces of every speaker ("+s.status": see db.accepted_hours)
        kept = {r["speaker_id"]: r for r in con.execute(
            """SELECT v.speaker_id, SUM(s.dur_s) / 3600.0 h, COUNT(*) n, SUM(s.human_ok=1) ok, SUM(s.human_ok=0) bad,
                      SUM(CASE WHEN s.human_ok=0 THEN s.dur_s END) / 3600.0 bad_h, SUM(s.transcript_human IS NOT NULL) human_n
               FROM segments s JOIN videos v ON v.video_key=s.video_key WHERE +s.status='accepted' GROUP BY v.speaker_id""")}
    out = []
    for r in rows:
        state = "not checked" if r["verified"] is None else ("confirmed" if r["verified"] == 1 else "rejected")
        k = kept.get(r["speaker_id"])
        out.append({**dict(r), "state": state, "accepted_h": round(k["h"], 3) if k else 0.0,
                    "clips": k["n"] if k else 0, "clips_ok": (k["ok"] or 0) if k else 0,
                    "clips_rejected": (k["bad"] or 0) if k else 0, "rejected_h": round(k["bad_h"] or 0, 3) if k else 0.0,
                    "human_n": (k["human_n"] or 0) if k else 0})
    return out


# What a teammate can write about a speaker (Evaluate page). Facts the pipeline measured (hours, videos, channel,
# voice print) are shown but not editable: changing them by hand would make them wrong.
INFO_CHOICES = {"age_group": ("", "18-30", "30-50", "50+", "unsure"),
                "style": ("", "podcast / talk", "vlog", "teaching", "news / reading", "religious / sermon",
                          "selling / live", "other"),
                "audio_quality": ("", "clean", "some noise", "noisy", "music in the background")}


@app.get("/api/eval/speaker/{speaker_id}/info", dependencies=[Depends(authed)])
def eval_info(speaker_id: str):
    """Everything about one speaker for the Evaluate page: the editable fields and the totals."""
    with db.connect() as con:
        s = _speaker_or_404(con, speaker_id)
        p = db.progress(con, speaker_id)
        used = _used(con, speaker_id)
        k = con.execute("""SELECT COUNT(*) n, SUM(s.human_ok=1) ok, SUM(s.human_ok=0) bad,
                                  SUM(CASE WHEN s.human_ok=1 THEN s.dur_s END) ok_s,
                                  SUM(CASE WHEN s.human_ok=0 THEN s.dur_s END) bad_s,
                                  SUM(s.transcript_human IS NOT NULL) human_n, COUNT(DISTINCT s.video_key) videos
                           FROM segments s JOIN videos v ON v.video_key=s.video_key
                           WHERE v.speaker_id=? AND +s.status='accepted'""", (speaker_id,)).fetchone()
        ch = con.execute("""SELECT COUNT(DISTINCT COALESCE(channel_url, channel)) n, MIN(upload_date) first,
                                   MAX(upload_date) last, MAX(channel) channel FROM videos
                            WHERE speaker_id=? AND status='segmented'""", (speaker_id,)).fetchone()
        src = con.execute("SELECT url FROM sources WHERE speaker_id=? ORDER BY source_id LIMIT 1", (speaker_id,)).fetchone()
    h = lambda sec: round((sec or 0) / 3600, 3)  # noqa: E731
    return {"speaker_id": speaker_id, "gender": s["gender"], "verified": s["verified"], "verified_by": s["verified_by"],
            "verified_at": s["verified_at"], "note": s["review_note"],
            **{f: s[f] for f in ("age_group", "accent", "style", "audio_quality")}, "choices": INFO_CHOICES,
            "voice_print": s["method"], "sim_threshold": s["sim_threshold"] or config.SIM_THRESHOLD,
            "channel": ch["channel"], "channels": ch["n"], "source_url": src["url"] if src else None,
            "upload_first": ch["first"], "upload_last": ch["last"],
            "totals": {"raw_h": round(p["raw_h"], 2), "videos": k["videos"] or 0,
                       "accepted_h": round(p["accepted_h"], 3), "clips": k["n"] or 0,
                       "used_h": h(sum(used.values())), "used_n": len(used), "kept_max_h": config.KEPT_MAX_HOURS,
                       "ok_n": k["ok"] or 0, "ok_h": h(k["ok_s"]), "rejected_n": k["bad"] or 0, "rejected_h": h(k["bad_s"]),
                       "human_n": k["human_n"] or 0}}


class SpeakerInfo(BaseModel):
    by: str
    gender: str = ""
    age_group: str = ""
    accent: str = ""
    style: str = ""
    audio_quality: str = ""
    note: str = ""


@app.post("/api/eval/speaker/{speaker_id}/info", dependencies=[Depends(can_edit)])
def eval_info_save(speaker_id: str, v: SpeakerInfo):
    """Save the fields a teammate can write about a speaker; each change is logged with the old and new value."""
    by = _who(v.by)
    new = {"gender": v.gender, "age_group": v.age_group, "accent": re.sub(r"\s+", " ", v.accent).strip()[:60],
           "style": v.style, "audio_quality": v.audio_quality,
           "review_note": re.sub(r"\s+", " ", v.note).strip()[:300]}
    if new["gender"] not in ("f", "m"):
        raise HTTPException(400, "gender = f | m")
    for f, ok in INFO_CHOICES.items():
        if new[f] not in ok:
            raise HTTPException(400, f"{f} = " + " | ".join(x or "(empty)" for x in ok))
    with db.connect() as con:
        s = _speaker_or_404(con, speaker_id)
        changed = [f for f in new if (s[f] or "") != new[f]]
        if not changed:
            return {"ok": True, "message": "nothing changed"}
        con.execute(f"UPDATE speakers SET {', '.join(f + '=?' for f in changed)} WHERE speaker_id=?",
                    [new[f] or None for f in changed] + [speaker_id])
        msg = "info: " + "; ".join(f"{f} {s[f] or '–'} -> {new[f] or '–'}" for f in changed)
        db.say(con, "evaluate", f"{msg} [by {by}]", speaker_id)
    return {"ok": True, "message": msg}


@app.get("/api/eval/speaker/{speaker_id}/clips", dependencies=[Depends(authed)])
def eval_clip_list(speaker_id: str):
    """Every kept piece of one speaker, in video order, short form (the text is fetched one clip at a time):
    [clip_id, seconds, similarity, human_ok (null/1/0), has human text, goes into the dataset]."""
    with db.connect() as con:
        _speaker_or_404(con, speaker_id)
        rows = con.execute("""SELECT s.clip_id, s.dur_s, s.sim, s.human_ok, s.transcript_human IS NOT NULL ht, s.video_key
                              FROM segments s JOIN videos v ON v.video_key=s.video_key
                              WHERE v.speaker_id=? AND +s.status='accepted' ORDER BY v.position, s.video_key, s.idx""",
                           (speaker_id,)).fetchall()
        used = _used(con, speaker_id)
    return {"speaker_id": speaker_id, "fields": ["clip_id", "dur_s", "sim", "human_ok", "has_text", "used"],
            "rows": [[r["clip_id"], round(r["dur_s"], 2), None if r["sim"] is None else round(r["sim"], 3), r["human_ok"],
                      int(r["ht"]), int(r["clip_id"] in used)] for r in rows]}


@app.get("/api/eval/clip/{clip_id}", dependencies=[Depends(authed)])
def eval_clip_get(clip_id: str):
    from scraping.transcribe import url_at
    with db.connect() as con:
        r = con.execute("""SELECT s.clip_id, s.start_s, s.dur_s, s.sim, s.status, s.transcript_asr, s.transcript_human,
                                  s.human_by, s.human_ok, s.human_ok_by, s.human_ok_at, s.human_note, v.speaker_id,
                                  v.url, v.platform, v.title FROM segments s JOIN videos v ON v.video_key=s.video_key
                           WHERE s.clip_id=?""", (clip_id,)).fetchone()
    if not r:
        raise HTTPException(404, "no such clip")
    return {**{k: r[k] for k in r.keys() if k not in ("url", "platform")},
            "source_url_at": url_at(r["url"], r["platform"], r["start_s"])}


@app.get("/api/eval/speaker/{speaker_id}/samples", dependencies=[Depends(authed)])
def eval_samples(speaker_id: str, n: int = 6, seed: int = 0):
    """Clips to judge a speaker by ear: random used clips from different videos + the 2 least similar used clips
    (where a wrong voice would show first)."""
    import random
    with db.connect() as con:
        s = _speaker_or_404(con, speaker_id)
        used = _used(con, speaker_id)
        rows = con.execute("""SELECT s.clip_id, s.video_key, s.start_s, s.dur_s, s.sim, s.transcript_asr, s.transcript_human,
                                     v.url, v.platform, v.title FROM segments s JOIN videos v ON v.video_key=s.video_key
                              WHERE v.speaker_id=? AND s.status='accepted'""", (speaker_id,)).fetchall()
    rows = [r for r in rows if r["clip_id"] in used] or rows
    rng = random.Random(seed)
    low = sorted([r for r in rows if r["sim"] is not None], key=lambda r: r["sim"])[:2]
    low_ids = {r["clip_id"] for r in low}
    by_video: dict = {}
    for r in rows:
        if r["clip_id"] not in low_ids:                    # the least similar ones are shown separately
            by_video.setdefault(r["video_key"], []).append(r)
    pick, videos = [], list(by_video.values())
    rng.shuffle(videos)
    while len(pick) < max(1, n - len(low)) and any(videos):
        for v in videos:
            if v and len(pick) < n - len(low):
                pick.append(v.pop(rng.randrange(len(v))))
    from scraping.transcribe import url_at
    clip = lambda r, why: {**{k: r[k] for k in ("clip_id", "dur_s", "sim", "transcript_asr", "transcript_human", "title")},  # noqa: E731
                           "why": why, "source_url_at": url_at(r["url"], r["platform"], r["start_s"])}
    return {"speaker_id": speaker_id, "gender": s["gender"], "verified": s["verified"], "verified_by": s["verified_by"],
            "note": s["review_note"], "clips": [clip(r, "random") for r in pick] +
            [clip(r, "least similar") for r in low]}


class SpeakerVerdict(BaseModel):
    action: str            # confirm | reject | gender | reset
    by: str
    note: str = ""
    gender: str = ""


@app.post("/api/eval/speaker/{speaker_id}", dependencies=[Depends(can_edit)])
def eval_speaker(speaker_id: str, v: SpeakerVerdict):
    import time
    by, now = _who(v.by), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    note = (v.note or "").strip()[:300]
    with db.connect() as con:
        s = _speaker_or_404(con, speaker_id)
        if s["verified"] == 0 and s["verified_by"] == "auto":
            raise HTTPException(409, "the pipeline dropped this speaker; nothing to check")
        if v.action == "confirm":
            con.execute("UPDATE speakers SET verified=1, verified_by=?, verified_at=?, review_note=? WHERE speaker_id=?",
                        (by, now, note or None, speaker_id))
            msg = "confirmed by ear (one person, right gender, a real voice)"
        elif v.action == "reject":
            if not note:
                raise HTTPException(400, "write why (e.g. two people, AI voice, child)")
            con.execute("UPDATE speakers SET verified=0, verified_by=?, verified_at=?, review_note=? WHERE speaker_id=?",
                        (by, now, note, speaker_id))
            msg = f"rejected: {note}"
        elif v.action == "gender":
            if v.gender not in ("f", "m"):
                raise HTTPException(400, "gender = f | m")
            con.execute("UPDATE speakers SET gender=? WHERE speaker_id=?", (v.gender, speaker_id))
            msg = f"gender changed {s['gender']} -> {v.gender}"
        elif v.action == "reset":
            con.execute("UPDATE speakers SET verified=NULL, verified_by=NULL, verified_at=NULL WHERE speaker_id=?",
                        (speaker_id,))
            msg = "check undone (back to not checked)"
        else:
            raise HTTPException(400, "action = confirm | reject | gender | reset")
        db.say(con, "evaluate", f"{msg} [by {by}]", speaker_id)
    return {"ok": True, "message": msg}


class ClipText(BaseModel):
    by: str
    text: str | None = None    # None = leave the human text as it is; "" = remove it
    verdict: str = ""          # "" = leave as it is | ok | reject | clear
    note: str = ""             # why the clip was rejected


@app.post("/api/eval/clip/{clip_id}", dependencies=[Depends(can_edit)])
def eval_clip(clip_id: str, t: ClipText):
    """One clip, by a teammate: save (or, with empty text, remove) the human transcript, and/or mark the clip usable
    (ok) or not (reject: left out of the next export, the next kept clip takes its place). The ASR text is never
    changed; the audio is never deleted."""
    import time
    by = _who(t.by)
    if t.verdict not in ("", "ok", "reject", "clear"):
        raise HTTPException(400, "verdict = ok | reject | clear")
    note = re.sub(r"\s+", " ", t.note or "").strip()[:200]
    if t.verdict == "reject" and not note:
        raise HTTPException(400, "write why (e.g. another voice, music, not Khmer)")
    msgs = []
    with db.connect() as con:
        r = con.execute("""SELECT s.clip_id, s.transcript_human, s.human_ok, v.speaker_id FROM segments s JOIN videos v
                           ON v.video_key=s.video_key WHERE s.clip_id=?""", (clip_id,)).fetchone()
        if not r:
            raise HTTPException(404, "no such clip")
        if t.text is not None:
            text = re.sub(r"\s+", " ", t.text).strip()[:2000]
            if (text or None) != r["transcript_human"]:
                con.execute("UPDATE segments SET transcript_human=?, human_by=? WHERE clip_id=?",
                            (text or None, by if text else None, clip_id))
                msgs.append(("corrected" if r["transcript_human"] else "transcribed") if text else "transcript removed")
        if t.verdict:
            ok = {"ok": 1, "reject": 0, "clear": None}[t.verdict]
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) if ok is not None else None
            con.execute("UPDATE segments SET human_ok=?, human_ok_by=?, human_ok_at=?, human_note=? WHERE clip_id=?",
                        (ok, by if ok is not None else None, now, note if ok == 0 else None, clip_id))
            if ok != r["human_ok"] or ok == 0:
                msgs.append({1: "clip ok", 0: f"clip rejected: {note}", None: "clip check undone"}[ok])
        msg = ", ".join(msgs) or "nothing changed"
        if msgs:
            db.say(con, "evaluate", f"{clip_id}: {msg} [by {by}]", r["speaker_id"])
    return {"ok": True, "message": msg}


@app.get("/api/eval/transcripts", dependencies=[Depends(authed)])
def eval_transcripts(limit: int = 50):
    """Human transcripts so far (by speaker), with the ASR text and the CER of that one clip."""
    with db.connect() as con:
        rows = con.execute("""SELECT s.clip_id, s.transcript_asr, s.transcript_human, s.human_by, v.speaker_id
                              FROM segments s JOIN videos v ON v.video_key=s.video_key
                              WHERE s.transcript_human IS NOT NULL ORDER BY v.speaker_id, s.clip_id LIMIT ?""",
                           (max(1, min(limit, 300)),)).fetchall()
    return [{**dict(r), "cer": _cer([r])} for r in rows]


@app.get("/api/eval/log", dependencies=[Depends(authed)])
def eval_log(limit: int = 100):
    with db.connect() as con:
        rows = con.execute("SELECT * FROM events WHERE step='evaluate' ORDER BY id DESC LIMIT ?",
                           (max(1, min(limit, 500)),)).fetchall()
    return [dict(r) for r in rows]
