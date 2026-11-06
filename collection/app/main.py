"""Recording site API (FastAPI). Static pages in ../static, audio under DATA_DIR/raw/<code>/.

Run:  uvicorn collection.app.main:app --host 127.0.0.1 --port 8765   (put HTTPS in front: deploy/README)
"""
from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import audio_checks, config, db

CONSENT_VERSION = "RECORDING_PROTOCOL.md draft 2026-10-07 / web form 2026-11-04"
STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Khmer Speaker Anonymization: recording site", docs_url=None, redoc_url=None)


# ------------------------------------------------------------------ helpers

def _hash_pin(pin: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{pin}".encode()).hexdigest()


def _new_code(con) -> str:
    while True:
        code = "own-" + secrets.token_hex(2)
        if con.execute("SELECT 1 FROM speakers WHERE code=?", (code,)).fetchone() is None:
            return code


def current_speaker(x_session: str = Header(default="")) -> str:
    if not x_session:
        raise HTTPException(401, "no session")
    with db.connect() as con:
        r = con.execute("""SELECT s.code FROM sessions se JOIN speakers s ON s.code=se.code
                           WHERE se.token=? AND s.withdrawn_at IS NULL""", (x_session,)).fetchone()
    if r is None:
        raise HTTPException(401, "invalid session")
    return r["code"]


def require_admin(request: Request, x_admin_token: str = Header(default="")):
    tok = x_admin_token or request.query_params.get("token", "")
    if not secrets.compare_digest(tok, config.admin_token()):
        raise HTTPException(403, "admin token required")


def _token_hash(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


def current_reviewer(request: Request, x_reviewer_token: str = Header(default="")) -> str:
    """A teammate's own review key -> their name. The admin token also works and reviews as "admin"."""
    tok = x_reviewer_token or request.query_params.get("token", "")
    if not tok:
        raise HTTPException(401, "review key required")
    if secrets.compare_digest(tok, config.admin_token()):
        return "admin"
    with db.connect() as con:
        r = con.execute("SELECT name FROM reviewers WHERE token_hash=? AND active=1", (_token_hash(tok),)).fetchone()
    if r is None:
        raise HTTPException(401, "unknown or disabled review key")
    return r["name"]


# ------------------------------------------------------------------ models

class Consent(BaseModel):
    is_adult: bool
    participate: bool
    research: bool
    anon_demo: bool = False
    orig_demo: bool = False
    listening: bool = False
    open_release: bool = False


class Profile(BaseModel):
    gender: str = Field(pattern="^(female|male|other|na)$")
    age_band: str = Field(pattern="^(18-25|26-45|46-59|60\\+)$")
    region: str = Field(max_length=80)
    first_language: str = Field(pattern="^(khmer|other)$")
    device: str = Field(max_length=120)          # self-reported: phone / laptop / headset / USB mic


class Register(BaseModel):
    consent: Consent
    profile: Profile
    contact: str = Field(default="", max_length=200)   # phone / Telegram, for withdrawal only (encrypted, separate DB)
    user_agent: str = Field(default="", max_length=400)


class SpeakerEdit(BaseModel):
    """Admin edit of a speaker's record. Only the fields given are changed."""
    gender: str | None = Field(default=None, pattern="^(female|male|other|na)$")
    age_band: str | None = Field(default=None, pattern="^(18-25|26-45|46-59|60\\+)$")
    region: str | None = Field(default=None, max_length=80)
    first_language: str | None = Field(default=None, pattern="^(khmer|other)$")
    device: str | None = Field(default=None, max_length=120)
    target_minutes: float | None = Field(default=None, ge=1, le=600)
    admin_note: str | None = Field(default=None, max_length=1000)
    withdrawn: bool | None = None          # true = withdraw (hide), false = restore
    review_assignee: str | None = Field(default=None, max_length=40)   # reviewer name; "" = nobody


class ClipReview(BaseModel):
    human_status: str | None = Field(default=None, pattern="^(accepted|rejected)$")   # null clears the human verdict
    human_note: str | None = Field(default=None, max_length=500)


class NewReviewer(BaseModel):
    name: str = Field(min_length=1, max_length=40, pattern="^[A-Za-z0-9 ._-]+$")


class ReviewerEdit(BaseModel):
    active: bool | None = None
    new_key: bool = False                   # true = issue a new key (the old one stops working)


class Verdict(BaseModel):
    verdict: str | None = Field(default=None, pattern="^(accepted|rejected)$")   # null = back to automatic
    reason: str | None = Field(default=None, max_length=40)
    note: str | None = Field(default=None, max_length=500)


class Login(BaseModel):
    code: str
    pin: str
    user_agent: str = Field(default="", max_length=400)


# ------------------------------------------------------------------ routes: speakers

@app.post("/api/speakers")
def register(body: Register):
    c = body.consent
    if not (c.is_adult and c.participate and c.research):
        raise HTTPException(400, "items 1, 2 and the 18+ confirmation are required to take part")
    pin = f"{secrets.randbelow(10**6):06d}"
    salt = secrets.token_hex(8)
    with db.connect() as con:
        code = _new_code(con)
        con.execute(
            """INSERT INTO speakers(code,pin_salt,pin_hash,gender,age_band,region,first_language,device,is_adult,
               c_participate,c_research,c_anon_demo,c_orig_demo,c_listening,c_open_release,consent_version,consent_at,
               target_seconds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,strftime('%Y-%m-%dT%H:%M:%SZ','now'),?)""",
            (code, salt, _hash_pin(pin, salt), body.profile.gender, body.profile.age_band, body.profile.region.strip(),
             body.profile.first_language, body.profile.device.strip(), 1, 1, 1, int(c.anon_demo), int(c.orig_demo),
             int(c.listening), int(c.open_release), CONSENT_VERSION, config.TARGET_MINUTES * 60))
        token = secrets.token_urlsafe(24)
        con.execute("INSERT INTO sessions(token,code,user_agent) VALUES (?,?,?)", (token, code, body.user_agent))
    if body.contact.strip():
        from cryptography.fernet import Fernet
        enc = Fernet(config.fernet_key().encode()).encrypt(body.contact.strip().encode())
        with db.connect_private() as pcon:
            pcon.execute("INSERT INTO contacts(code,contact_enc) VALUES (?,?)", (code, enc))
    (config.RAW_DIR / code).mkdir(parents=True, exist_ok=True)
    return {"code": code, "pin": pin, "session": token}


@app.post("/api/login")
def login(body: Login):
    with db.connect() as con:
        r = con.execute("SELECT pin_salt,pin_hash,withdrawn_at FROM speakers WHERE code=?",
                        (body.code.strip().lower(),)).fetchone()
        if r is None or r["withdrawn_at"] or not secrets.compare_digest(_hash_pin(body.pin.strip(), r["pin_salt"]),
                                                                        r["pin_hash"]):
            raise HTTPException(401, "wrong code or PIN")
        token = secrets.token_urlsafe(24)
        con.execute("INSERT INTO sessions(token,code,user_agent) VALUES (?,?,?)",
                    (token, body.code.strip().lower(), body.user_agent))
        return {"code": body.code.strip().lower(), "session": token, "progress": db.speaker_progress(con, body.code.strip().lower())}


@app.get("/api/progress")
def progress(code: str = Depends(current_speaker)):
    with db.connect() as con:
        return db.speaker_progress(con, code)


@app.get("/api/next")
def next_sentence(code: str = Depends(current_speaker)):
    with db.connect() as con:
        s = db.next_sentence(con, code, config.MAX_TAKES)
        prog = db.speaker_progress(con, code)
        if s is None:
            return {"sentence": None, "progress": prog}
        takes = con.execute("SELECT COUNT(*) FROM clips WHERE code=? AND sentence_id=?",
                            (code, s["sentence_id"])).fetchone()[0]
        return {"sentence": {"sentence_id": s["sentence_id"], "text": s["text"], "block": s["block"],
                             "take": takes + 1, "approx_s": s["approx_s"]}, "progress": prog}


# ------------------------------------------------------------------ routes: clips

@app.post("/api/clips")
async def upload_clip(code: str = Depends(current_speaker), file: UploadFile = File(...),
                      sentence_id: str = Form(...), client_sr: int = Form(0), user_agent: str = Form("")):
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "recording too large")
    with db.connect() as con:
        s = con.execute("SELECT text FROM sentences WHERE sentence_id=? AND active=1", (sentence_id,)).fetchone()
        if s is None:
            raise HTTPException(404, "unknown sentence")
        take = con.execute("SELECT COUNT(*) FROM clips WHERE code=? AND sentence_id=?", (code, sentence_id)).fetchone()[0] + 1
        if take > config.MAX_TAKES:
            raise HTTPException(409, "no more takes for this sentence")
        try:
            x, sr = audio_checks.decode_wav(data)
        except Exception:
            raise HTTPException(400, "not a readable WAV file")
        res = audio_checks.check(x, sr, s["text"])
        rel = f"raw/{code}/{code}_{sentence_id}_t{take}.wav"
        out = config.DATA_DIR / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        con.execute(
            """INSERT INTO clips(code,sentence_id,take,path,sr,duration_s,peak,rms_dbfs,speech_ratio,snr_db,clip_ratio,
               auto_status,auto_reasons,qc_status,session_token,user_agent,client_sr)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (code, sentence_id, take, rel, res.sr, res.duration_s, res.peak, res.rms_dbfs, res.speech_ratio,
             res.snr_db, res.clip_ratio, res.status, json.dumps(res.reasons),
             "pending" if res.status == "accepted" else "skipped", None, user_agent[:400], client_sr))
        prog = db.speaker_progress(con, code)
    return {"status": res.status, "reasons": res.reasons, "take": take, "max_takes": config.MAX_TAKES,
            "checks": res.as_dict(), "progress": prog}


# ------------------------------------------------------------------ routes: admin

def _wav(row):
    f = config.DATA_DIR / row["path"] if row is not None else None
    if f is None or not f.is_file():
        raise HTTPException(404, "audio file not found")
    return FileResponse(f, media_type="audio/wav")


@app.get("/admin/stats", dependencies=[Depends(require_admin)])
def stats():
    with db.connect() as con:
        return db.admin_stats(con)


@app.get("/admin/clips/{clip_id}/audio", dependencies=[Depends(require_admin)])
def clip_audio(clip_id: int):
    with db.connect() as con:
        r = con.execute("SELECT path FROM clips WHERE id=?", (clip_id,)).fetchone()
    return _wav(r)


@app.get("/admin/speakers/{code}", dependencies=[Depends(require_admin)])
def speaker_detail(code: str):
    with db.connect() as con:
        row = con.execute("""SELECT code,gender,age_band,region,first_language,device,target_seconds,admin_note,withdrawn_at,
                                    review_assignee,created_at,consent_version,consent_at,c_anon_demo,c_orig_demo,c_listening,c_open_release
                             FROM speakers WHERE code=?""", (code,)).fetchone()
        if row is None:
            raise HTTPException(404, "unknown speaker")
        return {"speaker": dict(row), "progress": db.speaker_progress(con, code)}


@app.get("/admin/speakers/{code}/clips", dependencies=[Depends(require_admin)])
def speaker_clips(code: str):
    with db.connect() as con:
        rows = con.execute(f"""SELECT c.id,c.sentence_id,s.text,c.take,c.duration_s,c.auto_status,c.auto_reasons,
                                     c.qc_status,c.qc_cer,c.qc_hyp,c.human_status,c.human_reason,c.human_by,c.human_at,c.human_note,{db.COUNTS} AS counts,c.created_at
                              FROM clips c JOIN sentences s ON s.sentence_id=c.sentence_id
                              WHERE c.code=? ORDER BY c.id DESC""", (code,)).fetchall()
    return [dict(r) for r in rows]


@app.patch("/admin/speakers/{code}", dependencies=[Depends(require_admin)])
def edit_speaker(code: str, body: SpeakerEdit):
    """Edit one speaker's profile, target, note, or withdrawn state. Every change is written to admin_log."""
    changes = body.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(400, "nothing to change")
    sets, vals = [], []
    for k, v in changes.items():
        if k == "target_minutes":
            sets.append("target_seconds=?"); vals.append(float(v) * 60)
        elif k == "review_assignee":
            sets.append("review_assignee=?"); vals.append(v.strip() or None)
        elif k == "withdrawn":
            sets.append("withdrawn_at=" + ("strftime('%Y-%m-%dT%H:%M:%SZ','now')" if v else "NULL"))
        else:
            sets.append(f"{k}=?"); vals.append(v.strip() if isinstance(v, str) else v)
    with db.connect() as con:
        if con.execute("SELECT 1 FROM speakers WHERE code=?", (code,)).fetchone() is None:
            raise HTTPException(404, "unknown speaker")
        con.execute(f"UPDATE speakers SET {', '.join(sets)} WHERE code=?", (*vals, code))
        if changes.get("withdrawn"):
            con.execute("DELETE FROM sessions WHERE code=?", (code,))
        db.log_admin(con, "edit_speaker", code, changes)
        row = con.execute("""SELECT code,gender,age_band,region,first_language,device,target_seconds,admin_note,withdrawn_at,
                                    created_at FROM speakers WHERE code=?""", (code,)).fetchone()
        return {"speaker": dict(row), "progress": db.speaker_progress(con, code)}


@app.post("/admin/speakers/{code}/reset-pin", dependencies=[Depends(require_admin)])
def reset_pin(code: str):
    """New random PIN for a speaker who lost theirs (they still need their code). Old sessions are kept."""
    pin = f"{secrets.randbelow(10**6):06d}"
    salt = secrets.token_hex(8)
    with db.connect() as con:
        if con.execute("UPDATE speakers SET pin_salt=?, pin_hash=? WHERE code=?", (salt, _hash_pin(pin, salt), code)).rowcount == 0:
            raise HTTPException(404, "unknown speaker")
        db.log_admin(con, "reset_pin", code, {})
    return {"code": code, "pin": pin}


@app.patch("/admin/clips/{clip_id}", dependencies=[Depends(require_admin)])
def review_clip(clip_id: int, body: ClipReview):
    """Human verdict on a take: accepted / rejected overrides the automatic checks; null returns to automatic."""
    with db.connect() as con:
        if con.execute("SELECT 1 FROM clips WHERE id=?", (clip_id,)).fetchone() is None:
            raise HTTPException(404, "unknown clip")
        db.set_verdict(con, clip_id, "admin", body.human_status, None, body.human_note)
        code = con.execute("SELECT code FROM clips WHERE id=?", (clip_id,)).fetchone()["code"]
        db.log_admin(con, "review_clip", str(clip_id), body.model_dump())
        return {"clip_id": clip_id, "human_status": body.human_status, "progress": db.speaker_progress(con, code)}


@app.get("/admin/log", dependencies=[Depends(require_admin)])
def admin_log(limit: int = 200):
    with db.connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM admin_log ORDER BY id DESC LIMIT ?", (min(limit, 2000),))]


@app.post("/admin/speakers/{code}/withdraw", dependencies=[Depends(require_admin)])
def withdraw(code: str):
    """Marks the speaker withdrawn (hidden from stats and exports). Deleting the audio is a manual, logged step."""
    with db.connect() as con:
        con.execute("UPDATE speakers SET withdrawn_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE code=?", (code,))
        con.execute("DELETE FROM sessions WHERE code=?", (code,))
    return {"ok": True}


# ------------------------------------------------------------------ routes: reviewer logins (admin only)

@app.get("/admin/reviewers", dependencies=[Depends(require_admin)])
def list_reviewers():
    with db.connect() as con:
        return db.review_overview(con)["reviewers"]


@app.post("/admin/reviewers", dependencies=[Depends(require_admin)])
def add_reviewer(body: NewReviewer):
    """Make a review key for one teammate. The key is returned once; only its hash is stored."""
    name, key = body.name.strip(), secrets.token_urlsafe(18)
    if name.lower() == "admin":
        raise HTTPException(400, "that name is reserved")
    with db.connect() as con:
        if con.execute("SELECT 1 FROM reviewers WHERE name=?", (name,)).fetchone():
            raise HTTPException(409, "a reviewer with that name exists")
        con.execute("INSERT INTO reviewers(name, token_hash) VALUES (?,?)", (name, _token_hash(key)))
        db.log_admin(con, "add_reviewer", name, {})
    return {"name": name, "key": key}


@app.patch("/admin/reviewers/{name}", dependencies=[Depends(require_admin)])
def edit_reviewer(name: str, body: ReviewerEdit):
    """Disable / enable a reviewer, or give them a new key. Their past verdicts are kept either way."""
    out = {"name": name}
    with db.connect() as con:
        if con.execute("SELECT 1 FROM reviewers WHERE name=?", (name,)).fetchone() is None:
            raise HTTPException(404, "unknown reviewer")
        if body.active is not None:
            con.execute("UPDATE reviewers SET active=? WHERE name=?", (int(body.active), name))
            out["active"] = body.active
        if body.new_key:
            key = secrets.token_urlsafe(18)
            con.execute("UPDATE reviewers SET token_hash=? WHERE name=?", (_token_hash(key), name))
            out["key"] = key
        db.log_admin(con, "edit_reviewer", name, body.model_dump())
    return out


# ------------------------------------------------------------------ routes: review (teammates)

REVIEW_COLS = """c.id, c.sentence_id, s.text, c.take, c.duration_s, c.auto_status, c.auto_reasons, c.qc_status, c.qc_cer,
                 c.qc_hyp, c.human_status, c.human_reason, c.human_note, c.human_by, c.human_at, c.created_at"""


@app.get("/review/me")
def review_me(who: str = Depends(current_reviewer)):
    return {"name": who, "reasons": db.REJECT_REASONS}


@app.get("/review/overview")
def review_overview(who: str = Depends(current_reviewer)):
    with db.connect() as con:
        out = db.review_overview(con)
    out["me"] = who
    return out


@app.post("/review/speakers/{code}/claim")
def claim_speaker(code: str, release: bool = False, who: str = Depends(current_reviewer)):
    """Put your name on a speaker so teammates don't review the same person twice. `release=true` removes it
    (only your own claim, unless you are admin)."""
    with db.connect() as con:
        r = con.execute("SELECT review_assignee FROM speakers WHERE code=? AND withdrawn_at IS NULL", (code,)).fetchone()
        if r is None:
            raise HTTPException(404, "unknown speaker")
        if release:
            if r["review_assignee"] not in (who, None) and who != "admin":
                raise HTTPException(409, f"claimed by {r['review_assignee']}")
            con.execute("UPDATE speakers SET review_assignee=NULL WHERE code=?", (code,))
        else:
            if r["review_assignee"] not in (who, None) and who != "admin":
                raise HTTPException(409, f"already claimed by {r['review_assignee']}")
            con.execute("UPDATE speakers SET review_assignee=? WHERE code=?", (who, code))
        db.log_admin(con, "release_speaker" if release else "claim_speaker", code, {"by": who})
    return {"code": code, "assignee": None if release else who}


@app.get("/review/speakers/{code}/clips")
def review_clips(code: str, who: str = Depends(current_reviewer)):
    """All takes of one speaker, oldest first. No consent or contact details: reviewers only need the audio."""
    with db.connect() as con:
        if con.execute("SELECT 1 FROM speakers WHERE code=? AND withdrawn_at IS NULL", (code,)).fetchone() is None:
            raise HTTPException(404, "unknown speaker")
        rows = con.execute(f"""SELECT {REVIEW_COLS}, {db.COUNTS} AS counts FROM clips c
                               JOIN sentences s ON s.sentence_id=c.sentence_id WHERE c.code=? ORDER BY c.id""",
                           (code,)).fetchall()
    return [dict(r) for r in rows]


@app.get("/review/clips/{clip_id}/audio")
def review_audio(clip_id: int, who: str = Depends(current_reviewer)):
    with db.connect() as con:
        r = con.execute("""SELECT c.path FROM clips c JOIN speakers s ON s.code=c.code
                           WHERE c.id=? AND s.withdrawn_at IS NULL""", (clip_id,)).fetchone()
    return _wav(r)


@app.get("/review/clips/{clip_id}/history")
def review_history(clip_id: int, who: str = Depends(current_reviewer)):
    with db.connect() as con:
        return [dict(r) for r in con.execute("SELECT reviewer, verdict, reason, note, at FROM reviews WHERE clip_id=? ORDER BY id",
                                             (clip_id,))]


@app.post("/review/clips/{clip_id}")
def give_verdict(clip_id: int, body: Verdict, who: str = Depends(current_reviewer)):
    """Accept or reject one take as `who`. A rejected take stops counting toward the speaker's minutes and the
    sentence is offered to them again; nothing is deleted. A later verdict replaces the earlier one (both kept in
    `reviews`)."""
    if body.verdict == "rejected" and body.reason not in db.REJECT_REASONS:
        raise HTTPException(400, "pick a reason for rejecting")
    with db.connect() as con:
        r = con.execute("""SELECT c.code FROM clips c JOIN speakers s ON s.code=c.code
                           WHERE c.id=? AND s.withdrawn_at IS NULL""", (clip_id,)).fetchone()
        if r is None:
            raise HTTPException(404, "unknown clip")
        db.set_verdict(con, clip_id, who, body.verdict, body.reason, (body.note or "").strip() or None)
        row = con.execute(f"SELECT {REVIEW_COLS}, {db.COUNTS} AS counts FROM clips c "
                          "JOIN sentences s ON s.sentence_id=c.sentence_id WHERE c.id=?", (clip_id,)).fetchone()
        return {"clip": dict(row), "progress": db.speaker_progress(con, r["code"])}


# ------------------------------------------------------------------ routes: second-reviewer agreement check

@app.get("/review/second/next")
def second_next(exclude: str = "", who: str = Depends(current_reviewer)):
    """A random take someone else has judged, for `who` to judge blind (the first verdict is not sent).
    `exclude` = comma-separated clip ids skipped in this sitting."""
    skip = tuple(int(x) for x in exclude.split(",") if x.strip().isdigit())[:500]
    with db.connect() as con:
        clip, left = db.second_next(con, who, skip)
    return {"clip": clip, "left": left}


@app.post("/review/second/{clip_id}")
def give_second(clip_id: int, body: Verdict, who: str = Depends(current_reviewer)):
    """Save a blind second verdict. It does not change whether the take counts: the first verdict stays."""
    if body.verdict is None:
        raise HTTPException(400, "accept or reject")
    if body.verdict == "rejected" and body.reason not in db.REJECT_REASONS:
        raise HTTPException(400, "pick a reason for rejecting")
    with db.connect() as con:
        r = con.execute("""SELECT c.human_status, c.human_by FROM clips c JOIN speakers s ON s.code=c.code
                           WHERE c.id=? AND s.withdrawn_at IS NULL""", (clip_id,)).fetchone()
        if r is None:
            raise HTTPException(404, "unknown clip")
        if r["human_status"] is None:
            raise HTTPException(409, "nobody has judged this take yet: use the normal review")
        if r["human_by"] == who or con.execute("SELECT 1 FROM reviews WHERE clip_id=? AND reviewer=?",
                                               (clip_id, who)).fetchone():
            raise HTTPException(409, "you already judged this take, so your second opinion would not be blind")
        db.save_second(con, clip_id, who, body.verdict, body.reason, (body.note or "").strip() or None)
        out = db.agreement(con)
        clip, left = db.second_next(con, who)
    return {"agreement": {k: out[k] for k in ("pairs", "agree_pct", "kappa", "goal")}, "next": clip, "left": left}


@app.get("/review/agreement")
def review_agreement(who: str = Depends(current_reviewer)):
    with db.connect() as con:
        return db.agreement(con)


@app.get("/healthz")
def healthz():
    with db.connect() as con:
        n = con.execute("SELECT COUNT(*) FROM sentences WHERE active=1").fetchone()[0]
    return {"ok": True, "sentences": n}


@app.exception_handler(HTTPException)
async def _http_exc(_, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


class _RevalidatedStatic(StaticFiles):
    """Pages, scripts and styles: the browser must ask the server before reusing its saved copy (an unchanged file
    costs a tiny 304 reply). Without this header browsers guess how long to keep files, and after an update they
    mixed a new theme.js with an old style.css (2026-11-05: the light/dark button did nothing)."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _RevalidatedStatic(directory=str(STATIC), html=True), name="static")
