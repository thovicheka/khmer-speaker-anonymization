"""SQLite schema and helpers. Two databases on purpose:

* `collection.sqlite` (DATA_DIR): speakers under pseudonymous codes, sentences, clips, QC results. No names.
* `private.sqlite` (PRIVATE_DIR): the code -> encrypted contact link, needed only for withdrawal requests.
  Keep PRIVATE_DIR on a different path (ideally an encrypted folder) and never back it up with the audio.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS speakers (
  code TEXT PRIMARY KEY,
  pin_salt TEXT NOT NULL, pin_hash TEXT NOT NULL,
  gender TEXT, age_band TEXT, region TEXT, first_language TEXT, device TEXT,
  is_adult INTEGER NOT NULL,
  c_participate INTEGER NOT NULL, c_research INTEGER NOT NULL, c_anon_demo INTEGER NOT NULL,
  c_orig_demo INTEGER NOT NULL, c_listening INTEGER NOT NULL, c_open_release INTEGER NOT NULL,
  consent_version TEXT NOT NULL, consent_at TEXT NOT NULL,
  target_seconds REAL NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  withdrawn_at TEXT
);
CREATE TABLE IF NOT EXISTS sessions (
  token TEXT PRIMARY KEY, code TEXT NOT NULL REFERENCES speakers(code),
  user_agent TEXT, started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE TABLE IF NOT EXISTS sentences (
  sentence_id TEXT PRIMARY KEY, text TEXT NOT NULL,
  source TEXT NOT NULL, license TEXT NOT NULL,
  block TEXT NOT NULL CHECK (block IN ('fixed','pool')),
  approx_s REAL, active INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS clips (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  code TEXT NOT NULL REFERENCES speakers(code),
  sentence_id TEXT NOT NULL REFERENCES sentences(sentence_id),
  take INTEGER NOT NULL,
  path TEXT NOT NULL, sr INTEGER NOT NULL, duration_s REAL NOT NULL,
  peak REAL, rms_dbfs REAL, speech_ratio REAL, snr_db REAL, clip_ratio REAL,
  auto_status TEXT NOT NULL CHECK (auto_status IN ('accepted','retry')),
  auto_reasons TEXT NOT NULL DEFAULT '[]',
  qc_status TEXT NOT NULL DEFAULT 'pending' CHECK (qc_status IN ('pending','accepted','flagged','error','skipped')),
  qc_cer REAL, qc_hyp TEXT, qc_at TEXT,
  session_token TEXT, user_agent TEXT, client_sr INTEGER,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE TABLE IF NOT EXISTS admin_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
  action TEXT NOT NULL, target TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS reviewers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE,               -- a teammate's first name or nickname (never a speaker)
  token_hash TEXT NOT NULL UNIQUE,         -- sha256 of the reviewer's login key; the key itself is shown once
  active INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE TABLE IF NOT EXISTS reviews (       -- every verdict ever given, oldest first; clips.human_* holds the latest
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER NOT NULL REFERENCES clips(id),
  reviewer TEXT NOT NULL,
  verdict TEXT NOT NULL CHECK (verdict IN ('accepted','rejected','cleared')),
  reason TEXT, note TEXT,
  at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE TABLE IF NOT EXISTS second_reviews (  -- blind second opinions for the agreement check; never change a clip's status
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  clip_id INTEGER NOT NULL REFERENCES clips(id),
  reviewer TEXT NOT NULL,
  verdict TEXT NOT NULL CHECK (verdict IN ('accepted','rejected')),
  reason TEXT, note TEXT,
  first_verdict TEXT NOT NULL, first_by TEXT NOT NULL, first_reason TEXT,   -- the first verdict as it was at that moment
  at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS second_reviews_clip ON second_reviews(clip_id);
CREATE INDEX IF NOT EXISTS reviews_clip ON reviews(clip_id);
CREATE INDEX IF NOT EXISTS reviews_reviewer ON reviews(reviewer, at);
CREATE INDEX IF NOT EXISTS clips_code ON clips(code, sentence_id);
CREATE INDEX IF NOT EXISTS clips_qc ON clips(qc_status, auto_status);
"""

PRIVATE_SCHEMA = """
CREATE TABLE IF NOT EXISTS contacts (
  code TEXT PRIMARY KEY, contact_enc BLOB NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
"""


# Columns added after the first release: (table, column, type). Applied to existing databases on connect.
MIGRATIONS = [
    ("speakers", "admin_note", "TEXT"),
    ("clips", "human_status", "TEXT CHECK (human_status IN ('accepted','rejected'))"),
    ("clips", "human_note", "TEXT"),
    ("clips", "human_reason", "TEXT"),
    ("clips", "human_by", "TEXT"),
    ("clips", "human_at", "TEXT"),
    ("speakers", "review_assignee", "TEXT"),
]

# Reasons a reviewer can pick when rejecting a take (shown as buttons on review.html).
REJECT_REASONS = {
    "misread": "wrong, missing or extra words",
    "noise": "noise, music, echo or other voices in the background",
    "cut_off": "start or end of the sentence is cut off",
    "other_speaker": "a different person is speaking",
    "unclear": "too fast, mumbled, or very hard to understand",
    "technical": "distorted, crackling, or very quiet",
    "other": "something else (write a note)",
}

# A take counts toward the speaker's minutes if a human said so, or (no human verdict) if the instant checks
# passed and the ASR check did not flag it. `c` is the clips alias.
COUNTS = ("(CASE WHEN c.human_status='accepted' THEN 1 WHEN c.human_status='rejected' THEN 0 "
          "WHEN c.auto_status='accepted' AND c.qc_status<>'flagged' THEN 1 ELSE 0 END)")


def _migrate(con: sqlite3.Connection) -> None:
    for table, col, typ in MIGRATIONS:
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        if col not in have:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")


def _connect(path: Path, schema: str) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(schema)
    if schema is SCHEMA:
        _migrate(con)
    return con


def log_admin(con: sqlite3.Connection, action: str, target: str, payload: dict) -> None:
    import json
    con.execute("INSERT INTO admin_log(action,target,payload) VALUES (?,?,?)", (action, target, json.dumps(payload, ensure_ascii=False)))


def set_verdict(con: sqlite3.Connection, clip_id: int, reviewer: str, verdict: str | None,
                reason: str | None = None, note: str | None = None) -> None:
    """Record a person's verdict on one take. `verdict` None clears it (back to the automatic checks).
    The latest verdict lives on the clip; every verdict, including clears, is appended to `reviews`."""
    con.execute("""UPDATE clips SET human_status=?, human_reason=?, human_note=?, human_by=?,
                   human_at=CASE WHEN ? IS NULL THEN NULL ELSE strftime('%Y-%m-%dT%H:%M:%SZ','now') END WHERE id=?""",
                (verdict, reason if verdict == "rejected" else None, note, reviewer if verdict else None, verdict, clip_id))
    con.execute("INSERT INTO reviews(clip_id,reviewer,verdict,reason,note) VALUES (?,?,?,?,?)",
                (clip_id, reviewer, verdict or "cleared", reason if verdict == "rejected" else None, note))


@contextmanager
def connect():
    con = _connect(config.DB_PATH, SCHEMA)
    try:
        yield con
    finally:
        con.close()


@contextmanager
def connect_private():
    con = _connect(config.PRIVATE_DB_PATH, PRIVATE_SCHEMA)
    try:
        yield con
    finally:
        con.close()
    try:
        config.PRIVATE_DB_PATH.chmod(0o600)
    except OSError:
        pass


# ------------------------------------------------------------------ queries used by the API and the admin page

def speaker_progress(con: sqlite3.Connection, code: str) -> dict:
    row = con.execute(
        f"""SELECT
             COALESCE(SUM({COUNTS} * c.duration_s), 0) AS accepted_s,
             COUNT(*) AS takes,
             SUM({COUNTS}) AS auto_ok,
             SUM(CASE WHEN c.qc_status='flagged' AND c.human_status IS NULL THEN 1 ELSE 0 END) AS flagged
           FROM clips c WHERE c.code=?""", (code,)).fetchone()
    tgt = con.execute("SELECT target_seconds FROM speakers WHERE code=?", (code,)).fetchone()["target_seconds"]
    fixed_total = con.execute("SELECT COUNT(*) FROM sentences WHERE block='fixed' AND active=1").fetchone()[0]
    fixed_done = con.execute(
        f"""SELECT COUNT(DISTINCT s.sentence_id) FROM sentences s JOIN clips c ON c.sentence_id=s.sentence_id
           WHERE s.block='fixed' AND c.code=? AND {COUNTS}=1""", (code,)).fetchone()[0]
    return {"accepted_seconds": round(row["accepted_s"], 1), "target_seconds": tgt,
            "percent": round(100 * min(1.0, row["accepted_s"] / tgt), 1) if tgt else 0,
            "takes": row["takes"], "auto_ok": row["auto_ok"] or 0, "flagged": row["flagged"] or 0,
            "fixed_done": fixed_done, "fixed_total": fixed_total}


def next_sentence(con: sqlite3.Connection, code: str, max_takes: int) -> sqlite3.Row | None:
    """Fixed block first (same 86 sentences for everyone, order fixed per speaker), then sentences the QC
    flagged for a re-read, then a random pool sentence this speaker has not read yet."""
    # takes per sentence for this speaker, and whether one take already counts
    done = {r["sentence_id"]: r for r in con.execute(
        f"""SELECT c.sentence_id, COUNT(*) AS takes, SUM({COUNTS}) AS ok
           FROM clips c WHERE c.code=? GROUP BY c.sentence_id""", (code,))}
    fixed = con.execute("SELECT * FROM sentences WHERE block='fixed' AND active=1 ORDER BY sentence_id").fetchall()
    import hashlib, random
    rnd = random.Random(int(hashlib.sha256(code.encode()).hexdigest()[:8], 16))
    order = list(range(len(fixed)))
    rnd.shuffle(order)
    for i in order:
        s = fixed[i]
        d = done.get(s["sentence_id"])
        if d is None or (d["ok"] == 0 and d["takes"] < max_takes):
            return s
    for sid, d in done.items():
        if d["ok"] == 0 and d["takes"] < max_takes:
            r = con.execute("SELECT * FROM sentences WHERE sentence_id=? AND active=1", (sid,)).fetchone()
            if r is not None:
                return r
    return con.execute(
        """SELECT * FROM sentences WHERE block='pool' AND active=1
           AND sentence_id NOT IN (SELECT sentence_id FROM clips WHERE code=?)
           ORDER BY RANDOM() LIMIT 1""", (code,)).fetchone()


def admin_stats(con: sqlite3.Connection) -> dict:
    def q(sql, *a):
        return [dict(r) for r in con.execute(sql, a).fetchall()]
    by_gender = q(f"""SELECT s.gender, COUNT(DISTINCT s.code) AS speakers,
                            ROUND(COALESCE(SUM({COUNTS} * c.duration_s),0)/3600.0, 2) AS hours
                     FROM speakers s LEFT JOIN clips c ON c.code=s.code
                     WHERE s.withdrawn_at IS NULL GROUP BY s.gender""")
    speakers = q(f"""SELECT s.code, s.gender, s.age_band, s.region, s.first_language, s.device, s.created_at,
                           s.target_seconds, s.admin_note,
                           COUNT(c.id) AS takes,
                           ROUND(COALESCE(SUM({COUNTS} * c.duration_s),0)/60.0, 1) AS accepted_min,
                           SUM(CASE WHEN c.auto_status='retry' THEN 1 ELSE 0 END) AS auto_retry,
                           SUM(CASE WHEN c.qc_status='flagged' THEN 1 ELSE 0 END) AS qc_flagged,
                           SUM(CASE WHEN c.human_status IS NOT NULL THEN 1 ELSE 0 END) AS human_reviewed,
                           SUM(CASE WHEN c.qc_status='pending' AND c.auto_status='accepted' THEN 1 ELSE 0 END) AS qc_pending,
                           ROUND(AVG(CASE WHEN c.qc_status IN ('accepted','flagged') THEN c.qc_cer END), 1) AS mean_cer,
                           MAX(c.created_at) AS last_clip,
                           (SELECT COUNT(*) FROM sentences x WHERE x.active=1 AND x.sentence_id NOT IN
                              (SELECT sentence_id FROM clips WHERE code=s.code)) AS sentences_left
                    FROM speakers s LEFT JOIN clips c ON c.code=s.code
                    WHERE s.withdrawn_at IS NULL GROUP BY s.code ORDER BY accepted_min DESC""")
    per_day = q("""SELECT substr(created_at,1,10) AS day, COUNT(*) AS takes, COUNT(DISTINCT code) AS speakers,
                          ROUND(SUM(CASE WHEN auto_status='accepted' THEN duration_s ELSE 0 END)/3600.0, 2) AS hours
                   FROM clips GROUP BY day ORDER BY day DESC LIMIT 60""")
    totals = q(f"""SELECT COUNT(*) AS takes,
                         SUM(CASE WHEN c.auto_status='accepted' THEN 1 ELSE 0 END) AS auto_ok,
                         SUM(CASE WHEN c.qc_status='flagged' THEN 1 ELSE 0 END) AS qc_flagged,
                         SUM(CASE WHEN c.qc_status='pending' AND c.auto_status='accepted' THEN 1 ELSE 0 END) AS qc_pending,
                         ROUND(COALESCE(SUM({COUNTS} * c.duration_s),0)/3600.0, 2) AS accepted_hours,
                         ROUND(COALESCE(SUM(c.duration_s),0)/3600.0, 2) AS raw_hours FROM clips c""")[0]
    sentences = q("SELECT block, COUNT(*) AS n FROM sentences WHERE active=1 GROUP BY block")
    withdrawn = q("SELECT code, withdrawn_at, admin_note FROM speakers WHERE withdrawn_at IS NOT NULL ORDER BY withdrawn_at DESC")
    return {"totals": totals, "by_gender": by_gender, "sentences": sentences, "speakers": speakers, "per_day": per_day,
            "withdrawn": withdrawn}


def review_overview(con: sqlite3.Connection) -> dict:
    """Numbers for the review page: per speaker (how many takes, how many a person has checked, accepted, rejected)
    and per reviewer (how many verdicts each teammate gave). Withdrawn speakers are left out."""
    def q(sql, *a):
        return [dict(r) for r in con.execute(sql, a).fetchall()]
    speakers = q(f"""SELECT s.code, s.gender, s.review_assignee AS assignee,
                           COUNT(c.id) AS takes,
                           SUM(CASE WHEN c.auto_status='accepted' THEN 1 ELSE 0 END) AS passed_auto,
                           SUM(CASE WHEN c.human_status IS NOT NULL THEN 1 ELSE 0 END) AS reviewed,
                           SUM(CASE WHEN c.human_status='accepted' THEN 1 ELSE 0 END) AS human_accepted,
                           SUM(CASE WHEN c.human_status='rejected' THEN 1 ELSE 0 END) AS human_rejected,
                           SUM(CASE WHEN c.id IS NOT NULL AND c.human_status IS NULL AND c.auto_status='accepted' THEN 1 ELSE 0 END) AS to_review,
                           ROUND(COALESCE(SUM(CASE WHEN c.human_status='accepted' THEN c.duration_s END),0)/60.0, 1) AS human_accepted_min,
                           ROUND(COALESCE(SUM({COUNTS} * c.duration_s),0)/60.0, 1) AS counting_min,
                           ROUND(s.target_seconds/60.0) AS target_min,
                           MAX(c.human_at) AS last_review
                    FROM speakers s LEFT JOIN clips c ON c.code=s.code
                    WHERE s.withdrawn_at IS NULL GROUP BY s.code ORDER BY s.created_at""")
    reviewers = q("""SELECT r.name, r.active, r.created_at,
                            COUNT(v.id) AS verdicts,
                            SUM(CASE WHEN v.verdict='accepted' THEN 1 ELSE 0 END) AS accepted,
                            SUM(CASE WHEN v.verdict='rejected' THEN 1 ELSE 0 END) AS rejected,
                            SUM(CASE WHEN substr(v.at,1,10)=strftime('%Y-%m-%d','now') THEN 1 ELSE 0 END) AS today,
                            COUNT(DISTINCT c.code) AS speakers,
                            (SELECT COUNT(*) FROM clips c2 WHERE c2.human_by=r.name) AS current_verdicts,
                            (SELECT COUNT(*) FROM second_reviews x WHERE x.reviewer=r.name) AS second_opinions,
                            MAX(v.at) AS last_review
                     FROM reviewers r LEFT JOIN reviews v ON v.reviewer=r.name AND v.verdict<>'cleared'
                     LEFT JOIN clips c ON c.id=v.clip_id
                     GROUP BY r.name ORDER BY verdicts DESC, r.name""")
    totals = q("""SELECT COUNT(c.id) AS takes,
                         SUM(CASE WHEN c.human_status IS NOT NULL THEN 1 ELSE 0 END) AS reviewed,
                         SUM(CASE WHEN c.human_status='accepted' THEN 1 ELSE 0 END) AS human_accepted,
                         SUM(CASE WHEN c.human_status='rejected' THEN 1 ELSE 0 END) AS human_rejected,
                         SUM(CASE WHEN c.human_status IS NULL AND c.auto_status='accepted' THEN 1 ELSE 0 END) AS to_review,
                         ROUND(COALESCE(SUM(CASE WHEN c.human_status='accepted' THEN c.duration_s END),0)/3600.0, 2) AS human_accepted_hours
                  FROM clips c JOIN speakers s ON s.code=c.code WHERE s.withdrawn_at IS NULL""")[0]
    reasons = q("""SELECT c.human_reason AS reason, COUNT(*) AS n FROM clips c JOIN speakers s ON s.code=c.code
                   WHERE s.withdrawn_at IS NULL AND c.human_status='rejected' GROUP BY c.human_reason ORDER BY n DESC""")
    return {"totals": totals, "speakers": speakers, "reviewers": reviewers, "reasons": reasons,
            "reason_labels": REJECT_REASONS}


# ------------------------------------------------------------------ second-reviewer agreement check
# A teammate listens to a random take that someone else has already judged, without seeing that verdict, and gives
# their own. The second verdict goes to `second_reviews` only: the take keeps the first verdict. Comparing the two
# tells us how reliable one person's judgement is (a number the thesis needs). Goal: a second opinion on 10 % of
# the judged takes, at least 200 (fewer if fewer takes have been judged).
SECOND_SHARE, SECOND_MIN = 0.10, 200


def _blind_eligible(who: str) -> str:
    """SQL condition (alias c) for takes `who` may judge blind: judged by someone else, never seen by `who`,
    no second opinion yet, speaker not withdrawn."""
    return """c.human_status IS NOT NULL AND c.human_by <> :who
              AND NOT EXISTS (SELECT 1 FROM reviews v WHERE v.clip_id=c.id AND v.reviewer=:who)
              AND NOT EXISTS (SELECT 1 FROM second_reviews x WHERE x.clip_id=c.id)
              AND (SELECT withdrawn_at FROM speakers s WHERE s.code=c.code) IS NULL"""


def second_next(con: sqlite3.Connection, who: str, exclude: tuple[int, ...] = ()):
    """One random take for `who` to judge blind, from the speaker with the fewest second opinions so far (so the
    sample covers many speakers). None when nothing is left. The first verdict is NOT returned."""
    r = con.execute(f"""SELECT c.id, c.code, c.sentence_id, t.text, c.take, c.duration_s, c.qc_hyp, c.qc_cer
                        FROM clips c JOIN sentences t ON t.sentence_id=c.sentence_id
                        WHERE {_blind_eligible(who)} AND c.id NOT IN ({",".join(str(int(i)) for i in exclude) or "0"})
                        ORDER BY (SELECT COUNT(*) FROM second_reviews x JOIN clips c2 ON c2.id=x.clip_id
                                  WHERE c2.code=c.code), random() LIMIT 1""", {"who": who}).fetchone()
    left = con.execute(f"SELECT COUNT(*) FROM clips c WHERE {_blind_eligible(who)}", {"who": who}).fetchone()[0]
    return (dict(r) if r else None), left


def save_second(con: sqlite3.Connection, clip_id: int, who: str, verdict: str, reason, note) -> None:
    """Store the blind verdict together with a copy of the first verdict as it is now, so a first verdict changed
    later (for example after the team discussed a disagreement) does not hide the disagreement."""
    con.execute("""INSERT INTO second_reviews(clip_id,reviewer,verdict,reason,note,first_verdict,first_by,first_reason)
                   SELECT ?,?,?,?,?, human_status, human_by, human_reason FROM clips WHERE id=?""",
                (clip_id, who, verdict, reason if verdict == "rejected" else None, note, clip_id))


def _wilson(k: int, n: int, z: float = 1.96):
    """95 % confidence interval for a share k/n (Wilson score), in percent."""
    if not n:
        return None
    import math
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, mid - half), 1), round(100 * min(1.0, mid + half), 1)]


def _kappa(pairs):
    """Cohen's kappa for (first, second) accept/reject pairs: agreement corrected for the agreement two people
    would reach by chance. 1 = always agree, 0 = no better than chance. None when it cannot be computed."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    a1 = sum(a == "accepted" for a, _ in pairs) / n
    b1 = sum(b == "accepted" for _, b in pairs) / n
    pe = a1 * b1 + (1 - a1) * (1 - b1)
    return None if pe >= 1 else round((po - pe) / (1 - pe), 3)


def agreement_pairs(con: sqlite3.Connection) -> list[dict]:
    """One row per blind second opinion: the first verdict as it was at that moment vs. the second verdict.
    `first_now` is the take's verdict today (it differs if the team changed it after discussing)."""
    return [dict(r) for r in con.execute("""
        SELECT c.id AS clip_id, c.code, c.sentence_id, t.text, x.first_verdict AS first, x.first_by,
               x.first_reason, c.human_status AS first_now, x.verdict AS second, x.reviewer AS second_by, x.reason AS second_reason,
               x.note AS second_note, x.at
        FROM second_reviews x JOIN clips c ON c.id=x.clip_id JOIN sentences t ON t.sentence_id=c.sentence_id
        JOIN speakers s ON s.code=c.code
        WHERE s.withdrawn_at IS NULL
        ORDER BY x.id""")]


def agreement(con: sqlite3.Connection) -> dict:
    """Numbers for the agreement check: share of takes where both people agree (with a 95 % interval), Cohen's
    kappa, the 2 x 2 table, per pair of reviewers, and the takes they disagree on (for the team to discuss)."""
    rows = agreement_pairs(con)
    pairs = [(r["first"], r["second"]) for r in rows]
    n, agree = len(pairs), sum(a == b for a, b in pairs)
    confusion = {f"{a}/{b}": sum(p == (a, b) for p in pairs) for a in ("accepted", "rejected") for b in ("accepted", "rejected")}
    both_rej = [r for r in rows if r["first"] == r["second"] == "rejected"]
    by_pair = {}
    for r in rows:
        k = " + ".join(sorted((r["first_by"], r["second_by"])))
        by_pair.setdefault(k, []).append((r["first"], r["second"]))
    judged = con.execute("""SELECT COUNT(*) FROM clips c JOIN speakers s ON s.code=c.code
                            WHERE s.withdrawn_at IS NULL AND c.human_status IS NOT NULL""").fetchone()[0]
    import math
    goal = min(judged, max(SECOND_MIN, math.ceil(SECOND_SHARE * judged)))
    return {
        "pairs": n, "agree": agree, "agree_pct": round(100 * agree / n, 1) if n else None, "agree_ci": _wilson(agree, n),
        "kappa": _kappa(pairs), "confusion": confusion,
        "reason_same": sum(r["first_reason"] == r["second_reason"] for r in both_rej), "both_rejected": len(both_rej),
        "speakers": len({r["code"] for r in rows}), "judged_takes": judged, "goal": goal,
        "by_pair": [{"pair": k, "pairs": len(v), "agree_pct": round(100 * sum(a == b for a, b in v) / len(v), 1),
                     "kappa": _kappa(v)} for k, v in sorted(by_pair.items())],
        "disagreements": [r for r in rows if r["first"] != r["second"]][-200:],
    }
