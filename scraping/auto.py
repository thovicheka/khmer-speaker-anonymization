"""Run the whole scraping pipeline by itself, round after round, until the goal is reached.

    python -m scraping.auto                    # goal: SCRAPE_WOMEN + SCRAPE_MEN speakers with SCRAPE_TARGET_HOURS each
    python -m scraping.auto --once             # one round, then stop (for testing)
    python -m scraping.auto --no-asr           # skip transcription (do it later on a faster machine)
    touch data/scraped_v1/STOP                 # stop cleanly after the current step (the file is removed on start)

One round:
  1. find:       while sources.csv has fewer speakers than the goal, search YouTube, size and listen to channels
                 (find_sources.py) and add the good ones;
  2. discover:   list the videos of new sources;
  3. download:   up to 4 more videos per speaker who is still short of the target;
  4. segment + link: cut, voice-print and keep the speaker's own speech;
  5. transcribe: Qwen3-ASR on up to 400 new accepted pieces;
  6. drop:       a speaker who cannot reach SCRAPE_MIN_HOURS (voice not found, or videos ran out) is rejected and
                 replaced by a new one in the next round;
  7. export:     when every speaker is done (TARGET_HOURS, or MIN_HOURS when nothing is left), write clips and stop.
Each step is a separate process (a crash in one video does not stop the loop) and writes what it does to the
`events` table, which the dashboard (dashboard.py) shows live. A round that changes nothing waits 10 min.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

STOP = config.DATA_DIR / "STOP"
IDLE_S = 600
SEARCH_SIZES = [40, 100, 200, 400]     # results per query; each new search level reaches deeper into YouTube


def step(con, name: str, *args: str) -> int:
    db.say(con, "auto", f"running: {name} {' '.join(args)}".strip())
    p = subprocess.run([sys.executable, "-m", f"scraping.{name}", *args], cwd=REPO)
    if p.returncode != 0:
        db.say(con, "auto", f"{name} exited with code {p.returncode}; continuing")
    db.snapshot(con)
    return p.returncode


def counts(con) -> dict:
    """Totals over active speakers (rejected ones, verified=0, are left out and replaced by find_sources)."""
    spk = con.execute("SELECT speaker_id, gender FROM speakers WHERE COALESCE(verified, 1)=1").fetchall()
    states = {s["speaker_id"]: db.speaker_state(db.progress(con, s["speaker_id"])) for s in spk}
    return {"f": sum(s["gender"] == "f" for s in spk), "m": sum(s["gender"] == "m" for s in spk),
            "done": sum(st in ("complete", "enough") for st in states.values()), "speakers": len(spk),
            "states": states,
            "hours": sum(db.accepted_hours(con, s["speaker_id"]) for s in spk),
            "videos": con.execute("SELECT COUNT(*) FROM videos WHERE status IN ('downloaded','segmented')").fetchone()[0],
            "pending_candidates": con.execute("SELECT COUNT(*) FROM candidates WHERE status IN ('new','sized')").fetchone()[0],
            "untranscribed": con.execute("""SELECT COUNT(*) FROM segments WHERE status='accepted'
                                            AND transcript_asr IS NULL""").fetchone()[0]}


def drop_short(con, states: dict) -> None:
    """A speaker who cannot reach SCRAPE_MIN_HOURS is rejected (verified=0), so find_sources adds someone else."""
    for sid, st in states.items():
        if st == "short":
            p = db.progress(con, sid)
            note = (f"auto: only {p['accepted_h']:.2f} h of this voice in {p['segmented']} videos "
                    f"({p['segmented_h']:.1f} h listened)")
            con.execute("UPDATE speakers SET verified=0, verified_by='auto', verified_at=strftime('%Y-%m-%dT%H:%M:%SZ','now'),"
                        " review_note=? WHERE speaker_id=?", (note, sid))
            db.say(con, "auto", f"dropped: {note}; a new speaker will be found", sid)


def stopped() -> bool:
    return STOP.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--asr-batch", type=int, default=400)
    a = ap.parse_args()
    STOP.unlink(missing_ok=True)
    level = 0
    with db.connect() as con:
        db.say(con, "auto", f"started: goal {config.WOMEN} women + {config.MEN} men, {config.TARGET_HOURS} h each")
        db.snapshot(con)
        rnd = 0
        while not stopped():
            rnd += 1
            before = counts(con)
            db.say(con, "auto", f"round {rnd}: {before['speakers']} speakers (f {before['f']}, m {before['m']}), "
                                f"{before['done']} complete, {before['hours']:.1f} h accepted")
            # 1. find new speakers while below the goal
            if before["f"] < config.WOMEN or before["m"] < config.MEN:
                if before["pending_candidates"] == 0 and level < len(SEARCH_SIZES):
                    step(con, "find_sources", "search", "--per-query", str(SEARCH_SIZES[level]))
                    level += 1
                if not stopped():
                    step(con, "find_sources", "size", "--limit", "40")
                if not stopped():
                    step(con, "find_sources", "probe", "--limit", "15")
                if not stopped():
                    step(con, "find_sources", "add")
            # 2-4. collect audio for the speakers we have
            for name, args in (("discover", []), ("download", ["--max-videos", "4"]), ("segment", []), ("link", [])):
                if stopped():
                    break
                step(con, name, *args)
            # 5. transcripts
            if not a.no_asr and not stopped() and counts(con)["untranscribed"]:
                step(con, "transcribe", "--limit", str(a.asr_batch))
            after = counts(con)
            drop_short(con, after["states"])
            goal = config.WOMEN + config.MEN
            if after["done"] >= goal and after["f"] >= config.WOMEN and after["m"] >= config.MEN:
                step(con, "export_manifest", "--include-unverified")
                db.say(con, "auto", f"goal reached: {after['done']} speakers complete, {after['hours']:.1f} h. Stopped.")
                break
            if a.once:
                break
            progressed = (after["hours"] > before["hours"] + 0.01 or after["speakers"] > before["speakers"]
                          or after["videos"] > before["videos"])
            if not progressed:
                if level >= len(SEARCH_SIZES) and after["pending_candidates"] == 0:
                    db.say(con, "auto", "no progress and no channels left to try: add queries to scraping/queries.txt "
                                        "or sources to sources.csv")
                db.say(con, "auto", f"nothing changed this round; waiting {IDLE_S // 60} min")
                for _ in range(IDLE_S // 5):
                    if stopped():
                        break
                    time.sleep(5)
        if stopped():
            db.say(con, "auto", "stopped by the STOP file")


if __name__ == "__main__":
    main()
