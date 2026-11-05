"""Run the whole scraping pipeline by itself until the goal is reached: four lanes that work AT THE SAME TIME.

    python -m scraping.auto                    # goal: SCRAPE_WOMEN + SCRAPE_MEN speakers with SCRAPE_TARGET_HOURS each
    python -m scraping.auto --once             # old behaviour: every step one after another, one round, then stop
    python -m scraping.auto --no-asr           # skip transcription (do it later on a faster machine)
    touch data/scraped_v1/STOP                 # stop cleanly: every lane finishes its current step (file removed on start)

Why lanes (2026-11-05): run one after another, the CPU sat idle (load ~0.5 of 12) for the ~25 min per round that
finding and downloading wait on the internet, and the internet sat idle while the CPU cut speech. Now:

  finder      search YouTube (women-aimed topics first while women are behind), size channels, listen to 5 channels,
              add the good ones (gender-gap rule in find_sources.add). Mostly network; models with 2 threads.
  downloader  list new sources' videos, download up to 4 more videos per speaker who is still short. Network only,
              one video at a time with the polite pause (SCRAPE_SLEEP).
  processor   as soon as videos are downloaded: segment (several videos at once, config.worker_count) -> link ->
              reject AI (TTS) voices (synthetic.py) -> drop speakers who cannot reach SCRAPE_MIN_HOURS (they are
              replaced by the finder).
  transcriber Qwen3-ASR on new kept pieces, only while the processor has nothing waiting (the CPU goes to finding
              voices first).

CPU budget on the 12-thread Kali box: finder 2 threads, processor (12 - SCRAPE_KEEP_CPUS - 2) workers, transcriber all
but SCRAPE_KEEP_CPUS when the processor is idle; segment.py also refuses to start a video below the RAM reserve.
Each step is still a separate process (a crash in one video does not stop the loop) and writes to the `events` table;
the main thread writes a `snapshots` row every minute for the dashboard's chart and stops everything at the goal.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

STOP = config.DATA_DIR / "STOP"
IDLE_S = 600
SEARCH_SIZES = [40, 100, 200, 400]     # results per query; each new search level reaches deeper into YouTube
FINDER_THREADS = 2
_halt = threading.Event()              # set at the goal, when a lane dies, or by the STOP file


def stopped() -> bool:
    return _halt.is_set() or STOP.exists()


def nap(seconds: float) -> None:
    """Sleep, but wake up at once when the loop is stopping."""
    end = time.time() + seconds
    while time.time() < end and not stopped():
        time.sleep(min(5, max(end - time.time(), 0)))


def step(con, name: str, *args: str, lane: str = "auto", env: dict | None = None) -> int:
    db.say(con, "auto", f"[{lane}] running: {name} {' '.join(args)}".strip())
    p = subprocess.run([sys.executable, "-m", f"scraping.{name}", *args], cwd=REPO,
                       env={**os.environ, **(env or {})}, preexec_fn=config.die_with_parent)
    if p.returncode != 0:
        db.say(con, "auto", f"[{lane}] {name} exited with code {p.returncode}; continuing")
    return p.returncode


def counts(con) -> dict:
    """Totals over active speakers (rejected ones, verified=0, are left out and replaced by find_sources)."""
    spk = con.execute("SELECT speaker_id, gender FROM speakers WHERE COALESCE(verified, 1)=1").fetchall()
    states = {s["speaker_id"]: db.speaker_state(db.progress(con, s["speaker_id"])) for s in spk}
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    return {"f": sum(s["gender"] == "f" for s in spk), "m": sum(s["gender"] == "m" for s in spk),
            "done": sum(st in ("complete", "enough") for st in states.values()), "speakers": len(spk),
            "states": states,
            "hours": sum(db.accepted_hours(con, s["speaker_id"]) for s in spk),
            "videos": one("SELECT COUNT(*) FROM videos WHERE status IN ('downloaded','segmented')"),
            "waiting": one("SELECT COUNT(*) FROM videos WHERE status='downloaded'"),
            "candidates": one("SELECT COUNT(*) FROM candidates"),
            "pending_candidates": one("SELECT COUNT(*) FROM candidates WHERE status IN ('new','sized')"),
            "untranscribed": one("SELECT COUNT(*) FROM segments WHERE status='accepted' AND transcript_asr IS NULL")}


def drop_short(con, states: dict) -> None:
    """A speaker who cannot reach SCRAPE_MIN_HOURS is rejected (verified=0), so find_sources adds someone else.
    Called by the processor right after link, so a freshly segmented but not yet linked video never counts as 0 h."""
    for sid, st in states.items():
        if st == "short":
            p = db.progress(con, sid)
            note = (f"auto: only {p['accepted_h']:.2f} h of this voice in {p['segmented']} videos "
                    f"({p['segmented_h']:.1f} h listened)")
            con.execute("UPDATE speakers SET verified=0, verified_by='auto', verified_at=strftime('%Y-%m-%dT%H:%M:%SZ','now'),"
                        " review_note=? WHERE speaker_id=?", (note, sid))
            db.say(con, "auto", f"dropped: {note}; a new speaker will be found", sid)


def goal_reached(c: dict) -> bool:
    return c["done"] >= config.WOMEN + config.MEN and c["f"] >= config.WOMEN and c["m"] >= config.MEN


# ------------------------------------------------------------------ lanes

def finder() -> None:
    from scraping.find_sources import pending_women_topics, women_behind
    lane, level, f_level = "finder", 0, 0
    env = {"SCRAPE_TORCH_THREADS": str(FINDER_THREADS)}
    with db.connect() as con:
        while not stopped():
            c = counts(con)
            if c["f"] >= config.WOMEN and c["m"] >= config.MEN:
                nap(IDLE_S)                    # enough speakers in the list: the other lanes work on them
                continue
            before = (c["candidates"], c["speakers"])
            if women_behind(con) and f_level < len(SEARCH_SIZES) and pending_women_topics(con) < 20:
                step(con, "find_sources", "search", "--tag", "f", "--per-query", str(SEARCH_SIZES[f_level]), lane=lane)
                f_level += 1
            elif c["pending_candidates"] == 0 and level < len(SEARCH_SIZES):
                step(con, "find_sources", "search", "--per-query", str(SEARCH_SIZES[level]), lane=lane)
                level += 1
            for args in (("size", "--limit", "20"), ("probe", "--limit", "5"), ("add",)):
                if stopped():
                    break
                step(con, "find_sources", *args, lane=lane, env=env)
            c = counts(con)
            if (c["candidates"], c["speakers"]) == before and c["pending_candidates"] == 0:
                if level >= len(SEARCH_SIZES):
                    db.say(con, "auto", "[finder] no channels left to try: add topics to scraping/queries.txt")
                nap(IDLE_S)


def downloader() -> None:
    lane = "downloader"
    with db.connect() as con:
        while not stopped():
            before = counts(con)["videos"]
            step(con, "discover", lane=lane)
            if not stopped():
                step(con, "download", "--max-videos", "4", lane=lane)
            if counts(con)["videos"] == before:
                nap(120)                       # nothing to download right now: wait for the finder


def processor(workers_env: dict) -> None:
    lane = "processor"
    with db.connect() as con:
        while not stopped():
            if counts(con)["waiting"] == 0:
                nap(60)
                continue
            step(con, "segment", lane=lane, env=workers_env)
            # only judge speakers after a link that finished: freshly cut pieces are still 'pending' and count as 0 h
            # (2026-11-05: S0024/S0025 were dropped at 0.00 h when STOP skipped link)
            if stopped() or step(con, "link", lane=lane) != 0:
                continue
            step(con, "synthetic", "check", "--apply", lane=lane)       # a voice print that sounds like TTS -> out
            drop_short(con, counts(con)["states"])


def transcriber(batch: int) -> None:
    lane = "transcriber"
    with db.connect() as con:
        while not stopped():
            c = counts(con)
            if c["waiting"] or not c["untranscribed"]:
                nap(120)                       # the processor has work (the CPU goes there first), or nothing new
                continue
            step(con, "transcribe", "--limit", str(batch), lane=lane)


def lanes(no_asr: bool, batch: int) -> int:
    workers_env = {"SCRAPE_KEEP_CPUS": str(config.KEEP_CPUS + FINDER_THREADS)}   # leave room for the finder
    threads = [threading.Thread(target=finder, name="finder", daemon=True),
               threading.Thread(target=downloader, name="downloader", daemon=True),
               threading.Thread(target=processor, args=(workers_env,), name="processor", daemon=True)]
    if not no_asr:
        threads.append(threading.Thread(target=transcriber, args=(batch,), name="transcriber", daemon=True))
    died = []
    with db.connect() as con:
        db.say(con, "auto", f"started: goal {config.WOMEN} women + {config.MEN} men, {config.TARGET_HOURS} h each; "
                            f"lanes: {', '.join(t.name for t in threads)} (side by side)")
        if not (config.DATA_DIR / "tts_refs" / "refs.npz").exists():
            step(con, "synthetic", "build")    # once, before the lanes, so two lanes never build it together
        step(con, "synthetic", "check", "--apply")
        for t in threads:
            t.start()
        last = 0.0
        while not stopped():
            if time.time() - last >= 60:
                last = time.time()
                db.snapshot(con)
                if goal_reached(counts(con)):
                    _halt.set()
                    break
                died = [t.name for t in threads if not t.is_alive()]
                if died and stopped():
                    died = []         # STOP arrived after the while check and that lane already obeyed it: not a crash
                    break             # (else exit 1 = systemd restart instead of stop; seen 1 in ~60 test runs)
                if died:
                    db.say(con, "auto", f"lane stopped unexpectedly: {', '.join(died)}; stopping so it can restart")
                    _halt.set()
                    break
            time.sleep(5)
        db.say(con, "auto", "stopping: every lane finishes its current step")
        for t in threads:
            t.join()
        db.snapshot(con)
        c = counts(con)
        if goal_reached(c):
            step(con, "export_manifest", "--include-unverified")
            db.say(con, "auto", f"goal reached: {c['done']} speakers complete, {c['hours']:.1f} h. Stopped.")
        elif STOP.exists():
            db.say(con, "auto", "stopped by the STOP file")
    return 1 if died else 0                   # a lane died: exit 1 so systemd (Restart=on-failure) starts us again


def one_round(no_asr: bool, batch: int) -> None:
    """The old sequential round (for testing): find -> discover -> download -> segment -> link -> transcribe."""
    with db.connect() as con:
        c = counts(con)
        if c["f"] < config.WOMEN or c["m"] < config.MEN:
            if c["pending_candidates"] == 0:
                step(con, "find_sources", "search", "--per-query", str(SEARCH_SIZES[0]))
            for args in (("size", "--limit", "40"), ("probe", "--limit", "15"), ("add",)):
                step(con, "find_sources", *args)
        for name, args in (("discover", []), ("download", ["--max-videos", "4"]), ("segment", [])):
            step(con, name, *args)
        linked = step(con, "link") == 0
        if not no_asr and counts(con)["untranscribed"]:
            step(con, "transcribe", "--limit", str(batch))
        if linked:
            drop_short(con, counts(con)["states"])
        db.snapshot(con)


def single_instance():
    """Hold an exclusive lock on DATA_DIR/auto.lock for the life of this process; None if another loop holds it.
    (2026-11-04: the loop was started twice; two downloaders fetched the same videos and deleted each other's files,
    381 videos ended as 'error'.) The OS frees the lock when the process dies, so a crash never leaves it stuck."""
    import fcntl
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    f = open(config.DATA_DIR / "auto.lock", "a+")    # noqa: SIM115 (kept open on purpose)
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    f.seek(0)
    f.truncate()
    f.write(f"{os.getpid()}\n")
    f.flush()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="one sequential round, then stop")
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--asr-batch", type=int, default=200)
    a = ap.parse_args()
    lock = single_instance()          # noqa: F841 (held until the process exits)
    if lock is None:
        print("another scraping.auto is already running (see auto.lock); not starting a second one", flush=True)
        sys.exit(0)                   # 0: systemd (Restart=on-failure) must not keep retrying
    STOP.unlink(missing_ok=True)
    if a.once:
        one_round(a.no_asr, a.asr_batch)
    else:
        sys.exit(lanes(a.no_asr, a.asr_batch))


if __name__ == "__main__":
    main()
