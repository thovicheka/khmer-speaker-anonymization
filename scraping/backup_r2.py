"""Copy the scraped data from this machine to Cloudflare R2 (the lab's file storage), so it has a backup and Modal
jobs can read it.

    python -m scraping.backup_r2 check                       # can we reach the bucket? (read-only)
    python -m scraping.backup_r2 run [--dry-run]              # copy new audio, voice prints, metadata, a DB snapshot
    python -m scraping.backup_r2 remove-speaker S0012 --yes   # a person asked to be removed: delete their R2 files

Where it goes: r2:<R2_BUCKET>/khmer-speaker-anonymization/datasets/scraped_v1/ (same layout as SCRAPE_DATA_DIR).
What is copied: for every video that finished downloading (status downloaded/segmented) of a speaker who is not
rejected: raw/<platform>/<key>.wav + .json (provenance), emb/<key>.npy; plus sources.csv, tts_refs/ and a consistent
snapshot of the database (db/scraped.sqlite, made with SQLite's backup API: copying the live file while the loop
writes can give a broken copy). Never copied: the dashboard password, logs, half-downloaded files, probe samples of
channels we did not keep.

Safety (lab rule 5): `run` only ever uses `rclone copy` (adds and updates files, never deletes). The only deletion is
`remove-speaker`, which needs --yes and touches only that speaker's files.

Keys: R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET from the repo's .env. They are handed to
rclone as environment variables (never on the command line, where `ps` would show them, and never in a config file).
Optional: SCRAPE_R2_BWLIMIT (e.g. "4M" = 4 MB/s) so the upload leaves bandwidth for yt-dlp.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

PREFIX = f"khmer-speaker-anonymization/datasets/{config.DATASET}"   # one R2 folder per data folder, never mixed
REMOTE = "ksar2"                       # rclone remote defined only through RCLONE_CONFIG_KSAR2_* variables
KEYS = ("R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
SNAPSHOT = "db/scraped.sqlite"
EXTRA = ("sources.csv",)               # small files next to the data, copied as they are
EXTRA_DIRS = ("tts_refs",)             # AI-voice references (made by us, no real people)


def rclone_bin() -> str:
    for c in (shutil.which("rclone"), str(Path.home() / ".local/bin/rclone")):
        if c and Path(c).exists():
            return c
    raise SystemExit("rclone not found: install it (see scraping/README.md, 'Backup to R2')")


def rclone_env() -> dict:
    missing = [k for k in KEYS if not os.environ.get(k) or os.environ[k] in ("fake",) or "<" in os.environ[k]]
    if missing:
        raise SystemExit(f"missing in .env: {', '.join(missing)} (see scraping/README.md, 'Backup to R2')")
    p = f"RCLONE_CONFIG_{REMOTE.upper()}_"
    return {**os.environ, p + "TYPE": "s3", p + "PROVIDER": "Cloudflare", p + "ENDPOINT": os.environ["R2_ENDPOINT_URL"],
            p + "ACCESS_KEY_ID": os.environ["R2_ACCESS_KEY_ID"], p + "SECRET_ACCESS_KEY": os.environ["R2_SECRET_ACCESS_KEY"],
            p + "NO_CHECK_BUCKET": "true"}      # a token limited to one bucket may not create buckets


def dest() -> str:
    return f"{REMOTE}:{os.environ['R2_BUCKET']}/{PREFIX}"


def rclone(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([rclone_bin(), *args], env=rclone_env(), check=check)


def video_files(con, speaker_id: str | None = None, active_only: bool = True) -> list[str]:
    """Paths (relative to DATA_DIR) of the finished videos' files: audio, provenance, voice prints."""
    q = """SELECT v.video_key, v.wav_path, v.info_path FROM videos v JOIN speakers s ON s.speaker_id=v.speaker_id
           WHERE v.status IN ('downloaded','segmented')"""
    args: list = []
    if active_only:
        q += " AND COALESCE(s.verified, 1) != 0"
    if speaker_id:
        q += " AND v.speaker_id=?"
        args.append(speaker_id)
    out = []
    for r in con.execute(q + " ORDER BY v.video_key", args):
        out += [p for p in (r["wav_path"], r["info_path"]) if p]
        out.append(f"emb/{db.safe_key(r['video_key'])}.npy")
    return out


def snapshot_db(dst: Path) -> None:
    """A consistent copy of the live database (safe while the loop writes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True, timeout=60)
    out = sqlite3.connect(dst)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()


def file_list(con) -> list[str]:
    files = [f for f in video_files(con) if (config.DATA_DIR / f).exists()]
    files += [f for f in EXTRA if (config.DATA_DIR / f).exists()]
    for d in EXTRA_DIRS:
        if (config.DATA_DIR / d).is_dir():
            files += [str(p.relative_to(config.DATA_DIR)) for p in sorted((config.DATA_DIR / d).rglob("*")) if p.is_file()]
    return files


def run(dry_run: bool) -> int:
    rclone_env()                       # stop early with a clear message if a key is missing
    with db.connect() as con:
        files = file_list(con)
    with tempfile.TemporaryDirectory() as tmp:
        lst = Path(tmp) / "files.txt"
        lst.write_text("\n".join(files) + "\n")
        common = ["--transfers", "4", "--checkers", "8", "--stats-one-line", "--stats", "60s", "-v"]
        if os.environ.get("SCRAPE_R2_BWLIMIT"):
            common += ["--bwlimit", os.environ["SCRAPE_R2_BWLIMIT"]]
        if dry_run:
            common.append("--dry-run")
        print(f"backup: {len(files)} files -> {dest()}", flush=True)
        p = rclone("copy", str(config.DATA_DIR), dest(), "--files-from-raw", str(lst), *common, check=False)
        if p.returncode != 0:
            print(f"backup: rclone exited with {p.returncode}", flush=True)
            return p.returncode
        snap = Path(tmp) / "db" / "scraped.sqlite"
        snapshot_db(snap)
        p = rclone("copyto", str(snap), f"{dest()}/{SNAPSHOT}", *common, check=False)
    with db.connect() as con:
        db.say(con, "backup", f"R2 backup {'dry run' if dry_run else 'done'}: {len(files)} files + DB snapshot"
               + ("" if p.returncode == 0 else f" (DB snapshot failed: rclone {p.returncode})"))
    return p.returncode


def remove_speaker(speaker_id: str, yes: bool) -> int:
    with db.connect() as con:
        if not con.execute("SELECT 1 FROM speakers WHERE speaker_id=?", (speaker_id,)).fetchone():
            raise SystemExit(f"unknown speaker {speaker_id}")
        files = video_files(con, speaker_id, active_only=False)
    print(f"{speaker_id}: {len(files)} files in {dest()}")
    if not yes:
        print("nothing deleted: add --yes to delete them from R2")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        lst = Path(tmp) / "files.txt"
        lst.write_text("\n".join(files) + "\n")
        p = rclone("delete", dest(), "--files-from-raw", str(lst), "-v", check=False)
    with db.connect() as con:
        db.say(con, "backup", f"removed from R2 on request ({len(files)} files, rclone {p.returncode}); "
                              "the DB snapshot in R2 is replaced at the next backup", speaker_id)
    return p.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="list the backup folder (read-only)")
    r = sub.add_parser("run", help="copy new files to R2 (never deletes)")
    r.add_argument("--dry-run", action="store_true")
    rm = sub.add_parser("remove-speaker", help="delete one speaker's files from R2 (removal on request)")
    rm.add_argument("speaker_id")
    rm.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        p = rclone("lsf", f"{REMOTE}:{os.environ.get('R2_BUCKET', '')}/khmer-speaker-anonymization/", check=False)
        print("R2 reachable" if p.returncode == 0 else f"R2 check failed (rclone {p.returncode})")
        sys.exit(p.returncode)
    sys.exit(run(a.dry_run) if a.cmd == "run" else remove_speaker(a.speaker_id, a.yes))


if __name__ == "__main__":
    main()
