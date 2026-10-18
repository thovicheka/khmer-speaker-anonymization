"""Listening check of the SLR42 gender labels (open question from AGENT-P, TASKS §6; research/06 Limitations).

OpenSLR 42 ships only `km_kh_male.zip`, so eval_v1 labels all 16 SLR42 speakers `male`. AGENT-P measured
female-range F0 for them, so a human now listens to one clip per speaker and records what they hear.

    python3 shared/data_prep/gender_check.py [--listener NAME]   # play each unanswered clip, ask M / F / U
    python3 shared/data_prep/gender_check.py --summary            # agreement with the current label
    python3 shared/data_prep/gender_check.py --build              # (re)create the CSV from eval_v1 (no answers yet)

File: shared/sets/slr42_gender_check.csv, one row per SLR42 eval speaker (16).
  * `utt_id`: that speaker's FIRST enrollment utterance in shared/sets/eval_v1/utts.csv (file order).
  * `f0_median_hz`: filled only where AGENT-P's per-speaker value is committed (F0_COMMITTED below). Otherwise empty.
Playback uses macOS `afplay`; without it the clip path is printed so you can open it yourself. Every answer is
written back immediately (atomic rewrite), so you can stop with Q and resume later.
Standard library only. This script writes ONLY the check CSV. eval_v1 and roles.csv stay frozen: if the labels
turn out wrong, the fix is a new protocol `eval_v2` (shared/sets/README.md), never an edit of eval_v1.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SETS = REPO / "shared" / "sets"
CHECK_CSV = SETS / "slr42_gender_check.csv"
FIELDS = ["speaker", "utt_id", "path", "current_label", "f0_median_hz", "perceived_gender", "listener", "notes"]
ANSWERS = {"m": "male", "f": "female", "u": "unsure"}
PROTECTED = [SETS / "eval_v1", SETS / "roles.csv", SETS / "demo_v1.csv"]

# Copied exactly from AGENT-P's committed output: course/01_speech_science/lab_solution.ipynb, cell 7
# (printed with course/tools/show_outputs.py). Praat autocorrelation F0 (75–500 Hz), median over the voiced frames
# of the speaker's two demo_v1 clips (NOT the check clip below). The other 13 SLR42 speakers have no committed
# per-speaker value (course/STATUS.md only gives the range 211–284 Hz for all 16), so their cell stays empty.
F0_COMMITTED = {"slr42-3154": "206.68", "slr42-7548": "208.97", "slr42-6438": "233.09"}
F0_NOTE = "f0: AGENT-P lab01 cell 7 (Praat, demo_v1 clips)"


def read(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    """Atomic rewrite of the check CSV; refuses the frozen set files."""
    path = Path(path).resolve()
    for p in PROTECTED:
        if path == p.resolve() or p.resolve() in path.parents:
            raise SystemExit(f"refusing to write {path}: eval_v1 / roles.csv / demo_v1.csv are frozen")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
    os.replace(tmp, path)


def build_rows(utts_csv: Path) -> list[dict]:
    rows, seen = [], set()
    for r in read(utts_csv):
        if r["dataset"] != "slr42" or r["role"] != "enroll" or r["speaker"] in seen:
            continue
        seen.add(r["speaker"])
        f0 = F0_COMMITTED.get(r["speaker"], "")
        rows.append({"speaker": r["speaker"], "utt_id": r["utt_id"], "path": r["path"], "current_label": r["gender"],
                     "f0_median_hz": f0, "perceived_gender": "", "listener": "", "notes": F0_NOTE if f0 else ""})
    return sorted(rows, key=lambda r: r["speaker"])


def play(path: Path) -> None:
    if shutil.which("afplay") and path.exists():
        subprocess.run(["afplay", str(path)], check=False)
    else:
        print(f"    (no afplay or file missing) open it yourself: {path}")


def listen(csv_path: Path, listener: str, redo: bool = False, player=play, ask=input) -> int:
    rows = read(csv_path)
    todo = [r for r in rows if redo or not r["perceived_gender"]]
    print(f"{len(todo)}/{len(rows)} clips to rate. Answer m = male, f = female, u = unsure, r = replay, "
          "q = quit. Anything after a space is saved as a note (e.g. 'f child-like?').")
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {r['speaker']}  {r['utt_id']}")
        while True:
            player(REPO / r["path"])
            a = ask("    perceived gender (m/f/u, r, q): ").strip()
            key, _, note = a.partition(" ")
            key = key.lower()
            if key == "q":
                print("stopped; answers so far are saved")
                return 0
            if key in ANSWERS:
                r["perceived_gender"], r["listener"] = ANSWERS[key], listener
                if note.strip():
                    r["notes"] = f"{r['notes']} | {note.strip()}" if r["notes"] else note.strip()
                write(csv_path, rows)
                break
            if key != "r":
                print("    please type m, f, u, r or q")
    return 0


def summary(csv_path: Path) -> dict:
    rows = read(csv_path)
    done = [r for r in rows if r["perceived_gender"]]
    agree = [r for r in done if r["perceived_gender"] == r["current_label"]]
    differ = [r for r in done if r["perceived_gender"] not in ("unsure", r["current_label"])]
    unsure = [r for r in done if r["perceived_gender"] == "unsure"]
    print(f"{'speaker':<12} {'label':<7} {'heard':<8} {'f0_hz':>7}  listener")
    for r in rows:
        print(f"{r['speaker']:<12} {r['current_label']:<7} {r['perceived_gender'] or '-':<8} "
              f"{r['f0_median_hz'] or '-':>7}  {r['listener']}")
    print(f"\nrated {len(done)}/{len(rows)}: agree with the current label {len(agree)}, "
          f"differ {len(differ)}, unsure {len(unsure)}")
    if differ:
        print("differ: " + ", ".join(r["speaker"] for r in differ))
        print("eval_v1 stays frozen. If the labels are wrong, build eval_v2 (shared/sets/README.md) and say so in research/06.")
    return {"rated": len(done), "total": len(rows), "agree": len(agree), "differ": [r["speaker"] for r in differ],
            "unsure": [r["speaker"] for r in unsure]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=CHECK_CSV)
    ap.add_argument("--listener", default=None, help="name or initials stored with each answer")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--force", action="store_true", help="--build: overwrite even if answers exist")
    ap.add_argument("--redo", action="store_true", help="ask again for clips that already have an answer")
    a = ap.parse_args(argv)
    if a.build:
        if a.csv.exists() and any(r["perceived_gender"] for r in read(a.csv)) and not a.force:
            raise SystemExit(f"{a.csv} already has answers; use --force to rebuild")
        rows = build_rows(SETS / "eval_v1" / "utts.csv")
        write(a.csv, rows)
        print(f"{len(rows)} speakers → {a.csv}")
        return 0
    if a.summary:
        summary(a.csv)
        return 0
    listener = a.listener or input("listener name or initials: ").strip() or "anonymous"
    return listen(a.csv, listener, a.redo)


if __name__ == "__main__":
    sys.exit(main())
