"""Load sentences into the recording DB.

    python -m collection.scripts.import_sentences --seed-iany          # the 86 shared iAny sentences (block=fixed)
    python -m collection.scripts.import_sentences pool.csv --block pool --source "Khmer Wikipedia" --license CC-BY-SA-4.0

CSV columns: sentence_id,text[,source,license,approx_s]. Existing IDs are updated (text/source/license), not duplicated.
Rejected on import: empty text, text > 200 characters, lines without Khmer letters.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from collection.app import db  # noqa: E402

KHMER = re.compile(r"[ក-៿]")
IANY = REPO / "shared" / "data_prep" / "own_recording_sentences.csv"


def load(rows, block, source, license_, approx_per_char=0.10) -> tuple[int, int]:
    ok = bad = 0
    with db.connect() as con:
        for r in rows:
            text = (r.get("text") or "").strip()
            sid = (r.get("sentence_id") or "").strip()
            if not sid or not text or len(text) > 200 or not KHMER.search(text):
                bad += 1
                continue
            approx = r.get("median_s") or r.get("approx_s") or round(approx_per_char * len(text.replace(" ", "")), 2)
            con.execute("""INSERT INTO sentences(sentence_id,text,source,license,block,approx_s) VALUES (?,?,?,?,?,?)
                           ON CONFLICT(sentence_id) DO UPDATE SET text=excluded.text, source=excluded.source,
                           license=excluded.license, approx_s=excluded.approx_s, active=1""",
                        (sid, text, r.get("source") or source, r.get("license") or license_, block, float(approx)))
            ok += 1
    return ok, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--seed-iany", action="store_true")
    ap.add_argument("--block", default="pool", choices=["fixed", "pool"])
    ap.add_argument("--source", default="")
    ap.add_argument("--license", default="")
    a = ap.parse_args()
    if a.seed_iany:
        with IANY.open(encoding="utf-8") as f:
            ok, bad = load(csv.DictReader(f), "fixed", "iAny Khmer Voice (E-KHMER Technology), sengtha/iany-khmer-voice", "CC-BY-SA-4.0")
        print(f"iAny fixed block: {ok} loaded, {bad} rejected")
    if a.csv:
        if not a.source or not a.license:
            sys.exit("--source and --license are required for a pool file (or give per-row columns)")
        with open(a.csv, encoding="utf-8") as f:
            ok, bad = load(csv.DictReader(f), a.block, a.source, a.license)
        print(f"{a.csv}: {ok} loaded as {a.block}, {bad} rejected")


if __name__ == "__main__":
    main()
