"""Build the reading pool CSV from open, licensed Khmer text, ready for import_sentences.py.

Sources (both CC BY-SA 4.0; the files are not in git, fetch them first):
  * OpenSLR 42 `line_index.tsv` (Google Khmer TTS prompts, https://www.openslr.org/42/). Only this file is needed,
    not the 866 MB audio zip.
  * FLORES-200 `dev/khm_Khmr.dev` + `devtest/khm_Khmr.devtest`
    (https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz; licence: https://github.com/facebookresearch/flores).
    FLORES+ asks users not to republish the file openly: the site shows one sentence at a time to signed-in
    speakers, and the sentence list itself is never published.

    python -m collection.scripts.build_pool --slr42 line_index.tsv --flores-dir flores200_dataset -o pool.csv
    python -m collection.scripts.import_sentences pool.csv --block pool --source "see CSV" --license CC-BY-SA-4.0

Reading rules (why a sentence is left out), counted in the printout:
  latin     contains Latin letters (names in English, units): hard to read aloud the same way twice
  digits    contains digits (Arabic or Khmer): people read numbers in different ways, which breaks the CER check
  symbols   brackets, quotes, slashes, colons, % ...: no single way to read them
  too_long  more than 200 characters (the importer's limit; about 15 s of speech)
  too_short fewer than 15 letters
  duplicate same text already kept (or already in the database, e.g. the 86 fixed sentences)
Zero-width spaces (common in FLORES) are removed; runs of spaces become one. Nothing else in the text is changed,
so OpenSLR 42's word-by-word spacing stays (CER ignores spaces).
"""
from __future__ import annotations

import argparse
import collections
import csv
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ZERO_WIDTH = re.compile("[​‌‍⁠﻿]")
LICENSE = "CC-BY-SA-4.0"


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", ZERO_WIDTH.sub("", text)).strip()


def problem(text: str) -> str | None:
    if re.search(r"[A-Za-z]", text):
        return "latin"
    if re.search(r"[0-9០-៩]", text):
        return "digits"
    if re.search(r"[()\[\]{}/\\\"“”‘’'<>:;%&+=@#*_|~^$]", text):
        return "symbols"
    if len(text) > 200:
        return "too_long"
    if len(text.replace(" ", "")) < 15:
        return "too_short"
    return None


def read_slr42(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip():
            yield f"slr42-{parts[0].strip()}", parts[-1], "OpenSLR 42 (Google Khmer TTS prompts)"


def read_flores(root: Path):
    for split, rel in (("dev", "dev/khm_Khmr.dev"), ("devtest", "devtest/khm_Khmr.devtest")):
        for i, line in enumerate((root / rel).read_text(encoding="utf-8").splitlines(), 1):
            yield f"flores-{split}-{i:04d}", line, f"FLORES-200 khm_Khmr {split}"


def existing_texts() -> set[str]:
    try:
        from collection.app import db
        with db.connect() as con:
            return {clean(r[0]) for r in con.execute("SELECT text FROM sentences")}
    except Exception:
        return set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slr42", type=Path, help="OpenSLR 42 line_index.tsv")
    ap.add_argument("--flores-dir", type=Path, help="flores200_dataset/ folder")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--no-db", action="store_true", help="do not skip texts already in the database")
    a = ap.parse_args()
    seen = set() if a.no_db else existing_texts()
    rows, stats = [], collections.defaultdict(collections.Counter)
    sources = []
    if a.slr42:
        sources.append(("slr42", read_slr42(a.slr42)))
    if a.flores_dir:
        sources.append(("flores", read_flores(a.flores_dir)))
    for name, it in sources:
        for sid, raw, src in it:
            t = clean(raw)
            why = problem(t) or ("duplicate" if t in seen else None)
            stats[name][why or "kept"] += 1
            if why:
                continue
            seen.add(t)
            rows.append({"sentence_id": sid, "text": t, "source": src, "license": LICENSE,
                         "approx_s": round(0.10 * len(t.replace(" ", "")), 2)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sentence_id", "text", "source", "license", "approx_s"])
        w.writeheader()
        w.writerows(rows)
    for name, c in stats.items():
        print(f"{name}: {dict(c)}")
    hours = sum(r["approx_s"] for r in rows) / 3600
    print(f"{len(rows)} sentences -> {a.out}  (about {hours:.1f} h of reading if one person read them all)")


if __name__ == "__main__":
    main()
