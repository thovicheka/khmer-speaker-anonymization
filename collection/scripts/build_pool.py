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
  too_long  longer than --max-letters (default 80) and no way to cut it at its spaces into pieces of
            15..max letters (letters = characters without spaces)
  too_short fewer than 15 letters
Long sentences are cut at their spaces (Khmer writing puts spaces at phrase pauses) into about
letters / --target-letters pieces of similar length; each piece gets the ID `<id>-p1`, `<id>-p2`, ...
The target (57 letters, about 5 s of reading) is the length the team leader asked for on 2026-11-04.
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


def letters(text: str) -> int:
    return len(text.replace(" ", ""))


def split_long(text: str, max_letters: int, target: int, min_letters: int = 15) -> list[str] | None:
    """Cut `text` at spaces into pieces of about `target` letters, none longer than `max_letters`.
    None if that is impossible (too few spaces) or a piece would be shorter than `min_letters`."""
    if letters(text) <= max_letters:
        return [text]
    words = text.split(" ")
    total = letters(text)
    for k in range(max(2, round(total / target)), len(words) + 1):
        pieces, cur, done = [], [], 0
        for i, w in enumerate(words):
            cur.append(w)
            done += len(w)
            # cut when this piece has reached its share, keeping enough words for the remaining pieces
            if len(pieces) < k - 1 and done >= total * (len(pieces) + 1) / k and len(words) - i - 1 >= k - 1 - len(pieces):
                pieces.append(" ".join(cur)); cur = []
        if cur:
            pieces.append(" ".join(cur))
        sizes = [letters(x) for x in pieces]
        if max(sizes) <= max_letters:
            return pieces if min(sizes) >= min_letters else None
    return None


def problem(text: str) -> str | None:
    if re.search(r"[A-Za-z]", text):
        return "latin"
    if re.search(r"[0-9០-៩]", text):
        return "digits"
    if re.search(r"[()\[\]{}/\\\"“”‘’'<>:;%&+=@#*_|~^$]", text):
        return "symbols"
    if letters(text) < 15:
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
    ap.add_argument("--max-letters", type=int, default=80, help="longest sentence shown (letters, spaces not counted)")
    ap.add_argument("--target-letters", type=int, default=57, help="typical length of a piece when a sentence is cut")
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
            pieces = None if why else split_long(t, a.max_letters, a.target_letters)
            if not why and pieces is None:
                why = "too_long"
            stats[name][why or ("kept_split" if len(pieces) > 1 else "kept")] += 1
            if why:
                continue
            seen.add(t)
            for j, piece in enumerate(pieces, 1):
                rows.append({"sentence_id": sid if len(pieces) == 1 else f"{sid}-p{j}", "text": piece, "source": src,
                             "license": LICENSE, "approx_s": round(0.10 * letters(piece), 2)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sentence_id", "text", "source", "license", "approx_s"])
        w.writeheader()
        w.writerows(rows)
    for name, c in stats.items():
        print(f"{name}: {dict(c)}")
    hours = sum(r["approx_s"] for r in rows) / 3600
    if rows:
        n = sorted(letters(r["text"]) for r in rows)
        print(f"length in letters: mean {sum(n) / len(n):.0f}, median {n[len(n) // 2]}, max {n[-1]}")
    print(f"{len(rows)} sentences -> {a.out}  (about {hours:.1f} h of reading if one person read them all)")


if __name__ == "__main__":
    main()
