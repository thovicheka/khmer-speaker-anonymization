"""Write data/own_v1/speakers.csv and data/own_v1/clips.csv (the layout RECORDING_PROTOCOL.md §5 asks for),
plus agreement.csv (second-reviewer check) and a short summary. Withdrawn speakers are left out. Run before copying to R2 or building a set version.

    python -m collection.scripts.export_manifest [--only-accepted]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from collection.app import config, db  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-accepted", action="store_true", help="clips.csv keeps only auto-accepted, not QC-flagged takes")
    a = ap.parse_args()
    with db.connect() as con:
        spk = con.execute("""SELECT code AS speaker_code, gender, age_band, region, first_language, device, created_at AS date,
                                    c_anon_demo, c_orig_demo, c_listening, c_open_release, consent_version, target_seconds, admin_note, review_assignee
                             FROM speakers WHERE withdrawn_at IS NULL ORDER BY code""").fetchall()
        where = f"AND {db.COUNTS}=1" if a.only_accepted else ""
        clips = con.execute(f"""SELECT c.code AS speaker_code, c.sentence_id, s.text, s.block, c.take, c.path, c.sr, c.duration_s,
                                       c.auto_status, c.auto_reasons, c.qc_status, c.qc_cer, c.human_status, c.human_reason, c.human_note, c.human_by, c.human_at,
                                       {db.COUNTS} AS counts, c.client_sr, c.created_at
                                FROM clips c JOIN sentences s ON s.sentence_id=c.sentence_id
                                JOIN speakers p ON p.code=c.code WHERE p.withdrawn_at IS NULL {where}
                                ORDER BY c.code, c.sentence_id, c.take""").fetchall()
        pairs = db.agreement_pairs(con)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("speakers.csv", spk), ("clips.csv", clips)):
        with (config.DATA_DIR / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if rows:
                w.writerow(rows[0].keys())
                w.writerows([tuple(r) for r in rows])
    # agreement.csv: first vs. blind second verdict per take (has teammate names: drop them before any public release)
    with (config.DATA_DIR / "agreement.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["clip_id", "code", "sentence_id", "first", "first_by", "first_reason", "first_now", "second", "second_by",
                "second_reason", "second_note", "at"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(pairs)
    hours = sum(r["duration_s"] for r in clips if r["counts"]) / 3600
    g = {}
    for r in spk:
        g[r["gender"]] = g.get(r["gender"], 0) + 1
    print(f"{len(spk)} speakers {g}; {len(clips)} clips written; {hours:.2f} accepted hours -> {config.DATA_DIR}")


if __name__ == "__main__":
    main()
