"""Step 6: teammates listen and confirm each speaker (one person, right gender, threshold OK).

    python -m scraping.review                               # build review/index.html + one page per speaker
    python -m scraping.review --speaker S0001
    python -m scraping.review --verify S0001 --by dara      # confirmed: one person, gender as in sources.csv
    python -m scraping.review --verify S0001 --by dara --threshold 0.62   # borderline clips were someone else
    python -m scraping.review --verify S0001 --by dara --gender m --note "sources.csv said f"
    python -m scraping.review --reject S0007 --by dara --note "two hosts mixed"

Each page plays 12 random accepted clips, the 6 accepted clips that are least like the voice print (where mistakes
hide) and the 6 rejected clips that are most like it (voice wrongly thrown away?). After --threshold, run
`python -m scraping.link --speaker <id>` again. Only verified speakers are exported by default.
"""
from __future__ import annotations

import argparse
import html
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.discover import now  # noqa: E402
from scraping.transcribe import cut, url_at  # noqa: E402
from shared.io import load_audio, save_audio  # noqa: E402

STYLE = ("body{font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px}"
         "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px;text-align:left}"
         "audio{height:32px}.bad{color:#b00}.ok{color:#070}")


def pick(segs, seed=0):
    acc = [s for s in segs if s["status"] == "accepted"]
    rej = [s for s in segs if s["status"] == "other_voice"]
    rnd = random.Random(seed).sample(acc, min(12, len(acc)))
    shown = {s["clip_id"] for s in rnd}
    low = sorted((s for s in acc if s["clip_id"] not in shown), key=lambda s: s["sim"])[:6]
    near = sorted(rej, key=lambda s: -s["sim"])[:6]
    return [("random accepted", rnd), ("accepted, least similar", low), ("rejected, most similar", near)]


def speaker_page(con, spk) -> str:
    sid = spk["speaker_id"]
    segs = con.execute("""SELECT s.*, v.wav_path, v.url, v.platform, v.title FROM segments s
                          JOIN videos v ON v.video_key=s.video_key WHERE v.speaker_id=? AND s.sim IS NOT NULL""",
                       (sid,)).fetchall()
    out_dir = config.REVIEW_DIR / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = spk["sim_threshold"] or config.SIM_THRESHOLD
    parts = [f"<!doctype html><meta charset=utf-8><title>{sid}</title><style>{STYLE}</style>",
             f"<p><a href=index.html>all speakers</a></p><h1>{sid} ({spk['gender']})</h1>",
             f"<p>{db.accepted_hours(con, sid):.2f} h accepted, voice print: {spk['method']}, threshold {thr:.2f}. "
             "Listen: is every accepted clip the same person, with the gender above? Are rejected clips really "
             "someone else (or music, noise)?</p>"]
    cache = {}
    for title, group in pick(segs):
        parts.append(f"<h2>{title}</h2><table><tr><th>clip</th><th>similarity</th><th>source</th><th>ASR text</th></tr>")
        for s in group:
            if s["wav_path"] not in cache:
                cache = {s["wav_path"]: load_audio(config.DATA_DIR / s["wav_path"], normalize=False)}
            save_audio(out_dir / f"{s['clip_id']}.wav", cut(cache[s["wav_path"]], s))
            link = html.escape(url_at(s["url"], s["platform"], s["start_s"]))
            parts.append(f"<tr><td><audio controls preload=none src='{sid}/{s['clip_id']}.wav'></audio></td>"
                         f"<td>{s['sim']:.2f}</td><td><a href='{link}' target=_blank>{html.escape(s['title'] or 'video')}"
                         f"</a> @ {s['start_s']:.0f} s</td><td>{html.escape(s['transcript_asr'] or '')}</td></tr>")
        parts.append("</table>")
    parts.append(f"<p>Then: <code>python -m scraping.review --verify {sid} --by &lt;your name&gt;</code> "
                 f"(add <code>--threshold 0.6</code> or <code>--gender m</code> if needed), or "
                 f"<code>--reject {sid}</code>.</p>")
    return "\n".join(parts)


def index_page(con) -> str:
    rows = con.execute("SELECT * FROM speakers ORDER BY speaker_id").fetchall()
    status = {None: "not reviewed", 1: "<span class=ok>verified</span>", 0: "<span class=bad>rejected</span>"}
    parts = [f"<!doctype html><meta charset=utf-8><title>Scraped speakers</title><style>{STYLE}</style>",
             "<h1>Scraped speakers</h1><table><tr><th>speaker</th><th>gender</th><th>hours</th><th>voice print</th>"
             "<th>status</th><th>by</th></tr>"]
    for r in rows:
        parts.append(f"<tr><td><a href='{r['speaker_id']}.html'>{r['speaker_id']}</a></td><td>{r['gender']}</td>"
                     f"<td>{db.accepted_hours(con, r['speaker_id']):.2f}</td><td>{r['method'] or '-'}</td>"
                     f"<td>{status[r['verified']]}</td><td>{html.escape(r['verified_by'] or '')}</td></tr>")
    return "\n".join(parts + ["</table>"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append")
    ap.add_argument("--verify", metavar="SPEAKER")
    ap.add_argument("--reject", metavar="SPEAKER")
    ap.add_argument("--by", help="your name (required with --verify / --reject)")
    ap.add_argument("--gender", choices=["f", "m"])
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--note")
    a = ap.parse_args()
    with db.connect() as con:
        target = a.verify or a.reject
        if target:
            if not a.by:
                sys.exit("--by <your name> is required")
            if not con.execute("SELECT 1 FROM speakers WHERE speaker_id=?", (target,)).fetchone():
                sys.exit(f"unknown speaker {target}")
            con.execute("""UPDATE speakers SET verified=?, verified_by=?, verified_at=?, review_note=COALESCE(?, review_note),
                             gender=COALESCE(?, gender), sim_threshold=COALESCE(?, sim_threshold) WHERE speaker_id=?""",
                        (0 if a.reject else 1, a.by, now(), a.note, a.gender, a.threshold, target))
            print(f"{target}: {'rejected' if a.reject else 'verified'} by {a.by}"
                  + (f"; threshold {a.threshold}: now run python -m scraping.link --speaker {target}" if a.threshold else ""))
            return
        config.REVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for spk in con.execute("SELECT * FROM speakers WHERE method IS NOT NULL ORDER BY speaker_id").fetchall():
            if a.speaker and spk["speaker_id"] not in a.speaker:
                continue
            (config.REVIEW_DIR / f"{spk['speaker_id']}.html").write_text(speaker_page(con, spk), encoding="utf-8")
        (config.REVIEW_DIR / "index.html").write_text(index_page(con), encoding="utf-8")
        print("open", config.REVIEW_DIR / "index.html")


if __name__ == "__main__":
    main()
