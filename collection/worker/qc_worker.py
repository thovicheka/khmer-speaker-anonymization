"""QC worker: transcribes accepted takes with Qwen3-ASR-0.6B-Khmer and flags the ones whose CER against the
prompt is above QC_CER_MAX. Runs in the eval venv (shared/eval/requirements.txt), on CPU or CUDA.

    .venvs/eval/bin/python -m collection.worker.qc_worker            # loop forever (systemd unit in deploy/)
    .venvs/eval/bin/python -m collection.worker.qc_worker --once     # one pass

Why loose: the ASR's own CER floor is 7.6 % on studio audio, and 5 % of correctly read iAny clips score > 30 %.
A flag means "please read it again", never "delete". Both takes stay on disk and in the DB, so the data chapter
can report the rate. The same model is the thesis's CER metric: say so in the limitations (selection bias).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from collection.app import config, db                       # noqa: E402
from shared.eval.scoring import edit_distance, normalize_khmer   # noqa: E402

BATCH = 8


def cer(ref: str, hyp: str) -> float:
    r, h = normalize_khmer(ref), normalize_khmer(hyp)
    return 100.0 * edit_distance(r, h) / max(len(r), 1)


def pending(con, limit: int):
    return con.execute(
        """SELECT c.id, c.path, s.text FROM clips c JOIN sentences s ON s.sentence_id=c.sentence_id
           WHERE c.qc_status='pending' AND c.auto_status='accepted' ORDER BY c.id LIMIT ?""", (limit,)).fetchall()


def run_once(transcribe) -> int:
    with db.connect() as con:
        rows = pending(con, BATCH)
    if not rows:
        return 0
    paths = [str(config.DATA_DIR / r["path"]) for r in rows]
    try:
        hyps = transcribe(paths)
    except Exception as e:  # one bad file must not stall the queue
        with db.connect() as con:
            for r in rows:
                con.execute("UPDATE clips SET qc_status='error', qc_hyp=?, qc_at=strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE id=?",
                            (f"error: {e}"[:300], r["id"]))
        return len(rows)
    with db.connect() as con:
        for r, h in zip(rows, hyps):
            c = cer(r["text"], h)
            con.execute("""UPDATE clips SET qc_status=?, qc_cer=?, qc_hyp=?, qc_at=strftime('%Y-%m-%dT%H:%M:%SZ','now')
                           WHERE id=?""", ("flagged" if c > config.QC_CER_MAX else "accepted", round(c, 2), h, r["id"]))
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--sleep", type=float, default=10.0)
    a = ap.parse_args()
    from shared.eval.models import transcribe   # loads the model lazily on first call
    while True:
        n = run_once(transcribe)
        if a.once:
            break
        if n == 0:
            time.sleep(a.sleep)


if __name__ == "__main__":
    main()
