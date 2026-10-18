"""Post one system's fresh eer_semi (E1 slot ⑤) to TASKS.md §6 and shared/eval/reports/e1_live.md.

    .venvs/eval/bin/python -m shared.eval.e1_post <system> [--failed "reason"] [--dry-run]

Called by shared/eval/e1_slot5.sh right after each system is scored (LEAD 2026-10-08 02:10: post every eer_semi as
soon as it exists, for the flagship rule "on eval_v2, lowest CER among systems with eer_semi ≥ 30 %, else the
highest eer_semi"). Reads results/<id>/metrics.json (eval_v2) + metrics_eval_v1.json; never computes anything.
TASKS.md is re-read immediately before the write and replaced atomically (os.replace); the line goes at the end of
§6 (before "## 7."). Other agents' Edit tools refuse a file that changed since they read it, so they re-read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile

from shared.eval import evalsets
from shared.io import REPO, RESULTS

FLAGSHIP_MIN_SEMI = 30.0
LIVE = REPO / "shared" / "eval" / "reports" / "e1_live.md"


def line(system: str, failed: str | None) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    if failed:
        return f"- {now} AGENT-E → LEAD (E1 slot ⑤, auto-post): **`{system}` eer_semi FAILED**: {failed}. Log: `data/e_agent/logs/e1_slot5.log`."
    m2 = json.loads(evalsets.metrics_path(RESULTS / system, "eval_v2").read_text())
    p1 = evalsets.metrics_path(RESULTS / system, "eval_v1")
    m1 = json.loads(p1.read_text()) if p1.exists() else {}
    att = m2.get("details", {}).get("test", {}).get("asv", {}).get("semi", {}).get("attacker", {})
    ci = m2.get("eer_ci95", {}).get("eer_semi") or [None, None]
    semi = m2.get("eer_semi")
    flag = ("≥ 30 → flagship-eligible" if semi is not None and semi >= FLAGSHIP_MIN_SEMI else "< 30")
    prov = "; **provisional** (v1-label outputs)" if m2.get("provisional") else ""
    return (f"- {now} AGENT-E → LEAD (E1 slot ⑤, auto-post): **`{system}` eer_semi = {semi} [{ci[0]}, {ci[1]}]** "
            f"on eval_v2 ({flag}; eval_v1: {m1.get('eer_semi')}); lazy {m2.get('eer_lazy')}, ignorant "
            f"{m2.get('eer_ignorant')}, CER {m2.get('cer')}{prov}. Attacker: {att.get('train_set')}, "
            f"{att.get('n_train_speakers')} spk, {att.get('train_seconds')} s on {att.get('train_device')}.")


def post_tasks(text: str):
    p = REPO / "TASKS.md"
    s = p.read_text()                                         # re-read right before the write
    anchor = "\n---\n\n## 7."
    if s.count(anchor) != 1:
        raise SystemExit("TASKS.md: §6/§7 boundary not found exactly once; not posting")
    s = s.replace(anchor, "\n" + text + anchor, 1)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".TASKS.", suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(s)
    os.chmod(tmp, os.stat(p).st_mode & 0o777)                 # mkstemp makes 0600; keep TASKS.md's mode
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system")
    ap.add_argument("--failed")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    text = line(args.system, args.failed)
    print(text)
    if args.dry_run:
        return
    if not LIVE.exists():
        LIVE.write_text("# E1 slot ⑤: eer_semi as each system is scored (auto-posted; also in TASKS §6)\n\n")
    with open(LIVE, "a") as f:
        f.write(text[2:] + "\n\n")
    post_tasks(text)


if __name__ == "__main__":
    main()
