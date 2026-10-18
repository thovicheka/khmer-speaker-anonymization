"""Free-disk guard for the E1 attacker sets (LEAD 2026-10-08 06:50), run detached until the experiment freeze.

    nohup caffeinate -i .venvs/eval/bin/python -m shared.eval.e1_disk_guard >> data/e_agent/logs/e1_disk_guard.log 2>&1 &

Every 60 s: if free space on /System/Volumes/Data < 5 GB, delete ONE attacker set data/attacker/anon/<id>/ in the
LEAD's order (SALT, b_en_…sg, A1, then the rest; never B1 = flagship, never `original` = the LibriSpeech source)
and post it to TASKS §6. A set is only deleted when its system already has eer_semi from attacker_train_v2 in
metrics.json, so a set that is being built or trained on is never touched. Regenerate a deleted set with
`python -m shared.eval.e1_anon_sets --systems <id>` (deterministic, seeded by utt_id). Stops on 2026-10-22.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import time

from shared.eval.e1_post import post_tasks
from shared.io import REPO, RESULTS

MIN_FREE_GB = 5.0
ORDER = ["a_zh_salt", "b_en_knnvc_samegender", "a_en_mcadams", "a_en_knnvc", "a_en_private_knnvc",
         "b_km_private_knnvc", "b_km_knnvc_kmpool_samegender", "a_en_sslsas", "b_km_sslsas_kmpool",
         "b_km_sslsas_multilan_kmpool", "b_en_sslsas", "b_km_private_knnvc_enpred"]   # B1 + original: never
FREEZE = dt.date(2026, 10, 22)
ANON = REPO / "data" / "attacker" / "anon"


def free_gb() -> float:
    return shutil.disk_usage("/System/Volumes/Data").free / 2**30


def scored(sid: str) -> bool:
    try:
        m = json.loads((RESULTS / sid / "metrics.json").read_text())
        att = m["details"]["test"]["asv"]["semi"]["attacker"]
        return m.get("eer_semi") is not None and att.get("train_set") == "attacker_train_v2"
    except Exception:
        return False


def main():
    print(f"[{dt.datetime.now():%F %T}] disk guard on, limit {MIN_FREE_GB} GB, free {free_gb():.1f} GB", flush=True)
    while dt.date.today() <= FREEZE:
        f = free_gb()
        if f < MIN_FREE_GB:
            victim = next((s for s in ORDER if (ANON / s).exists() and scored(s)), None)
            if victim is None:
                msg = (f"- {dt.datetime.now():%Y-%m-%d %H:%M} AGENT-E → LEAD (disk guard, auto-post): **only {f:.1f} GB "
                       "free and no deletable attacker set** (every remaining one is unscored, B1 or original).")
                print(msg, flush=True)
                post_tasks(msg)
                time.sleep(3600)
                continue
            size = sum(p.stat().st_size for p in (ANON / victim).rglob("*") if p.is_file()) / 2**20
            shutil.rmtree(ANON / victim)
            msg = (f"- {dt.datetime.now():%Y-%m-%d %H:%M} AGENT-E → LEAD (disk guard, auto-post): free space was "
                   f"{f:.1f} GB (< {MIN_FREE_GB:g}) → deleted the attacker set `data/attacker/anon/{victim}/` "
                   f"({size:.0f} MB; its eer_semi is already scored; regenerate: `python -m shared.eval.e1_anon_sets "
                   f"--systems {victim}`). Free now {free_gb():.1f} GB.")
            print(msg, flush=True)
            post_tasks(msg)
            continue
        time.sleep(60)
    print(f"[{dt.datetime.now():%F %T}] freeze date passed, guard off", flush=True)


if __name__ == "__main__":
    main()
