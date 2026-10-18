"""E1 step 1: anonymize the attacker set with each system, exactly as its eval run did → data/attacker/anon/<id>/.

    .venvs/eval/bin/python -m shared.eval.e1_anon_sets --systems b_km_knnvc_kmpool a_en_knnvc --print   # commands only
    .venvs/eval/bin/python -m shared.eval.e1_anon_sets --systems b_km_knnvc_kmpool a_en_knnvc             # run (hold the lock!)

For each system the command is `<venv>/bin/python -m shared.batch --system <id> --entrypoint <system.json entrypoint>
--params <system.json params.run_params> --sets attacker_train_v2`, i.e. the same entrypoint and parameters the
website lab uses (TASKS §6, AGENT-W 2026-10-03). The venv is .venvs/<id> or .venvs/<entrypoint folder>.
shared.batch passes the manifest row as `utt`/`item`, so per-utterance choices (target, McAdams α) are seeded by
utt_id exactly as in the eval run. Files that already exist are skipped (resumable).

Speaker-level pseudo-voice tables (owners' answers, TASKS §6 2026-10-07 22:40 / 22:45): A3 needs its attacker table
passed as run_params (ATTACKER_PARAMS); B4's default tables already cover the attacker speakers. Any output whose
log says `pseudo_live: true` (a speaker missing from the table) fails the system. NOT_APPLICABLE systems are refused.
This script does not take .gpu.lock itself; run it inside a lock slot (shared/eval/e1_slot*.sh).
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

from shared.io import REPO, RESULTS

SET = "attacker_train_v2"
# attacker-set-only overrides of run_params (owner-confirmed); merged over system.json's run_params
ATTACKER_PARAMS = {
    "a_en_sslsas": {"pseudo_path": "data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json"},   # AGENT-A 22:40
}
NOT_APPLICABLE = {
    "b_km_asr_tts": "MMS-TTS-khm maps English text to 0 token ids: every attacker-set output is 0.3 s of silence "
                    "(AGENT-B 22:45), so a semi-informed attacker cannot be trained; eer_semi = n/a (research/08 §5.4)",
}
NEEDS_OWNER: dict[str, str] = {}
# outputs have the input's length (kNN-VC: frames × 320; McAdams: same samples). A clip more than LEN_TOL s off its
# source = truncated write (2 B1-sg clips when the disk filled, 2026-10-08 05:19, found by AGENT-B) → system fails.
LENGTH_PRESERVING = {"a_en_mcadams", "a_en_knnvc", "b_km_knnvc_kmpool", "b_km_knnvc_kmpool_samegender",
                     "b_en_knnvc_samegender"}
LEN_TOL = 0.05
GROSS = 0.3      # other systems: warn (not fail) below 30 % of the source length


def command(system: str) -> list[str]:
    card = json.loads((RESULTS / system / "system.json").read_text())
    ep = card["entrypoint"]
    folder = ep.split("/")[1]
    venv = next((REPO / ".venvs" / v for v in (system, folder) if (REPO / ".venvs" / v / "bin/python").exists()), None)
    if venv is None:
        raise SystemExit(f"{system}: no venv at .venvs/{system} or .venvs/{folder}")
    params = {**((card.get("params") or {}).get("run_params") or {}), **ATTACKER_PARAMS.get(system, {})}
    return [str(venv / "bin/python"), "-m", "shared.batch", "--system", system, "--entrypoint", ep,
            "--params", json.dumps(params), "--sets", SET]


def check_log(system: str) -> str | None:
    """Problems in the attacker-set run log: failures, or a pseudo-voice computed live (speaker not in the table)."""
    log = json.loads((REPO / "data" / "attacker" / "anon" / system / "run_log.json").read_text())
    st = log.get("sets", {}).get(SET, {})
    live = [u for u, r in st.get("per_utt", {}).items() if isinstance(r, dict) and r.get("pseudo_live")]
    if st.get("failed"):
        return f"{st['failed']} failed utterances"
    if live:
        return f"{len(live)} utterances got a live pseudo-voice (e.g. {live[:3]})"
    return check_lengths(system)


def check_lengths(system: str) -> str | None:
    import pandas as pd
    import soundfile as sf
    d = REPO / "data" / "attacker" / "anon" / system
    short, unreadable = [], []
    for p in pd.read_csv(REPO / "shared" / "sets" / f"{SET}.csv").path:
        out, src = d / Path(p).name, REPO / p
        try:
            od, sd = sf.info(str(out)).duration, sf.info(str(src)).duration
        except Exception:
            unreadable.append(out.name)
            continue
        if (system in LENGTH_PRESERVING and abs(od - sd) > LEN_TOL) or od < GROSS * sd:
            short.append(f"{out.name} {od:.2f}/{sd:.2f} s")
    if unreadable:
        return f"{len(unreadable)} missing/unreadable outputs (e.g. {unreadable[:3]})"
    if short and system in LENGTH_PRESERVING:
        return f"{len(short)} truncated outputs (e.g. {short[:3]}): delete them and re-run"
    if short:
        print(f"[{system}] WARNING: {len(short)} outputs < {GROSS:.0%} of their source (e.g. {short[:3]})", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--print", action="store_true", help="only print the commands")
    ap.add_argument("--force-owner-ok", nargs="*", default=[], help="systems whose owner confirmed (TASKS §6)")
    args = ap.parse_args()
    for s in args.systems:
        if s in NOT_APPLICABLE:
            print(f"SKIP {s}: not applicable: {NOT_APPLICABLE[s]}", flush=True)
            sys.exit(3)
        if s in NEEDS_OWNER and s not in args.force_owner_ok:
            print(f"SKIP {s}: {NEEDS_OWNER[s]}", flush=True)
            sys.exit(3)
        cmd = command(s)
        print(shlex.join(cmd).replace(str(REPO) + "/", ""), flush=True)
        if args.print:
            continue
        t0 = time.time()
        r = subprocess.run(cmd, cwd=REPO)
        print(f"[{s}] exit {r.returncode} after {time.time() - t0:.0f} s", flush=True)
        if r.returncode:
            sys.exit(r.returncode)
        problem = check_log(s)
        if problem:
            print(f"[{s}] attacker set NOT usable: {problem}", flush=True)
            sys.exit(4)


if __name__ == "__main__":
    main()
