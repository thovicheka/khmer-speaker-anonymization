#!/bin/zsh
# LEAD slot ⑪ (2026-10-07 22:30), Track A part: re-run the gender-dependent Track A baselines A4 a_en_private_knnvc
# and A3 a_en_sslsas with the eval_v2 labels (SLR42 → female) as NEW systems `<id>_v2` (AGENT-E's layout,
# TASKS §6 23:00 item 3; results/<id>/ is never touched). They pair with AGENT-B's B3/_enpred _v2 and B4 _v2 re-runs.
#   1. shared.eval.fork_v2 <id>  → copies of every output whose speaker's gender did not change (+ cache entries).
#      Valid: A4 seeds its target from utt_id + gender; A3's v2 pseudo-voice table differs from the evaluated one only
#      for the 16 SLR42 speakers (checked 2026-10-07: 48 identical, 16 changed male → female pool).
#   2. <id>'s own run.py on demo_v2 + eval_v2 (dev + test, as the v1 runs) → converts only the relabelled clips.
#      A3 uses data/a_agent/sslsas_pool/pseudo_libritts500_eval_v2.json (build_pool.py --set demo_v2 --set eval_v2).
#   3. system.json: id/name/notes for <id>_v2, RTF of the full v1 run; run_log.json merged with the v1 entries
#      of the copied clips.
#   4. shared.eval.run --system <id>_v2 (eval_v2; only the new files are scored).
# Run UNDER THE LOCK (queue_slots.sh queues it after AGENT-B's slot ⑪ part). Resumable.
cd "$(dirname "$0")/../.."
setopt pipefail
EV=.venvs/eval/bin/python
PSEUDO_V2=data/a_agent/sslsas_pool/pseudo_libritts500_eval_v2.json
typeset -A EXTRA=(a_en_private_knnvc "" a_en_sslsas "--pseudo-path $PSEUDO_V2")
[[ -f $PSEUDO_V2 ]] || .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py \
  --set shared/sets/demo_v2.csv --set shared/sets/eval_v2/utts.csv --out $PSEUDO_V2 2>&1 | tail -1
for id in ${=SYSTEMS:-a_en_private_knnvc a_en_sslsas}; do
  v2=${id}_v2
  echo "=== $v2 $(date '+%T')"
  if [[ -z "$(ls -A results/$v2 2>/dev/null)" ]]; then
    $EV -m shared.eval.fork_v2 $id || { echo "!!! $id fork failed"; continue; }
  else
    echo "  results/$v2 exists: fork skipped (resume)"
  fi
  HF_HUB_OFFLINE=1 .venvs/$id/bin/python systems/$id/run.py --set shared/sets/demo_v2.csv --set shared/sets/eval_v2/utts.csv \
      --out results/$v2 ${=EXTRA[$id]} 2>&1 | grep --line-buffered -E "^\[|Done|Error|Traceback|utterances" \
      || { echo "!!! $v2 run failed"; continue; }
  $EV - $id <<'EOF' || { echo "!!! $v2 card failed"; continue; }
import json, sys
from pathlib import Path
base = sys.argv[1]; src, dst = Path("results") / base, Path("results") / f"{base}_v2"
v1 = json.loads((src / "system.json").read_text()); c = json.loads((dst / "system.json").read_text())
n_new = c.get("n_outputs")
c["id"] = dst.name
c["name"] = v1["name"] + " [eval_v2 labels]"
c["rtf"], c["device_tested"] = v1.get("rtf"), v1.get("device_tested")   # full v1 run (this run covers ~214 clips)
c["derived_from"] = base
c["notes"] = (v1.get("notes", "") + " Re-run of " + base + " with the eval_v2 gender labels (SLR42 speakers = female; "
              "LEAD slot 11, 2026-10-07): only the relabelled speakers' clips were converted again; all other outputs "
              "are byte-identical copies from the v1 run (shared.eval.fork_v2).").strip()
if base == "a_en_sslsas":   # documentation only: run_params stay {} like the v1 card (E1 passes its own attacker table)
    c.setdefault("params", {})["pseudo_table"] = "data/a_agent/sslsas_pool/pseudo_libritts500_eval_v2.json (run.py --pseudo-path)"
(dst / "system.json").write_text(json.dumps(c, ensure_ascii=False, indent=2) + "\n")
log = {r["utt_id"]: r for r in json.loads((dst / "run_log.json").read_text())}
have = {p.stem for d in ("audio", "eval_audio") for p in (dst / d).glob("*.wav")}
for r in json.loads((src / "run_log.json").read_text()):
    if r["utt_id"] in have and r["utt_id"] not in log:
        log[r["utt_id"]] = r
(dst / "run_log.json").write_text(json.dumps(sorted(log.values(), key=lambda r: r["utt_id"]), ensure_ascii=False, indent=2) + "\n")
print(f"  card + run_log written ({len(log)} log rows, outputs {n_new})")
EOF
  echo "=== $v2 eval (eval_v2) $(date '+%T')"
  $EV -m shared.eval.run --system $v2 2>&1 | grep -vE "Warning|warn\(" | tail -8 || echo "!!! $v2 eval failed"
done
echo "[done $(date '+%F %T')]"
