#!/bin/zsh
# E1 slot ⑤, last part (LEAD 2026-10-08 10:05): B4 ×3 + `_enpred`, which slot 5b could not run (disk < 2 GB at 06:55).
# Fires when AGENT-B's B5 lock (slot ⑥, text "AGENT-B: B5 …") has been seen and released, before AGENT-A's slot ⑦.
# Same steps as e1_slot5b.sh: free-disk check (≥ 2 GB) before each system, auto-post of every result to TASKS §6.
# When done it writes data/e_agent/e1_slot5_done (AGENT-A's slot ⑦ can wait for that file).
# Start: nohup caffeinate -i shared/eval/e1_slot5d.sh >> data/e_agent/logs/e1_slot5d.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
TS=attacker_train_v2
MIN_FREE_GB=2
SYSTEMS=(b_km_sslsas_kmpool b_km_sslsas_multilan_kmpool b_en_sslsas b_km_private_knnvc_enpred)
POST() { $PY -m shared.eval.e1_post "$@" > /dev/null 2>&1 || echo "[post FAILED: $*]"; }
free_gb() { df -k /System/Volumes/Data | awk 'NR==2 {printf "%.1f", $4 / 1048576}'; }
rm -f data/e_agent/e1_slot5_done
seen=0
echo "[$(date '+%F %T')] slot 5d: waiting for AGENT-B's B5 lock to be released"
while true; do
  t=$(cat .gpu.lock 2>/dev/null)
  [[ "$t" == "AGENT-B: B5"* ]] && seen=1
  if [[ $seen == 1 && -z "$t" ]]; then
    if ( set -o noclobber; echo "AGENT-E: E1 slot 5 last part (B4 x3 + _enpred, shared/eval/e1_slot5d.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  fi
  sleep 1
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')], free $(free_gb) GB"
for s in $SYSTEMS; do
  f=$(free_gb)
  if (( f < MIN_FREE_GB )); then
    echo "[STOP: only $f GB free before $s]"
    i=${SYSTEMS[(i)$s]}; rest="${SYSTEMS[$i,-1]}"
    $PY -c "from shared.eval.e1_post import post_tasks; import datetime as d; post_tasks(f'- {d.datetime.now():%Y-%m-%d %H:%M} AGENT-E → LEAD (E1 slot ⑤ last part, auto-post): **stopped: only $f GB free** before \`$s\` (limit $MIN_FREE_GB GB); lock released. Remaining: $rest.')" \
      || echo "[post FAILED: stop]"
    break
  fi
  echo "[$s: attacker set $(date '+%F %T'), free $f GB]"
  if ! $PY -m shared.eval.e1_anon_sets --systems $s; then
    echo "[$s: anonymization FAILED]"; POST $s --failed "attacker-set anonymization failed or unusable"; continue
  fi
  echo "[$s: fine-tune + score $(date '+%F %T')]"
  if $PY -m shared.eval.attacker --system $s --train-set $TS; then
    echo "[$s done $(date '+%F %T')]"; POST $s
  else
    echo "[$s: attacker FAILED $(date '+%F %T')]"; POST $s --failed "fine-tune/scoring failed"
  fi
done
$PY -m shared.eval.audit > /dev/null
$PY -m shared.eval.audit --eval-set eval_v1 > /dev/null
$PY -m shared.eval.leaderboard > /dev/null
$PY -m shared.eval.leaderboard --eval-set eval_v1 > /dev/null
$PY -m shared.eval.sensitivity_gender > /dev/null
echo "[reports done $(date '+%F %T')]"
date '+%F %T' > data/e_agent/e1_slot5_done
