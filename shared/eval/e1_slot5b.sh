#!/bin/zsh
# E1 slot ⑤ resume (LEAD 2026-10-08 05:45, after the disk filled at ~05:26 and stopped e1_slot5.sh at system 6/13).
# Same steps as e1_slot5.sh for the systems that were not scored; checks free disk before each system and stops
# (with a TASKS §6 post) below MIN_FREE_GB. Resumable: existing attacker-set files are skipped.
# Start: nohup caffeinate -i shared/eval/e1_slot5b.sh >> data/e_agent/logs/e1_slot5.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
TS=attacker_train_v2
MIN_FREE_GB=2
SYSTEMS=(b_km_knnvc_kmpool_samegender b_en_knnvc_samegender a_zh_salt
         a_en_sslsas b_km_sslsas_kmpool b_km_sslsas_multilan_kmpool b_en_sslsas b_km_private_knnvc_enpred)
POST() { $PY -m shared.eval.e1_post "$@" > /dev/null 2>&1 || echo "[post FAILED: $*]"; }
free_gb() { df -k /System/Volumes/Data | awk 'NR==2 {printf "%.1f", $4 / 1048576}'; }

echo "[$(date '+%F %T')] slot 5b: waiting for a free lock"
until ( set -o noclobber; echo "AGENT-E: E1 slot 5 resume (attacker sets + fine-tunes, shared/eval/e1_slot5b.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; do
  sleep 5
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')], free $(free_gb) GB"
for s in $SYSTEMS; do
  f=$(free_gb)
  if (( f < MIN_FREE_GB )); then
    echo "[STOP: only $f GB free before $s]"
    i=${SYSTEMS[(i)$s]}; rest="${SYSTEMS[$i,-1]}"
    $PY -c "from shared.eval.e1_post import post_tasks; import datetime as d; post_tasks(f'- {d.datetime.now():%Y-%m-%d %H:%M} AGENT-E → LEAD (E1 slot ⑤ resume, auto-post): **stopped: only $f GB free** before \`$s\` (limit $MIN_FREE_GB GB); lock released. Remaining: $rest.')" \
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
