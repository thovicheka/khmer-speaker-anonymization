#!/bin/zsh
# E1 slot 5e (LEAD 2026-10-08 19:40): semi-informed attacker for A7 a_en_openvoice and A10 a_en_vpc_b5, AFTER the slot-⑪
# re-runs of AGENT-A and AGENT-B. Starts when none of their slot waiters / re-run jobs is alive and .gpu.lock has been
# free for 2 consecutive checks (10 s). A10 is skipped if data/e_agent/e1_skip_a_en_vpc_b5 exists (open question in
# TASKS §6: 221 of A10's 241 target voices are attacker_train_v2 speakers). Same steps as e1_slot5d.sh.
# Start: nohup caffeinate -i shared/eval/e1_slot5e.sh >> data/e_agent/logs/e1_slot5e.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
TS=attacker_train_v2
MIN_FREE_GB=2
POST() { $PY -m shared.eval.e1_post "$@" > /dev/null 2>&1 || echo "[post FAILED: $*]"; }
free_gb() { df -k /System/Volumes/Data | awk 'NR==2 {printf "%.1f", $4 / 1048576}'; }
OTHERS='systems/(a_common/(run_queue|after_slot|queue_slots)|b_common/(slot11_waiter|v2_reruns|with_lock|after_lock_of|b6_))'
echo "[$(date '+%F %T')] slot 5e: waiting until no A/B slot job is alive and the lock is free"
free=0
while true; do
  if ! pgrep -f -E "$OTHERS" > /dev/null && [[ ! -f .gpu.lock ]]; then free=$((free + 1)); else free=0; fi
  if (( free >= 2 )); then
    if ( set -o noclobber; echo "AGENT-E: E1 slot 5e (A7 + A10 attacker, shared/eval/e1_slot5e.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  fi
  sleep 5
done
trap 'rm -f .gpu.lock' EXIT INT TERM
SYSTEMS=(a_en_openvoice a_en_vpc_b5)
[[ -f data/e_agent/e1_skip_a_en_vpc_b5 ]] && SYSTEMS=(a_en_openvoice) && echo "[A10 skipped: data/e_agent/e1_skip_a_en_vpc_b5 exists]"
echo "[lock acquired $(date '+%F %T')], free $(free_gb) GB, systems: $SYSTEMS"
for s in $SYSTEMS; do
  f=$(free_gb)
  if (( f < MIN_FREE_GB )); then
    echo "[STOP: only $f GB free before $s]"; POST $s --failed "stopped: only $f GB free"; break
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
$PY -m shared.eval.audit > /dev/null; $PY -m shared.eval.audit --eval-set eval_v1 > /dev/null
$PY -m shared.eval.leaderboard > /dev/null; $PY -m shared.eval.leaderboard --eval-set eval_v1 > /dev/null
echo "[reports done $(date '+%F %T')]"
date '+%F %T' > data/e_agent/e1_slot5e_done
