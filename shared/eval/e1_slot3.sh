#!/bin/zsh
# E1 lock slot ③ (LEAD order 2026-10-07: ① B3 → ② B4 → ③ E1 tiny check + original).
# Waits until AGENT-B's B4 slot has held AND released .gpu.lock, takes the lock (noclobber, TASKS §0 rule 5),
# runs the smoke check, then the full `original` attacker, then the reports; always releases the lock.
# Start: nohup caffeinate -i shared/eval/e1_slot3.sh >> data/e_agent/logs/e1_slot3.log 2>&1 &
# Slot ② counts as done when its lock ("AGENT-B: B4 …") was seen and released, OR when all three B4 metrics.json
# exist (robust to a restart that hides the B4 lock from this waiter). Either way the lock must be free.
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
seen=0
echo "[$(date '+%F %T')] waiting for slot ② (AGENT-B: B4) to take and release the lock"
while true; do
  t=$(cat .gpu.lock 2>/dev/null)
  [[ "$t" == "AGENT-B: B4"* ]] && seen=1
  [[ -f results/b_km_sslsas_kmpool/metrics.json && -f results/b_km_sslsas_multilan_kmpool/metrics.json \
     && -f results/b_en_sslsas/metrics.json ]] && seen=1
  if [[ $seen == 1 && -z "$t" ]]; then
    if ( set -o noclobber; echo "AGENT-E: E1 slot 3 (attacker smoke + original, shared/eval/e1_slot3.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  fi
  sleep 5
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')]"
set -e
# attacker_train_v2 (v1 minus SALT's 20 pool speakers, D2) is used if AGENT-D has frozen it in shared/sets/ on a
# LEAD go before this slot starts; otherwise v1 (TASKS §6 AGENT-E 01:35)
TS=attacker_train_v1; [[ -f shared/sets/attacker_train_v2.csv ]] && TS=attacker_train_v2
echo "[train set: $TS]"
$PY -m shared.eval.attacker --system original --smoke --train-set $TS
echo "[smoke ok $(date '+%F %T')]"
$PY -m shared.eval.attacker --system original --train-set $TS
echo "[original done $(date '+%F %T')]"
$PY -m shared.eval.audit > /dev/null
$PY -m shared.eval.leaderboard > /dev/null
echo "[reports done $(date '+%F %T')]"
