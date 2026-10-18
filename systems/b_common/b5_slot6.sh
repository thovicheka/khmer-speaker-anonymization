#!/bin/zsh
# B5 lock slot ⑥ (LEAD 2026-10-07 22:30): waits until AGENT-E's slot ⑤ (E1 attacker sets + fine-tunes) has held AND
# released .gpu.lock, takes the lock (noclobber, TASKS §0 rule 5), runs the pre-registered B5 sweep on eval_v2 dev,
# the selection, the one test run + harness + paired compare vs A1, and the eval_v1 sensitivity selection.
# Always releases the lock. Resumable: sweep points with dev metrics are skipped; `final` refuses a second test run.
# Start: nohup caffeinate -i systems/b_common/b5_slot6.sh >> data/b_agent/logs/b5_slot6.log 2>&1 &
# Slot ⑤ counts as done when its lock ("AGENT-E: E1 slot 5 …") was seen and released, OR when E's log gets a NEW
# "[reports done" line after this waiter started (robust to a restart that hides the lock), OR when the manual go-file
# data/b_agent/slot6.go exists (LEAD/AGENT-E/AGENT-B: if slot ⑤ is not re-run). The lock must be free AND the disk
# must have >= MIN_FREE_GB (default 20) GB free (LEAD 2026-10-08 05:50, after the disk filled at 05:26).
# It also yields while any AGENT-E slot-5 script (shared/eval/e1_slot5*.sh, e.g. the 5c follow-up that regenerates
# B1-sg clips) is alive, since those continue slot ⑤ (unless the go-file exists).
cd "$(dirname "$0")/../.."
MIN_FREE_GB=${MIN_FREE_GB:-20}
free_gb() { df -k . | awk 'NR==2 {print int($4 / 1048576)}'; }
E_LOG=data/e_agent/logs/e1_slot5.log
n0=$( [[ -f $E_LOG ]] && wc -l < $E_LOG || echo 0 )
seen=0
echo "[$(date '+%F %T')] waiting for slot ⑤ (AGENT-E: E1 slot 5) to take and release the lock (E log at line $n0) or data/b_agent/slot6.go, and for >= ${MIN_FREE_GB} GB free (now $(free_gb) GB)"
while true; do
  t=$(cat .gpu.lock 2>/dev/null)
  [[ "$t" == "AGENT-E: E1 slot 5"* ]] && seen=1
  [[ -f $E_LOG ]] && tail -n +$((n0 + 1)) $E_LOG | grep -q '^\[reports done' && seen=1
  [[ -f data/b_agent/slot6.go ]] && seen=1
  e_alive=0; pgrep -f "shared/eval/e1_slot5" >/dev/null && e_alive=1
  if [[ $seen == 1 && -z "$t" ]] && { [[ $e_alive == 0 ]] || [[ -f data/b_agent/slot6.go ]]; } && (( $(free_gb) >= MIN_FREE_GB )); then
    if ( set -o noclobber; echo "AGENT-B: B5 sweep + final (slot 6, systems/b_common/b5_slot6.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  fi
  sleep 5
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')]"
S=systems/b_km_mcadams_tuned/sweep.py
python3 $S run || echo "!!! sweep run had failures $(date '+%T') (select refuses missing points)"
if python3 $S select; then
  echo "=== final $(date '+%T')"
  python3 $S final || echo "!!! final failed $(date '+%T')"
  python3 $S select --eval-set eval_v1 || echo "!!! v1 sensitivity selection failed"
else
  echo "!!! select failed: no test run $(date '+%T')"
fi
echo "[done $(date '+%F %T')]"
