#!/bin/zsh
# AGENT-B lock slot ⑪ (LEAD 2026-10-07 22:30: ⑩ A8 CosyVoice → ⑪ v2 re-runs, AGENT-B first, then AGENT-A).
# Fires when AGENT-A's slot ⑩ is over, i.e. results/a_zh_cosyvoice/metrics.json exists, OR when the manual go-file
# data/b_agent/slot11.go exists (create it if A8 is cut or fails: `touch data/b_agent/slot11.go`), and .gpu.lock
# has then been absent for 2 checks in a row (AGENT-A's after_slot.sh convention). Takes the lock with noclobber,
# runs systems/b_common/v2_reruns.sh (7 systems, ends with b_en_sslsas_v2, which AGENT-A's own ⑪ waiter keys on),
# always releases the lock.
# Start: nohup caffeinate -i systems/b_common/slot11_waiter.sh >> data/b_agent/logs/v2_reruns.log 2>&1 &
# Also requires >= MIN_FREE_GB (default 20) GB free on the disk (LEAD 2026-10-08 05:50), and yields while any
# AGENT-E E1 shell script (shared/eval/e1_*.sh) is alive (LEAD 10:05: B5 → E1 B4/_enpred → A ⑦–⑩ → ⑪). Not matched:
# E's disk guard (python -m shared.eval.e1_disk_guard) and AGENT-A's own ⑪ waiter, which waits for THIS slot.
cd "$(dirname "$0")/../.."
MIN_FREE_GB=${MIN_FREE_GB:-20}
free_gb() { df -k . | awk 'NR==2 {print int($4 / 1048576)}'; }
free=0
echo "[$(date '+%F %T')] waiting for results/a_zh_cosyvoice/metrics.json (slot ⑩) or data/b_agent/slot11.go, then a free lock"
while true; do
  ok=0
  [[ -f results/a_zh_cosyvoice/metrics.json || -f data/b_agent/slot11.go ]] && ok=1
  e_alive=0; pgrep -f "shared/eval/e1_" >/dev/null && e_alive=1
  if [[ $ok == 1 && $e_alive == 0 && ! -f .gpu.lock ]] && (( $(free_gb) >= MIN_FREE_GB )); then free=$((free + 1)); else free=0; fi
  if (( free >= 2 )); then
    if ( set -o noclobber; echo "AGENT-B: v2 re-runs (slot 11, systems/b_common/v2_reruns.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
    free=0
  fi
  sleep 30
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')]"
systems/b_common/v2_reruns.sh
echo "[slot 11 done $(date '+%F %T')]"
