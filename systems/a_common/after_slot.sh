#!/bin/zsh
# Start AGENT-A's run_queue.sh only when the previous lock slot (TASKS.md §6 lock order) is really over:
#   every file in $DONE_FILES exists, every "pattern:file" in $DONE_GREPS matches, $DONE_CMD (if set) exits 0,
#   .gpu.lock has been absent for $FREE_CHECKS checks in a row (so a multi-step owner can re-take it between steps),
#   and the data volume has ≥ $MIN_FREE_GB GB free (disk incident 2026-10-08; run_queue.sh stops below 2 GB).
# Fallback 1: if the files exist, DONE_CMD passes and the lock stays free for 10 min, start even if a grep fails.
# Fallback 2 (opt-in): REQUIRE_FILES present + lock free for FALLBACK_MIN minutes → start even if DONE_* fail.
# Usage (detached):
#   DONE_FILES="results/b_km_mcadams_tuned/metrics.json" DONE_CMD="python3 systems/a_common/semi_done.py b_en_sslsas" \
#     nohup caffeinate -i systems/a_common/after_slot.sh a11_sanity >> data/a_agent/slot_a11_sanity.log 2>&1 &
# Never edit this file while a waiter runs it (zsh reads scripts lazily): kill the waiters, edit, re-queue.
cd "$(dirname "$0")/../.."
free=0; idle=0
FREE_CHECKS=${FREE_CHECKS:-2}; POLL=${POLL:-30}; MIN_FREE_GB=${MIN_FREE_GB:-5}
while true; do
  ok=1
  for f in ${=DONE_FILES}; do [[ -f $f ]] || ok=0; done
  if [[ -n $DONE_CMD ]] && (( ok )); then eval "$DONE_CMD" > /dev/null 2>&1 || ok=0; fi
  grep_ok=1
  for g in ${=DONE_GREPS}; do grep -q "${g%%:*}" "${g#*:}" 2>/dev/null || grep_ok=0; done
  disk_ok=1; (( $(df -g . | tail -1 | awk '{print $4}') >= MIN_FREE_GB )) || disk_ok=0
  if [[ ! -f .gpu.lock && $ok == 1 ]]; then free=$((free+1)); else free=0; fi
  req=1
  for f in ${=REQUIRE_FILES}; do [[ -f $f ]] || req=0; done
  if [[ ! -f .gpu.lock ]]; then idle=$((idle+1)); else idle=0; fi
  if (( disk_ok )); then
    if (( ok && grep_ok && free >= FREE_CHECKS )) || (( ok && free * POLL >= 600 )); then break; fi
    if [[ -n $REQUIRE_FILES ]] && (( req && ${FALLBACK_MIN:-0} > 0 && idle * POLL >= ${FALLBACK_MIN:-0} * 60 )); then
      echo "=== fallback: lock free ${FALLBACK_MIN} min, required files present, previous slot's files missing"; break
    fi
  fi
  sleep $POLL
done
echo "=== slot free $(date '+%F %T') (files+cmd ok=$ok greps ok=$grep_ok free checks=$free disk ok=$disk_ok)"
exec systems/a_common/run_queue.sh "$@"
