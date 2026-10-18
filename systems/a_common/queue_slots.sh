#!/bin/zsh
# AGENT-A lock slots ⑦–⑩ + ⑪ (LEAD order 2026-10-07 22:30): ⑦ A11 (+A3) → ⑧ A7 → ⑨ A10 → ⑩ A8 → ⑪ A4/A3 on eval_v2
# (after AGENT-B's ⑪ part: results/b_en_sslsas_v2/metrics.json, the last system of systems/b_common/v2_reruns.sh), one detached
# after_slot.sh waiter per slot. A waiter fires when the previous slot's result file exists AND .gpu.lock has been
# free for 2 checks (30 s apart); each slot takes and releases the lock itself (run_queue.sh, no KEEP_LOCK).
# Slots whose own result already exists are skipped, and a slot whose waiter is still alive is not queued twice,
# so this is safe to re-run after a Mac restart (finished clips are skipped by the runners too):
#   systems/a_common/queue_slots.sh          # logs: data/a_agent/slot_<id>.log
# Previous slot of ⑦ is ⑥ = B5 (AGENT-B, results/b_km_mcadams_tuned/metrics.json); ④ (Seed-VC v2anon) is required too.
# ⑦ also needs AGENT-E's E1 slot 5d marker; every waiter needs ≥ 5 GB free, and run_queue.sh stops a slot below 2 GB.
cd "$(dirname "$0")/../.."
typeset -a ORDER=(a11_sanity a_en_openvoice a_en_vpc_b5 a_zh_cosyvoice a_v2_reruns)
typeset -A DONE=(a11_sanity results/a_sanity_libri/a_en_sslsas/sanity_metrics.json
                 a_en_openvoice results/a_en_openvoice/metrics.json
                 a_en_vpc_b5 results/a_en_vpc_b5/metrics.json
                 a_zh_cosyvoice results/a_zh_cosyvoice/metrics.json
                 a_v2_reruns results/a_en_sslsas_v2/metrics.json)
# LEAD 2026-10-08 10:15: ⑦ waits for ⑥ B5 AND for AGENT-E's E1 slot 5d, whose end marker data/e_agent/e1_slot5_done
# is written at the very end (also when a system failed) and then the lock is released (shared/eval/e1_slot5d.sh).
prev="results/a_zh_seedvc_v2anon/metrics.json results/b_km_mcadams_tuned/metrics.json data/e_agent/e1_slot5_done"
for id in $ORDER; do
  [[ $id == a_v2_reruns ]] && prev="$prev results/b_en_sslsas_v2/metrics.json"
  if [[ -f ${DONE[$id]} ]]; then
    echo "skip $id (done: ${DONE[$id]})"
  elif pgrep -f "after_slot.sh $id\$" > /dev/null || pgrep -f "run_queue.sh $id\$" > /dev/null; then
    echo "skip $id (waiter or run already alive)"
  else
    echo "=== waiter queued $(date '+%F %T'), fires after: $prev" >> data/a_agent/slot_$id.log
    fb=()
    env $fb DONE_FILES="$prev" nohup caffeinate -i systems/a_common/after_slot.sh $id >> data/a_agent/slot_$id.log 2>&1 < /dev/null &!
    echo "queued $id (after: $prev)"
  fi
  prev=${DONE[$id]}
done
