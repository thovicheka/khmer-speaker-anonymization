#!/bin/zsh
# AGENT-A queue: Seed-VC v2anon → Seed-VC v1 → SALT, each = run (resumable: existing outputs are skipped)
# + shared.eval, holding .gpu.lock per system and releasing it for 2 min between systems.
# Each Seed-VC system takes ~4 h on an M3 Pro (MPS), SALT < 1 h. Start detached so it outlives the terminal:
#   nohup systems/a_common/run_queue.sh > data/a_agent/run_queue.log 2>&1 &
#   tail -f data/a_agent/run_queue.log
# Optional: pass system ids to run only those, e.g.  systems/a_common/run_queue.sh a_zh_salt
# KEEP_LOCK=1 holds .gpu.lock for the whole list instead of releasing it between systems.
# Known ids: a_zh_seedvc_v2anon a_zh_seedvc a_zh_salt a_en_sslsas (~12 min run + eval), a11_sanity (A11, ~55 min),
#   a_en_openvoice (A7), a_en_vpc_b5 (A10), a_zh_cosyvoice (A8, demo + test, ~4 h CPU),
#   a_v2_reruns (slot ⑪: A4 + A3 as <id>_v2 on eval_v2, systems/a_common/v2_reruns.sh),
#   a3_attacker_pool (A3 pseudo-voices for the E1 attacker speakers, own file; no run, no eval)
cd "$(dirname "$0")/../.."
run_one() {  # $1 = system id, $2 = python, $3 = extra runner args
  if [[ -z $KEEP_LOCK ]]; then take_lock "$1 run + shared.eval. Lock released between systems"; fi
  trap 'rm -f .gpu.lock; exit 1' INT TERM
  echo "=== $1 lock acquired $(date '+%F %T')"
  slot_body "$@" &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do   # 2 GB stop rule (disk incident 2026-10-08)
    if (( $(df -m . | tail -1 | awk '{print $4}') < ${STOP_MB:-2048} )); then
      echo "!!! $1: < 2 GB free at $(date '+%F %T'): stopping this slot"
      local tree=($(descendants $pid) $pid)   # only this slot's own process tree, never a pattern match
      kill -STOP $tree 2>/dev/null; kill -TERM $tree 2>/dev/null; kill -CONT $tree 2>/dev/null
      sleep 10; kill -KILL $tree 2>/dev/null
      echo "!!! files written in the last 2 min (check for truncation before resuming):"
      find results data/a_agent -mmin -2 -type f -name "*.wav" 2>/dev/null | head -20
      rm -f .gpu.lock; trap - INT TERM; echo "=== lock released (disk stop) $(date '+%F %T')"
      exit 2
    fi
    sleep 30
  done
  wait $pid
  if [[ -z $KEEP_LOCK ]]; then
    rm -f .gpu.lock; trap - INT TERM; echo "=== $1 lock released $(date '+%F %T')"
    sleep 120
  fi
}
slot_body() {  # $1 = system id, $2 = python, $3 = extra runner args
  if [[ $1 == a11_sanity ]]; then  # A11 English sanity check (no Khmer eval)
    systems/a_common/sanity_steps.sh
  elif [[ $1 == a_v2_reruns ]]; then  # slot ⑪: A4 + A3 re-runs on eval_v2 labels (own run + eval inside)
    systems/a_common/v2_reruns.sh
  elif [[ $1 == a3_attacker_pool ]]; then  # E1: A3 pseudo-voices for attacker_train_v2 (eval table untouched)
    [[ -f data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json ]] || .venvs/a_en_sslsas/bin/python \
      systems/a_en_sslsas/build_pool.py --set shared/sets/attacker_train_v2.csv \
      --out data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json 2>&1 | grep -vE "Warning|warn\(" | tail -3
  else
  HF_HUB_OFFLINE=1 $2 systems/$1/run.py ${=3} 2>&1 | grep --line-buffered -E "^\[|Done|Error|Traceback|utterances"
  echo "=== $1 eval $(date '+%T')"
  .venvs/eval/bin/python -m shared.eval.run --system $1 2>&1 | grep -vE "Warning|warn\(" | tail -22
  fi
}
descendants() {  # all child PIDs of $1, recursively
  local c
  for c in $(pgrep -P $1); do echo $c; descendants $c; done
}
take_lock() {  # $1 = description
  while true; do
    if ( set -o noclobber; echo "AGENT-A: $1 (run_queue.sh, log: data/a_agent/run_queue.log). Started $(date '+%F %T')." > .gpu.lock ) 2>/dev/null; then break; fi
    sleep 30
  done
}
typeset -A PY=(a_zh_seedvc_v2anon .venvs/a_zh_seedvc/bin/python a_zh_seedvc .venvs/a_zh_seedvc/bin/python a_zh_salt .venvs/a_zh_salt/bin/python
             a_en_sslsas .venvs/a_en_sslsas/bin/python a_en_openvoice .venvs/a_en_openvoice/bin/python
             a_en_vpc_b5 .venvs/a_en_vpc_b5/bin/python a_zh_cosyvoice .venvs/a_zh_cosyvoice/bin/python)
typeset -A ARGS=(a_zh_seedvc_v2anon "--splits test" a_zh_seedvc "--splits test" a_zh_salt "" a_en_sslsas ""
               a_en_openvoice "" a_en_vpc_b5 "" a_zh_cosyvoice "--splits test")
systems=(${@:-a_zh_seedvc_v2anon a_zh_seedvc a_zh_salt})
if [[ -n $KEEP_LOCK ]]; then  # one lock for the whole list (a single lock-order slot), e.g. slot ④ = A3 + Seed-VC v2anon
  take_lock "slot: ${systems[*]}, each run + shared.eval, lock held until the last one ends"
  trap 'rm -f .gpu.lock; exit 1' INT TERM
  echo "=== lock acquired for ${systems[*]} $(date '+%F %T')"
fi
for s in $systems; do run_one $s ${PY[$s]} "${ARGS[$s]}"; done
if [[ -n $KEEP_LOCK ]]; then rm -f .gpu.lock; trap - INT TERM; echo "=== lock released $(date '+%F %T')"; fi
echo "ALL DONE $(date '+%F %T')"
