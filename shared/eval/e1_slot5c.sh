#!/bin/zsh
# E1 slot ⑤ follow-up (2026-10-08): B1-sg `b_km_knnvc_kmpool_samegender` again, after 2 of its attacker clips were found
# truncated by the full disk (AGENT-B) and deleted. Waits for e1_slot5b.sh to finish, takes the lock, regenerates the
# 2 clips (shared.batch skips the rest), checks every clip's length (e1_anon_sets), fine-tunes + scores + auto-posts.
# ~8 min of lock. Start: nohup caffeinate -i shared/eval/e1_slot5c.sh >> data/e_agent/logs/e1_slot5.log 2>&1 &
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
s=b_km_knnvc_kmpool_samegender
POST() { $PY -m shared.eval.e1_post "$@" > /dev/null 2>&1 || echo "[post FAILED: $*]"; }
echo "[$(date '+%F %T')] slot 5c: waiting for e1_slot5b.sh to finish and a free lock"
while pgrep -f "shared/eval/e1_slot5b.sh" > /dev/null; do sleep 1; done
until ( set -o noclobber; echo "AGENT-E: E1 slot 5 follow-up (B1-sg redo, ~8 min, shared/eval/e1_slot5c.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; do
  sleep 1
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')] $s redo"
if ! $PY -m shared.eval.e1_anon_sets --systems $s; then
  echo "[$s: anonymization FAILED]"; POST $s --failed "attacker-set regeneration or length check failed"; exit 1
fi
if $PY -m shared.eval.attacker --system $s --train-set attacker_train_v2; then
  echo "[$s done $(date '+%F %T')]"; POST $s
else
  echo "[$s: attacker FAILED $(date '+%F %T')]"; POST $s --failed "fine-tune/scoring failed (redo)"
fi
$PY -m shared.eval.leaderboard > /dev/null
$PY -m shared.eval.leaderboard --eval-set eval_v1 > /dev/null
$PY -m shared.eval.audit > /dev/null
echo "[reports done (5c) $(date '+%F %T')]"
