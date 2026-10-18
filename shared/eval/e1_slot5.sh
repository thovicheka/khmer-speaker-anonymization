#!/bin/zsh
# E1 lock slot ⑤ (LEAD 2026-10-07 22:30): after AGENT-A's slot ④ (Seed-VC v2anon) → `original` on attacker_train_v2,
# then per system: anonymize attacker_train_v2 → fine-tune on it → score eer_semi on eval_v2 + eval_v1.
# One system failing does not stop the others. Fine-tuning stays on MPS: slot ③ measured ~7 min per system.
# Start: nohup caffeinate -i shared/eval/e1_slot5.sh >> data/e_agent/logs/e1_slot5.log 2>&1 &
# Resumable: the attacker-set anonymization skips existing files, and attacker.py reuses a v2 checkpoint.
cd "$(dirname "$0")/../.."
PY=.venvs/eval/bin/python
TS=attacker_train_v2
# LEAD order (22:30): B1, A2, A1, A4, B3, then B1-sg, b_en_…sg, SALT; then A3 + B4 (owners confirmed 22:40 / 22:45),
# `_enpred` last (descriptive only, RTF 0.375). B2 b_km_asr_tts is excluded: its English output is silence (e1_anon_sets).
SYSTEMS=(b_km_knnvc_kmpool a_en_knnvc a_en_mcadams a_en_private_knnvc b_km_private_knnvc
         b_km_knnvc_kmpool_samegender b_en_knnvc_samegender a_zh_salt
         a_en_sslsas b_km_sslsas_kmpool b_km_sslsas_multilan_kmpool b_en_sslsas b_km_private_knnvc_enpred)
seen=0
echo "[$(date '+%F %T')] waiting for slot ④ (AGENT-A: Seed-VC v2anon) to take and release the lock, and for $TS"
while true; do
  t=$(cat .gpu.lock 2>/dev/null)
  [[ "$t" == "AGENT-A"*"seedvc_v2anon"* ]] && seen=1
  [[ -f results/a_zh_seedvc_v2anon/metrics.json ]] && seen=1
  if [[ $seen == 1 && -z "$t" && -f shared/sets/$TS.csv ]]; then
    if ( set -o noclobber; echo "AGENT-E: E1 slot 5 (attacker sets + fine-tunes, shared/eval/e1_slot5.sh) started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  fi
  sleep 5
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%F %T')]"
# eval_v1 appendix rows for systems that were first evaluated on harness 1.1 (e.g. Seed-VC v2anon from slot ④):
# re-scoring from the caches only, seconds each
for d in results/*/; do
  s=$(basename $d)
  if [[ -f $d/metrics.json && ! -f $d/metrics_eval_v1.json ]]; then
    $PY -m shared.eval.run --system $s --eval-set eval_v1 > /dev/null 2>&1 && echo "[eval_v1 appendix: $s]" \
      || echo "[eval_v1 appendix FAILED: $s]"
  fi
done
# every result is posted to TASKS §6 + reports/e1_live.md as soon as it exists (LEAD 2026-10-08 02:10)
POST() { $PY -m shared.eval.e1_post "$@" > /dev/null 2>&1 || echo "[post FAILED: $*]"; }
if $PY -m shared.eval.attacker --system original --train-set $TS; then
  echo "[original on $TS done $(date '+%F %T')]"; POST original
else
  echo "[original FAILED $(date '+%F %T')]"; POST original --failed "attacker run failed"
fi
for s in $SYSTEMS; do
  echo "[$s: attacker set $(date '+%F %T')]"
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
