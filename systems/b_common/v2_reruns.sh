#!/bin/zsh
# LEAD slot ⑪ (2026-10-07 22:30): re-run the gender-dependent Track B systems with the eval_v2 labels (SLR42 → female)
# as NEW systems `<id>_v2` (AGENT-E's layout, TASKS §6 23:00 item 3; results/<id>/ is never touched):
#   1. shared.eval.fork_v2 <id>  → results/<id>_v2/ with copies (same bytes + mtime) of every output whose speaker's
#      gender did not change, plus their cache entries (seeding by utt_id + gender makes those outputs identical)
#   2. shared.batch --system <id>_v2 --sets demo_v2,eval_v2  → converts only the relabelled utterances (208 eval +
#      6 demo per system; the copies are skipped)
#   3. card.py <id>_v2 (system.json derived from <id>'s card, run_params from run_log.json)
#   4. shared.eval.run --system <id>_v2  (eval_v2 headline; only the new files are scored)
#   5. shared.eval.attacker --system <id>_v2 --rescore  (E1 semi-informed EER with <id>'s copied attacker; no training)
# Run it UNDER THE LOCK, e.g.
#   nohup caffeinate -i systems/b_common/with_lock.sh "v2 re-runs (slot 11)" systems/b_common/v2_reruns.sh \
#     > data/b_agent/logs/v2_reruns.log 2>&1 &
# Resumable: an existing non-empty results/<id>_v2/ skips the fork; batch skips existing files; the harness caches.
# SYSTEMS="id id ..." limits the run (default: all 7, pre-registered pairs first).
cd "$(dirname "$0")/../.."
typeset -A VENV ENTRY PARAMS
for id in b_km_knnvc_kmpool_samegender b_en_knnvc_samegender; do
  VENV[$id]=.venvs/b_km_knnvc_kmpool; ENTRY[$id]=systems/b_km_knnvc_kmpool/anonymize.py:anonymize; done
PARAMS[b_km_knnvc_kmpool_samegender]='{"pool": "km", "selection": "same_gender"}'
PARAMS[b_en_knnvc_samegender]='{"pool": "en", "selection": "same_gender"}'
for id in b_km_private_knnvc b_km_private_knnvc_enpred; do
  VENV[$id]=.venvs/b_km_private_knnvc; ENTRY[$id]=systems/b_km_private_knnvc/anonymize.py:anonymize; done
PARAMS[b_km_private_knnvc]='{"predictors": "km"}'
PARAMS[b_km_private_knnvc_enpred]='{"predictors": "en"}'
for id in b_km_sslsas_kmpool b_km_sslsas_multilan_kmpool b_en_sslsas; do
  VENV[$id]=.venvs/b_km_sslsas; ENTRY[$id]=systems/b_km_sslsas/anonymize.py:anonymize; done
PARAMS[b_km_sslsas_kmpool]='{"pool": "km", "vocoder": "libritts", "labels": "eval_v2"}'
PARAMS[b_km_sslsas_multilan_kmpool]='{"pool": "km", "vocoder": "multilan", "labels": "eval_v2"}'
PARAMS[b_en_sslsas]='{"pool": "en", "vocoder": "libritts", "labels": "eval_v2"}'
SYSTEMS=(${=SYSTEMS:-b_km_private_knnvc b_km_knnvc_kmpool_samegender b_en_knnvc_samegender b_km_sslsas_kmpool
                      b_km_private_knnvc_enpred b_km_sslsas_multilan_kmpool b_en_sslsas})
EV=.venvs/eval/bin/python

for id in $SYSTEMS; do
  v2=${id}_v2
  echo "=== $v2 $(date '+%T')"
  if [[ -z "$(ls -A results/$v2 2>/dev/null)" ]]; then
    $EV -m shared.eval.fork_v2 $id || { echo "!!! $id fork failed"; continue; }
  else
    echo "  results/$v2 exists: fork skipped (resume)"
  fi
  ${VENV[$id]}/bin/python -m shared.batch --system $v2 --entrypoint ${ENTRY[$id]} --params ${PARAMS[$id]} \
      --sets demo_v2,eval_v2 || { echo "!!! $v2 run failed"; continue; }
  python3 systems/b_common/card.py $v2 > /dev/null && echo "  card written"
  echo "=== $v2 eval (eval_v2) $(date '+%T')"
  $EV -m shared.eval.run --system $v2 || echo "!!! $v2 eval failed"
  # E1 (AGENT-E 2026-10-08 17:41): <id>'s attacker applies unchanged (LibriSpeech labels do not change with eval_v2);
  # fork_v2 copied eval_cache/asv_semi.pt, so this only re-embeds + scores (≈ 1–2 min). --rescore never trains.
  echo "=== $v2 semi-informed attacker (re-embed + score) $(date '+%T')"
  $EV -m shared.eval.attacker --system $v2 --rescore || echo "!!! $v2 attacker scoring failed"
done
echo "[done $(date '+%F %T')]"
