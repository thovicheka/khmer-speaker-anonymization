#!/usr/bin/env bash
# A12 scoring on a CPU Linux box (Kali), after modal_a12.py made the outputs on Modal GPUs and `--fetch` copied
# them to results/a_zh_streamvoiceanon/ + data/attacker/anon/a_zh_streamvoiceanon/.
# Same steps and harness as every system (shared/README.md): ignorant/lazy EER, CER, UTMOS, rhoF0 on eval_v2
# (headline) and eval_v1 (appendix), then the semi-informed attacker, then the outputs to R2 (copy only).
#
#   ENV_FILE=/path/to/.env tmux new-session -d -s ksa-a12s "bash systems/a_zh_streamvoiceanon/kali_a12_score.sh 2>&1 | tee -a data/a12_score.log; exec bash"
#
# Needs the eval venv at .venvs/eval (shared/eval/requirements.txt) and the original clips in data/khm.
set -euo pipefail
cd "$(dirname "$0")/../.."
SID=a_zh_streamvoiceanon
EVAL_PY=${EVAL_PY:-$PWD/.venvs/eval/bin/python}
log() { echo "[$(date '+%F %T')] $*"; }

n_eval=$(ls "results/$SID/eval_audio" | wc -l); n_demo=$(ls "results/$SID/audio" | wc -l)
n_att=$(ls "data/attacker/anon/$SID"/*.wav | wc -l)
log "inputs: $n_eval eval (expect 832), $n_demo demo (expect 20), $n_att attacker (expect 1405)"
[ "$n_eval" -eq 832 ] && [ "$n_demo" -eq 20 ] && [ "$n_att" -eq 1405 ] || { echo "missing outputs: fetch again"; exit 1; }

log "score (eval_v2 headline, then eval_v1 appendix)"
"$EVAL_PY" -m shared.eval.run --system "$SID"
"$EVAL_PY" -m shared.eval.run --system "$SID" --eval-set eval_v1

log "semi-informed attacker (ECAPA fine-tuned on A12's anonymized LibriSpeech, CPU)"
"$EVAL_PY" -m shared.eval.attacker --system "$SID" --device cpu

log "outputs to R2 (copy only)"
ENV_FILE=${ENV_FILE:-.env}
set -a; eval "$(grep -E '^R2_(ENDPOINT_URL|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' "$ENV_FILE")"; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ENDPOINT="$R2_ENDPOINT_URL" RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
R2="r2:$R2_BUCKET/khmer-speaker-anonymization"
rclone copy "results/$SID/eval_audio" "$R2/runs/$SID/eval_audio"
rclone copy "data/attacker/anon/$SID" "$R2/runs/$SID/attacker_anon"
"$EVAL_PY" -c "import json; m=json.load(open('results/$SID/metrics.json')); print({k: m.get(k) for k in ['eer_ignorant','eer_lazy','eer_semi','cer','utmos','utmos_original','rho_f0']})"
log "finished"
