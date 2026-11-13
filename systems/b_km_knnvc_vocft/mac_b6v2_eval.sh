#!/usr/bin/env bash
# B6 v2 evaluation on the team leader's Mac (M3 Pro), at LOW PRIORITY so the Mac stays usable:
# nice 19 + 4 CPU threads; the attacker fine-tune uses MPS like the other systems' E1 runs on this Mac.
# Same steps as kali_b6_eval.sh / mac_sg_v2.sh: setup -> wait for the checkpoint -> demo + eval outputs (CPU kNN-VC,
# as B1/B6) -> card -> score (eval_v2 + eval_v1) -> attacker set + semi-informed attacker -> zip + R2 (copy only).
#   ENV_FILE=$HOME/Downloads/khmer-speaker-anonymization/.env nohup bash systems/b_km_knnvc_vocft/mac_b6v2_eval.sh >> b6v2_eval.log 2>&1 &
# The checkpoint arrives from Kali (scp) into data/b_agent/vocft_v2/{best_g.pt,finetune_report.json}; the script waits.
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
SID=b_km_knnvc_vocft_v2
PARAMS='{"checkpoint": "data/b_agent/vocft_v2/best_g.pt"}'
ENTRY=systems/b_km_knnvc_vocft/anonymize.py:anonymize
KNNVC_URL=https://github.com/bshall/knn-vc
KNNVC_COMMIT=c616845c4e309e24d5927f15adbdf277a3d65358
export PATH="$HOME/.local/bin:$PATH"
UV=${UV:-$(command -v uv)}
KNNVC_PY=$REPO/.venvs/b_km_knnvc_kmpool/bin/python
EVAL_PY=$REPO/.venvs/eval/bin/python
LOW="nice -n 19"
export KSA_KNNVC_DEVICE=cpu PYTORCH_ENABLE_MPS_FALLBACK=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
log() { echo "[$(date '+%F %T')] $*"; }
step() { log "== $*"; "$@"; local rc=$?; log "   exit $rc"; return $rc; }

ENV_FILE=${ENV_FILE:-.env}
set -a; eval "$(grep -E '^R2_(ENDPOINT_URL|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' "$ENV_FILE")"; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ENDPOINT="$R2_ENDPOINT_URL" RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
R2="r2:$R2_BUCKET/khmer-speaker-anonymization"

log "setup (light): venvs, kNN-VC code, data from R2"
for pair in "b_km_knnvc_kmpool:systems/b_km_knnvc_kmpool/requirements.txt" "eval:shared/eval/requirements.txt"; do
  name=${pair%%:*}; req=${pair#*:}
  [ -x "$REPO/.venvs/$name/bin/python" ] || { $LOW "$UV" venv -q --python 3.12 "$REPO/.venvs/$name" && $LOW "$UV" pip install -q --python "$REPO/.venvs/$name/bin/python" -r "$req"; } || exit 1
done
[ -d data/b_agent/knn-vc ] || { git clone -q "$KNNVC_URL" data/b_agent/knn-vc && git -C data/b_agent/knn-vc checkout -q "$KNNVC_COMMIT"; }
while read -r src dst; do $LOW rclone copy --transfers 8 "$R2/$src" "$REPO/$dst" || exit 1; done <<EOF
datasets/khm data/khm
datasets/pools/ddd_pool data/b_agent/ddd_pool
datasets/pools/knnvc_pool_ddd data/b_agent/knnvc_pool_ddd
datasets/attacker/libri100 data/attacker/libri100
EOF
log "setup done: $(ls data/khm/clips | wc -l | xargs) clips; waiting for the B6 v2 checkpoint from Kali"
until [ -f data/b_agent/vocft_v2/best_g.pt ] && [ -f data/b_agent/vocft_v2/finetune_report.json ] && [ -f data/b_agent/vocft_v2/READY ]; do sleep 60; done

step $LOW "$KNNVC_PY" -m shared.batch --system $SID --entrypoint $ENTRY --params "$PARAMS" --sets demo_v1,eval_v1 || exit 1
KSA_DEVICE_TESTED="Apple M3 Pro (CPU, low priority)" step $LOW "$EVAL_PY" systems/b_km_knnvc_vocft/card_b6v2.py || exit 1
step $LOW "$EVAL_PY" -m shared.eval.run --system $SID || exit 1
step $LOW "$EVAL_PY" -m shared.eval.run --system $SID --eval-set eval_v1
step $LOW "$KNNVC_PY" -m shared.batch --system $SID --entrypoint $ENTRY --params "$PARAMS" --sets attacker_train_v2 || exit 1
step $LOW "$EVAL_PY" -m shared.eval.attacker --system $SID

log "save: zip + R2 (copy only)"
out=$REPO/data/b6v2_out; rm -rf "$out"; mkdir -p "$out/results/$SID"
for f in metrics.json metrics_eval_v1.json system.json run_log.json; do [ -f "results/$SID/$f" ] && cp "results/$SID/$f" "$out/results/$SID/"; done
cp -r "results/$SID/audio" "$out/results/$SID/"
cp -r "results/$SID/eval_cache" "$out/results/$SID/" 2>/dev/null   # lets Kali run the paired compare without re-scoring
[ -f "data/attacker/anon/$SID/run_log.json" ] && cp "data/attacker/anon/$SID/run_log.json" "$out/attacker_run_log.json"
(cat COMMIT 2>/dev/null || git rev-parse HEAD) > "$out/code_commit.txt"
(cd "$out" && rm -f ../b6v2_results.zip && "$EVAL_PY" -m zipfile -c ../b6v2_results.zip .)
rclone copy "$REPO/data/b6v2_results.zip" "$R2/runs/$SID/mac/"
rclone copy "results/$SID/eval_audio" "$R2/runs/$SID/eval_audio"
"$EVAL_PY" -c "import json; m=json.load(open('results/$SID/metrics.json')); print({k: m.get(k) for k in ['eer_ignorant','eer_lazy','eer_semi','cer','utmos','rho_f0']})"
log "b6v2 mac eval finished"
