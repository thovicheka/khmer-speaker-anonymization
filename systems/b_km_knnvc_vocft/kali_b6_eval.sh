#!/usr/bin/env bash
# B6 evaluation on a CPU Linux box (Kali), the same steps as colab_b6_eval.ipynb Parts 0, A, B, C and D.
# Why: Colab's free tier kept dropping the session (no Drive, no GPU, OOM kills). Here the work stays on
# disk, every step skips what is already done, and the job runs in tmux without a browser.
#
#   ENV_FILE=/path/to/.env tmux new-session -d -s ksa-b6 "bash systems/b_km_knnvc_vocft/kali_b6_eval.sh 2>&1 | tee -a data/b6_kali_eval.log; exec bash"
#   STEP=setup|A|B|C|D bash systems/b_km_knnvc_vocft/kali_b6_eval.sh   # one step only
#
# Needs: R2 keys in .env (R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET), rclone, git,
# uv (UV=path, default ~/.venvs/uv/bin/uv). Everything runs on CPU, as B1's outputs were made (fair compare).
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
B6=b_km_knnvc_vocft
B1=b_km_knnvc_kmpool
B6_PARAMS='{"checkpoint": "data/b_agent/vocft/best_g.pt"}'
KNNVC_URL=https://github.com/bshall/knn-vc
KNNVC_COMMIT=c616845c4e309e24d5927f15adbdf277a3d65358
UV=${UV:-$HOME/.venvs/uv/bin/uv}
KNNVC_PY=$REPO/.venvs/knnvc/bin/python
EVAL_PY=$REPO/.venvs/eval/bin/python
OUT=$REPO/data/b6_kali_eval          # comparison, B1 check, zip (not in git: data/ is ignored)
STEP=${STEP:-all}
mkdir -p "$OUT"

log() { echo "[$(date '+%F %T')] $*"; }
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }

# R2 access for rclone from .env (ENV_FILE: a worktree has none of its own), without printing the keys.
ENV_FILE=${ENV_FILE:-.env}
set -a; eval "$(grep -E '^R2_(ENDPOINT_URL|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' "$ENV_FILE")"; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ENDPOINT="$R2_ENDPOINT_URL" RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
R2="r2:$R2_BUCKET/khmer-speaker-anonymization"

# Memory settings that stopped the out-of-memory kills (exit 137) on Colab; harmless with more RAM.
export KSA_KNNVC_DEVICE=cpu MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 ONEDNN_PRIMITIVE_CACHE_CAPACITY=8

retry137() {  # shared.batch skips finished clips, so a re-run after a kill continues where it stopped
  local rc
  for attempt in $(seq 1 30); do
    set +e; "$@"; rc=$?; set -e
    log "attempt $attempt: exit $rc"
    [ "$rc" -ne 137 ] && return "$rc"
  done
  return "$rc"
}

if want setup; then
  log "setup: venvs"
  for pair in "knnvc:systems/$B1/requirements.txt" "eval:shared/eval/requirements.txt"; do
    name=${pair%%:*}; req=${pair#*:}
    if [ ! -x "$REPO/.venvs/$name/bin/python" ]; then
      "$UV" venv -q --python 3.12 "$REPO/.venvs/$name"
      "$UV" pip install -q --python "$REPO/.venvs/$name/bin/python" -r "$req"
    fi
  done
  "$KNNVC_PY" -c 'import torch; print("knnvc torch", torch.__version__)'
  "$EVAL_PY" -c 'import torch; print("eval torch", torch.__version__)'

  log "setup: kNN-VC code at the pinned commit (as B1)"
  if [ ! -d data/b_agent/knn-vc ]; then
    git clone -q "$KNNVC_URL" data/b_agent/knn-vc && git -C data/b_agent/knn-vc checkout -q "$KNNVC_COMMIT"
  fi

  log "setup: data from R2 (rclone copy only adds files)"
  while read -r src dst; do
    rclone copy --transfers 16 "$R2/$src" "$REPO/$dst" --exclude last.pt
  done <<EOF
datasets/khm data/khm
datasets/pools/ddd_pool data/b_agent/ddd_pool
datasets/pools/knnvc_pool_ddd data/b_agent/knnvc_pool_ddd
datasets/attacker/libri100 data/attacker/libri100
checkpoints/$B6/ck data/b_agent/vocft
runs/$B1/eval_audio results/$B1/eval_audio
EOF
  [ -f "$OUT/b1_metrics_git.json" ] || cp "results/$B1/metrics.json" "$OUT/b1_metrics_git.json"
  log "setup done: $(ls data/khm | wc -l) khm files, $(ls results/$B1/eval_audio | wc -l) B1 outputs, vocft: $(ls data/b_agent/vocft | tr '\n' ' ')"
fi

if want A; then
  log "Part A: B6 on the test + demo clips (CPU)"
  retry137 "$KNNVC_PY" -m shared.batch --system "$B6" --entrypoint "systems/$B6/anonymize.py:anonymize" \
    --params "$B6_PARAMS" --sets demo_v1,eval_v1
  cpu_name=$(lscpu | grep 'Model name' | cut -d: -f2 | xargs)
  KSA_DEVICE_TESTED="Kali Linux CPU ($cpu_name)" "$EVAL_PY" "systems/$B6/card_b6.py"
  log "Part A done: $(ls results/$B6/eval_audio | wc -l) test outputs (expect 832), $(ls results/$B6/audio | wc -l) demo (expect 20)"
fi

if want B; then
  log "Part B: score B6, re-score B1, compare"
  "$EVAL_PY" -m shared.eval.run --system "$B6"
  "$EVAL_PY" -m shared.eval.run --system "$B6" --eval-set eval_v1
  "$EVAL_PY" -m shared.eval.run --system "$B1"
  cp "results/$B1/metrics.json" "$OUT/b1_metrics_kali.json"
  "$EVAL_PY" - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
git, new = json.load(open(f"{out}/b1_metrics_git.json")), json.load(open(f"{out}/b1_metrics_kali.json"))
print("B1 reproduce check (Mac in git -> Kali):")
for k in ["eer_ignorant", "eer_lazy", "cer", "rho_f0", "utmos"]:
    a, b = git.get(k), new.get(k)
    flag = "" if a is None or b is None else ("  same" if abs(a - b) < 0.05 else ("  expected (CPU vs MPS)" if k == "utmos" else "  CHECK"))
    print(f"  {k:13s} {a} -> {b}{flag}")
PY
  "$EVAL_PY" -m shared.eval.compare "$B1" "$B6" > "$OUT/compare_b1_b6.json"
  cat "$OUT/compare_b1_b6.json"
  # B1's metrics.json in git is the Mac's (the record); the Kali re-score is kept only in $OUT.
  git checkout -- "results/$B1/metrics.json" 2>/dev/null || true
fi

if want C; then
  log "Part C: semi-informed attacker for B6 (anonymize 1,405 LibriSpeech clips, train ECAPA, score)"
  retry137 "$KNNVC_PY" -m shared.batch --system "$B6" --entrypoint "systems/$B6/anonymize.py:anonymize" \
    --params "$B6_PARAMS" --sets attacker_train_v2
  log "attacker clips: $(ls data/attacker/anon/$B6/*.wav | wc -l) (expect 1405)"
  "$EVAL_PY" -m shared.eval.attacker --system "$B6" --device cpu
fi

if want D; then
  log "Part D: zip + upload to R2 (copy only)"
  z=$OUT/zip; rm -rf "$z"; mkdir -p "$z/$B6"
  for f in metrics.json metrics_eval_v1.json system.json run_log.json; do
    [ -f "results/$B6/$f" ] && cp "results/$B6/$f" "$z/$B6/" || true
  done
  cp -r "results/$B6/audio" "$z/$B6/"
  for f in compare_b1_b6.json b1_metrics_git.json b1_metrics_kali.json; do [ -f "$OUT/$f" ] && cp "$OUT/$f" "$z/" || true; done
  [ -f "data/attacker/anon/$B6/run_log.json" ] && cp "data/attacker/anon/$B6/run_log.json" "$z/attacker_run_log_b6.json" || true
  git rev-parse HEAD > "$z/code_commit.txt"
  (cd "$z" && rm -f "$OUT/b6_results.zip" && "$EVAL_PY" -m zipfile -c "$OUT/b6_results.zip" .)
  rclone copy "results/$B6/eval_audio" "$R2/runs/$B6/eval_audio"
  rclone copy "$OUT/b6_results.zip" "$R2/runs/$B6/kali/"
  log "Part D done: R2 runs/$B6/eval_audio + runs/$B6/kali/b6_results.zip"
fi
log "finished STEP=$STEP"
