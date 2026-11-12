#!/usr/bin/env bash
# B1 same-gender on the eval_v2 labels (b_km_knnvc_kmpool_samegender_v2, slot ⑪), finished on a Mac.
# Its 832 eval outputs were made on Modal on 2026-10-19 (R2 runs/<id>_v2/eval_audio, from scratch, CPU kNN-VC,
# seeded by utt_id + gender like every run); its metrics were never saved and its attacker checkpoint was lost
# with the Mac's data/ (2026-11-05). This script does the rest, like kali_b6_eval.sh does for B6:
#   setup   venvs (B1's + the harness), kNN-VC code at B1's commit, rclone, data from R2 (copy only)
#   demo    the 20 demo_v2 clips (eval_v2 outputs from R2 are skipped: shared.batch never redoes a file)
#   score   card + shared.eval.run (eval_v2 headline)
#   attack  anonymize attacker_train_v2 with the same params, train + score the semi-informed attacker
#   save    zip of the small result files + upload to R2 runs/<id>_v2/mac/ (copy only); the team leader commits it
#
#   ENV_FILE=/path/to/.env bash systems/b_common/mac_sg_v2.sh 2>&1 | tee -a sg_v2.log      (STEP=setup|demo|... for one)
# Resumable: every step skips what exists. kNN-VC runs on CPU (as B1); the attacker fine-tune uses MPS like the
# other systems' E1 runs on this Mac.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD
ID=b_km_knnvc_kmpool_samegender
V2=${ID}_v2
PARAMS='{"pool": "km", "selection": "same_gender"}'
ENTRY=systems/b_km_knnvc_kmpool/anonymize.py:anonymize
KNNVC_URL=https://github.com/bshall/knn-vc
KNNVC_COMMIT=c616845c4e309e24d5927f15adbdf277a3d65358
RCLONE_VERSION=v1.68.2
UV=${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}
KNNVC_PY=$REPO/.venvs/b_km_knnvc_kmpool/bin/python
EVAL_PY=$REPO/.venvs/eval/bin/python
STEP=${STEP:-all}
log() { echo "[$(date '+%F %T')] $*"; }
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }
export KSA_KNNVC_DEVICE=cpu PYTORCH_ENABLE_MPS_FALLBACK=1

# rclone, user-level (no sudo, no Homebrew needed)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v rclone >/dev/null; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) rc=osx-arm64 ;; Darwin-x86_64) rc=osx-amd64 ;; Linux-x86_64) rc=linux-amd64 ;; *) echo "unknown OS"; exit 1 ;;
  esac
  log "installing rclone $RCLONE_VERSION to ~/.local/bin"
  tmp=$(mktemp -d); mkdir -p "$HOME/.local/bin"
  curl -sSL -o "$tmp/r.zip" "https://downloads.rclone.org/$RCLONE_VERSION/rclone-$RCLONE_VERSION-$rc.zip"
  unzip -q "$tmp/r.zip" -d "$tmp" && cp "$tmp/rclone-$RCLONE_VERSION-$rc/rclone" "$HOME/.local/bin/" && rm -rf "$tmp"
fi

# R2 keys from .env (never printed)
ENV_FILE=${ENV_FILE:-.env}
set -a; eval "$(grep -E '^R2_(ENDPOINT_URL|ACCESS_KEY_ID|SECRET_ACCESS_KEY|BUCKET)=' "$ENV_FILE")"; set +a
export RCLONE_CONFIG_R2_TYPE=s3 RCLONE_CONFIG_R2_PROVIDER=Cloudflare RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_R2_ENDPOINT="$R2_ENDPOINT_URL" RCLONE_CONFIG_R2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
R2="r2:$R2_BUCKET/khmer-speaker-anonymization"

if want setup; then
  log "setup: venvs (B1's pins and the harness's pins)"
  for pair in "b_km_knnvc_kmpool:systems/b_km_knnvc_kmpool/requirements.txt" "eval:shared/eval/requirements.txt"; do
    name=${pair%%:*}; req=${pair#*:}
    if [ ! -x "$REPO/.venvs/$name/bin/python" ]; then
      "$UV" venv -q --python 3.12 "$REPO/.venvs/$name"
      "$UV" pip install -q --python "$REPO/.venvs/$name/bin/python" -r "$req"
    fi
  done
  "$KNNVC_PY" -c 'import torch; print("knnvc torch", torch.__version__)'
  "$EVAL_PY" -c 'import torch; print("eval torch", torch.__version__, "mps", torch.backends.mps.is_available())'
  [ -d data/b_agent/knn-vc ] || { git clone -q "$KNNVC_URL" data/b_agent/knn-vc && git -C data/b_agent/knn-vc checkout -q "$KNNVC_COMMIT"; }
  log "setup: data from R2 (rclone copy only adds files)"
  while read -r src dst; do
    rclone copy --transfers 16 "$R2/$src" "$REPO/$dst"
  done <<EOF
datasets/khm data/khm
datasets/pools/ddd_pool data/b_agent/ddd_pool
datasets/pools/knnvc_pool_ddd data/b_agent/knnvc_pool_ddd
datasets/attacker/libri100 data/attacker/libri100
runs/$V2/eval_audio results/$V2/eval_audio
EOF
  log "setup done: $(ls data/khm/clips | wc -l | xargs) clips, $(ls results/$V2/eval_audio | wc -l | xargs) $V2 outputs (expect 832)"
fi

if want demo; then
  log "demo_v2 (20 clips; the 832 eval_v2 outputs exist and are skipped)"
  "$KNNVC_PY" -m shared.batch --system "$V2" --entrypoint "$ENTRY" --params "$PARAMS" --sets demo_v2,eval_v2
fi

if want score; then
  log "card + score (eval_v2)"
  "$EVAL_PY" systems/b_common/card.py "$V2" > /dev/null
  "$EVAL_PY" -m shared.eval.run --system "$V2"
fi

if want attack; then
  log "semi-informed attacker: anonymize 1,405 LibriSpeech clips (CPU kNN-VC), then train + score"
  "$KNNVC_PY" -m shared.batch --system "$V2" --entrypoint "$ENTRY" --params "$PARAMS" --sets attacker_train_v2
  log "attacker clips: $(ls data/attacker/anon/$V2/*.wav | wc -l | xargs) (expect 1405)"
  "$EVAL_PY" -m shared.eval.attacker --system "$V2"
fi

if want save; then
  log "save: zip + R2 runs/$V2/mac/ (copy only)"
  out=$REPO/data/sg_v2_out; rm -rf "$out"; mkdir -p "$out/results/$V2"
  for f in metrics.json system.json run_log.json; do [ -f "results/$V2/$f" ] && cp "results/$V2/$f" "$out/results/$V2/" || true; done
  cp -r "results/$V2/audio" "$out/results/$V2/"
  [ -f "data/attacker/anon/$V2/run_log.json" ] && cp "data/attacker/anon/$V2/run_log.json" "$out/attacker_run_log.json" || true
  git rev-parse HEAD > "$out/code_commit.txt"
  (cd "$out" && rm -f ../sg_v2_results.zip && "$EVAL_PY" -m zipfile -c ../sg_v2_results.zip .)
  rclone copy "$REPO/data/sg_v2_results.zip" "$R2/runs/$V2/mac/"
  "$EVAL_PY" -c "import json; m=json.load(open('results/$V2/metrics.json')); print({k: m.get(k) for k in ['eer_ignorant','eer_lazy','eer_semi','cer','utmos','rho_f0']})"
fi
log "finished STEP=$STEP"
