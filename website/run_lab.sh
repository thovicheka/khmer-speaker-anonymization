#!/usr/bin/env bash
# Full-lab website (W8): every local system runs live, each in its own venv, plus a public HTTPS share link.
#
#   website/run_lab.sh                 # lab mode + public link (https://xxxx.gradio.live)
#   website/run_lab.sh --local         # lab mode, only http://127.0.0.1:7860 (no public link)
#   website/run_lab.sh --ignore-lock   # run jobs even while another agent holds .gpu.lock (meetings)
#   website/run_lab.sh --no-warmup     # don't load the models at start-up
#
# Stop with Ctrl+C. The public link works only while this terminal runs and the Mac is awake
# (caffeinate keeps it awake while plugged in). A new link is created at every start.
# Gradio says a share link lasts "up to 1 week (best effort)". See website/DEPLOY.md.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$REPO/.venvs/website/bin/python"
LOG="$REPO/website/build/lab.log"
SHARE="--share"
EXTRA=()

for arg in "$@"; do
  case "$arg" in
    --local) SHARE="" ;;
    --ignore-lock) export LAB_IGNORE_GPU_LOCK=1 ;;
    --no-warmup) EXTRA+=("--no-warmup") ;;
    --debug) export LAB_DEBUG=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg (see --help)"; exit 2 ;;
  esac
done

if [[ ! -x "$PY" ]]; then
  echo "Website env missing. Create it once:"
  echo "  python3.12 -m venv .venvs/website && .venvs/website/bin/pip install -r website/requirements.txt"
  exit 1
fi

cd "$REPO/website"   # Gradio writes .gradio/ (share-link certificate) into the working directory
mkdir -p "$(dirname "$LOG")"
echo "Khmer Speaker Anonymization: full-lab mode   ($(date '+%Y-%m-%d %H:%M'))"
echo "  systems with a venv in .venvs/ run live; the others are listed as 'not available on this computer'"
if [[ -f "$REPO/.gpu.lock" && -z "${LAB_IGNORE_GPU_LOCK:-}" ]]; then
  echo "  ⚠️  .gpu.lock is held: $(cat "$REPO/.gpu.lock")"
  echo "     Try-it jobs will answer 'busy, try again shortly' until it is released (or restart with --ignore-lock)."
fi
[[ -n "$SHARE" ]] && echo "  public link: printed below as 'Running on public URL: https://….gradio.live' (also in website/build/lab.log)"
echo "  stop: Ctrl+C"
echo

export PYTHONWARNINGS=ignore GRADIO_SERVER_NAME=127.0.0.1 GRADIO_ANALYTICS_ENABLED=False
PORT="${GRADIO_SERVER_PORT:-7860}"
# Safety net: never leave the public tunnel running after the app stops.
trap 'pkill -f "frpc_.* -l $PORT " 2>/dev/null || true' EXIT
# caffeinate: no idle/system sleep while the lab runs (-s applies on AC power)
caffeinate -ims "$PY" -u app.py --lab ${SHARE:+$SHARE} "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee "$LOG"
