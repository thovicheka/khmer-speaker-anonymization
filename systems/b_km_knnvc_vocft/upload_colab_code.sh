#!/usr/bin/env bash
# Pack this repo's code (git HEAD: code, sets, metrics.json, demo clips; never data/, .env or secrets) and copy it
# to R2 for systems/b_km_knnvc_vocft/colab_b6_eval.ipynb, which downloads it in Colab.
#
#   bash systems/b_km_knnvc_vocft/upload_colab_code.sh            # run on Kali (or the server), from any folder
#
# Why: the GitHub repo is private, so Colab cannot clone it; it can read R2 with the keys stored in Colab Secrets.
# Only committed files are packed (git archive), so commit first. Uploads with `rclone copy` (never deletes).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain -- systems shared)" ] || echo "note: uncommitted changes in systems/ or shared/ are NOT packed"

# R2 keys from .env, read line by line (sourcing .env breaks on other keys' <placeholder> values).
# .env is gitignored, so a `git worktree` has none: fall back to the main checkout's .env.
ENV_FILE=".env"
[ -f "$ENV_FILE" ] || ENV_FILE="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)/.env"
[ -f "$ENV_FILE" ] || { echo "no .env found (looked here and in the main checkout)" >&2; exit 1; }
echo "R2 keys from $ENV_FILE"
while IFS='=' read -r k v; do
  case "$k" in R2_ENDPOINT_URL|R2_ACCESS_KEY_ID|R2_SECRET_ACCESS_KEY|R2_BUCKET)
    v="${v%\"}"; v="${v#\"}"; export "$k=$v";; esac
done < "$ENV_FILE"
for k in R2_ENDPOINT_URL R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_BUCKET; do
  [ -n "${!k:-}" ] || { echo "missing $k in .env" >&2; exit 1; }
done
export RCLONE_CONFIG_KSAR2_TYPE=s3 RCLONE_CONFIG_KSAR2_PROVIDER=Cloudflare RCLONE_CONFIG_KSAR2_NO_CHECK_BUCKET=true \
       RCLONE_CONFIG_KSAR2_ENDPOINT="$R2_ENDPOINT_URL" RCLONE_CONFIG_KSAR2_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
       RCLONE_CONFIG_KSAR2_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY"
RCLONE="$(command -v rclone || echo "$HOME/.local/bin/rclone")"

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
commit="$(git rev-parse --short HEAD)"
git archive --format=tar.gz -o "$tmp/ksa_code.tar.gz" HEAD
echo "$commit $(git rev-parse --abbrev-ref HEAD) $(date -u +%FT%TZ)" > "$tmp/ksa_code.commit"
ls -l "$tmp"
dest="ksar2:$R2_BUCKET/khmer-speaker-anonymization/runs/b_km_knnvc_vocft/colab/"
"$RCLONE" copy -P "$tmp/" "$dest"
echo "uploaded code at commit $commit → $dest"
