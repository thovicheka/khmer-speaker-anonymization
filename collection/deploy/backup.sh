#!/usr/bin/env bash
# Nightly copy of the audio + metadata DB to the lab's R2 bucket (lab rule 5: rclone copy only, never sync/delete).
# The private DB (contact details) is NOT copied: it stays on the server's encrypted folder only.
# crontab: 30 3 * * * /home/ksa/khmer-speaker-anonymization/collection/deploy/backup.sh >> ~/ksa-backup.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/../.."
.venvs/collection/bin/python -m collection.scripts.export_manifest
sqlite3 data/own_v1/collection.sqlite ".backup data/own_v1/collection.backup.sqlite"
rclone copy data/own_v1 r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/own_v1 --exclude "collection.sqlite*" --exclude "*.sqlite-wal" --exclude "*.sqlite-shm" --transfers 8
rclone copy data/own_v1/collection.backup.sqlite r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/own_v1/
echo "$(date -u +%FT%TZ) backup done"
