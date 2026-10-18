#!/bin/zsh
# B3 lock slot ⑤ (TASKS §6): run → card → eval for the Khmer-predictor system and the English-predictor ablation.
# Run under ONE lock: systems/b_common/with_lock.sh "B3 runs (slot 5)" systems/b_common/b3_runs.sh
set -e
cd "$(dirname "$0")/../.."
for id p in b_km_private_knnvc km b_km_private_knnvc_enpred en; do
  echo "=== $id run $(date '+%T')"
  .venvs/b_km_private_knnvc/bin/python -m shared.batch --system $id --entrypoint systems/b_km_private_knnvc/anonymize.py:anonymize --params "{\"predictors\": \"$p\"}"
  python3 systems/b_common/card.py $id
  echo "=== $id eval $(date '+%T')"
  .venvs/eval/bin/python -m shared.eval.run --system $id
done
