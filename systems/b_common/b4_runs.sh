#!/bin/zsh
# B4 lock slot ⑥ (TASKS §6): run → card → eval for the three SSL-SAS configurations (baseline A3 is AGENT-A's).
# Run under ONE lock: systems/b_common/with_lock.sh "B4 runs (slot 6)" systems/b_common/b4_runs.sh
cd "$(dirname "$0")/../.."
for cfg in 'b_km_sslsas_kmpool {"pool":"km","vocoder":"libritts"}' \
           'b_km_sslsas_multilan_kmpool {"pool":"km","vocoder":"multilan"}' \
           'b_en_sslsas {"pool":"en","vocoder":"libritts"}'; do
  id=${cfg%% *}; params=${cfg#* }
  echo "=== $id run $(date '+%T')"
  .venvs/b_km_sslsas/bin/python -m shared.batch --system $id --entrypoint systems/b_km_sslsas/anonymize.py:anonymize --params "$params" || { echo "!!! $id run failed"; continue; }
  python3 systems/b_common/card.py $id
  echo "=== $id eval $(date '+%T')"
  .venvs/eval/bin/python -m shared.eval.run --system $id || echo "!!! $id eval failed"
done
