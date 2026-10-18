#!/bin/zsh
# Resume after the 2026-10-07 10:52 restart: finish slot ① (B3 _enpred: card + eval; its 832 eval clips + 20 demo clips
# exist) and then run slot ② (B4 runs), all under ONE lock.
# Run: systems/b_common/with_lock.sh "B4 runs (slot 2) after B3 _enpred eval (slot 1 finish)" systems/b_common/b3_enpred_eval_then_b4.sh
cd "$(dirname "$0")/../.."
id=b_km_private_knnvc_enpred
python3 systems/b_common/card.py $id
echo "=== $id eval $(date '+%T')"
.venvs/eval/bin/python -m shared.eval.run --system $id || echo "!!! $id eval failed"
systems/b_common/b4_runs.sh
