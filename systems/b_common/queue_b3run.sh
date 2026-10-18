#!/bin/zsh
# B3 runs: wait until the Khmer predictors exist, then anonymize (2 variants) → card → eval, each under the lock.
cd "$(dirname "$0")/../.."
until [ -f data/b_agent/private_knnvc_km/train_report.json ]; do sleep 30; done
L=systems/b_common/with_lock.sh
PY=.venvs/b_km_private_knnvc/bin/python
EV=.venvs/eval/bin/python
run() {  # id params
  $L "B3 anonymize $1 (852 utts + target clustering, CPU ~40 min)" $PY -m shared.batch --system $1 \
     --entrypoint systems/b_km_private_knnvc/anonymize.py:anonymize --params "$2" 2>&1 \
     | grep -vE "Warn|warn|WeightNorm|fit_method" | tail -6
  $PY systems/b_common/card.py $1 > /dev/null
  $L "B3 eval $1 (~15 min)" $EV -m shared.eval.run --system $1 2>&1 \
     | grep -E "eer_ignorant\"|eer_lazy\"|\"cer\"|utmos\"|rho_f0|missing|Error|Traceback" | head -8
}
run b_km_private_knnvc '{"predictors": "km"}'
run b_km_private_knnvc_enpred '{"predictors": "en"}'
echo "B3 RUN QUEUE DONE"
