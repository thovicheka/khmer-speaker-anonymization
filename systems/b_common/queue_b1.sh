#!/bin/zsh
# B1 queue: anonymize (3 variants) → system card → full eval. Each step holds .gpu.lock separately.
cd "$(dirname "$0")/../.."
L=systems/b_common/with_lock.sh
PY=.venvs/b_km_knnvc_kmpool/bin/python
EV=.venvs/eval/bin/python
run() {  # id params
  $L "B1 anonymize $1 (852 utts, CPU ~20 min)" $PY -m shared.batch --system $1 \
     --entrypoint systems/b_km_knnvc_kmpool/anonymize.py:anonymize --params "$2" 2>&1 | grep -vE "Warn|WeightNorm" | tail -4
  $PY systems/b_common/card.py $1 > /dev/null
  $L "B1 eval $1 (~15 min, CPU+MPS)" $EV -m shared.eval.run --system $1 2>&1 \
     | grep -E "eer_ignorant\"|eer_lazy\"|\"cer\"|utmos\"|rho_f0|missing|Error|Traceback" | head -8
}
run b_km_knnvc_kmpool '{"pool": "km", "selection": "random"}'
run b_km_knnvc_kmpool_samegender '{"pool": "km", "selection": "same_gender"}'
run b_en_knnvc_samegender '{"pool": "en", "selection": "same_gender"}'
echo "B1 QUEUE DONE"
