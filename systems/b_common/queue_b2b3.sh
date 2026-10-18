#!/bin/zsh
# B2 + B3 queue. Each heavy step holds .gpu.lock separately (TASKS §0 rule 5).
cd "$(dirname "$0")/../.."
L=systems/b_common/with_lock.sh
EV=.venvs/eval/bin/python
F="Warn|warn|WeightNorm|pad_token|generation flags|autocast"
# ---- B2: ASR→TTS cascade
$L "B2 anonymize b_km_asr_tts (852 utts, CPU ~30 min)" .venvs/b_km_asr_tts/bin/python -m shared.batch \
   --system b_km_asr_tts --entrypoint systems/b_km_asr_tts/anonymize.py:anonymize 2>&1 | grep -vE "$F" | tail -4
$L "B2 eval b_km_asr_tts incl. cer_alt (~20 min)" $EV -m shared.eval.run --system b_km_asr_tts \
   --metrics asv,cer,mos,f0,demo,cer_alt 2>&1 | grep -E "eer_|\"cer|utmos\"|rho_f0|Error|Traceback" | head -12
$L "B2 cer_alt for original (~4 min)" $EV -m shared.eval.run --system original --metrics cer_alt 2>&1 | grep -E "cer_alt|Error"
# ---- B3: Khmer predictors
$L "B3 prepare data (DDD shards, kfa, WavLM-24 on MPS, ~40 min)" .venvs/b_km_private_knnvc/bin/python \
   systems/b_km_private_knnvc/prepare_data.py --shards 6 2>&1 | grep -vE "$F|it/s\]|s/it\]" | tail -25
$L "B3 train predictors (MPS, ~20 min)" .venvs/b_km_private_knnvc/bin/python \
   systems/b_km_private_knnvc/train_predictors.py 2>&1 | grep -vE "$F" | tail -30
echo "B2B3 QUEUE DONE"
