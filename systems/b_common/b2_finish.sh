#!/bin/zsh
# B2 finish, run under ONE lock (lock order ①): card → full eval incl. cer_alt → cer_alt for the original row.
# Usage: caffeinate -i nohup systems/b_common/with_lock.sh "B2 eval" systems/b_common/b2_finish.sh > data/b_agent/logs/b2_eval.log 2>&1 &
set -e
cd "$(dirname "$0")/../.."
python3 systems/b_common/card.py b_km_asr_tts
.venvs/eval/bin/python -m shared.eval.run --system b_km_asr_tts --metrics asv,cer,mos,f0,demo,cer_alt
.venvs/eval/bin/python -m shared.eval.run --system original --metrics cer_alt
