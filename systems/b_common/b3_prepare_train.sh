#!/bin/zsh
# B3 lock slot ③ (TASKS §6): resume training-data prep (finished clips are skipped), then train the Khmer predictors.
# Usage: nohup caffeinate -i systems/b_common/with_lock.sh "B3 prepare + train" systems/b_common/b3_prepare_train.sh > data/b_agent/logs/b3_prepare_train.log 2>&1 &
set -e
cd "$(dirname "$0")/../.."
.venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/prepare_data.py
.venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/train_predictors.py
