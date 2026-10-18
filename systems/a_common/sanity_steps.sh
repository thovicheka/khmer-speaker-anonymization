#!/bin/zsh
# A11 steps (research/05 §6), WITHOUT lock handling: called by run_queue.sh (id a11_sanity) inside a held lock.
# Runs A1 + A2 + A3 unchanged on the LibriSpeech dev-clean set, then scores original, A1, A2, A3 (ECAPA EER + Whisper WER).
# A3 a_en_sslsas added 2026-10-07 (research/05 §6: "A3 if done"; ~13 min).
cd "$(dirname "$0")/../.."
SET=data/a_agent/sanity_libri/utts.csv
# A3 needs speaker-level pseudo-voices for the LibriSpeech speakers (same official rule as on Khmer), else it would
# fall back to per-utterance live pseudo-voices and the lazy EER would not be comparable.
PSEUDO=data/a_agent/sslsas_pool/pseudo_libritts500_sanity_libri.json
[[ -f $PSEUDO ]] || .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py --set $SET --out $PSEUDO 2>&1 | tail -2
typeset -A EXTRA=(a_en_sslsas "--pseudo-path $PSEUDO")
for sid in a_en_mcadams a_en_knnvc a_en_sslsas; do
  HF_HUB_OFFLINE=1 .venvs/$sid/bin/python systems/$sid/run.py --set $SET --splits test --out results/a_sanity_libri/$sid ${=EXTRA[$sid]} 2>&1 \
    | grep --line-buffered -E "^\[|Done|Error|Traceback|utterances"
done
for sid in original a_en_mcadams a_en_knnvc a_en_sslsas; do
  echo "--- score $sid"
  .venvs/eval/bin/python -m systems.a_common.sanity_libri score --system $sid 2>&1 | grep -vE "Warning|warn\(" | tail -3
done
