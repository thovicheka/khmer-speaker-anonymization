# B2 — ASR → TTS cascade (maximum-privacy baseline)

Track B. Owner: AGENT-B. Idea: VPC 2024 baseline B3 (ASR + TTS), here with **Khmer** components only (`research/03` §2.2, family "asr-tts").

## What it does
1. [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) (Apache-2.0; trained on DDD only) turns the speech into Khmer text. It runs on CPU/fp32, because MPS/fp16 produced garbage (`shared/eval/models.py`).
2. [MMS-TTS-khm](https://huggingface.co/facebook/mms-tts-khm) (VITS, Meta MMS, **CC-BY-NC-4.0**, one voice) reads the text aloud. The input is raw Khmer script (`is_uroman: false`). VITS noise is seeded per utterance with `sha256(utt_id)`.

Only the words survive. Voice, pitch contour, rhythm, accent and emotion are all replaced, and **every speaker comes out with the same synthetic voice**. That is the privacy ceiling. The price is everything that is not text: ASR errors become permanent, prosody is lost (ρF0 is measured after DTW and is expected to be near 0), and naturalness is limited to that of the TTS.

## Evaluation caveat: circular CER
The harness ASR is also Qwen3-ASR-Khmer, so it re-reads its own transcripts spoken by a clean TTS voice. Errors in step 1 are measured, but the evaluator shares the system's biases. We therefore also report **`cer_alt`**, measured by an independent ASR, [seanghay/whisper-small-khmer-v2](https://huggingface.co/seanghay/whisper-small-khmer-v2) @ `1072fe2c`, on **iAny clips only**. That ASR was trained on OpenSLR (= SLR42), FLEURS and km-speech-corpus, so SLR42 would be leaky, but no Khmer ASR has seen iAny. Its own CER on original iAny audio is much higher than Qwen3's (it is a weaker model), so compare `cer_alt` with `cer_alt_original`, never with `cer`.

## Run
```bash
python3 -m venv .venvs/b_km_asr_tts && .venvs/b_km_asr_tts/bin/pip install -r systems/b_km_asr_tts/requirements.txt
.venvs/b_km_asr_tts/bin/python -m shared.batch --system b_km_asr_tts --entrypoint systems/b_km_asr_tts/anonymize.py:anonymize
.venvs/eval/bin/python -m shared.eval.run --system b_km_asr_tts --metrics asv,cer,mos,f0,demo,cer_alt
.venvs/eval/bin/python -m shared.eval.run --system original --metrics cer_alt     # reference for cer_alt
```
Per-clip ASR text is logged in `results/b_km_asr_tts/run_log.json` (`per_utt.asr_text`).

## License note
MMS-TTS is CC-BY-NC-4.0, so the outputs are for research and the demo site only, not for commercial use.

## Results
See `research/06_khmer_adaptation_methods.md` §B2.
