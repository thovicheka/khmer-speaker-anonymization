# B3 — Private kNN-VC with Khmer phone + duration predictors (RQ3b, main contribution)

Track B. Owner: AGENT-B. Baseline: **A4 `a_en_private_knnvc`** (released English predictors, 4 LibriTTS targets).

## Why
[Private kNN-VC](https://arxiv.org/abs/2505.17584) (Franzreb et al., Interspeech 2025; [code](https://github.com/carlosfranzreb/private_knnvc), MIT) adds two privacy steps to kNN-VC:
1. **Rhythm anonymization.** Each phone's length becomes `0.7 × predicted + 0.3 × real` frames, so the speaker's own timing is mostly replaced.
2. **Phonetic-detail anonymization.** Each frame is replaced by the nearest of 16 k-means centres of the *same phone* in the target voice.

Both steps need a **phone predictor** (WavLM layer 24 → phone per 20 ms frame) and a **duration predictor** (phone → frames). The released ones are English: 41 SUPERB/LibriSpeech phones, durations from single-speaker LJSpeech. On Khmer, A4 measured **CER 113.6%** (original 7.6%) and UTMOS 1.23: the English phone guesses plus English rhythm destroy Khmer content. B3 replaces both predictors with Khmer ones.

## How (3 scripts)
| Step | Script | What |
|---|---|---|
| 1 | `prepare_data.py` | ≥ 5 h of DDD speech (9 shards, all 17 pool speakers; never evaluation speakers) → **frame-level Khmer phone labels** from [kfa](https://github.com/seanghay/kfa) @ `da7dbfb` (wav2vec2-CTC over Khmer phoneme symbols from a Phonetisaurus G2P). kfa's API only returns words; we use its CTC trellis path, which assigns every 20 ms frame (= WavLM's frame rate) to a phoneme token. 32 classes: SIL (word gaps), `.` (syllable break), 30 phoneme symbols. Plus WavLM-Large layer-24 features (MPS; identical to CPU within 1.5e-5 relative) |
| 2 | `train_predictors.py` | The authors' `ConvDecoder` and losses: phone predictor CE + CTC (lr 1e-4, 15 epochs), duration predictor MSE (lr 1e-3, 100 epochs). Held-out **speakers** `f-adt3-0001`, `m-adt4-0002` measure generalization (frame accuracy, phone error rate, duration MAE vs. a per-phone-mean baseline) |
| 3 | `anonymize.py` | The authors' WavLM, HiFi-GAN and `convert_vecs` unchanged, with the Khmer predictors, A4's settings (dur_w 0.7, 16 clusters, same-gender random target per utterance) and the **17-speaker Khmer DDD target pool** (B1) |

## Systems (fair comparison)
| System | Predictors | Targets | Isolates |
|---|---|---|---|
| `a_en_private_knnvc` (AGENT-A, A4) | English | 4 English LibriTTS | baseline |
| `b_km_private_knnvc_enpred` | English | 17 Khmer DDD | effect of the target pool |
| **`b_km_private_knnvc`** | **Khmer** | 17 Khmer DDD | **effect of the Khmer predictors** (vs. row above) |

## Run
```bash
python3 -m venv .venvs/b_km_private_knnvc && .venvs/b_km_private_knnvc/bin/pip install -r systems/b_km_private_knnvc/requirements.txt
git clone https://github.com/carlosfranzreb/private_knnvc data/b_agent/private_knnvc && git -C data/b_agent/private_knnvc checkout 39e7570834534ab7ee3e30a15047ee6ba67a9e9e
# + release v1.0.0 checkpoints.zip unzipped into data/b_agent/private_knnvc/ (or copied from AGENT-A's identical copy)
# needs the B1 pool (systems/b_km_knnvc_kmpool/build_pool.py) and data/raw/ddd/shard_index.csv
.venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/prepare_data.py       # ~40 min
# Disk note (2026-10-08, LEAD go): data/b_agent/pknn_train/feats24 (1.7 GB, WavLM layer-24 training features) was deleted.
# Inference (anonymize.py → data/b_agent/private_knnvc_km/) and the slot ⑪ v2 re-run never read it; only
# train_predictors.py and compare_predictors.py do. To retrain or re-compare, run prepare_data.py again first:
# it recomputes the missing feats24/<clip>.npy (labels/ and meta.csv are kept; DDD shards may be re-downloaded).
.venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/train_predictors.py   # MPS
for p in km en; do id=b_km_private_knnvc$([ $p = en ] && echo _enpred)
  .venvs/b_km_private_knnvc/bin/python -m shared.batch --system $id --entrypoint systems/b_km_private_knnvc/anonymize.py:anonymize --params "{\"predictors\": \"$p\"}"
  .venvs/b_km_private_knnvc/bin/python systems/b_common/card.py $id
  .venvs/eval/bin/python -m shared.eval.run --system $id
done
```
Outputs: `data/b_agent/private_knnvc_km/{phone_decoder_km.pt, duration_decoder_km.pt, train_report.json, target_feats_*pred/}`.

## Known limitations
- kfa's CTC alignment is peaky: final consonants often get 1–2 frames, so the "true" durations the duration predictor learns are approximate for codas.
- The kfa G2P writes some Khmer phonemes as two symbols (e.g. aspiration `kh`, long vowels), so a "phone" class is sometimes half a phoneme.
- The released `ConvDecoder.forward` is wrapped in `@torch.inference_mode()`; training uses `forward.__wrapped__` (same weights format).

## Results
See `research/06_khmer_adaptation_methods.md` §B3.
