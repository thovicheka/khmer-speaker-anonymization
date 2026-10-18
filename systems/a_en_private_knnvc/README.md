# a_en_private_knnvc — Private kNN-VC as released (English phone + duration models)

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2.4.
**This is the baseline for Track B's main contribution** (B3 `b_km_private_knnvc`: Khmer phone durations).

## What it is
kNN-VC plus two privacy steps:
1. a **phone predictor** (on WavLM layer 24) segments the input into phones; a **duration predictor** gives
   each phone an "average" length, mixed with the real one: `0.7 · predicted + 0.3 · real`. Rhythm no longer
   follows the speaker;
2. each target speaker's frames are grouped per phone and reduced to **16 k-means centroids**, which removes
   some of the target's phonetic variation. Each input frame (WavLM layer 6) is replaced by the most similar
   centroid of the same phone, then HiFi-GAN vocodes.

- Paper: Franzreb, Das, Polzehl, Möller, *Private kNN-VC: Interpretable Anonymization of Converted Speech*, Interspeech 2025, [arXiv 2505.17584](https://arxiv.org/abs/2505.17584)
- Code: [carlosfranzreb/private_knnvc](https://github.com/carlosfranzreb/private_knnvc) (MIT) @ `39e7570` (2026-03-11): we call the authors' self-contained `demo_model.Converter` unchanged
- Weights: [release v1.0.0](https://github.com/carlosfranzreb/private_knnvc/releases/tag/v1.0.0): `checkpoints.zip` (810 MB: WavLM-Large, phone + duration decoders, HiFi-GAN) and `target_feats.zip` (367 MB: 4 LibriTTS target speakers)

## Settings (= the authors' VPC 2024 reproduction config `vpc2024/spane_cfg.yaml`)
| Parameter | Value |
|---|---|
| duration_prediction_weight | 0.7 |
| n_phone_clusters | 16 |
| targets | the 4 released LibriTTS speakers: 7585 F, 6967 F, 6077 M, 517 M |
| target selection | random per utterance (`consistent_targets: false`), **same gender** as the source (`gender_conversion: same`); we seed it with `hash(utt_id)` |
| seed | 0 (we seed NumPy before the k-means clustering, which upstream leaves unseeded) |

⚠️ The repo's other config, `private_knnvc/config.yaml`, says `n_phone_clusters: 8`. We follow the newer, explicit reproduction config (16). The published table (`vpc_results.csv`) has both: on English (VPC 2024 LibriSpeech test, as published by the authors), **7-16 same-gender: WER 5.0%, EER 48.7%**; 7-16 random-gender: EER 23.6%; 7-8 same-gender: WER 5.7%, EER 48.5%.

Source gender comes from the manifest (`gender` column). Without it (live demo), any of the 4 targets is drawn.

## What to expect on Khmer
The phone predictor knows only **English phones** (`private_knnvc/phone_lexicon.txt`, trained on LibriSpeech). On Khmer it outputs English phone guesses, so (a) durations are "anonymized" for the wrong units and (b) each frame is matched only against target frames of the *guessed* English phone. Both may hurt Khmer intelligibility (CER). Output duration differs from the input by design (`out_dur_ratio` per clip in `run_log.json`).

## Run
```bash
git clone https://github.com/carlosfranzreb/private_knnvc data/a_agent/private_knnvc
git -C data/a_agent/private_knnvc checkout 39e7570834534ab7ee3e30a15047ee6ba67a9e9e
cd data/a_agent/private_knnvc && for f in checkpoints target_feats; do
  curl -LO https://github.com/carlosfranzreb/private_knnvc/releases/download/v1.0.0/$f.zip && unzip $f.zip && rm $f.zip; done; cd -
python3.12 -m venv .venvs/a_en_private_knnvc
.venvs/a_en_private_knnvc/bin/pip install -r systems/a_en_private_knnvc/requirements.txt
.venvs/a_en_private_knnvc/bin/python systems/a_en_private_knnvc/run.py      # demo_v1 + eval_v1
```
Model loading + clustering the 4 targets takes ~30 s (CPU).

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, gender=None, pknnvc_dir=None)`: any sample rate / channels in, 16 kHz mono out. Without gender, any of the 4 targets is drawn; without `utt_id` the draw is seeded from the audio content. Default assets: `data/a_agent/private_knnvc` (~2.3 GB: checkpoints 1.3 GB + target features 0.4 GB + code). Model loading briefly changes the working directory (the authors' code uses relative paths), so load it from one thread.
Measured 2026-10-03 (M3 Pro CPU, 5 s 44.1 kHz stereo clip): **cold 12.3 s, warm 1.4 s** → `live_demo: true`.

## Results
Harness v1.0, test split: EER ignorant 47.9%, lazy 48.4%, but **CER 113.6%** (original 7.6%): Khmer content destroyed. The same wrapper gives 6.3% WER on English LibriSpeech (Whisper-small), so this is a Khmer failure, not a wrapper bug. Details: `research/05` §4.3.

## Disk note (2026-10-08)
`data/a_agent/private_knnvc/checkpoints/WavLM-Large.pt` is now a **hard link** to `~/.cache/torch/hub/checkpoints/WavLM-Large.pt` (same bytes, md5 `c3813bfe66fa1624e66b589ffd1e3429`; saves 1.26 GB). Nothing changes for the code; if the torch cache is cleared, the file survives at this path.
