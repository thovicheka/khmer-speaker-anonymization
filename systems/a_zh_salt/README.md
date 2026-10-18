# a_zh_salt — SALT (kNN-VC with a random mix of 4 English speakers)

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey: `research/05` §2.9. Task A13 (P2).

## What it is
kNN-VC matching (§ a_en_knnvc), but against **several** target speakers at once: each input frame is
replaced by a weighted sum of its k-NN averages from 4 pool speakers. The weights come from
`softmax(randn)`, so the pseudo-speaker is a voice "between" four real people that matches nobody.

- Paper: Lv, Yao, Chen, Zhou, Lu, Xie, *SALT: Distinguishable Speaker Anonymization Through Latent Space Transformation*, ASRU 2023, [arXiv 2310.05051](https://arxiv.org/abs/2310.05051)
- Code: [BakerBunker/SALT](https://github.com/BakerBunker/SALT) @ `4616f3a` (2024-08-13). ⚠️ The repo has **no license file** (default: all rights reserved) [verify with authors before publishing outputs on the website]
- Weights + pool: [release 1.0.0](https://github.com/BakerBunker/SALT/releases/tag/1.0.0): `WavLM-Base.pt`, `base_g_02500000.pt` (prematched HiFi-GAN for WavLM-Base), `librispeech-pack.zip` = **20 LibriSpeech train-clean-100 speakers (12 F / 8 M), 8–11 min each**

## Settings (README quick start + web demo defaults)
`torch.hub.load(..., 'salt', pretrained=True, base=True)` (WavLM-Base) · all 20 packs added · per utterance
`get_random_speaker(speakers=4, preservation_factor=0)` → `interpolate(wav, mix, topk=4)` without chunking
(our clips are 2–8 s). A new mix per utterance, seeded with `hash(utt_id)` (Python `random` + torch);
mix weights are logged in `run_log.json`. Output loudness −16 dB (kNN-VC default). Deterministic (checked).

## Run
```bash
git clone https://github.com/BakerBunker/SALT data/a_agent/SALT && git -C data/a_agent/SALT checkout 4616f3af3dc55e4175ceaf821639e76399593c8e
cd data/a_agent/SALT/assets && curl -LO https://github.com/BakerBunker/SALT/releases/download/1.0.0/librispeech-pack.zip && unzip librispeech-pack.zip && rm librispeech-pack.zip && cd -
python3.12 -m venv .venvs/a_zh_salt && .venvs/a_zh_salt/bin/pip install -r systems/a_zh_salt/requirements.txt
.venvs/a_zh_salt/bin/python systems/a_zh_salt/run.py
```
Loading the 20 packs takes ~1 min.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, salt_dir=None)`: any sample rate in, 16 kHz mono out. Default `data/a_agent/SALT` (speaker packs in `assets/`, 1.7 GB; WavLM-Base + vocoder in the torch hub cache, 0.44 GB). Measured 2026-10-03 (M3 Pro CPU, 5 s 44.1 kHz stereo clip, run from another working directory): **cold 3.5 s (incl. model + pack load, packs in the OS file cache), warm 0.7 s** → `live_demo: true`. The first load after a reboot reads 1.7 GB from disk and took ~1 min earlier.

## Results
Harness v1.0, test split: EER ignorant 36.5 %, lazy 39.4 %, CER 30.8 % (original 7.6 %), UTMOS 2.64, ρF0 0.70, CPU RTF 0.144. Details: `research/05` §4.5.
