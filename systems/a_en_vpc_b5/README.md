# a_en_vpc_b5 — VoicePrivacy baseline B5 (English ASR bottleneck + VQ + HiFi-GAN)

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Task A10 (P2). Survey card: `research/05` §2.11.

> **Status (2026-10-03): code ready, UNTESTED WITH WEIGHTS. Run on the Mac.** Written in a cloud session where GitHub
> release downloads (the weights) are blocked. Checked there: the pinned environment installs (Linux, Python 3.12 instead
> of 3.11); SA-toolkit @ `22c298e` imports (satools + the B5 model definitions); satools' YAAPT F0 runs; the wrapper's unit
> tests pass (`systems/a_common/tests/test_vpc_b5_wrapper.py`). Not checked: the release weights, the model itself,
> anything about Khmer.

## What it is
Three streams go into a HiFi-GAN vocoder ([VPC 2024 README](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/README.md), [arXiv 2308.04455](https://arxiv.org/abs/2308.04455)):
1. **Content:** bottleneck features of an **English** ASR model (wav2vec2-large front end + TDNN-F, trained for LibriSpeech ASR), **vector-quantized to 48 codes** (the "vq_48" in the tag), which removes most speaker detail.
2. **Pitch:** the original F0 (YAAPT), unchanged.
3. **Speaker:** a **one-hot** vector of one of the vocoder's training speakers (LibriTTS; 247 classes per a comment in the VPC module [verify]).

- VPC 2024: [`configs/anon_asrbn.yaml`](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/configs/anon_asrbn.yaml) (`model_tag_version: "hifigan_bn_tdnnf_wav2vec2_vq_48_v1" # This is B5`; B6 = `hifigan_bn_tdnnf_600h_vq_48_v1`), code [`anonymization/modules/asrbn/anonymise_dir.py`](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/anonymization/modules/asrbn/anonymise_dir.py) (GPL-3.0)
- VPC 2026 Track 1 uses the same B5: [`configs/track1/anon_asrbn.yaml`](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026/blob/main/configs/track1/anon_asrbn.yaml); the module differs only in `exit_if_new_version=False`
- Model code + weights: [deep-privacy/SA-toolkit](https://github.com/deep-privacy/SA-toolkit) (Apache-2.0), loaded via `torch.hub.load("deep-privacy/SA-toolkit", "anonymization", tag_version=...)` → `satools.infer_helper.load_model("https://github.com/deep-privacy/SA-toolkit/releases/download/<tag>/final.pt")`. The release tags `hifigan_bn_tdnnf_wav2vec2_vq_48_v1` and `bn_tdnnf_wav2vec2_vq_48_v1` exist (checked with `git ls-remote --tags`, 2026-10-03); the release assets themselves could not be opened from the cloud [verify on the Mac].

## Settings (as released) and deviations
| | Here | Release (VPC config / module) |
|---|---|---|
| model | `hifigan_bn_tdnnf_wav2vec2_vq_48_v1` (B5) | same |
| target speaker | `anon_level_random_per_utt`: one of the model's own training speakers per utterance, uniform; `random.Random(hash(utt_id))` | same rule with Python's **unseeded** global `random` (not reproducible) |
| F0 | `model.get_f0(Wav(audio))` → `model.set_f0` → `model.convert(audio, target=[spk])` | same calls |
| batch | 1 utterance | 8, zero-padded to the longest in the batch |
| device | CPU unless CUDA | config `device: "cuda"` (module default `"cpu"`) |
| code loading | the same `load_model(url)` call, from a pinned clone (`data/a_agent/SA-toolkit` @ `22c298e`) | `torch.hub` of SA-toolkit's moving `master` |
| I/O | `shared.io` input (16 kHz mono); output trimmed to the input length (as the module) and written as 16 kHz PCM16 | 16 kHz LibriSpeech/IEMOCAP in, `torchaudio.save` PCM16 out |

The target pool is the model's own (one-hot classes), so A10 does **not** use the shared LibriSpeech test-clean target rule of A2/A6/A7/A8.

## Published results (English, LibriSpeech test; from the official result files)
| Source | Attacker | EER % | WER % (orig → anon) |
|---|---|---|---|
| [VPC 2024 B5](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/results/result_for_rank_asrbn_hifigan_bn_tdnnf_wav2vec2_vq_48_v1) | `ASV_eval^anon` (semi-informed), f / m | 33.9 / 34.7 | 1.84 → 4.37 |
| [VPC 2024 B6](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/results/result_for_rank_asrbn_hifigan_bn_tdnnf_600h_vq_48_v1) | `ASV_eval^anon`, f / m | 21.1 / 21.1 | 1.84 → 9.09 |
| [VPC 2026 Track 1 B5](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026/blob/main/results/track1/result_for_rank_asrbn_hifigan_bn_tdnnf_wav2vec2_vq_48_v1) | `ASV_eval` (lazy) / `ASV_eval^anon` (semi), mixed-gender | 25.7 / 17.1 | 1.84 → 4.53 |

## Hypothesis for Khmer (not a result)
The content stream is an **English** ASR bottleneck squeezed into 48 codes. We expect it to **destroy much of the Khmer
content** (high CER), for the same reason A4 Private kNN-VC's English phone model did (A4: CER **113.6 %** on Khmer vs
7.6 % for the original, `research/05` §4.3). Privacy may still be high, because the speaker stream is a one-hot English
voice. To be tested by running it.

> **Update 2026-10-07 (Mac, AGENT-A): weights work, smoke test passed.** No uv on this Mac: `/opt/homebrew/bin/python3.11 -m venv .venvs/a_en_vpc_b5`
> + `pip install --no-deps -r requirements.txt`. torch.hub's download of `final.pt` (1.37 GB) stalled; finish it with
> `curl -L -C - -o ~/.cache/torch/hub/checkpoints/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt <release URL>`. 3 Khmer clips: CPU RTF 0.23.
> English check (2 LibriSpeech clips, Whisper-small) is intelligible; the 3 Khmer clips are not (CER 81–167 %). `research/05` §2.11.

## Run (on the Mac)
```bash
# 1. SA-toolkit at the pinned commit (gitignored); the model code is loaded from here
git clone https://github.com/deep-privacy/SA-toolkit data/a_agent/SA-toolkit && git -C data/a_agent/SA-toolkit checkout 22c298edfa3ef92accf347053cd00826702a2c0d
# 2. env: Python 3.11 + torch 2.8.0 (VPC 2026's install), exact pins
uv venv -p 3.11 .venvs/a_en_vpc_b5
uv pip install -p .venvs/a_en_vpc_b5/bin/python --no-deps -r systems/a_en_vpc_b5/requirements.txt
# 3. smoke test (3 clips, own output folder). The first run downloads from GitHub releases: final.pt into
#    ~/.cache/torch/hub/checkpoints/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/ (size [verify]) and the BN extractor's conf.pt into the clone
.venvs/a_en_vpc_b5/bin/python systems/a_en_vpc_b5/run.py --limit 3 --out /tmp/a_en_vpc_b5_smoke
# 4. listen to one output, check run_log.json (target in the model's speaker list), time it; then the full run + eval under .gpu.lock
.venvs/a_en_vpc_b5/bin/python systems/a_en_vpc_b5/run.py
.venvs/eval/bin/python -m shared.eval.run --system a_en_vpc_b5
```
Offline alternative for step 3: download `final.pt` from the [release](https://github.com/deep-privacy/SA-toolkit/releases/tag/hifigan_bn_tdnnf_wav2vec2_vq_48_v1) yourself and pass `weights=<path>` to `anonymize()`.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, tag=TAG_B5, weights=None, sa_dir=None)`: any sample rate / channels in, 16 kHz
mono out; model loaded lazily and cached per tag. Without `utt_id` the target is seeded from the audio. CPU speed unknown:
`live_demo` stays `false` until timed on the Mac.

## Observation from the cloud check (not a result)
On synthetic harmonic test tones, satools' YAAPT (with B5's options) returned about half the true F0 (140 → 69.9 Hz,
220 → 109.6 Hz). The model was trained and runs with this same tracker, so this does not change "as released". We did not
check it on real speech [verify].

## Files
`anonymize.py` (wrapper, target selection), `run.py` (batch run via `systems/a_common/runner.py`), `requirements.txt`
(pinned lock, macOS arm64, Python 3.11).

## License
VPC pipeline code GPL-3.0 ([LICENSE](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/LICENSE)); SA-toolkit code Apache-2.0 ([LICENSE](https://github.com/deep-privacy/SA-toolkit/blob/master/LICENSE)); weights: no separate license found in the repo [verify on the release page].
