# a_en_mcadams — VoicePrivacy 2024 baseline B2 (McAdams coefficient)

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2.1.

## What it is
Signal processing, no neural network, no training. Every 20 ms frame is modelled by an order-20 LPC
filter; the angle φ of each complex pole (≈ a formant) becomes φ^α with α ~ U(0.5, 0.9), which moves the
formants and changes the perceived voice. The excitation (residual) is kept, so pitch and rhythm stay.

- Paper: Patino et al., *Speaker anonymisation using the McAdams coefficient*, Interspeech 2021, [arXiv 2011.01130](https://arxiv.org/abs/2011.01130); VPC 2024 eval plan [arXiv 2404.02677](https://arxiv.org/abs/2404.02677)
- Code: `anonym_v2` copied **verbatim** from [VPC 2024 `anonymise_dir_mcadams_rand_seed.py`](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/anonymization/modules/mcadams/anonymise_dir_mcadams_rand_seed.py) (GPL-3.0). Diffed against the official file on 2026-10-02: identical.
- Settings: [configs/anon_mcadams.yaml](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/configs/anon_mcadams.yaml): `n_coeffs 20, winLengthinms 20, shiftLengthinms 10, mc_coeff 0.5–0.9, anon_level_utt` (unchanged in VPC 2026 Track 1).

## Run
```bash
python3.12 -m venv .venvs/a_en_mcadams
.venvs/a_en_mcadams/bin/pip install -r systems/a_en_mcadams/requirements.txt
.venvs/a_en_mcadams/bin/python systems/a_en_mcadams/run.py            # demo_v1 + eval_v1 → results/a_en_mcadams/
.venvs/a_en_mcadams/bin/python systems/a_en_mcadams/run.py --set demo_v1 --overwrite
```
Single file (live demo / website): `from anonymize import anonymize; anonymize("in.wav", "out.wav")`
(α is then seeded from the audio content; pass `mcadams=0.8` to fix it).

## Differences from the official pipeline (I/O only)
| | Official VPC 2024 | Here | Why |
|---|---|---|---|
| α per utterance | one RNG seeded with `hash("VPC2024")`, drawn in `wav.scp` order | RNG seeded with `hash(utt_id)` per utterance | the output of a clip must not depend on which other files are in the set (website, live demo) |
| Input | LibriSpeech wav as is | `shared.io.load_audio`: 16 kHz mono, RMS loudness −25 dBFS (AGENT-B's convention, identical for every system) | same input for all systems |
| Output level | peak-normalized to int16 full scale | peak-normalized to 0.95 | headroom; level does not affect EER/CER |

α values per clip are logged in `results/a_en_mcadams/run_log.json`.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, mcadams=None)`: any sample rate / channels in, 16 kHz mono out; no model files, CPU only, ~0.1 s for a 5 s clip → `live_demo: true`. Without `utt_id`, α is seeded from the audio content.

## Results
- 2026-10-02: 852 utterances (`demo_v1` 20 + `eval_v1` 832), Apple M3 Pro CPU, **RTF 0.014**. All outputs finite, 16 kHz, same duration as input.
- Harness v1.0, test split: EER ignorant 25.8%, lazy 20.9%, CER 38.4% (original 7.6%), UTMOS 1.64. CER depends strongly on α (α < 0.7 → 51–62%). Details: `research/05` §4.1.
- Published English reference: VPC 2026 Track 1 (LibriSpeech test, mixed-gender trials) lazy-informed EER 5.6%, semi-informed 3.7%, WER 1.8 → 9.1% ([results](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026/blob/main/results/track1/result_for_rank_mcadams)).
