# a_en_knnvc — kNN-VC with an English (LibriSpeech) target pool

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2.2.
Track B counterpart: `b_km_knnvc_kmpool` (B1, same model with a **Khmer** target pool), which is the comparison RQ3a needs.

## What it is
WavLM-Large (layer 6) encodes speech into one vector every 20 ms. Each input vector is replaced by the
mean of its **k = 4 nearest** vectors (cosine) from a target speaker's "matching set", and a HiFi-GAN
trained on prematched features turns the result into audio.

- Paper: Baas, van Niekerk, Kamper, *Voice Conversion With Just Nearest Neighbors*, Interspeech 2023, [arXiv 2305.18975](https://arxiv.org/abs/2305.18975)
- Code + weights: [bshall/knn-vc](https://github.com/bshall/knn-vc) (MIT), pinned to commit `c616845c4e309e24d5927f15adbdf277a3d65358` (2026-01-16); weights [release v0.1](https://github.com/bshall/knn-vc/releases/tag/v0.1) (`WavLM-Large.pt`, `prematch_g_02500000.pt`)
- All kNN-VC defaults unchanged: `prematched=True`, `topk=4`, layer 6, matching-set VAD trigger 7, output loudness −16 dB.

## Anonymization choices (kNN-VC does not define these)
| Choice | Value | Why |
|---|---|---|
| Target pool | LibriSpeech **test-clean**, 40 speakers (20 F / 20 M), [OpenSLR 12](https://www.openslr.org/12), CC-BY-4.0 | English, as the task requires; the kNN-VC paper's own test speakers; ~8 min each, and the README says quality saturates beyond 5 min |
| Target per … | **utterance**, uniform random over the 40 speakers (any gender), RNG seeded with `hash(utt_id)` | Same as VPC 2024 evaluation data (`anon_level_utt`, `anon_level_random_per_utt`) and A1. Same-gender selection is B1's experiment |
| Device | CPU | the official `torch.hub` loader forces CPU when CUDA is absent; we keep that (no MPS numerics) |

Per-clip targets are logged in `results/a_en_knnvc/run_log.json` (`target`, `target_gender`).

## Run
```bash
# data (gitignored): LibriSpeech test-clean + pinned kNN-VC code
mkdir -p data/a_agent && curl -L https://www.openslr.org/resources/12/test-clean.tar.gz | tar xz -C data/a_agent
git clone https://github.com/bshall/knn-vc data/a_agent/knn-vc && git -C data/a_agent/knn-vc checkout c616845c4e309e24d5927f15adbdf277a3d65358
# env
python3.12 -m venv .venvs/a_en_knnvc && .venvs/a_en_knnvc/bin/pip install -r systems/a_en_knnvc/requirements.txt
# run (first run downloads ~1.3 GB of weights and builds 40 matching sets, 3.4 GB, cached in data/a_agent/knnvc_pool_testclean/)
.venvs/a_en_knnvc/bin/python systems/a_en_knnvc/run.py               # demo_v1 + eval_v1
.venvs/a_en_knnvc/bin/python systems/a_en_knnvc/run.py --set demo_v1 --overwrite
```
Single file: `from anonymize import anonymize; anonymize("in.wav", "out.wav", target="1089")`.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, librispeech_dir=None, pool_dir=None)`: any sample rate / channels in, 16 kHz mono out. Without `utt_id` the target is seeded from the audio content. Defaults: LibriSpeech test-clean in `data/a_agent/LibriSpeech` (357 MB), cached matching sets in `data/a_agent/knnvc_pool_testclean` (3.4 GB for all 40 speakers; a missing one is built on first use, ~15 s CPU), kNN-VC code in `data/a_agent/knn-vc`, weights in the torch hub cache (~1.3 GB).
Measured 2026-10-03 (M3 Pro CPU, 5 s 44.1 kHz stereo clip, run from another working directory): **cold 12.5 s (model load), warm 2.0 s** → `live_demo: true`.

## Results
Harness v1.0, test split: EER ignorant 41.0%, lazy 43.3%, CER 27.6% (original 7.6%), UTMOS 2.52. Details: `research/05` §4.2.
