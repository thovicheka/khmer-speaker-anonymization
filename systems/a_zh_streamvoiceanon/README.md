# a_zh_streamvoiceanon — StreamVoiceAnon (codec language model), run as released

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2 (found in A0).

## What it is
StreamVoiceAnon is a **streaming** speaker anonymizer (Kuzmin, Liu, Lee, Chng; NTU Singapore, A*STAR, PolyU; **ICASSP 2026**, [arXiv 2601.13948](https://arxiv.org/abs/2601.13948)).
1. **Content tokenizer:** a causal ConvNeXt mel encoder distilled from an ASR model turns speech into 8,192-way "what was said" tokens, ~21.5 per second.
2. **Codec language model:** a dual autoregressive transformer generates codec tokens for the content, *continuing a reference voice prompt*. A delay of d frames lets it look slightly ahead.
3. **Anonymization:** (a) the reference prompt is made of **4 random strangers' utterances** (3 s each), and (b) the speaker embeddings that also steer the LM (CAM++ style vector, Spark-TTS timbre latents) are blurred: `emb' = α·emb + (1 − α)·noise`.
4. **Decoder:** Firefly-GAN codec → 44.1 kHz audio (we resample to 16 kHz).

- Code: [Plachtaa/StreamVoiceAnon](https://github.com/Plachtaa/StreamVoiceAnon) @ `201705182c045298225071481e7cd59d537e935e` (2026-06-23), Apache-2.0 (the VPC recipe in `anon/` is GPL-3.0, not used)
- Weights: [HF `Plachta/StreamVoiceAnon`](https://huggingface.co/Plachta/StreamVoiceAnon) @ `3684dff8e8706b306e6d1f0217a1f79968bbb966`, MIT (model card), 1.5 GB (`dual_ar_delay_0_8.pth`, `asr_s2s_bsq_8192_causal_down_whisper.pth`, `firefly-gan-vq-fsq-8x1024-21hz-generator.pth`, `campplus_cn_common.bin`, `spark_speaker_encoder.pth`)
- Training data: Emilia (multilingual in-the-wild speech; languages [verify]). `campplus_cn_common` is a Chinese CAM++ speaker model, hence origin "zh".

## Settings (paper §3.3 / Table 1) and our deviations
| Setting | Here | Paper |
|---|---|---|
| α (noise mixing) | **0.9** | 0.9 (main setting) |
| delay d | **2** frames | 2 |
| references | **vctk-4rnd**: 4 different random VCTK speakers, 1 random utterance each, random 3 s crop | headline: *cross-ds-4rnd* (1 utt each from VCTK, VoxCeleb1, CREMA-D, ESD). vctk-4rnd is the paper's VCTK-only variant. VoxCeleb1 / ESD need registration, so we use it. Table 1 reports **no numbers** for vctk-4rnd |
| reference pool | all VCTK speakers, ~6 utterances each: 700 evenly spaced rows of HF `sanchit-gandhi/vctk` @ `73ef4ee` (VCTK 0.92 silence-trimmed), fetched through the datasets-server `/rows` API, kept if ≥ 3 s after trimming → **359 references from 107 speakers (61 F), 1–7 per speaker, 51 MB** (`build_refs.py`, built 2026-10-03) | all of VCTK (110 speakers) |
| inference | offline `InferenceWrapper.infer` (whole utterance), released sampling defaults | streaming. The LM and the encoder are causal, so offline decoding should match streaming up to chunking effects [verify] |
| randomness | reference speakers, utterances, crop offsets and torch RNG (noise + sampling) seeded with hash(utt_id): a new pseudo-voice per utterance, reproducible | random |

Published result (LibriSpeech, VPC 2024 protocol, paper Table 1): WER 4.71 %, EER lazy-informed 47.72 %, semi-informed 18.98 % (cross-ds-4rnd, α 0.9, d 2).

## Why Colab/Kaggle
The released inference hard-codes `torch.autocast(device_type="cuda")`, `torch.cuda.Event` timers (streaming path) and bf16 KV caches. The README says "Full MacOS support is still under construction". So it needs a CUDA GPU.

## Run
```bash
# on the Mac (network only, no lock): VCTK reference pool (~700 single-utterance requests, ~50 min with HTTP 429 back-off, keeps 51 MB) + bundle (132 MB)
.venvs/eval/bin/python systems/a_zh_streamvoiceanon/build_refs.py          # resumable; any venv with numpy/scipy/soundfile
python3 systems/a_common/pack_colab.py a_zh_streamvoiceanon               # → data/a_agent/colab/a_zh_streamvoiceanon_bundle.zip
# on Colab/Kaggle: open systems/a_zh_streamvoiceanon/colab_streamvoiceanon.ipynb, GPU runtime, run all
#   (clones the code + downloads the weights at the pinned revisions, smoke test, full run, results zip)
# back on the Mac
unzip -o ~/Downloads/a_zh_streamvoiceanon_results.zip -d .
.venvs/eval/bin/python -m shared.eval.run --system a_zh_streamvoiceanon     # take .gpu.lock first
```
On any CUDA Linux machine (e.g. a CADT server), the same as the notebook: clone the code into `data/a_agent/StreamVoiceAnon` at the commit above, put the weights into its `pretrained_checkpoints/`, `pip install hydra-core==1.3.2 einops==0.8.0 einx vector-quantize-pytorch==1.14.24 munch==4.0.0 librosa soundfile scipy` next to a CUDA torch, then `python systems/a_zh_streamvoiceanon/run.py [--splits test]`.

Local venv `.venvs/a_zh_streamvoiceanon` (`requirements.txt`) exists only to check the wrapper on the Mac; it cannot run inference.

## Live use
`anonymize(in_wav, out_wav, utt_id=None, item=None, alpha=0.9, delay=2, sva_dir=None, refs_csv=None)`. CUDA only, so `live_demo: false` (not available in the Mac lab).

## Results
See `research/05` §4.7.
