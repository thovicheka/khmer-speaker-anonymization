# a_zh_seedvc (v1) and a_zh_seedvc_v2anon (v2, anonymization-only) — Seed-VC as released

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2.6.
Both system IDs share this folder's `anonymize.py`; `systems/a_zh_seedvc_v2anon/` only re-exports `anonymize_v2anon`.

## What they are
- **v1** (`a_zh_seedvc`): Whisper-small encoder (content) → diffusion transformer (DiT, 25 steps) conditioned on a
  ~20 s reference of the target voice → BigVGAN (22.05 kHz). Zero-shot VC: we pick a **random LibriSpeech
  test-clean speaker per utterance** as the "pseudo-target" (same pool as A2).
- **v2** (`a_zh_seedvc_v2anon`): HuBERT-large (English Libri-Light, `facebook/hubert-large-ll60k`) + ASTRAL
  quantization → autoregressive model that regenerates rhythm/accent (`convert_style`) → DiT → BigVGAN. With
  **`anonymization_only=true`** the reference's prompt and style vector are zeroed inside the model
  ("anonymize source speech to an average voice", README).

- Paper (v1): Liu, *Zero-shot Voice Conversion with Diffusion Transformers*, [arXiv 2411.09943](https://arxiv.org/abs/2411.09943). v2 has no paper.
- Code: [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc) (GPL-3.0, **archived**), pinned @ `51383ef` (2025-04-20)
- Weights: [HF Plachta/Seed-VC](https://huggingface.co/Plachta/Seed-VC) (revision `257283f`), [Plachta/ASTRAL-quantization](https://huggingface.co/Plachta/ASTRAL-quantization) (`4a2e967`), `funasr/campplus`, `nvidia/bigvgan_v2_22khz_80band_256x`, `openai/whisper-small`, `facebook/hubert-large-ll60k`

## Settings (README examples, unchanged)
| | v1 | v2 |
|---|---|---|
| diffusion steps | 25 | 25 |
| CFG | inference_cfg_rate 0.7 | intelligibility 0.7, similarity 0.7 |
| other | length_adjust 1.0, f0_condition False | convert_style true, anonymization_only true, top_p 0.9, temperature 1.0, repetition_penalty 1.0 |
| reference | random LibriSpeech test-clean speaker per utterance (seeded by `utt_id`), first ~20 s of that speaker | fixed (LibriSpeech 1089, ~20 s), zeroed inside the model |
| randomness | torch/NumPy seeded with `hash(utt_id)` per utterance → deterministic (checked) | same |

## Deviations needed to run on a Mac (device / I/O only, no model change)
1. **torch 2.5.1** instead of the pinned 2.4.0: 2.4.0 raises "unsupported autocast device_type 'mps'" (the repo's `requirements-mac.txt` itself asks for a torch nightly).
2. **BigVGAN vocoder on CPU** (`_CPUVocoder`): MPS rejects its anti-aliasing `conv_transpose1d` ("Output channels > 65536 not supported at the MPS device"), and `PYTORCH_ENABLE_MPS_FALLBACK=1` does not help because the kernel exists but refuses the shape.
3. **v2 MP3 preview skipped** (`_NoMP3`): the anonymization path exists only in `convert_voice_with_streaming`; with `stream_output=False` that function drops the audio (returns `None`), so we stream like the official `inference_v2.py`, which MP3-encodes every chunk for the GUI via pydub/ffmpeg. We stub that encoder; the waveform is returned separately.
4. Input written as a 16 kHz WAV after `shared.io` loading; 22.05 kHz output resampled to 16 kHz.

## Speed (Apple M3 Pro, idle machine, one 6.3 s clip)
v1: 39 s (RTF ≈ 6.2) · v2: 45 s (RTF ≈ 7.1). The DiT takes ~1 s per diffusion step on MPS; CPU-only is slower still.
⇒ eval_v1 test split (559 utts, ~34 min of audio) ≈ 4 h per system locally. A CUDA GPU (Kaggle/Colab) should be far faster.

## Run
```bash
git clone https://github.com/Plachtaa/seed-vc data/a_agent/seed-vc && git -C data/a_agent/seed-vc checkout 51383efd921027683c89e5348211d93ff12ac2a8
/opt/homebrew/bin/python3.11 -m venv .venvs/a_zh_seedvc && .venvs/a_zh_seedvc/bin/pip install -r systems/a_zh_seedvc/requirements.txt
.venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc/run.py --set demo_v1                     # website clips
.venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc/run.py --splits test                    # demo + test split (for metrics)
.venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc_v2anon/run.py --splits test
```
The first run downloads ~3 GB of weights (to `data/a_agent/seed-vc/checkpoints/` and `~/.cache/huggingface`). If a download stalls, set `HF_HUB_DOWNLOAD_TIMEOUT=60` and retry.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, seedvc_dir=None, librispeech_dir=None)` (v1) and `systems/a_zh_seedvc_v2anon/anonymize.py:anonymize` (v2): any sample rate in, 16 kHz mono out. `.venvs/a_zh_seedvc_v2anon` is a symlink to `.venvs/a_zh_seedvc`. **`live_demo: false`**: ~40 s per 6 s clip on MPS, slower on CPU.

## Results
See `research/05` §4.4.

## Disk note (2026-10-08): do not delete the 44 kHz model or RMVPE
Seed-VC v1 never *uses* `DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema.pth` (HF `Plachta/Seed-VC` @ `257283f`, 821 MB) or `rmvpe.pt` (HF `lj1995/VoiceConversionWebUI` @ `e6d0c1a`, 181 MB), because we use the whisper-small model with `f0_condition=False`. But the authors' `SeedVCWrapper.__init__` (`seed_vc_wrapper.py` lines 93 and 144) **loads both on construction**, so v1 fails offline without them. Keep them while v1 (slot ⑫) or the website lab may run it.
