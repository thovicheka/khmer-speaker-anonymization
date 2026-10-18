# a_zh_cosyvoice — CosyVoice-300M voice conversion to a random English voice

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Task A8 (P2). Survey card: `research/05` §2.8.

> **Update 2026-10-07 20:45 (Mac, AGENT-A): weights work, smoke test passed.** HF `FunAudioLLM/CosyVoice-300M` @ `24c4050`.
> The model load first failed: the frontend's `wetext` text normalizer calls ModelScope `snapshot_download("pengzhendong/wetext")`
> on every load, and ModelScope's anonymous revisions query now answers HTTP 403 ("Authentication token does not exist",
> modelscope 1.20). `anonymize._wetext_cache_first()` makes that call use the local cache first (`local_files_only=True`,
> network fallback if nothing is cached). An environment fix only: the normalizer handles TTS text and `inference_vc` never
> uses it. 3 clips (SLR42, CPU): RTF 6.9 (26–31 s per 3–6 s clip), out_dur_ratio 0.996–1.001; scratch check
> cos(orig, out) 0.14–0.35, CER 8–30 % vs 1–16 % on the originals (not a result). Full run = LEAD slot ⑩ (queued).
>
> *Earlier status (2026-10-03)*: code ready, untested with weights, run on the Mac. Written in a cloud session where Hugging Face
> and ModelScope are blocked. Checked there: the pinned environment installs and imports (Linux, Python 3.10, with torch
> 2.8.0 instead of the pinned 2.3.1); the release's VC model path (`CosyVoiceModel.tts` with VC inputs → flow matching →
> HiFT) runs end-to-end with **random weights** and the repo's training config as a stand-in; the wrapper's unit tests pass
> (`systems/a_common/tests/test_shared_targets.py`). Not checked: the real weights, the ONNX frontend (speech tokenizer,
> CAM++), anything about Khmer.

## What it is
CosyVoice 1.0 (Alibaba Tongyi) is a TTS system: text → LLM → supervised speech tokens → flow matching → mel → HiFT vocoder.
Its **voice-conversion mode** skips the text and the LLM: the source speech is turned into the same speech tokens (a speech
tokenizer trained for recognition, 25 Hz), and the flow-matching decoder re-generates the speech from those tokens,
conditioned on a **prompt** (reference voice): the prompt's tokens, mel features and CAM++ speaker embedding. Output 22.05 kHz.

- Paper: Du et al., *CosyVoice: A Scalable Multilingual Zero-shot Text-to-speech Synthesizer based on Supervised Semantic Tokens* ([PDF](https://funaudiollm.github.io/pdf/CosyVoice_v1.pdf); arXiv 2407.05407 [verify])
- Code: [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0; [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice) serves the same repo, identical README/requirements/LICENSE on 2026-10-03), pinned to the release tag **`v2.0` = `8555549e882236e6541748b1042d95693caa82ba`** (2025-07-07) + submodule `third_party/Matcha-TTS` @ `dd9105b34bf2be2230f4aa1e4769fb586a3c824e`
- Weights: **CosyVoice-300M**, [HF FunAudioLLM/CosyVoice-300M](https://huggingface.co/FunAudioLLM/CosyVoice-300M) or [ModelScope iic/CosyVoice-300M](https://www.modelscope.cn/models/iic/CosyVoice-300M) (files used: `cosyvoice.yaml`, `llm.pt`, `flow.pt`, `hift.pt`, `campplus.onnx`, `speech_tokenizer_v1.onnx`, `spk2info.pt`). License apache-2.0 per the HF card as shown in search results [verify on the Mac]; size [verify].

## Which model and which commit (as released)
- The roadmap lists VC only for CosyVoice 1.0: "25hz CosyVoice-300M voice conversion function" (main README, 2024/09; "25hz cosyvoice voice conversion model" in the v2.0 README), and the examples call `inference_vc` only on `CosyVoice-300M` (v2.0 README; `example.py` on main). `CosyVoice2` / `CosyVoice3` inherit `inference_vc` from the base class in code, but no README, example or roadmap item documents VC for them, so they are not "as released" for VC and are not used.
- **Tag v2.0, not main.** On main, commit `622a3a1` (2025-12-08, "use wav file rather than tensor") changed `_extract_speech_feat` to load the prompt at a fixed **24 kHz**. CosyVoice-300M runs at **22.05 kHz** (`sample_rate: 22050`), and v2.0 resampled the prompt to the model's own rate. That looks like a regression for the 300M model's VC/zero-shot path (inferred from the code, not run). v2.0 is the latest release tag and documents exactly the call we use.

## Settings and anonymization choices
| | Here | Source |
|---|---|---|
| model | `CosyVoice('pretrained_models/CosyVoice-300M', load_jit=False, load_trt=False, fp16=False)`; CUDA if available, else CPU (the release has no MPS path) | v2.0 README |
| call | `inference_vc(source_speech_16k, prompt_speech_16k, stream=False)`, speed 1.0 | v2.0 README "vc usage" |
| prompt (target voice) | a random LibriSpeech test-clean speaker per utterance (any gender), RNG seeded with `hash(utt_id)`; prompt = that speaker's first ~20 s of speech, loaded with the release's `load_wav(path, 16000)` | **our choice** (CosyVoice does not define one): `systems/a_common/targets.py`, the same rule and seed as A2 `a_en_knnvc`, A6 `a_zh_seedvc` and A7 `a_en_openvoice`, so every utterance gets the **same target speaker** in all four (unit-tested against A2's run log) |
| randomness | torch seeded per utterance (the flow decoder samples noise) | deterministic per clip |
| I/O | source = `shared.io`-loaded 16 kHz mono tensor (what `load_wav(path, 16000)` returns for a 16 kHz file); output 22.05 kHz → 16 kHz | I/O only |
| length | ≤ 30 s (the speech tokenizer asserts "do not support extract speech token for audio longer than 30s"); the wrapper raises a clear error beyond | release limit |

## Run (on the Mac)
```bash
# 1. code at the release tag + its submodule (gitignored)
git clone --recursive https://github.com/FunAudioLLM/CosyVoice data/a_agent/CosyVoice
git -C data/a_agent/CosyVoice checkout v2.0 && git -C data/a_agent/CosyVoice submodule update --init --recursive
git -C data/a_agent/CosyVoice rev-parse HEAD                          # expect 8555549e882236e6541748b1042d95693caa82ba
git -C data/a_agent/CosyVoice/third_party/Matcha-TTS rev-parse HEAD   # expect dd9105b34bf2be2230f4aa1e4769fb586a3c824e
# 2. env: Python 3.10, exact pins (resolved as of the release date), no resolver; see the header of requirements.txt
uv venv -p 3.10 .venvs/a_zh_cosyvoice
uv pip install -p .venvs/a_zh_cosyvoice/bin/python --no-deps --build-constraints <(echo 'setuptools<81') \
    -r systems/a_zh_cosyvoice/requirements.txt
# 3. weights (HF; ModelScope `iic/CosyVoice-300M` is the alternative), then record the revision for the system card
.venvs/a_zh_cosyvoice/bin/python -c "from huggingface_hub import snapshot_download as s; \
  print(s('FunAudioLLM/CosyVoice-300M', local_dir='data/a_agent/CosyVoice/pretrained_models/CosyVoice-300M'))"
.venvs/a_zh_cosyvoice/bin/python -c "from huggingface_hub import model_info; print(model_info('FunAudioLLM/CosyVoice-300M').sha)"
# 4. smoke test (3 clips, own output folder): listen to one, check run_log.json (target, out_dur_ratio ≈ 1.0)
.venvs/a_zh_cosyvoice/bin/python systems/a_zh_cosyvoice/run.py --limit 3 --out /tmp/a_zh_cosyvoice_smoke
# 5. demo + test split (579 utts, 2,146 s of audio) + eval, under .gpu.lock: ~3.5-4 h on CPU at RTF 6.9 (caffeinate + nohup)
.venvs/a_zh_cosyvoice/bin/python systems/a_zh_cosyvoice/run.py --splits test
.venvs/eval/bin/python -m shared.eval.run --system a_zh_cosyvoice
```
LibriSpeech test-clean is already in `data/a_agent/LibriSpeech` (A2). The 20 s prompts are cached in `data/a_agent/cosyvoice_refs/`.
First model load: the frontend tries `ttsfrd` (not installed → falls back to `wetext`, text normalization only, unused by VC).
`wetext` needs its FSTs in `~/.cache/modelscope/hub/pengzhendong/wetext` (downloaded once on 2026-10-07; a fresh machine needs
one successful ModelScope download first, which may now hit the same HTTP 403).

## Speed
Mac (Apple Silicon), CPU, release defaults: **RTF 6.9** on the 3-clip smoke test (2026-10-07), i.e. ~35 s for a 5 s clip,
so `live_demo` stays `false`. (Earlier cloud hint with random weights and the 50 Hz training config: 14.8 s for 3 s.)

## Expected behaviour on Khmer (hypotheses, not results)
- Content passes through CosyVoice's **supervised** speech tokenizer. The release's language tags are zh/en/ja/yue/ko (`<|zh|><|en|><|jp|><|yue|><|ko|>` in the v2.0 README), so Khmer is outside its training languages [verify the tokenizer's training data]: expect content loss (CER), possibly more than for WavLM-based kNN-VC.
- The source's own speaker embedding is never used, and rhythm comes from the source tokens (token rate), so privacy should resemble other zero-shot VC to a random target [hypothesis].

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, cosyvoice_dir=None, librispeech_dir=None, ref_dir=None)`: any sample rate / channels
in (≤ 30 s), 16 kHz mono out; model loaded lazily and cached; without `utt_id` the target and noise are seeded from the audio.

## Files
`anonymize.py` (wrapper), `run.py` (batch run via `systems/a_common/runner.py`), `requirements.txt` (pinned lock, macOS
arm64, Python 3.10). Target rule: `systems/a_common/targets.py`.

## License
Code Apache-2.0 ([LICENSE](https://github.com/FunAudioLLM/CosyVoice/blob/main/LICENSE)); CosyVoice-300M weights apache-2.0 per the HF card [verify]; LibriSpeech targets CC-BY-4.0.

## Disk note (2026-10-08)
`flow.decoder.estimator.fp32.onnx` (329 MB) was deleted from `pretrained_models/CosyVoice-300M/` to free disk space (LEAD OK, TASKS §6 06:05). It is read only by `load_trt` (TensorRT, CUDA only); A8 runs with `load_trt=False`, and the model loads without it (checked). To restore it: download `flow.decoder.estimator.fp32.onnx` from HF `FunAudioLLM/CosyVoice-300M` @ `24c4050`.
