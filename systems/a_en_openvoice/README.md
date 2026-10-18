# a_en_openvoice — OpenVoice V2 tone-color converter to a random English voice

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Task A7 (P2). Survey card: `research/05` §2.7.

> **Status (2026-10-03): code ready, UNTESTED WITH WEIGHTS. Run on the Mac.** Written in a cloud session where the
> checkpoint could not be downloaded (Hugging Face is blocked there, and the official S3 zip no longer exists). What was
> checked there: the pinned environment installs and imports (Linux, Python 3.10); the released code path (model
> construction, `extract_se`, `convert`) runs end-to-end with **random weights** and a stand-in config through this
> wrapper (16 kHz mono out, deterministic per utterance); the wrapper's unit tests pass
> (`systems/a_common/tests/test_openvoice_wrapper.py`). Nothing is known yet about the real model on Khmer.

> **Update 2026-10-07 (Mac, AGENT-A): weights work, smoke test passed.** HF `myshell-ai/OpenVoiceV2` @ `f36e7ed`
> has `converter/{config.json, checkpoint.pth}` (131 MB) as expected. Env installed with `python -m pip install --no-deps -r requirements.txt`
> (uv is not on this Mac; pip bootstrapped with `ensurepip`). ffmpeg: instead of Homebrew, `pip install imageio-ffmpeg==0.6.0` and
> `ln -sf $(.venvs/a_en_openvoice/bin/python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())") .venvs/a_en_openvoice/bin/ffmpeg`,
> then run with `PATH=$PWD/.venvs/a_en_openvoice/bin:$PATH` (only needed to build the 40 target embeddings, now cached in
> `data/a_agent/openvoice_targets/se/`). 3 clips: CPU RTF 0.51 (with another job on the machine), `out_dur_ratio` 0.997–1.0.
> Full run + eval = LEAD lock slot ⑧ (queued, `systems/a_common/queue_slots.sh`).

## What it is
OpenVoice separates *what* is said and *how* it is said from the speaker's **tone color** (timbre). The tone-color
converter is a VITS-style flow model: it encodes the input spectrogram while removing the source speaker's tone-color
embedding, then decodes with a target speaker's embedding. Rhythm, intonation and accent come from the source.

- Paper: Qin, Zhao, Yu, Sun, *OpenVoice: Versatile Instant Voice Cloning*, [arXiv 2312.01479](https://arxiv.org/abs/2312.01479)
- Code: [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice) (MIT, V1 and V2) pinned @ `74a1d147b17a8c3092dd5430504bd83ef6c7eb23` (2025-04-19, the latest commit on `main` on 2026-10-03)
- Usage reference: [docs/USAGE.md](https://github.com/myshell-ai/OpenVoice/blob/main/docs/USAGE.md) ("The input speech audio of OpenVoice can be in **Any Language**") and [demo_part3.ipynb](https://github.com/myshell-ai/OpenVoice/blob/main/demo_part3.ipynb) (the V2 example)
- Weights: V2 converter `checkpoints_v2/converter/{config.json, checkpoint.pth}`.
  - The official link in USAGE.md, `https://myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip`, is **dead**: S3 returns `404 NoSuchBucket` ("The specified bucket does not exist"), checked 2026-10-03. The V1 zip `checkpoints_1226.zip` in the same bucket is gone too.
  - The authors' HF repo [myshell-ai/OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) hosts the same files under `converter/` (seen in search results and in [OpenVINO's OpenVoice notebook](https://docs.openvino.ai/2024/notebooks/openvoice-with-output.html), which downloads `converter/config.json` + `converter/checkpoint.pth` from it). Not opened by us: HF is blocked in the cloud session [verify on the Mac].

## Settings (as released) and anonymization choices
| | Here | Source |
|---|---|---|
| converter | V2 `checkpoints_v2/converter`, device `cuda:0` if available else `cpu` | demo_part3.ipynb |
| tau | 0.3 | `ToneColorConverter.convert` default (demo uses the default) |
| watermark | **on**, message `"default"` | released default. It cannot be switched off through the API: `ToneColorConverter(..., enable_watermark=False)` raises a TypeError (the kwarg is forwarded to a base `__init__` that does not accept it) |
| target embedding | `se_extractor.get_se(reference, converter, vad=True)` | demo_part3.ipynb |
| source embedding | `converter.extract_se([input clip])` on the whole clip | **our choice**: the demo converts TTS output whose embedding ships with the checkpoint. `get_se` (a wrapper around `extract_se`) cuts audio into ~10 s VAD segments and asserts `input audio is too short` below ~5 s of speech; our clips are 2–8 s |
| target pool + selection | the 40 LibriSpeech test-clean speakers (20 F / 20 M, CC-BY-4.0); one random speaker **per utterance** (any gender), RNG seeded with `hash(utt_id)` | **our choice** (OpenVoice is a VC tool and does not define one): the same rule and seed as A2 `a_en_knnvc` and A6 `a_zh_seedvc`, so every utterance gets the **same target speaker** in all three systems (unit-tested against `results/a_en_knnvc/run_log.json`) |
| target reference | first ~20 s of that speaker's test-clean speech (utterances in sorted order) | same rule as Seed-VC v1 |
| randomness | torch seeded per utterance with `hash(utt_id)` (the posterior encoder samples noise scaled by tau) | deterministic per clip |
| I/O | input loaded with `shared.io` (16 kHz mono, −25 dBFS) and written as a 16 kHz float WAV; `convert()` resamples it to the model rate with librosa; output resampled to 16 kHz | I/O only |

## Run (on the Mac)
```bash
# 1. code (gitignored) at the pinned commit
git clone https://github.com/myshell-ai/OpenVoice data/a_agent/OpenVoice && git -C data/a_agent/OpenVoice checkout 74a1d147b17a8c3092dd5430504bd83ef6c7eb23
# 2. env: Python 3.10 (numpy 1.22.0 has no wheels for >= 3.11), exact pins, no resolver (see the header of requirements.txt)
uv venv -p 3.10 .venvs/a_en_openvoice
uv pip install -p .venvs/a_en_openvoice/bin/python --no-deps -r systems/a_en_openvoice/requirements.txt
# 3. weights: the S3 zip is gone, use the authors' HF repo [verify the layout: converter/config.json + converter/checkpoint.pth]
.venvs/a_en_openvoice/bin/hf download myshell-ai/OpenVoiceV2 --local-dir data/a_agent/OpenVoice/checkpoints_v2
ls data/a_agent/OpenVoice/checkpoints_v2/converter          # expect: checkpoint.pth  config.json
# 4. runtime needs: the ffmpeg CLI (get_se reads the target reference with whisper.load_audio)
which ffmpeg || brew install ffmpeg
# 5. smoke test (3 clips, own output folder). The first run also downloads silero-vad (GitHub, torch.hub)
#    and the wavmark weights (HF M4869/WavMark), and builds the 40 target embeddings (data/a_agent/openvoice_targets/)
.venvs/a_en_openvoice/bin/python systems/a_en_openvoice/run.py --limit 3 --out /tmp/a_en_openvoice_smoke
# 6. full run (demo_v1 20 + eval_v1 832) + eval, under .gpu.lock
.venvs/a_en_openvoice/bin/python systems/a_en_openvoice/run.py
.venvs/eval/bin/python -m shared.eval.run --system a_en_openvoice
```
LibriSpeech test-clean is already in `data/a_agent/LibriSpeech` (A2). After the smoke test, listen to one output and
check `run_log.json` (`target`, `out_dur_ratio` ≈ 1.0) before the full run.

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, target=None, tau=0.3, openvoice_dir=None, librispeech_dir=None, target_dir=None)`: any sample
rate / channels in, 16 kHz mono out; model loaded lazily and cached. Without `utt_id` the target and the noise are seeded
from the audio content. Needs `data/a_agent/OpenVoice` (code + `checkpoints_v2`, size [verify]),
`data/a_agent/LibriSpeech` (357 MB) and the cached target embeddings in `data/a_agent/openvoice_targets/` (small).
`live_demo` stays `false` until a CPU timing on the Mac (random-weight smoke test in the cloud: 1.6 s for a 3 s clip on
2 CPU threads, which suggests it will qualify [verify with the real weights]).

## Expected behaviour on Khmer (hypotheses, not results)
- The converter has no text or phone model, so Khmer content should survive better than in Private kNN-VC (A4) [hypothesis].
- It keeps the source rhythm and intonation, which identify speakers (see `research/05` §2.4), and it was built for
  cloning, not anonymization: expect weaker privacy than kNN-VC against the lazy attacker [hypothesis].

## Files
`anonymize.py` (wrapper + target embeddings; the target rule itself is the shared `systems/a_common/targets.py`), `run.py` (batch run via `systems/a_common/runner.py`, builds the 40
target embeddings first), `requirements.txt` (pinned lock for macOS arm64, Python 3.10).

## License
OpenVoice V1 and V2: MIT, "Free for both commercial and research use" ([README](https://github.com/myshell-ai/OpenVoice#license)). LibriSpeech targets: CC-BY-4.0.
