# B6 — kNN-VC with a Khmer fine-tuned vocoder (RQ3c)

Track B. Owner: AGENT-B. **Baseline: B1 `b_km_knnvc_kmpool`.** Everything is identical except the vocoder: the same 17 Khmer DDD pool voices, k = 4, WavLM-Large layer 6, the same random target per utterance (seeded with `sha256(utt_id)`), and the same output level. So `shared.eval.compare b_km_knnvc_kmpool b_km_knnvc_vocft` isolates the vocoder.

Status 2026-11-12: **trained** (Colab T4, 2026-10-08, best step 5,000 of 8,000) and **evaluated** (Kali CPU, `kali_b6_eval.sh`): EER ignorant 44.65, lazy 48.05, semi 43.67, CER 23.51, UTMOS 2.27, ρF0 0.569. Paired vs. B1 (C6): no evidence of a difference. Details: `research/06` §4.6.
(Status 2026-10-03: code, notebook and tests done in a cloud session, synthetic data only.)

## Why it might help
kNN-VC's prematched HiFi-GAN was trained only on English (LibriSpeech train-clean-100 prematched features, 2.5 M updates; [README](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/README.md)). In B1, every Khmer frame is rebuilt from Khmer target frames and then vocoded by this English-trained vocoder, and CER is still 24.4 % (original 7.6 %). [hypothesis] Part of the remaining content loss is the vocoder rendering Khmer-specific sounds (`research/03` P2) badly, because it never saw them. Fine-tuning it on Khmer prematched features of the very voices it must render could cut CER. The effect on privacy could go either way: a more faithful target voice could raise or lower EER, so it is measured.

## Upstream check (raw.githubusercontent.com, kNN-VC @ `c616845`, 2026-10-03)
| Upstream piece | What it does | Used how |
|---|---|---|
| [`prematch_dataset.py`](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/prematch_dataset.py) | Pads each waveform with `320 − len % 320` zeros and takes WavLM-Large layer 6 (matching = synthesis layer). Each frame becomes the mean of its 4 nearest frames (cosine) among the **other utterances of the same LibriSpeech folder**. Saves fp16 `.pt` | **Same math, re-implemented** in `prematch.py`. The script itself hard-codes the LibriSpeech layout (`train-clean-100`/`dev-clean`, `*.flac`, pool = chapter folder). Our pool = the speaker's other clips |
| [`hifigan/train.py`](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/hifigan/train.py) | HiFi-GAN V1 training on precomputed features (`--fine_tuning` = read features from disk): AdamW 2e-4 (0.8, 0.99), lr × 0.999 per epoch, 45 × mel-L1 + MPD/MSD adversarial + feature matching, validation mel-L1 | **Update reproduced line by line** in `finetune.py`, with upstream modules imported unchanged. The script itself is not used, for the reasons in the list below |
| [`hifigan/meldataset.py`](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/hifigan/meldataset.py) `MelDataset`, `LogMelSpectrogram` | Pairs `audio_path` with `feat_path` (CSV) and takes random 22-frame / 7,040-sample crops: frame i ↔ samples [320 i, 320 i + 320). Target audio is not re-normalized when fine-tuning | **Imported unchanged** (pairing tested) |
| [`hifigan/config_v1_wavlm.json`](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/hifigan/config_v1_wavlm.json) | batch 16, segment 7,040, hop 320, 80 mels, seed 1234 | **Unchanged** |
| Release v0.1 | `prematch_g_02500000.pt` (generator, used by `hubconf.py`, also B1's vocoder) and `WavLM-Large.pt`. The README says full training checkpoints with optimizer states are also released | Generator = initialization. Full checkpoint **verified 2026-10-08** (GitHub API, release v0.1 assets): `prematch_do_02500000.pt`, 981,436,885 bytes (also `do_02500000.pt`, `g_02500000.pt`, `WavLM-Large.pt`); `prematch_g_02500000.pt` is 66,214,643 bytes, the same size as our cached copy. Its keys (`mpd`, `msd`, `optim_g`, `optim_d`, `steps`, `epoch`) match `hifigan/train.py:58-76`. So the notebook loads released discriminators + optimizers |

Why `finetune.py` wraps `train.py` instead of running it:
- `train.py` has no step limit.
- It resumes only from `g_*`/`do_*` pairs in its folder. Each `do_` holds both discriminators and both optimizers (~1 GB) and is rewritten every interval, which would fill Google Drive.
- It parses `--fp16` with `type=bool`, so the README's `--fp16 False` actually switches fp16 **on**.

Two further upstream quirks:
- `MelDataset` pads short feature tensors with `mel.size(2)` (the 1024 dim) instead of the frame count. We drop clips under 24 frames; all our clips are ≥ 3 s.
- Upstream shuffles the training list once with a fixed seed (same order every epoch). Kept as is.

## Data (disjoint from evaluation)
- **Speakers.** Only the **17 DDD target-pool speakers** of B1 (`data/b_agent/ddd_pool/pool.json`, role `target_pool_km` in `shared/sets/roles.csv`, `research/04` §F). `pack_bundle.py` refuses any other role and any `eval_v1` or `attacker_train_v1` speaker. These are exactly the voices the converter synthesizes at inference.
- **Planned amount: 5 h**, ≈ 17.6 min per speaker. Sources:
  - the speaker's B1 pool clips (~8 min each, already `shared.io`-processed);
  - more 3–15 s clips of the same speaker from DDD shards, in sentence_id order, processed exactly like `build_pool.py`.
- If a speaker has less audio in DDD, all of it is used. `bundle_info.json` records the real hours. `--no-download` uses the pool clips only (~2.3 h).
- **Split.** Per speaker, max(2, 5 %) of the clips (lowest `sha256(clip_id)`) are validation, the rest training.
- **Prematching.** The pool for every clip is all other clips of its speaker, as upstream.

## Pre-registered protocol (2026-10-03, before any B6 output existed)
- **Init:** released prematched generator. Released discriminators and optimizers if the full checkpoint is found, else fresh (recorded in `finetune_report.json`). Config unchanged.
- **Budget:** 20,000 updates at batch 16 (≈ 7.8 passes over 5 h of 0.44 s segments). The step budget is a choice, not tuned. Speed on a T4 has not been measured, so stopping earlier is allowed and recorded (`steps_done`).
- **Checkpoint choice:** lowest validation mel-L1 (upstream's validation metric, held-out DDD clips) among step 0 (= the released vocoder) and every 1,000 steps. No evaluation-set data is used for any choice. **If step 0 is best, B6 is not run.** The result is then "Khmer fine-tuning did not improve the vocoder on held-out Khmer speech", and `card_b6.py` refuses to write a card.
- **Report:**
  - test split once, full harness;
  - paired comparison vs. B1, `shared.eval.compare b_km_knnvc_kmpool b_km_knnvc_vocft` (primary: ΔCER; also ΔEER ignorant/lazy, UTMOS, ρF0);
  - later B7 `eer_semi` with the same protocol as every system.

## Files
| File | Where it runs | What |
|---|---|---|
| `pack_bundle.py` | Mac, `.venvs/eval` | selects/downloads the Khmer audio → `data/b_agent/vocft/` + bundle zip |
| `colab_b6_vocft.ipynb` | Colab/Kaggle GPU | clone kNN-VC @ c616845 → weights → smoke test → `prematch.py` → `finetune.py` → `b_km_knnvc_vocft_vocoder.zip` |
| `prematch.py` | GPU | prematched layer-6 features (resumable per speaker) |
| `finetune.py` | GPU | fine-tuning, `last.pt` resume, `best_g.pt`, `train_log.jsonl`, `finetune_report.json` |
| `anonymize.py` | Mac / lab, B1's venv | B1's anonymize with the fine-tuned generator (`checkpoint` param, default `data/b_agent/vocft/best_g.pt`, 66 MB) |
| `card_b6.py` | Mac | `results/b_km_knnvc_vocft/system.json` via `systems/b_common/card.py` (read-only) |
| `tests/` | `.venvs/eval` | 15 tests, see below |

## Steps
**1. Mac: pack** (network + CPU, ~10–40 min depending on shard downloads, not measured; no lock needed unless it runs long, TASKS §0)
```bash
.venvs/eval/bin/python systems/b_km_knnvc_vocft/pack_bundle.py            # --hours 5 (default); --no-download = pool clips only
# → data/b_agent/colab/b_km_knnvc_vocft_bundle.zip (FLAC, ~0.3 GB for 5 h [estimate])
```
**2. User: Colab/Kaggle GPU.** Copy the zip to Google Drive `MyDrive/khmer_anon/`. Open `systems/b_km_knnvc_vocft/colab_b6_vocft.ipynb` in Colab, choose a GPU runtime, and run all cells.
- Rerunning after a disconnect resumes the run.
- Drive needs ~4 GB: features ~1.8 GB fp16, `last.pt` ~1 GB, the released `prematch_do_02500000.pt` 0.98 GB, `best_g.pt` + released generator 66 MB each.
- Download `b_km_knnvc_vocft_vocoder.zip`.

**3. Mac: run + evaluate** (from the repo root; B1's venv; ~10 min run + ~15 min eval, estimated from B1's RTF 0.159)
```bash
unzip -o ~/Downloads/b_km_knnvc_vocft_vocoder.zip -d .                    # → data/b_agent/vocft/best_g.pt + report + logs
python3 -c "import json; r=json.load(open('data/b_agent/vocft/finetune_report.json')); print(r['best_step'], r['val_mel_l1_step0'], r['best_val_mel_l1'])"
#    best_step == 0 → stop here (pre-registered): record the result in research/06 §B6, set TASKS B6 ✅ "no gain"
ln -s b_km_knnvc_kmpool .venvs/b_km_knnvc_vocft                           # same deps as B1 (lab finds the venv by id)
L=systems/b_common/with_lock.sh
$L "B6 run" .venvs/b_km_knnvc_kmpool/bin/python -m shared.batch --system b_km_knnvc_vocft \
    --entrypoint systems/b_km_knnvc_vocft/anonymize.py:anonymize
python3 systems/b_km_knnvc_vocft/card_b6.py
$L "B6 eval" .venvs/eval/bin/python -m shared.eval.run --system b_km_knnvc_vocft
.venvs/eval/bin/python -m shared.eval.compare b_km_knnvc_kmpool b_km_knnvc_vocft > results/b_km_knnvc_vocft/compare_vs_b1.json
```
Lock slot: B6 is P2 and not in the lead's lock order. Ask the LEAD for a slot (`with_lock.sh` takes a free lock at once and could jump a queued slot).

## Tests (cloud, 2026-10-03)
`.venvs/eval/bin/python -m pytest systems/b_km_knnvc_vocft/tests -q` → 15 passed. They need the kNN-VC clone in `data/b_agent/knn-vc` and use random weights only. Covered:
- **pack_bundle:** speaker roles against the real `roles.csv` (eval speaker and non-pool role refused), the deterministic split, and the shard choice. End to end `--no-download` in a fake repo (manifest, split, zip contents; an eval speaker is refused).
- **prematch:** upstream padding, the cosine formula, own frames excluded with the top-4 mean against brute force, and frame count with the upstream WavLM class (frames = ⌊len/320⌋).
- **Dataset:** upstream `MelDataset` pairs frame i with samples [320 i, 320 i + 320).
- **finetune:** CPU run of 2 updates (logs, `best_g.pt`, `last.pt`, generator weights change), resume to step 3, and the released-discriminator path.
- **anonymize:** vocoder swap loads the checkpoint (output = reference generator, cached), and a missing checkpoint fails before any model loads.
- **card_b6:** the card has all TASKS §1.3 fields, and it refuses to write when step 0 was best.

## Review notes (AGENT-B, 2026-10-08, read-only check before the user's GPU run)
- **Release asset names.** The local clone's `hubconf.py` (@ c616845) names `prematch_g_02500000.pt`, `g_02500000.pt` and `WavLM-Large.pt` under `releases/download/v0.1/`. The upstream README says full training checkpoints "with optimizer states" are released, but it does not give their names. `train.py` saves discriminators + optimizers as `do_<8-digit steps>`, so `prematch_do_02500000.pt` (the notebook's guess) was plausible. **Resolved 2026-10-08:** the release's asset list (GitHub API) contains `prematch_do_02500000.pt` (981,436,885 bytes), so the notebook's name is right. Fine-tuning then starts from the released discriminators and optimizers. It continues at the released optimizer's learning rate (already decayed by the per-epoch ×0.999 schedule), as an upstream resume would; `train_log.jsonl` logs the `lr`.
- **Device on the Mac:** `hubconf.wavlm_large` falls back to CPU when CUDA is absent, so `prematch.py --device cpu` works for a local smoke test.
- **Disk note (2026-10-08, LEAD go):** the unpacked copy `data/b_agent/vocft/clips/` (292 MB) was deleted. It held exactly the 1,887 clips inside `data/b_agent/colab/b_km_knnvc_vocft_bundle.zip` (names and sizes checked; `unzip -t` OK). The zip stays for H8. The Mac-side B6 steps need only `best_g.pt`. Restore from the repo root: `unzip -o data/b_agent/colab/b_km_knnvc_vocft_bundle.zip "data/b_agent/vocft/clips/*" -d .`
- **Resume behaviour:** after a disconnect, `finetune.py` restores step, optimizers, schedulers and history from `last.pt` (written at every validation step). The epoch's batches start again from the first one, so a resumed run sees a slightly different batch sequence than an uninterrupted one. That does not affect the pre-registered rule (validation mel-L1 at fixed steps).

- **Local smoke test with the real bundle (2026-10-08 02:08, Mac CPU, `.venvs/eval`).** This is the notebook's smoke cell, with `--device cpu` and `--num_workers 0`, on the shipped zip (its own `prematch.py` / `finetune.py` / manifest), the cached released `prematch_g_02500000.pt` (sha256 `f924c763…`) and `WavLM-Large.pt`:
  - prematch, 2 speakers × 4 clips: 3,181 frames for 63.7 s, 11 s;
  - `finetune.py`: step-0 validation, then 3 updates at batch 4, ~8–14 s per update on CPU;
  - `best_g.pt` (66 MB), `last.pt` (1.05 GB) and the report were written;
  - `anonymize.py` (B1's venv) loaded that `best_g.pt` and converted one eval clip (2.33 s → 2.32 s, 16 kHz).
  So every step from the zip to a Mac output runs. The smoke-test validation values are not results (2 clips, 3 updates) and are not reported. Not covered: GPU speed (unmeasured) and loading the released `do_` checkpoint itself (0.98 GB, not downloaded on the Mac; its keys match upstream's save format).

## Limitations
- 17 speakers, ~5 h: the vocoder may overfit to them. That is acceptable here, because those are the only voices it must render. Validation uses held-out clips of the same speakers, not unseen speakers.
- DDD is read speech recorded in one setting. Evaluation audio (SLR42 studio, iAny phone) never passes through the vocoder directly, only as kNN-matched DDD frames.
- Fresh discriminators (if the released full checkpoint is unavailable) make early fine-tuning updates noisier. The step-0 baseline in the selection rule guards against a net loss.

## Evaluation on Colab (2026-11-10, after the Mac's data was lost)
The Mac that held B6's checkpoint and B1's caches lost its `data/` folder (PROGRESS 2026-11-05). B6's files were recovered from Google Drive and are in R2 (`checkpoints/b_km_knnvc_vocft/`, `datasets/b6_bundle/`). The evaluation now runs in **`colab_b6_eval.ipynb`**:
1. On Kali: `bash systems/b_km_knnvc_vocft/upload_colab_code.sh` (packs the committed code → R2 `runs/b_km_knnvc_vocft/colab/`).
2. In Colab (T4 runtime, R2 keys in Colab Secrets): Run all. Part A makes the test outputs on **CPU** (as B1's), Part B scores B6 and re-scores B1 (reproduce check + `shared.eval.compare b_km_knnvc_kmpool b_km_knnvc_vocft`), Part C trains B6's semi-informed attacker (attacker set anonymized on **GPU**, `KSA_KNNVC_DEVICE=cuda`), optional C2 does the same for B1 so ΔEER-semi is paired. Progress is kept on Drive (`MyDrive/khmer_anon/b6_eval/`).
3. Results come back as `runs/b_km_knnvc_vocft/colab/b6_results.zip` + `runs/b_km_knnvc_vocft/eval_audio/`.
