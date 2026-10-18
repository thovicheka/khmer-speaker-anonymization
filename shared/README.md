# shared/: data sets, I/O and evaluation harness

Owners since 2026-10-07: `sets/` + `data_prep/` = AGENT-D; `eval/`, `io.py`, `batch.py`, `tests/`, this README = AGENT-E (TASKS.md roster). Evaluation chapter: `research/08_evaluation.md`.

Three steps take any system from code to a leaderboard row.

## 1. Run your system on the shared sets (in the system's own venv)
```bash
.venvs/<id>/bin/python -m shared.batch --system <id> --entrypoint systems/<id>/anonymize.py:anonymize \
    [--params '{"k": 4}'] [--limit 3]          # --limit = smoke test
```
Your function: `def anonymize(in_wav: str, out_wav: str, **params) -> None`. Add a parameter named `utt` to receive the manifest row (`speaker`, `gender`, …), e.g. for speaker-level or same-gender target selection. A parameter named `item` (the Track A runner's convention) receives the same row.
Outputs:
- `results/<id>/audio/<utt_id>.wav`: 20 demo clips (website)
- `results/<id>/eval_audio/<utt_id>.wav`: 832 eval utterances (enrollment + trials, dev + test, 50 min)
- `results/<id>/run_log.json`: timing → copy `rtf` into your `system.json`

`shared.batch` needs only numpy, scipy and soundfile. If you don't use it, write the same files yourself.

## 2. Evaluate (in `.venvs/eval`)
```bash
.venvs/eval/bin/python -m shared.eval.run --system <id>                 # test split, all metrics (~15 min on M3 Pro CPU/MPS)
.venvs/eval/bin/python -m shared.eval.run --system <id> --splits dev    # tuning: use dev, never test
.venvs/eval/bin/python -m shared.eval.run --system <id> --metrics asv,demo   # fast (<1 min): privacy only
```
Writes `results/<id>/metrics.json` (contract in `TASKS.md` §1.4, plus `details` and `harness`). Features are cached in `results/<id>/eval_cache/` (self-gitignored), so reruns only recompute changed files. A full eval takes > 2 min, so follow the `.gpu.lock` rule.
```bash
.venvs/eval/bin/python -m shared.eval.compare <id_A> <id_B> [--split test] [--allow-partial]   # paired ΔEER/ΔCER, speaker-bootstrap CIs (from the caches); stops if a system lacks utterances unless --allow-partial (then: common coverage, run.py's rule)
# B7 semi-informed attacker: anonymize the attacker set in the system's venv, then fine-tune + score (eer_semi)
.venvs/<id>/bin/python -m shared.batch --system <id> --entrypoint <entrypoint> [--params ...] --sets attacker_train_v1
.venvs/eval/bin/python -m shared.eval.attacker --system <id> [--train-set attacker_train_v1]
.venvs/eval/bin/python -m shared.eval.attacker --system original --smoke   # tiny check: 20 spk, 1 epoch, dev, writes no metrics
# E3/E4 reports (no model runs, < 2 min CPU): shared/eval/reports/
.venvs/eval/bin/python -m shared.eval.audit               # every results/ row comparable? fresh? ties? set fingerprints
.venvs/eval/bin/python -m shared.eval.leaderboard         # master table + pre-registered comparisons (research/08 §5)
.venvs/eval/bin/python -m shared.eval.sensitivity_gender  # indicative EERs with corrected SLR42 gender labels
.venvs/eval/bin/python -m pytest shared/tests -q          # tests on synthetic data (no data/, no weights, no network)
```
The attacker-set run writes audio and its log to `data/attacker/anon/<id>/`. It never touches `results/<id>/run_log.json`, so it also works for Track A systems.

| Key | Meaning | Tool |
|---|---|---|
| `eer_ignorant` (%) | attacker enrolls on **original** voices, tests on anonymized | ECAPA-TDNN, [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), cosine |
| `eer_lazy` (%) | attacker anonymizes the enrollment with the same system | same |
| `eer_semi` | attacker fine-tuned on anonymized speech of other speakers | `eval/attacker.py` (B7; null until it has run for that system) |
| `eer_ci95` | 95% CI, bootstrap over **speakers** (1000×) | |
| `cer` / `cer_original` (%) | content kept? Space- and punctuation-insensitive corpus CER on 430 test utts | [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer), CPU fp32 |
| `utmos` / `utmos_original` | naturalness proxy (English-trained) on 5 trial utts × 43 speakers = 215 | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2), MPS, seeded |
| `rho_f0` | pitch-contour preservation, Pearson on frames voiced in both; DTW if durations differ by > 5% | pyworld DIO + StoneMask |
| `demo_similarity` | ECAPA cosine(original, anonymized) per demo clip (lower = better hidden) | ECAPA |

Headline EERs use **same-gender** trials (VPC convention), pooled over genders. `details.test.asv.*` has per-gender values and the all-trials EER.

## 3. Reference row
`results/original/` = no anonymization (`--system original` reads the clean clips directly).

## Files
| Path | Purpose |
|---|---|
| `io.py` | `load_audio` (→ 16 kHz mono float32, optional trim + loudness norm), `save_audio`, `read_manifest` |
| `batch.py` | runs a system over the sets (step 1) |
| `sets/` | manifests + trial lists, see `sets/README.md` |
| `data_prep/build_sets.py` | builds `sets/` + `data/khm/clips/` from the raw datasets |
| `data_prep/build_attacker_set.py` | builds `sets/attacker_train_v1.csv` + `data/attacker/libri100/` (B7; LibriSpeech train-clean-100) |
| `data_prep/ddd_inventory.py` | speaker/duration index of the DDD shards without downloading audio (B1 pool) |
| `eval/run.py` | the harness CLI · `eval/models.py` ECAPA/ASR/UTMOS/F0 wrappers · `eval/scoring.py` EER, bootstrap, Khmer CER |
| `eval/compare.py` | paired A-vs-B speaker bootstrap from the caches |
| `eval/attacker.py` | E1 (was B7) semi-informed attacker → `eer_semi`; per-utt embeddings in `eval_cache/semi_emb_<split>.json` |
| `eval/audit.py` · `eval/leaderboard.py` · `eval/sensitivity_gender.py` | E4 audit · E3 table + pre-registered comparisons (Holm) · SLR42 gender sensitivity → `eval/reports/` |
| `eval/e1_slot3.sh` | E1 lock slot ③ waiter (smoke + `original` attacker) |
| `eval/identity.py` | the "no anonymization" system |
| `eval/requirements.txt` | pinned `.venvs/eval` |
| `tests/` | pytest suite on synthetic audio (68 tests passed on the Mac 2026-10-07, + 9 new for E1/E3). Model loaders are monkeypatched; the attacker's ECAPA is randomly initialized. Needs `pytest` in `.venvs/eval` (installed 2026-10-07) |

## Reference row (B0d, 2026-10-02, `results/original/metrics.json`)
| Split | Speakers | EER (ignorant = lazy) [95% CI] | EER M / F | CER (SLR42 / iAny) | UTMOSv2 |
|---|---|---|---|---|---|
| dev | 21 | 1.65 [0.95–2.86] | 1.54 / 3.75 | 7.70 (9.03 / 7.19) | 2.44 |
| **test** | 43 | **2.09 [1.32–3.16]** | 1.22 / 4.12 | **7.58** (9.09 / 6.88) | **2.40** |

Demo own-voice similarity 0.71–0.91; `demo_stranger_similarity` 0.268.

## Known limitations (v1)
- **UTMOSv2 rates Khmer low** even on clean audio (test: SLR42 studio ≈ 2.9, crowdsourced iAny ≈ 2.3). It is English-trained, so read it only *relative to `utmos_original`*. Single-clip scores vary by about ±0.2 with the random crop, which is why the harness seeds numpy + torch per call (repeat runs now match exactly).
- **Some iAny clips are misread or hard for the ASR** even on original audio. Per-clip CER median is 2.8%, but 32/640 CER clips are above 30% and 1 gets an empty transcript (`iany_e2186892_4122e11b`, 3.3 s, not silent). eval_v1 stays frozen. Always compare `cer` with `cer_original` on the same clips. A cleaned `eval_v2` could drop these clips after a listening check.
- 64 speakers (43 test). That is more than VPC's ~40 per set, but SLR42 is male-only, so all female speakers come from crowdsourced iAny audio. Gender and source are partly confounded: compare per-gender EERs with that in mind.
- CPU and MPS UTMOSv2 scores differ by about 0.2 per clip, so every system is scored on the same device (MPS; the device is part of the cache key).
- GVD (voice distinctiveness) is not implemented yet.
- `eer_semi` arrives with E1 (`research/08` §3).
