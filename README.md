# Khmer Speaker Anonymization

Year-3 bachelor's capstone of Group 11 (six students; 9 Oct 2026 to 31 Mar 2027; advisor Mr. HIM Soklong, CADT/IDRI; proposal in `proposal/CAPSTONE_PROPOSAL.md`): build and **honestly evaluate** speaker-anonymization systems for **Khmer** speech. Hide *who* is speaking, keep *what* is said (Khmer has no word spaces, so content is scored with **CER**, not WER), keep the voice natural.

This repository is the self-contained research unit for the **cloud AI/ML lab**: code, evaluation harness, every system tested so far with its metrics, the thesis-chapter drafts and the agent coordination files. Large artefacts (raw corpora, evaluation audio, caches, model weights, virtualenvs) live in cloud storage: see `cloud/`.

> **New to the team?** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first: setup, the everyday branch → pull request → review workflow, where things go, and what never goes in git.

## Research questions
| RQ | Question | Chapter |
|---|---|---|
| RQ1 | How do existing (English / Chinese) anonymization and voice-conversion systems behave on Khmer, unchanged? (Track A) | `research/05_existing_systems_survey.md` |
| RQ2 | How should Khmer anonymization be evaluated (attackers, CER, naturalness, pitch) so numbers are comparable and honest? | `research/08_evaluation.md` |
| RQ3 | Which Khmer-specific adaptations (Khmer target pools, same-gender targets, fine-tuned vocoders, ASR→TTS) help? (Track B) | `research/06_khmer_adaptation_methods.md` |

## Results so far (test split, `eval_v2`, 43 speakers; 2026-10-08)
Full, auto-generated table: `shared/eval/reports/leaderboard.md` (`python -m shared.eval.leaderboard`). EER in % on same-gender trials with 95 % speaker-bootstrap CIs; higher EER = more private (50 = chance). CER in % (original audio 7.58); lower = content kept. **Flagship: B6 `b_km_knnvc_vocft`** (lowest CER among systems with semi-informed EER ≥ 30 %: 23.51 at 43.67; LEAD 2026-11-12). It is B1 `b_km_knnvc_kmpool` with a Khmer fine-tuned vocoder and not significantly different from B1 (C6).

| System | Track | EER ignorant | EER lazy | EER semi | CER | UTMOS | ρF0 | RTF |
|---|---|---|---|---|---|---|---|---|
| `original` (no anonymization) | ref | 2.40 | 2.40 | 3.02 | 7.58 | 2.40 | 1.000 | 0 |
| `a_en_knnvc` kNN-VC, English pool | A | 40.62 | 43.65 | 37.96 | 27.55 | 2.52 | 0.673 | 0.15 |
| `a_en_mcadams` McAdams DSP | A | 29.63 | 25.27 | 14.19 | 38.35 | 1.64 | 0.732 | 0.01 |
| `a_en_openvoice` OpenVoice | A | 29.01 | 30.23 | 20.00 | 34.39 | 2.12 | 0.745 | 0.33 |
| `a_en_sslsas` SSL-SAS | A | 50.70 | 12.82 | 9.77 | 29.62 | 2.93 | 0.699 | 0.13 |
| `a_en_vpc_b5` VPC 2024 B5 | A | 46.51 | 48.77 | 46.79 | 102.72 | 1.83 | 0.605 | 0.16 |
| `a_zh_cosyvoice` CosyVoice | A | 42.56 | 41.37 | – | 31.56 | 2.78 | 0.700 | 5.60 |
| `a_zh_salt` SALT | A | 36.37 | 40.14 | 32.32 | 30.79 | 2.64 | 0.700 | 0.14 |
| `a_zh_seedvc_v2anon` Seed-VC | A | 45.81 | 45.35 | – | 69.43 | 2.61 | 0.135 | 10.33 |
| **`b_km_knnvc_kmpool`** kNN-VC, Khmer pool | B | 43.98 | 46.74 | **43.49** | **24.42** | 2.39 | 0.614 | 0.16 |
| `b_km_asr_tts` Khmer ASR → TTS | B | 45.31 | 49.99 | – | 31.25 | 2.49 | 0.317 | 0.86 |
| `b_km_sslsas_kmpool` SSL-SAS, Khmer pool | B | 43.49 | 7.44 | 6.28 | 27.04 | 2.49 | 0.734 | 0.12 |
| `b_km_private_knnvc` | B | 48.14 | 36.74 | 37.44 | 49.06 | 1.91 | 0.320 | 0.24 |

Rows marked *provisional* in the full table were produced with the older `eval_v1` gender labels and are being re-run. Source of every number: `results/<id>/metrics.json`.

## Layout
| Path | What |
|---|---|
| `research/01…09_*.md` | Project plan, requirements, problem analysis, dataset inventory, RQ1/RQ3 results chapters, data chapter, evaluation chapter, methods overview (`research/README.md` for the index) |
| `systems/<id>/` | One folder per anonymization system: `anonymize.py` (`anonymize(in_wav, out_wav, **params)`), `README.md`, `requirements.txt`. `a_*` = foreign systems unchanged, `b_*` = Khmer-adapted; `a_common/`, `b_common/` = runners and queue scripts |
| `shared/` | Evaluation harness (`shared/eval/run.py`, attackers, statistics, leaderboard), data-set manifests (`shared/sets/`), set builders (`shared/data_prep/`), tests. Read `shared/README.md` first |
| `results/<id>/` | `metrics.json` (contract in `TASKS.md` §1.4), `system.json` card, `run_log.json`, 20 demo clips in `audio/`. The 832 evaluation outputs per system and feature caches are in cloud storage |
| `website/` | Gradio app: listen, compare, rank, try every system (`website/README.md`) |
| `experiments/` | One folder per training or fine-tuning run: config, command, result (`experiments/README.md`) |
| `notebooks/` | Exploration, one folder per person; shared examples in `notebooks/examples/` (incl. the first-week demo) |
| `packages/anonymizer/` | The **one** model the product uses, behind `anonymize()`; `MODEL_VERSION` names it (`packages/anonymizer/README.md`) |
| `apps/` | What users see: `apps/api/` (FastAPI service + web page, was `production_ready/`), later `apps/web/`, `apps/mobile/` (`apps/README.md`) |
| `cloud/` | **Cloud lab**: data manifest, storage layout, W&B logger, how teammates and the advisor get access |
| `CLAUDE.md`, `TASKS.md`, `PROGRESS.md`, `TEAM.md`, `agents/` | Agent handoff, multi-agent task board, dated progress log, role guide, Claude memory and launch scripts |
| `MANIFEST.md` | Where every file came from in the parent repo and what was left out |

## Run (any machine)
```bash
python3 -m venv .venvs/eval && .venvs/eval/bin/pip install -r shared/eval/requirements.txt
.venvs/eval/bin/python -m pytest shared/tests -q                 # synthetic-audio tests, no data or weights needed
.venvs/eval/bin/python -m shared.eval.leaderboard                # rebuild the table from results/*/metrics.json
# run + evaluate one system (needs data/ from cloud storage, see cloud/DATA_MANIFEST.md)
python3 -m venv .venvs/b_km_knnvc_kmpool && .venvs/b_km_knnvc_kmpool/bin/pip install -r systems/b_km_knnvc_kmpool/requirements.txt
.venvs/b_km_knnvc_kmpool/bin/python -m shared.batch --system b_km_knnvc_kmpool --entrypoint systems/b_km_knnvc_kmpool/anonymize.py:anonymize
.venvs/eval/bin/python -m shared.eval.run --system b_km_knnvc_kmpool
python3 cloud/log_results_to_wandb.py --dry-run                  # then without --dry-run to push to W&B
```

## Data and licences
Khmer audio: [SLR42](https://openslr.org/42/) (CC-BY-SA-4.0, Google), [iAny Khmer voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice) (CC-BY-SA-4.0), [DDD Khmer speech](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) (CC-BY-SA-4.0, target pools only). Attacker training: [LibriSpeech](https://openslr.org/12/) (CC-BY-4.0). Anonymized outputs are derivatives: attribute the source corpora. Details and the speaker budget: `research/04_dataset_inventory.md`, `research/07_data_chapter.md`.
