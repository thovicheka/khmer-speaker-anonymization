# CLAUDE.md — Agent handoff for this project

**Read this first, then `PROGRESS.md`, before doing anything.**

## Project
Master's capstone research on **Khmer (Cambodian) speech AI**. The student must build or fine-tune **one** model with strong, honestly evaluated performance in **~1 month (Oct 1 – Oct 31, 2026)**.
Candidate topics: Speech Emotion Recognition (SER), Deepfake Speech Detection, Speaker Identification / Voice Anonymization.

## Where things are
| File | Contents |
|---|---|
| `Speech-Model-Base-Research/research/01_landscape_review.md` | Literature + dataset + model survey for all 3 topics, with links. Items tagged **[verify]** are unconfirmed |
| `Speech-Model-Base-Research/research/02_feasibility_and_recommendation.md` | Feasibility scoring, risk table, recommendation |
| `Speech-Model-Base-Research/research/03_research_plan.md` | RQs, dataset construction ("KhmerSpoof v1"), experiments, 4-week timeline, SER fallback, reading list |
| `Speech-Model-Base-Research/research/04_language_topic_catalog.md` | Per-language catalog (Khmer, Vietnamese, Thai, English, Chinese) × 4 topics: testable model links, code, training datasets, results |
| `Speech-Model-Base-Research/research/05_difficulty_ranking.md` | Difficulty/time ranking of the 5 topic variants + per-topic difficulties + stretch goals |
| `research/01_anonymization_project_plan.md` | **CONFIRMED PROJECT** plan: Khmer Speaker Anonymization (advisor HIM Soklong): systems, RQs, eval protocol, data, 4-week plan |
| `research/02_requirements_analysis.md` | Full requirements spec: scope, threat model, FR/ER/DR/HW/SW/NFR requirements, verified data inventory + speaker budget, ethics, deliverables, risks, W1 day plan |
| `research/03_problems_data_architecture_demos.md` | Khmer anonymization: how it works, architecture diagrams, 10 Khmer-specific problems, dataset acceptability, demo links, first local demo results |
| `research/04_dataset_inventory.md` | Plan A dataset inventory: core Khmer / supporting / English / unusable sets, role map (eval, target pool, attacker, CER) |
| `research/07_data_chapter.md`, `research/08_evaluation.md`, `research/09_methods_overview.md` | Thesis chapters: data (AGENT-D), evaluation/RQ2 (AGENT-E), methods overview tying the pipeline together (AGENT-D, created at LEAD request 2026-10-08) |
| `demo/khmer_anonymization_demo.py` | Working local demo: SLR42 Khmer clips → McAdams + kNN-VC → ECAPA similarity → `demo/outputs/index.html`. Env: `.venv` (see `demo/requirements.txt`) |
| `course/` | 1-day speech AI course (lessons + labs + web page), built by AGENT-P from `course/PROFESSOR_BRIEF.md`; separate from the capstone |
| `PROGRESS.md` | Dated log of what's done, decisions, open questions. **Append to it every session** |
| `TASKS.md` | **Multi-agent task board**. Core team of 4 since 2026-10-07: AGENT-D data, AGENT-A foreign systems (RQ1), AGENT-B Khmer methods (RQ3), AGENT-E evaluation (RQ2); support: AGENT-W website, AGENT-P course, AGENT-T tutor, AGENT-C bootcamp professor. Shared plug-in contract (`systems/`, `results/`, `shared/`, `website/`) |
| `TEAM.md` | Beginner-friendly guide to the 4 roles for teammates + how the user runs the 4 agents |
| `production_ready/` | Privacy-first anonymization service (FastAPI API + web page) serving one flagship system; owner: main tab. Run/test: `production_ready/README.md`, venv `.venvs/production` |
| `bootcamp/` | 20-hour speech DL bootcamp for the user (`SYLLABUS.md`), built and taught by **AGENT-C** (brief: `bootcamp/CLAUDE.md`, start: `bootcamp/start.sh`) |

## Key findings (as of 2026-10-01)
- No Khmer SER dataset/model exists. No Khmer anti-spoofing dataset/paper exists (Khmer is absent from SEA-CF 2026 and LRLspoof 2026). Khmer speaker ID: one 2025 Springer paper on a small closed set.
- **UPDATE 2026-10-02:** found `sengtha/iany-khmer-voice` (79 speakers, 72 with ≥10 clips, CC-BY-SA-4.0) and `byumatrixlab/cohp-asr` (640 oral-history interviews, pseudo-speakers via diarization). The open speaker-labelled ceiling is now **~100**, not ~28. See `research/04` §A2.
- (Older) Verified data facts: open Khmer data has only ~28 distinct speakers (DDD 12 + SLR42 16; khm-asr-cultural = same DDD speakers; FLEURS has no speaker IDs; Common Voice has no Khmer). Qwen3-ASR-Khmer was trained on DDD, so never measure CER on DDD.
- Largest open Khmer corpus: `Digital-Divide-Data/khmer-speech-dataset` (formerly DDD-Cambodia/…), CC-BY-SA-4.0. **Corrected 2026-10-08:** measured **1,073.9 h, 450,396 clips, 20 speakers in the audio** (21 in `speaker_metadata.xlsx`; `seconds` column summed over all 4,447 shards, `data/raw/ddd/shard_index.csv`). The dataset card's "~728 h" and the early "12 speakers" are outdated; thesis wording: "1,074 h measured (the card states ~728 h)".
- **Current state (2026-10-08):** headline protocol = `eval_v2` (SLR42 relabelled female per Sodimana et al. 2018); flagship = B1 `b_km_knnvc_kmpool` (eval_v2 semi-informed EER 43.49, CER 24.42); attacker = `attacker_train_v2` (English LibriSpeech, 231 spk: a stated limitation). Common Voice 26 now has a tiny Khmer set (10 contributors).
- **CONFIRMED TOPIC (advisor-proposed, 2026-10-01): Khmer Speaker Anonymization.** Advisor: Mr. HIM Soklong (CADT/IDRI). See `research/01_anonymization_project_plan.md`. The earlier deepfake recommendation (files 02/03/05) is superseded and kept only as background.
- Anonymization evaluation for Khmer: EER (ECAPA, ignorant/lazy/semi-informed attackers), **CER not WER** (Khmer has no word spaces) via Qwen3-ASR-0.6B-Khmer, UTMOS + small MOS test, rhoF0. No Khmer SER exists, so emotion preservation can't be measured.

## Multi-agent mode (several Claude tabs at once)
- If your first message names you as an agent (AGENT-D / AGENT-A / AGENT-B / AGENT-E / AGENT-W / AGENT-P), follow `TASKS.md` §0 protocol: claim tasks there, edit only the paths you own, follow the §1 contract, use the `.gpu.lock` rule, append to `PROGRESS.md` when done.
- Agents never commit, push, or deploy. The user does that from the main tab.
- If you are not named as an agent, you are the **main/lead tab**: you may read everything, commit on request, and resolve conflicts between agents.

## Working conventions
- Research rigor: cite links for every claim, mark unconfirmed facts **[verify]**, never invent results or numbers.
- Splits must avoid speaker/text/generator leakage. Primary metric for spoofing = EER.
- Keep code in `systems/`, `shared/`, `website/` (see `TASKS.md` §1), data scripts in `scripts/`, large data **outside git** (`data/` is gitignored).
- Update `PROGRESS.md` at the end of each session with date, what was done, and next steps.
