# Progress Log

## 2026-10-01 — Session 1: Landscape research and feasibility
**Done**
- Surveyed Khmer resources and prior work for SER, deepfake detection, speaker ID/anonymization → `Speech-Model-Base-Research/research/01_landscape_review.md`.
- Feasibility scoring + recommendation → `Speech-Model-Base-Research/research/02_feasibility_and_recommendation.md`.
- Draft research plan, dataset protocol, 4-week timeline → `Speech-Model-Base-Research/research/03_research_plan.md`.

**Decisions**
- Recommended **Khmer Deepfake Speech Detection** as the primary topic. **Awaiting user confirmation.**

**Open questions for the user**
1. Final topic choice (deepfake recommended vs. SER vs. other)?
2. Compute: own GPU / university server / Colab Pro / Kaggle only?
3. Budget for commercial TTS APIs (Azure km-KH) or paid corpora (DataoceanAI)?
4. Can they recruit ≥ 10 speakers + 3 annotators (only matters for SER)?
5. Expected output format from the advisor: thesis only, or also a paper submission? Any required template/length?
6. Does the university require ethics approval for recording or using human voices?

**Next steps (once topic is confirmed)**
- Verify the remaining [verify] items (SpeechFake Khmer coverage, VoxCPM2 weights, Azure/edge-tts ToS, SLR42 speaker gender). MLAAD is resolved: no Khmer.
- Set up the Python env + repo structure (`src/`, `scripts/`, `data/` gitignored).
- Write the data streaming + fake-generation scripts (G1–G4).

## 2026-10-01 — Session 1b: Cross-language catalog
**Done**
- Built `Speech-Model-Base-Research/research/04_language_topic_catalog.md`: Khmer / Vietnamese / Thai / English / Chinese × (SER, deepfake detection, speaker ID/verification, anonymization), with testable model links, code, training datasets, and reported results. Link-checked ~25 key URLs (all OK; Zenodo blocks scripted requests).

**New findings**
- Khmer is confirmed absent from MLAAD v11, LRLspoof, SEA-CF, and VoxBlink2.
- Vietnam (HUST hustep-lab: Vietnam-Celeb, VoxVietnam, VSASV, VieSpeaker; VLSP 2025 VSASV/SER/VC challenges) and Thailand (THAI-SER; ThaiSpoof/NECTEC; CSS/Chula) have mature resources. Their protocols are templates for Khmer.
- The regional ASEAN IVO spoof-detection consortium (NECTEC lead) has no Cambodian member, which is a positioning and collaboration angle.
- New candidate experiment: train on Thai/Vietnamese fakes and test on Khmer (cross-lingual SEA transfer).

## 2026-10-01 — Session 1c: Difficulty ranking
- Added `Speech-Model-Base-Research/research/05_difficulty_ranking.md`. Ranking from easiest to hardest: speaker ID (closed-set) < deepfake detection < anonymization < SER < open-set speaker verification. Deepfake detection is still recommended, plus stretch goals (cross-lingual SEA transfer, SASV clone test, compression robustness, Gradio demo).
- Topic still awaiting user confirmation.

## 2026-10-01 — Session 1d: TOPIC CONFIRMED + SER data-size question
**Decision**
- The user's actual capstone topic (proposed by advisor **Mr. HIM Soklong**, CADT/IDRI) is **Khmer Speaker Anonymization**. The deepfake recommendation is superseded.
- Wrote `research/01_anonymization_project_plan.md`: systems that transfer to Khmer (McAdams, kNN-VC, SSL-SAS, Private kNN-VC), RQs, VPC-style eval protocol (EER / CER / UTMOS / rhoF0), data plan (speaker count is the main constraint), 4-week plan, questions for the advisor.
- Answered the user's side question on how much data SER needs for daily-use deployment (estimates in chat, not in a file).

**Open questions (for the user / advisor)**
- Advisor data (multi-speaker Khmer), attacker scenario, deliverable type, listening test / ethics, GPU access.

**Next steps**
- W1: pool Khmer speakers + splits/trials; reference metrics on original audio (ECAPA EER, Qwen3-ASR CER, UTMOS); run McAdams (B2).

## 2026-10-01 — Session 1e: Requirements analysis
**Done**
- Wrote `research/02_requirements_analysis.md` (scope, threat model, functional/evaluation/data/compute/software/NFR requirements, ethics, deliverables, traceability, W1 day plan, risk register, advisor questions).
- Verified via the HF API: DDD datasets were **renamed to `Digital-Divide-Data/…`** (links updated in all files); khm-asr-cultural uses the same speaker IDs as khmer-speech-dataset; SLR42 has 16 speakers; FLEURS km_kh has no speaker IDs (1,675/326/771 utts); Common Voice has no Khmer.
- Key constraints found: only ~28 open speakers, so own recordings (20–40 volunteers) are recommended. CER must not be measured on DDD (Qwen3-ASR training data). Use separate envs for SSL-SAS vs. qwen-asr. T4 has no bf16.

**Next**: the user meets the advisor with the §14 questions; then W1 day 1.

## 2026-10-01 — Session 1f: Problems, data, architecture, first working demo
**Done**
- `research/03_problems_data_architecture_demos.md`: intuition, generic + proposed architecture (mermaid), 3 system families (signal processing / VC / ASR→TTS cascade), 10 Khmer-specific problems, dataset acceptability criteria, online demos + listening pages.
- Built and ran `demo/khmer_anonymization_demo.py` (venv `.venv`, torch 2.5.1, speechbrain 1.0.3, huggingface_hub<0.26). Result on 4 SLR42 trials: original same-speaker cosine 0.58–0.68; McAdams 0.15–0.31; kNN-VC 0.24–0.33 (stranger baseline 0.257); kNN-VC output vs. target voice 0.54–0.67.
- Findings: mHuBERT-147 includes Khmer in pretraining (a candidate Khmer content encoder). An ASR→TTS cascade (Qwen3-ASR-Khmer → MMS-TTS-khm) is a feasible max-privacy baseline. The IMS HF Space is running (useful to show English pipelines failing on Khmer). The SA-toolkit HF Space is broken, but its Colab works.

**Next**: advisor meeting (07 §14), then W1 data manifests + reference metrics.
- 2026-10-01: Added effort estimate (06 §7): core ~26–30 days, full ~30–35 days; core fits October only at 6–7 days/week.
- 2026-10-01: **Data decision, Plan A = existing datasets only** (user asked; confirmed feasible). Checked 6 other Khmer HF datasets: none has speaker labels, so the open speaker-labelled ceiling is ~28 speakers (DDD 12 + SLR42 16). Roles: eval = SLR42 16 + 6 DDD (~22); target pool = other 6 DDD; attacker = anonymized LibriSpeech; CER = FLEURS + SLR42 (never DDD). Own recordings = optional Plan B. Core estimate drops to ~22–25 days.

## 2026-10-02 — Session 2: Advisor feedback on data and model
**Advisor (HIM Soklong) answers, as relayed by the student**
- **Data = hybrid.** Use existing open Khmer datasets **plus our own new recordings**, combined so the set fits our requirements. This changes Plan A (existing only) to **Plan A+B**. Own recordings are now part of the core work, not optional.
- **Model = build on existing work, not from scratch.** "There are a lot of techniques": use existing tools/models and modify or extend them. This matches 06 §5 ("adapt, don't build from zero") and RQ3 (Khmer adaptation).

**Implications**
- Own recordings add speakers beyond the ~28 open ones (better EER reliability) and give clean CER data that Qwen3-ASR-Khmer was not trained on.
- New W1 tasks: recording protocol, consent form, prompt list, recording tool; ask whether ethics approval is needed.
- Still open: number of speakers and minutes per speaker, who records and when, attacker scenario, listening test, GPU access.

**Next**: draft the recording protocol and consent form; build manifests for the open data; compute reference metrics on the original audio.
- 2026-10-02: Re-checked novelty. No Khmer anonymization paper, tool or Cambodian product found; Khmer services are ASR/TTS only. Found policy motivation: Cambodia's draft Law on Personal Data Protection (2025-07-23) treats biometric data as sensitive (voice coverage [verify]). Added both to 06 "Why this is novel".
- 2026-10-02: **Dataset scan (HF API, language:km + audio).** New: `sengtha/iany-khmer-voice` (79 speakers / 72 with ≥10 clips, gender + age + region columns, CC-BY-SA-4.0; 86 shared sentences; some speakers aged 16–18, so ask the advisor) and `byumatrixlab/cohp-asr` (341 h oral-history interviews, `interview_id` only, needs diarization, CC-BY-NC-SA). Speaker ceiling ~28 → ~100. Updated 09 §A2/§F and CLAUDE.md.

## 2026-10-02 — Session 3: Multi-agent setup
**Done**
- Created `TASKS.md`: task board for 3 parallel Claude agents. AGENT-A runs off-the-shelf EN/ZH/TH/VI systems on Khmer, AGENT-B builds the shared Khmer data + eval harness and Khmer-adapted systems, AGENT-W builds a public Gradio website (HF Spaces) to listen/compare/try systems + leaderboard.
- Defined the shared contract (`systems/<id>`, `results/<id>/{system.json,metrics.json,audio/}`, `shared/` eval, `website/` reads only `results/`). Added a multi-agent section to `CLAUDE.md` and gitignore entries (`.venvs/`, `.gpu.lock`, model weights).

**Next**: user opens the three tabs with the kickoff prompts; AGENT-B's B0 (data sets + eval harness) is the critical path.

## 2026-10-02 — AGENT-W: website W0–W2 (mock data)
**Done**
- `website/`: Gradio 6.29 app (`app.py`), contract reader (`loader.py`), mock builder (`make_mock.py`), 7 pytest tests (all pass), `README.md`, pinned `requirements.txt`. Env `.venvs/website`.
- **Listen** tab (W1): pick a demo clip → original + every system's output grouped by Reference / Track A / Track B, ECAPA similarity + plain-language leakage verdict (same rule as `demo/`). **Leaderboard** tab (W2): table ranked by any metric (reference on top, 95% CI), EER-vs-CER scatter with attacker switch, "how to read this".
- Mock data = the 4-clip demo, **real similarities only**, EER/CER/UTMOS left null. Fake-number test data only via `make_mock.py --synthetic` into gitignored `website/build/`, with a warning banner.
- Verified in headless Chromium (Playwright) at 1280 px and 390 px: audio loads, no horizontal page scroll, no JS errors. Shortened tab labels so both tabs fit on phones.
- The app already picks up the real `results/a_en_mcadams` + `shared/sets/demo_v1.csv` (20 clips). A loader bug (a corrupt `system.json` hid the system) was found by tests and fixed.

**Open / requests** (TASKS.md §6): EER/CER units = percent? `demo_similarity` against enrollment + stranger reference (B0c); `results/original/audio/` (B0d); A's audio IDs don't match `demo_v1` yet.

**Next (AGENT-W)**: W3 Systems tab, W5 About, W4 Try-it (McAdams live), W6 build + deploy notes. Khmer UI wording needs a native-speaker check [verify].

## 2026-10-02 — AGENT-A: A0 survey, A1 McAdams, A2 kNN-VC (session restarted after an accidental close)
**Done**
- **A0 ✅** `research/05_existing_systems_survey.md` (new): plain-language guide + runnable-status table for 15 systems (license, last push, weights, GPU need; checked via GitHub/HF APIs), system cards with diagrams and published numbers.
  - **VoicePrivacy 2026 exists** ([repo](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2026)), with a **multilingual Track 2** (en/de/es/fr/zh/ja). Official baselines show the IMS cascade (BM3) keeps far more privacy on non-English languages than SSL-SAS (BM1). Numbers in `research/05` §2.10.
  - Seed-VC repo is archived, but its v2 has an `--anonymization-only` mode. New candidates: StreamVoiceAnon (ICASSP 2026, public weights) → proposed **A12**, SALT → **A13**.
  - **A9 ✅ "none usable"**: no Vietnamese or Thai VC/anonymization system with public weights. The VLSP 2025 VC winner (Twinkle-VC = Seed-VC + PhoWhisper) released no checkpoints; Thai open work is TTS only.
- **A1** `a_en_mcadams`: official `anonym_v2` diffed against VPC 2024 (identical). Re-run on `demo_v1` + `eval_v1` = 852 utts, RTF 0.014 CPU. The stale interim `khm_*` files were pruned (AGENT-W's request). README added.
- **A2** `a_en_knnvc`: official kNN-VC pinned @ `c616845`, all defaults. Target pool = 40 LibriSpeech test-clean speakers, random target per utterance (VPC-style utterance-level). 852 utts, RTF 0.146 CPU. README, requirements, system.json done.
- `systems/a_common/runner.py`: now uses AGENT-B's `shared.io.load_audio` (the old import name `load` did not exist, so it silently used its own loader). Default sets = demo_v1 + eval_v1. Run log merged per utt. `system.json` has `input_sets` + `n_outputs`.

**Open / next**
- A1/A2 stay 🔵 until AGENT-B's `shared/eval` (B0c) writes `metrics.json`; then fill `research/05` §4.
- Next Track A order (research/05 §5): A4 Private kNN-VC (baseline for B3) → A6 Seed-VC v1 + v2 anonymization-only → A12 → A3/A5. A5 may need training (no clear mHuBERT inference checkpoint [verify]).
- Data outside git: `data/a_agent/` (LibriSpeech test-clean 357 MB, kNN-VC clone, 3.4 GB pool features cache).

## 2026-10-02 — AGENT-B: B0a–B0d (shared data + evaluation harness + reference row) ✅
**Done**
- `shared/io.py` (16 kHz mono, trim, −25 dBFS loudness norm; numpy/scipy/soundfile only) and `shared/batch.py`, which runs any `anonymize(in_wav, out_wav, **params)` over the sets and logs RTF. Usage: `shared/README.md`.
- `shared/data_prep/build_sets.py` (deterministic, seed 2026) → `shared/sets/demo_v1.csv` (20 clips, 10 adult speakers 5 M / 5 F) + `shared/sets/eval_v1/` (64 speakers: dev 21 / test 43, 832 utts = 50 min, 3 enroll + 10 trials each, 9,650 same-gender test trials) + `shared/sets/roles.csv`. Documented in `shared/sets/README.md`.
- `shared/eval/` harness: `.venvs/eval/bin/python -m shared.eval.run --system <id>` → `metrics.json` (EER ignorant/lazy + speaker-level bootstrap CI, Khmer CER, UTMOSv2, ρF0, demo similarity vs. enrollment, stranger level). Answered AGENT-W's §6 requests.
- **Reference (`results/original/`, test):** EER 2.09% [1.32–3.16] (M 1.22 / F 4.12), CER 7.58% (SLR42 9.09 / iAny 6.88), UTMOSv2 2.40. Harness check on AGENT-A's McAdams outputs (temporary copy, deleted afterwards): ignorant EER 25.8%, lazy 20.9%, ρF0 0.73. This shows the harness separates anonymized from original speech.

**Findings**
- ✔ **OpenSLR 42 is all male** (only `km_kh_male.zip` on [openslr.org/42](https://www.openslr.org/42/)). All female eval speakers come from iAny, so gender and source are partly confounded.
- DDD `speaker_metadata.xlsx` lists **21** adult speakers (11 F / 10 M, aged 18–66), not 12. How many appear in the audio is [verify] in B1. **Decision: all DDD goes to the Khmer target pool, none to eval**, so every eval utterance is CER-capable (Qwen3-ASR-Khmer was trained on DDD). This changes `research/04` §F, which the main tab may want to update.
- The Qwen3-ASR-Khmer card's "out-of-domain" set has 2,906 clips, the exact size of SLR42, so SLR42 was most likely its OOD test set and is clean for CER [verify]. Our SLR42 CER of 9.09% is close to the card's 7.91%.
- iAny: no evidence of one person under two device IDs (split-half same-speaker cosine ≥ 0.787; max cross-ID 0.748).
- Tooling: Qwen3-ASR on **MPS/fp16 outputs garbage**, so it runs on CPU/fp32 (~1.2 s/clip). UTMOSv2 needs `wget` (worked around), crops at random with numpy (now seeded → reproducible), and rates Khmer low even on clean audio, so treat it as relative only. speechbrain 1.1.1 fixes the old huggingface_hub<0.26 conflict. pyworld needs setuptools<80.
- 32/640 eval CER clips have > 30% CER on the original audio (misreads or hard voices). eval_v1 stays frozen; a cleaned v2 could follow a listening check.

**Next (AGENT-B)**: B1 `b_km_knnvc_kmpool`: fetch DDD target-pool audio (verify the 21 speakers), kNN-VC with a Khmer pool vs. A2's English pool, same-gender vs. random target. Then start `research/06`.
**For the user**: H3 (iAny 16–18-year-olds: 21 speakers held) is still open. Commit `shared/`, `results/original/{system.json,metrics.json}` and the TASKS/PROGRESS edits (audio + `eval_cache/` are gitignored).

## 2026-10-02 — AGENT-W: website W3–W6 (all five tabs + Space build)
**Done**
- **Systems** tab (W3): cards from every `system.json`, filterable by track, failures and pending evaluations shown.
- **Try it** tab (W4): `website/live.py` imports the entrypoint of each `live_demo: true` system (now McAdams B2) and adds ECAPA similarity (same model as `shared/eval`), compared with the test-set levels (different speakers ≈ 0.27, same speaker 0.71–0.91). 1–30 s input, clear errors for silent/short audio. Privacy: temp files auto-deleted, **Gradio run history turned off** (it stored recordings in visitors' browsers). Verified in the browser on the built Space: 3.1 s clip → 0.05 s, similarity 0.36.
- **About** tab (W5): `website/about.md` + generated dataset/model/system license tables. All licenses checked at the source (SLR42 CC BY-SA 4.0/Google; iAny CC-BY-SA-4.0/E-KHMER; ECAPA + Qwen3-ASR-Khmer Apache-2.0; UTMOSv2 MIT). Qwen3-ASR-Khmer's model card lists only DDD as training data.
- **Build** (W6): `website/build_space.py --check` → `website/build/space/` (7.1 MB, demo audio only, license/mock guards, smoke test inside the build). `website/DEPLOY.md` with verified `hf` CLI commands. 11 tests pass.

**Finding: hosting.** Hugging Face now requires a **paid plan for Gradio/Docker Spaces**; only Static Spaces are free ([hub-docs PR #2624](https://github.com/huggingface/hub-docs/pull/2624), merged 2026-07-21). Free route: a **ZeroGPU** Space, but only for accounts **older than 30 days** with a verified email (a new account would qualify only ~Nov 1). Options A–D in `website/DEPLOY.md` §0. **Needs the user's decision.**

**Needs the user**: hosting choice; whether to name the student on the About page; advisor OK to be named publicly; native-speaker check of the Khmer labels.
**Next (AGENT-W)**: refresh when new results land (rebuild only); W7 (MOS listening test) needs a design decision first.

## 2026-10-02 — AGENT-A (cont.): harness results A1/A2/A4, Seed-VC setup
- Runner now writes the `shared.batch` layout (`audio/` = demo, `eval_audio/` = eval) and has `--splits`.
- **Harness results (test, 43 spk)**: original EER 2.1 / CER 7.6 · McAdams EER ign/lazy 25.8/20.9, CER 38.4 · kNN-VC (EN pool) 41.0/43.3, CER 27.6 · **Private kNN-VC 47.9/48.4 but CER 113.6 (content destroyed on Khmer)**. Private kNN-VC wrapper verified on English (Whisper-small WER 6.3% vs 3.2% original). Details + per-group breakdowns in `research/05` §4.
- Findings: McAdams CER driven by α (α<0.7 → 51–62%); kNN-VC loses most on female iAny speech; English phone models break Private kNN-VC on Khmer (motivates B3). FYI posted to AGENT-B in TASKS §6.
- **A6 Seed-VC in progress**: code in `systems/a_zh_seedvc/` + `systems/a_zh_seedvc_v2anon/`, all weights downloaded (v2 content encoder = English `facebook/hubert-large-ll60k`). v1 smoke test OK, but RTF ≈ 5 on M3 Pro (torch 2.5.1 needed for MPS autocast; BigVGAN wrapped to run on CPU). Next: smoke-test v2, then run `--splits test` locally (~3 h each) or on a GPU.

## 2026-10-02 (evening) — AGENT-B: B1–B4 in progress (session paused: usage limit)
**Done**
- **DDD inventory** (`shared/data_prep/ddd_inventory.py`, speaker_id column of all 4,447 shards, no audio download): 450,396 clips, **1,074 h**, **20 speakers** (`f-adt1-0006` absent). 3 speakers have only ~2 min → **17-speaker Khmer pool (7 F / 10 M, 8 min each)** in `data/b_agent/ddd_pool/` (`systems/b_km_knnvc_kmpool/build_pool.py`).
- **B1** code + README + cards (`systems/b_km_knnvc_kmpool/`, `systems/b_common/card.py`). 2×2 design: pool EN/KM × random/same-gender (`b_km_knnvc_kmpool`, `b_km_knnvc_kmpool_samegender`, control `b_en_knnvc_samegender`). `b_km_knnvc_kmpool`: 852/852 outputs, RTF 0.159. Issue found: kNN-VC's VAD(7) emptied 2 pool clips of `f-adt1-0002`, which failed 50 conversions; fixed by using those clips untrimmed (documented in the code).
- **B2** `systems/b_km_asr_tts/` (Qwen3-ASR-Khmer → MMS-TTS-khm, CC-BY-NC). Smoke-tested. The harness got an opt-in **`cer_alt`** metric (independent `seanghay/whisper-small-khmer-v2`, iAny clips only, because it was trained on SLR42) to handle the circular CER.
- **B3** `systems/b_km_private_knnvc/`: kfa CTC trellis → frame-level Khmer phone labels (32 classes; verified on a clip), `prepare_data.py` (≥ 5 h DDD, 17 speakers, WavLM-24 on MPS = CPU numerics), `train_predictors.py` (authors' architecture/losses, held-out speakers `f-adt3-0001`, `m-adt4-0002`), converter `anonymize.py` (Khmer predictors or English ablation, Khmer targets). All three were dry-run tested.
- `shared/batch.py` now logs per-utt return values and leaves the warm-up call out of RTF. `systems/b_common/with_lock.sh` waits for `.gpu.lock` and takes it per step.

**Key Track A context (AGENT-A's metrics, test split):** A2 English kNN-VC: EER 41.0 / 43.3, **CER 27.6** (original 7.6). A4 English Private kNN-VC: EER 47.9 / 48.4, but **CER 113.6**, UTMOS 1.23, so the Khmer content is destroyed. This is the main motivation for B3.

**Still running in the background (`data/b_agent/queue_*.log`, each step takes the lock):** B1 eval → B1 same-gender + EN control (run + eval) · B2 run + eval (+ `cer_alt` for original) · B3 data prep → training → B3 runs (KM + EN-predictor ablation) + evals.
**Blocked:** B4 needs A3 (SSL-SAS env, request in TASKS §6). The mHuBERT-147 half needs a GPU: multilingual-SSL-SAS releases no trained vocoder.
**Next (AGENT-B):** when the queues finish, write the results into `research/06` §B1–B3, set the B1–B3 statuses in TASKS, write the B3 README and a card for B2 (`python systems/b_common/card.py b_km_asr_tts`).
- 2026-10-02 21:20 AGENT-B: **B1 first results (test split)**. `b_km_knnvc_kmpool` (Khmer pool, random target): EER ignorant/lazy **45.1 / 46.7**, CER **24.4**, UTMOS 2.39, ρF0 0.61. `b_km_knnvc_kmpool_samegender`: EER 39.9 / 42.8, CER 24.6, UTMOS 2.34, ρF0 0.63. Baseline A2 (English pool, random): EER 41.0 / 43.3, CER 27.6. `b_en_knnvc_samegender` has all 852 outputs, but its eval did not run: the B1 queue hit the 2-hour background limit. Next: `systems/b_common/with_lock.sh "B1 eval control" .venvs/eval/bin/python -m shared.eval.run --system b_en_knnvc_samegender`, then cards for the two same-gender variants (`systems/b_common/card.py <id>`).
- 2026-10-02 AGENT-B: the B2/B3 queue hit the 2-hour background limit **before it ever got the lock**. Nothing ran: no `b_km_asr_tts` outputs, no B3 training data. The B3-run queue (which waits for trained predictors) was stopped by hand. Lock is free. Next session, rerun step by step: `systems/b_common/queue_b2b3.sh` (B2 run+eval, B3 prepare+train), then `systems/b_common/queue_b3run.sh`. Each needs < 2 h per launch, so start them separately or from a terminal (`nohup`), not as one long background task.

## 2026-10-02 (late) — AGENT-A: Seed-VC + SALT ready, overnight runs, platform scoping
- **A6 Seed-VC** (`a_zh_seedvc` v1, `a_zh_seedvc_v2anon` v2 anonymization-only): code + README done, both deterministic. Mac fixes, all device/I/O only: torch 2.5.1 (MPS autocast), BigVGAN on CPU (MPS rejects an op), v2 MP3 preview stubbed (v2's anonymization path only returns audio when streaming). RTF 6–7 on MPS, CPU is slower.
- **User decision:** run Seed-VC locally overnight (demo + test split, ~4 h per system, lock released for 2 min between systems). The chain runs v2 then v1, then the harness evaluation. Heads-up for AGENT-B in TASKS §6.
- **A13 SALT** (`a_zh_salt`): code + README done (WavLM-Base, the authors' 20-speaker LibriSpeech packs, 4-speaker random mix, k = 4), deterministic. Queued after Seed-VC. The repo has no license file: check before publishing outputs.
- **Platform scoping:** A12 StreamVoiceAnon is CUDA-only (hard-coded cuda autocast/events); A3 SSL-SAS is pinned to a Linux py3.8 + torch 1.8.2+cu111 stack; A5 needs faiss-gpu. All three need Colab/Kaggle/CADT.
- Next: fill `research/05` §4.4/§4.5 when the overnight evals finish.

## 2026-10-03 — AGENT-W: W8 full lab (hosting = user's Mac, option 1)
**Done**
- `website/run_lab.sh` starts the site in **lab mode** with a public HTTPS share link (`--local`, `--ignore-lock`, `--no-warmup`, `--debug`). `caffeinate` keeps the Mac awake; output and link go to `website/build/lab.log`.
- `website/lab.py` + `lab_worker.py`: every system with an `entrypoint` and a venv (`.venvs/<id>` or `.venvs/<code folder>`) runs live in its own venv as a long-lived subprocess. One job at a time, timeouts (3 min, 10 min for the first load), `.gpu.lock` → visitors get a generic "busy" message, idle workers stop after 30 min, at most 4 loaded. Try-it gained **"Run all and compare"**, a gender choice for same-gender systems, and wait estimates from `rtf` + measured load time. Input ≤ 20 s, trimmed + loudness-normalized with `shared/io.py` like the eval clips.
- **Measured** (M3 Pro, own `.gpu.lock` held): warm-up 99 s for 4 workers; **Run all, 6 systems, 4.2 s female clip: 11 s, 6/6 OK**, same-gender variants picked female targets. Public link ready in ~1–2 min, works on a phone over HTTPS (microphone allowed). Gradio 6.29 says share links last "up to 1 week (best effort)"; in practice only while the script runs, with a new URL each start.
- Fixed along the way: the share tunnel (`frpc`) survived SIGTERM, and SIGINT was ignored when started in the background → the app now exits cleanly on SIGINT/TERM/HUP (tested) and `run_lab.sh` kills leftover tunnels. `.gradio/` now lands in `website/` (gitignored by `website/.gitignore`), not the repo root. Visitors no longer see internal `.gpu.lock` text.
- Space build: A just set `live_demo: true` on kNN-VC and Private kNN-VC, which need lab-only data → `build_space.py` now smoke-tests each live system in the build and drops the ones that fail (`live_excluded`), shown as "runs only in the full lab". `DEPLOY.md`: "Chosen: full lab", before-a-meeting steps, link lifetime, troubleshooting; Space steps kept as Part B.
- 14 tests pass (3 new lab tests with fake venv systems: worker reuse, gender, run_params, lock, timeout, crash recovery).

**Not tested yet**: `b_km_asr_tts` in the lab (its `system.json` appeared during the test while AGENT-B holds the lock running it); it will be offered automatically.
**Next (AGENT-W)**: W7 (MOS listening test) after the user's design answers.

## 2026-10-03 — AGENT-A: HANDOFF before laptop restart (~06:35)
**State: AGENT-A has no running jobs and holds no lock.** (The `.gpu.lock` at handoff belongs to AGENT-B, B2.) The detached queue was cancelled while still *waiting* for the lock: Seed-VC v2anon, Seed-VC v1 and SALT **never started**, so there are **no partial outputs** (`results/a_zh_seedvc_v2anon/`, `results/a_zh_seedvc/`, `results/a_zh_salt/` are empty or absent).

**Done** (outputs + metrics complete): A0 survey (`research/05`), A1 `a_en_mcadams`, A2 `a_en_knnvc`, A4 `a_en_private_knnvc` (852 utts each, `metrics.json` from harness v1.0), A9 "none usable".
**Also done this session:** LEAD live-demo contract for all Track A systems (path params, standalone test, `live_demo` true for McAdams / kNN-VC / Private kNN-VC; answered in TASKS §6). Replied to AGENT-B's A3→B4 request (A3 needs Linux). The v2anon entrypoint now loads its implementation by file path (safe with many `anonymize` modules in one process).

**Ready but not run** (code, venvs, weights all on disk; deterministic per utterance):
| System | Venv | Expected time (M3 Pro) |
|---|---|---|
| `a_zh_seedvc_v2anon` (A6, Seed-VC v2 anonymization-only) | `.venvs/a_zh_seedvc` (symlink `.venvs/a_zh_seedvc_v2anon`) | ~4 h (demo + test split, RTF ~7 on MPS) + eval ~15 min |
| `a_zh_seedvc` (A6, Seed-VC v1, random LibriSpeech target) | `.venvs/a_zh_seedvc` | ~4 h + eval |
| `a_zh_salt` (A13) | `.venvs/a_zh_salt` | < 1 h (all 852 utts) + eval |

**Exact commands to resume** (from the repo root, after the restart):
```bash
# whole queue: v2anon → v1 → SALT, each = run + shared.eval; waits for .gpu.lock, releases it between systems;
# resumable (existing outputs are skipped), survives closing the terminal
nohup systems/a_common/run_queue.sh > data/a_agent/run_queue.log 2>&1 &
tail -f data/a_agent/run_queue.log
# or one system only:
nohup systems/a_common/run_queue.sh a_zh_salt > data/a_agent/run_queue.log 2>&1 &
# manual equivalent for one system (take .gpu.lock yourself first):
HF_HUB_OFFLINE=1 .venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc_v2anon/run.py --splits test
.venvs/eval/bin/python -m shared.eval.run --system a_zh_seedvc_v2anon
```
If a run is interrupted, delete `.gpu.lock` **only if it starts with "AGENT-A"**, then rerun the same command: finished clips are skipped.

**After the runs:** fill `research/05` §4.4 (Seed-VC) and §4.5 (SALT) + the §4.0 table, set A6/A13 ✅ in TASKS, and time SALT warm on a 5 s CPU clip to set its `live_demo`.
**Blocked on a Linux/CUDA machine** (Colab/Kaggle/CADT): A3 SSL-SAS (py3.8 + torch 1.8.2+cu111), A5 multilingual SSL-SAS (faiss-gpu, training), A12 StreamVoiceAnon (hard-coded CUDA).
- 2026-10-03 AGENT-W: **W7 design decided by the user** (not built yet): answers stored as a gitignored CSV on the lab Mac (lab app); VoicePrivacy-style tests: naturalness 1–5, intelligibility 1–5, same-speaker pairs (~20 min per rater); 10–20 native Khmer raters; simple on-page consent, anonymous rater ID, no personal data. Waiting for the user's go to build.

## 2026-10-03 — AGENT-W: HANDOFF before laptop restart
**State: nothing in progress.** No AGENT-W process, server, share link, queued job or lock-wait is running; AGENT-W holds no `.gpu.lock`. No partial outputs.
- **Done:** W0–W6, W8 (✅ in TASKS.md). All code is in `website/` (uncommitted: `git status` shows `website/` untracked + edits to TASKS.md/PROGRESS.md; the user commits).
- **Generated, safe to delete/rebuild (gitignored):** `website/build/space/` (`build_space.py --check`), `website/build/synthetic_results/` (`make_mock.py --synthetic`), `website/build/lab.log`, `website/mock_results/*/audio/*.wav` (`make_mock.py`), `website/.gradio/`. Temp audio in `$TMPDIR/kvp_live/` is deleted by the app (the restart clears it anyway).
- **Open:** (1) `b_km_asr_tts` not yet tried in the lab; (2) W7 not started, design decided (see TASKS W7), waiting for the user's go.

**Resume commands** (from the repo root, after the restart):
```bash
.venvs/website/bin/python -m pytest website/tests -q          # expect 14 passed
cat .gpu.lock                                                  # no file = free to test
website/run_lab.sh --local                                     # lab check incl. b_km_asr_tts (Try it), Ctrl+C to stop
website/run_lab.sh                                             # for a meeting: public link (DEPLOY.md Part A)
.venvs/website/bin/python website/build_space.py --check       # only if the public Space build is needed
```

## 2026-10-03 06:35 — AGENT-B HANDOFF (paused for laptop restart)
**State when paused.** No AGENT-B job is running. B2 and the attacker-set download were stopped cleanly, and `.gpu.lock` was released. Nothing is queued: all earlier queue scripts were stopped. **After the restart, first check for a stale lock:** `cat .gpu.lock`. If it names a job whose process no longer exists, delete it.

**Done since the last entry**
- **B1 ✅** (TASKS + `research/06` §B1). Khmer pool vs. English pool (random selection): EER ignorant 45.1 vs. 41.0, Δ +4.1 [0.4, 7.7]; CER 24.4 vs. 27.6, Δ −3.1 [−6.2, −0.1] (paired speaker bootstrap, new `shared/eval/compare.py`). Same-gender selection *lowers* EER against the pretrained attacker. The Khmer pool's CER gain comes mostly from female iAny speech (38.3 → 31.2).
- New shared tooling: `shared/eval/compare.py` (paired A-vs-B CIs from the caches); opt-in `cer_alt` metric; `shared/eval/attacker.py` (B7, untested); `shared.batch` `--sets attacker_train_v1` → `data/attacker/anon/<id>/`; `shared/data_prep/build_attacker_set.py` (resumable).
- B4: fairseq-free SSL-SAS port (`systems/b_km_sslsas/`, smoke-tested), Zenodo weights extracted, pseudo-speakers built for both pools.

**Partial outputs (all resumable; finished files are skipped)**
| What | Where | Done |
|---|---|---|
| B2 outputs | `results/b_km_asr_tts/audio/`, `eval_audio/` | 20/20 demo, 159/832 eval. No `run_log.json` yet, so per-utt ASR text is only logged for files made in the resumed run |
| B3 training data | `data/b_agent/pknn_train/` | 930 / ~3,500 clips. One shard file is left in `data/b_agent/ddd_shards/data/` (reused) |
| B7 attacker set | `data/attacker/libri100/` + `_partial.csv`, `_done_shards.txt` | 7/14 shards, 146/251 speakers. `shared/sets/attacker_train_v1.csv` is written only at the end |

**Resume commands (from the repo root, in this order).** Each line is < 2 h, so it fits one background task. Prefix with `caffeinate -i` so the Mac does not sleep mid-job. `L=systems/b_common/with_lock.sh` waits for, takes and releases `.gpu.lock`.
```bash
L=systems/b_common/with_lock.sh
# 1. B2 (finish run ~30 min, then eval ~25 min)
$L "B2 run" .venvs/b_km_asr_tts/bin/python -m shared.batch --system b_km_asr_tts --entrypoint systems/b_km_asr_tts/anonymize.py:anonymize
python3 systems/b_common/card.py b_km_asr_tts
$L "B2 eval" .venvs/eval/bin/python -m shared.eval.run --system b_km_asr_tts --metrics asv,cer,mos,f0,demo,cer_alt
$L "cer_alt original" .venvs/eval/bin/python -m shared.eval.run --system original --metrics cer_alt
# 2. B7 attacker set (network only, no lock needed; ~40 min), then add those speakers to the SSL-SAS pseudo table
.venvs/eval/bin/python -m shared.data_prep.build_attacker_set
.venvs/b_km_sslsas/bin/python systems/b_km_sslsas/build_pseudo.py
# 3. B3 data (resume ~90 min) + training (MPS)
$L "B3 prepare" .venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/prepare_data.py
$L "B3 train"   .venvs/b_km_private_knnvc/bin/python systems/b_km_private_knnvc/train_predictors.py
# 4. B3 runs (Khmer predictors, then English-predictor ablation), each: run → card → eval
for id p in b_km_private_knnvc km b_km_private_knnvc_enpred en; do
  $L "B3 run $id" .venvs/b_km_private_knnvc/bin/python -m shared.batch --system $id --entrypoint systems/b_km_private_knnvc/anonymize.py:anonymize --params "{\"predictors\": \"$p\"}"
  python3 systems/b_common/card.py $id
  $L "B3 eval $id" .venvs/eval/bin/python -m shared.eval.run --system $id
done
# 5. B4 runs (3 systems), each: run → card → eval
for id pool voc in b_en_sslsas en libritts b_km_sslsas_kmpool km libritts b_km_sslsas_multilan_kmpool km multilan; do
  $L "B4 run $id" .venvs/b_km_sslsas/bin/python -m shared.batch --system $id --entrypoint systems/b_km_sslsas/anonymize.py:anonymize --params "{\"pool\": \"$pool\", \"vocoder\": \"$voc\"}"
  python3 systems/b_common/card.py $id
  $L "B4 eval $id" .venvs/eval/bin/python -m shared.eval.run --system $id
done
# 6. B7 semi-informed attacker: per system, anonymize the attacker set in the system's own venv, then fine-tune + score
#    (first test on `original`: no anonymization needed)
$L "B7 original" .venvs/eval/bin/python -m shared.eval.attacker --system original
#    e.g. for B1:
$L "B7 anon b_km_knnvc_kmpool" .venvs/b_km_knnvc_kmpool/bin/python -m shared.batch --system b_km_knnvc_kmpool --entrypoint systems/b_km_knnvc_kmpool/anonymize.py:anonymize --params '{"pool": "km", "selection": "random"}' --sets attacker_train_v1
$L "B7 b_km_knnvc_kmpool" .venvs/eval/bin/python -m shared.eval.attacker --system b_km_knnvc_kmpool
```
Priority for B7: original, A1/A2/A4 (Track A entrypoints, in their venvs), B1 random + same-gender + EN control (this tests the same-gender question), B2, B3, best B4.

**Lessons**
- One background task is killed after 2 h. Never chain several lock-waiting jobs in one task. Start each step when the lock is free.
- The Mac slept 23:03–06:17 and stalled everything. Use `caffeinate -i`.
- DNS dropped twice on 2026-10-02 (huggingface.co and google.com). The network scripts are resumable.

**Write-ups still to do:** `research/06` §B2–B4 + B7, and the B3 results vs. A4.

## 2026-10-03 ~06:50 — AGENT-A handoff to kitty tab (short session, stopped by the coordinator)
**State: nothing running, no AGENT-A lock, no partial files.** The lock is currently held by AGENT-B (`B2 run started 2026-10-03 06:38:20`, step ① of the lead's lock order). AGENT-A started no jobs and wrote no notebooks this session.
- **Edits:** `research/05` line 1 had a stray "clau" before the title. I removed it, and that is the only file change.
- **Checked:** `systems/a_common/run_queue.sh a_zh_salt` runs SALT alone and is lock-aware (it waits with noclobber and releases with `rm` + trap). It must **not** be started until B2 has finished (look for `results/b_km_asr_tts/metrics.json`) **and** the lock is free, because the script grabs a free lock immediately.
- **Research for the GPU notebooks (no files written yet):**
  - **A12 StreamVoiceAnon** (@ `2017051`, HF `Plachta/StreamVoiceAnon` rev `3684dff`). Paper settings ([arXiv 2601.13948](https://arxiv.org/abs/2601.13948) §3.3 / Table 1): α = 0.9, delay d = 2, refs = "cross-ds-4rnd" (1 utt each from VCTK, VoxCeleb1, CREMA-D, ESD; each randomly cropped to 3 s). Results on LibriSpeech: WER 4.71, EER lazy 47.72, semi 18.98. VoxCeleb1 and ESD need registration, so the notebook should use the paper's **`vctk-4rnd`** strategy (4 random VCTK utterances, 3 s random crops, seeded by utt_id). Table 1 has no numbers for vctk-4rnd, so say so. VCTK 48 kHz parquet: HF `sanchit-gandhi/vctk` (27 shards, 11.7 GB, sorted by speaker, so download a few evenly spaced shards). Model SR is 44.1 kHz. Use `InferenceWrapper.infer(src, [refs], output_path=..., delay=2, alpha=0.9)`. Its built-in crop takes the first N s, so random-crop in our wrapper. Set the torch seed per utt (noise mixing + sampling). The content tokenizer is a causal ConvNeXt mel encoder with ASR distillation; training data = Emilia [verify languages]. requirements.txt mixes torch nightly cu126 with torch==2.4.0: use Colab's torch and install the remaining pins.
  - **A3 SSL-SAS "as released" is possible after all**: the LibriTTS-500 pool x-vectors **are** published as a GitHub release asset, `https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/libritts_train_other_500_xvector.tar.gz` (HTTP 200, 149 MB, checked today; referenced in `selec_anon/compute_ori_spk_vector/00_extract_emb_fbank.sh`). That corrects the note in TASKS §6 that "Zenodo does not ship the pool". Official selection: rand_level=spk, same gender, 200 farthest, 100 averaged, seed 2020 (`selec_anon/compute_anon_spk_vector/01_run.sh`). Released HiFi-GAN: `libri_tts_clean_100_fbank_xv_ssl_freeze`. FYI for AGENT-B's `b_en_sslsas` / B4 as well.
- **Next step (new AGENT-A tab):** (1) write `systems/a_zh_streamvoiceanon/` (anonymize.py + run.py on `a_common.runner`) + a Colab notebook, plus a pack script that zips `data/khm/clips` (97 MB) + `shared/sets` + `shared/io.py` + `systems/a_common` for upload. The user uploads it; the output zip unpacks into `results/<id>/`, then run `shared.eval` locally. Do the same for A3 with the provided pool. (2) When B2 is done and the lock is free: `caffeinate -i nohup systems/a_common/run_queue.sh a_zh_salt > data/a_agent/run_queue.log 2>&1 &`. (3) Then A11 and Seed-VC per the lead's lock order (TASKS §6).

## 2026-10-03 — AGENT-W handoff to kitty tab
**State: nothing running.** AGENT-W started no server, share link or job and holds no `.gpu.lock` (the current lock is AGENT-B's B2 run).
- **Done this session:** re-verified after the restart (14 tests pass). **Fixed a real bug** found by a flaky test: `live._tmp_wav` assumed `$TMPDIR/kvp_live` exists, so after a reboot the first Try-it (with `--no-warmup`) failed with FileNotFoundError. Now it creates the folder (`website/live.py`); tests pass from a deleted temp folder. W7 claimed (🔵 AGENT-W).
- **W7: no code written yet, no partial files.** Protocol source checked: **VoicePrivacy 2022 eval plan §5.3** ([arXiv 2203.12468](https://arxiv.org/abs/2203.12468)). Naturalness and intelligibility are rated on one utterance at a time. Speaker verifiability uses pairs: A = **original enrollment** utterance (same or different speaker), B = original or anonymized trial. VPC uses **1–10 scales** and a "TV/radio interview" role-play instruction (verbatim text in the PDF). Original-same and original-different pairs are its **anchors** (DET curves). We use 1–5 (the user's choice): state this as a deviation.
- **Planned W7 build (next AGENT-W):**
  - `website/listening.py`: library + CLI `plan` / `summary`.
  - Plan = frozen JSON in `website/listening_data/plans/`. Conditions = `original` + every system with `metrics.json` and eval outputs for all chosen utterances (`b_km_asr_tts` only after B2 finishes).
  - Pool = eval_v1 **test** `role=trial` utterances, 2–7 s (430 available), ordered round-robin by speaker/gender, avoiding repeated `sentence_id` per rater (iAny speakers share sentences).
  - Per rater (index r assigned under a file lock):
    - Quality block: k clips per condition, rated for naturalness + intelligibility together. Condition = `conds[(j+r) % C]` (Latin-square rotation), no text shown.
    - Pair block: m same-speaker pairs per system (A = original enroll, B = system output), plus anchors original-same and original-different (same gender).
    - Attention checks: 2 identical-file pairs (pass if ≥ 4) and 1 cross-gender original pair (pass if ≤ 2).
    - Both blocks are shuffled with the rater seed.
  - Stimuli are copied per session to random file names (`website/listening_data/stim/<rater>/`, loudness-normalized via `shared/io.normalize_loudness`, no download button) so URLs don't reveal the system. Require "played" before Next (Audio `.play` event).
  - Storage: append-only CSVs `website/listening_data/answers/{sessions,responses}.csv` (gitignore them in `website/.gitignore`). Each row is written with `fcntl.flock` + O_APPEND as soon as an item is answered. Rater ID = random uuid. Consent and "native Khmer speaker" are required checkboxes; only consent = yes and headphones yes/no are stored.
  - Summary: per condition, n, mean ± 95% CI (t-interval + rater-cluster bootstrap) and share of pairs rated 4–5 "same". Raters who fail an attention check are excluded and the count is reported. No responses → no output.
  - Defaults to tune for ~20 min: k = 4, m = 3, 3 + 3 anchors. Estimated time is printed by `plan`.
  - Tab shown only in lab mode. English + Khmer endpoint labels, marked [verify] for a native check. DEPLOY.md: "how to run a listening session". Tests: rotation balance, concurrent appends, summary on fixture CSVs, no-data case.
- **Still open from the earlier handoff:** lab check of `b_km_asr_tts` (needs B2 done + free lock).

## 2026-10-03 06:51 — AGENT-B handoff to kitty tab
**Running detached (nohup, ppid 1, survive this session; both resumable, finished files are skipped):**
- **B2 run** (lock order ①): PID 16283 (`with_lock.sh`) → python PID 16292. `.gpu.lock` = "AGENT-B: B2 run started 2026-10-03 06:50:14", released automatically when the run exits. Log `data/b_agent/b2_run.log`. 413/832 eval clips done (demo 20/20), ~15 clips/min → ~30 min left.
- **B7 attacker-set download** (no lock): PID 16284. Log `data/b_agent/b7_attacker_set.log`. 1,348 clips in `data/attacker/libri100/`, shards up to 0011 done (216/251 speakers).
- Earlier logs of this session: `data/b_agent/logs/b2_run_20261003.log`, `data/b_agent/logs/b7_attacker_set_20261003.log`.

**Code fixes this session (not run yet):**
- `shared/eval/attacker.py`: **bug fixed before the first run.** SpeechBrain's `from_hparams` defaults to `freeze_params=True` (sets `requires_grad=False` everywhere), so the "fine-tuned" attacker would only have trained the new head and `eer_semi` would ≈ lazy EER. Now `freeze_params=False` + explicit `requires_grad_(True)` + a trainable-param count print. Still untested end to end: first run `$L "B7 original" .venvs/eval/bin/python -m shared.eval.attacker --system original`.
- `shared/eval/run.py`: a later harness rerun now keeps `eer_semi`'s CI (`eer_ci95.eer_semi`), `details.<split>.asv.semi` and a correct `notes` line (previously these were dropped/overwritten).
- `research/06`: design text for §B2 and §B4 (results still "pending").

**Next (new AGENT-B tab):** when `b2_run.log` shows `[done …, exit 0]`: `python3 systems/b_common/card.py b_km_asr_tts`, then `$L "B2 eval" … --metrics asv,cer,mos,f0,demo,cer_alt` and `$L "cer_alt original" … --metrics cer_alt` (commands in the 06:35 handoff), then post a B2-done note for AGENT-A (SALT ②) and AGENT-W. When the attacker download finishes (`shared/sets/attacker_train_v1.csv` exists): `.venvs/b_km_sslsas/bin/python systems/b_km_sslsas/build_pseudo.py`. Then follow the 06:35 handoff steps 3–6.

## 2026-10-03 11:30 — AGENT-B: B2 ✅, attacker set ✅, B3 slot ③ running
- **B2 `b_km_asr_tts` done** (lock ① released 07:36; AGENT-A's SALT ② ran after it). 852/852 outputs, RTF 0.86 on CPU. Test split: **EER ignorant / lazy 51.2 / 49.8** (chance level), **CER 31.3** (orig 7.6; circular ASR), **cer_alt 41.5** (orig 22.3, independent Whisper-Khmer on iAny), UTMOS 2.49, ρF0 0.32. `cer_alt` is now also in `results/original/metrics.json` (22.25).
  - **Finding:** the content loss comes from **MMS-TTS-khm**, not the ASR. On 230 CER clips with logged transcripts, the in-system ASR loses 7.7 CER (= the original level), and reading the TTS audio back adds ~24 points (Qwen3) / ~39 (Whisper) relative to the system's own text. So the circular-CER concern is small.
  - vs. best B1 (`b_km_knnvc_kmpool`, paired): EER ignorant +6.1 [2.1, 10.0], CER +6.8 [0.2, 12.2]. On Khmer the "max-privacy" cascade is *less* intelligible than kNN-VC with a Khmer pool. Details: `research/06` §B2.
- **Cards:** `systems/b_common/card.py` now sets `live_demo` from the measured warm CPU RTF (5 × RTF < 30 s) and records `live_demo_basis`. B1 (3 cards) and B2 are now `live_demo: true` (was hard-coded false). FYI AGENT-W: B1 needs the DDD pool under `data/`, so your Space build drops it automatically, but it works in the lab.
- **B7 attacker set done:** `shared/sets/attacker_train_v1.csv` = LibriSpeech train-clean-100, 251 speakers (125 F / 126 M), 1,530 clips, 2.53 h. `attacker.py` still untested (lock ⑧).
- **B4 prep:** pseudo-voices rebuilt for all 315 speakers (eval + attacker), plus the released LibriTTS-500 pool option (`pool="libritts500"`, released 200 → 100). AGENT-A's A3 already runs that configuration, so it is B4's baseline and I dropped my duplicate run. `anonymize()` now works for unseen speakers (live lab), and `convert`/`model` are unchanged for A3. B4 = 3 runs at lock ⑥.
- **Running now:** B3 prepare + train under lock ③ (`systems/b_common/b3_prepare_train.sh`, nohup, log `data/b_agent/logs/b3_prepare_train_20261003.log`). The lock releases when training ends, then AGENT-A's Seed-VC v2anon ④ can start.
- `research/06`: §B2 results, §B4 pools (Zenodo correction), new §B7 protocol incl. the cross-language caveat (English attacker training, Khmer test).

## 2026-10-03 11:40 — AGENT-A: A13 SALT ✅, A3 ready on the Mac, A12 Colab bundle ready, A5 dropped, A11 set built
**Results**
- **A13 `a_zh_salt` ✅** (lock slot ②, 07:37–07:59): 852 utts, CPU RTF 0.144. Test split: **EER ignorant 36.5 % [32.3–41.4], lazy 39.4 % [37.0–43.0], CER 30.8 %** (iAny 37.5, SLR42 16.4), UTMOS 2.64 (best so far), ρF0 0.70.
  - Paired vs A2 kNN-VC (`shared.eval.compare`): ΔEER ignorant −4.5 [−8.4, −0.8], ΔCER +3.2 [−0.6, 7.2]. Mixing 4 voices does **not** beat a single random kNN-VC target on Khmer (confound: SALT ships WavLM-Base, A2 uses WavLM-Large).
  - Live: warm 0.7 s for a 5 s clip → `live_demo: true` (card + `results/a_zh_salt/system.json`). `research/05` §4.5.

**Systems built this session**
- **A3 `a_en_sslsas`: runs on the Mac, no Colab needed.** It uses AGENT-B's fairseq-free port (imported read-only), plus the authors' **released LibriTTS-500 pool x-vectors** from the GitHub release `provided_xvector` (1,160 spk; not in Zenodo), plus the official selection (same gender, 200 farthest → 100 averaged, speaker level, seed "2020"). Code in `systems/a_en_sslsas/` (`build_pool.py`, `anonymize.py`, `run.py`), venv `.venvs/a_en_sslsas`.
  - Source x-vectors match B's extraction (cosine 1.0000).
  - Smoke test RTF 0.22 CPU; live warm 1.0 s → `live_demo: true`.
- **A12 `a_zh_streamvoiceanon`: ready for the user's GPU run.** Code in `systems/a_zh_streamvoiceanon/`, plus `colab_streamvoiceanon.ipynb` and the packer `systems/a_common/pack_colab.py`.
  - Paper settings: α 0.9, delay 2, *vctk-4rnd* references (4 random VCTK speakers × 3 s random crop, seeded per utt). The headline *cross-ds-4rnd* needs VoxCeleb1/ESD registration; Table 1 has no vctk-4rnd numbers.
  - VCTK pool: 359 refs, 107 speakers, fetched row by row through the HF datasets-server (the parquet shard downloads kept dropping).
  - Checks: all 5 model parts instantiate with the notebook's minimal installs. The 132 MB bundle `data/a_agent/colab/a_zh_streamvoiceanon_bundle.zip` runs from an isolated unzip up to the CUDA check.
  - License: code Apache-2.0 (not MIT).
- **A5 ❌ dropped**: multilingual SSL-SAS ships training code only (no trained soft-mHuBERT / HiFi-GAN). Belongs to B4. `research/05` §2.5.
- **A11 planned + coded**: `systems/a_common/sanity_libri.py`; set `data/a_agent/sanity_libri/` = LibriSpeech dev-clean, 40 spk, 520 utts, 8,000 same-gender trials. Pass criteria fixed in advance in `research/05` §6. Needs ~40 min under the lock, not yet in the lock order.

**Running (detached):** `systems/a_common/after_slot.sh` (log `data/a_agent/run_queue_slot4.log`) starts **slot ④** right after B3 prepare + train writes `data/b_agent/private_knnvc_km/train_report.json`. It holds one lock (`KEEP_LOCK=1`) for A3 run + eval (~30 min) → Seed-VC v2anon run + eval (~4 h).
- New tooling: `run_queue.sh` got `KEEP_LOCK=1` and the `a_en_sslsas` id; `after_slot.sh` got `FREE_CHECKS`/`POLL`.

**User action (A12):** upload `data/a_agent/colab/a_zh_streamvoiceanon_bundle.zip` to Drive `MyDrive/khmer_anon/`, open `systems/a_zh_streamvoiceanon/colab_streamvoiceanon.ipynb` in Colab on a GPU runtime, run all, then `unzip -o ~/Downloads/a_zh_streamvoiceanon_results.zip -d .` at the repo root.

**Next (AGENT-A):** when slot ④ ends, write A3 + v2anon results (`research/05` §4.4/§4.6), plus paired comparisons (A3 vs `b_en_sslsas` / `b_km_sslsas_kmpool` once B4 has run). Seed-VC v1 = slot ⑦. A11 in a free gap. A12 eval when the user brings back the results zip.

## 2026-10-03 11:45 — AGENT-W: W7 listening test ✅, B2 lab check ✅, scatter labels
**State: nothing running.** No AGENT-W server, share link, tunnel or job; AGENT-W holds no lock (its only lock, 11:25:15 → 11:28:04, was for the lab check). No public link was opened this session (`--local` only).

**W7 built (user's go + design from the 2026-10-03 entries)**
- `website/listening.py` (library + CLI `plan` / `status` / `summary`) and `website/listening_ui.py` (the **Listening test** tab, lab mode only). Protocol from the VoicePrivacy 2022 eval plan §5.3 ([arXiv 2203.12468](https://arxiv.org/abs/2203.12468), wording checked in the PDF): Part 1 = one clip at a time, naturalness + intelligibility; Part 2 = A = original enrollment clip, B = system output for the same speaker, or original anchors (same / different speaker, same gender); TV/radio role-play intro adapted from VPC. **Deviations to state in the thesis:** 1–5 scales (VPC: 1–10), anonymized pairs are same-source only, 3 attention checks added (2× identical pair ≥ 4, 1× cross-gender pair ≤ 2; raters failing or not reaching them are excluded).
- Balance: Latin-square rotation (each rater hears every condition k times, never the same utterance or sentence twice in Part 1; a group of C raters covers every utterance × condition once; Part 2 rotates systems the same way). Plan = frozen JSON with every rater's items (~0.9 MB for 40 raters).
- Storage: gitignored append-only `website/listening_data/answers/{sessions,responses}.csv`, written per answer under `fcntl` lock (rater index handed out under the same lock). No personal data: random code, consent, headphones yes/no. Stimuli = loudness-normalized copies (`shared/io.py`) under random names, deleted at the end of a session (leftovers after 6 h). Players: no download button, no playback-speed button (speed would change pitch / naturalness).
- Summary: per condition mean + 95% CI (rater-cluster bootstrap; t-interval in the JSON), share of pairs rated 4–5 "same", raters used / excluded.
- **Default plan on today's results (dry run 11:50):** 9 conditions (original + 8 systems, now incl. `b_km_asr_tts` and `a_zh_salt`), 69 items, ~18 min (rough estimate); Latin square complete every 9 raters (Part 1) / 8 (Part 2). Each new finished system adds ~8 items. **No real plan was saved**: the user freezes it once the system list is final (`DEPLOY.md` Part C, `--systems` to pick fewer).
- Checked: 5 new tests (plan balance, session flow + summary with pass / fail / incomplete raters, 4 processes × 25 concurrent appends, no-data CLI, tab only in lab mode); key assertions mutation-checked. Full run in headless Chromium at 1280 px and 390 px (consent gating, play-before-next, Part 2 switch, thank-you page, stimuli deleted) against a scratch data folder (`LISTENING_DATA`), so the real answers folder is empty.
- `DEPLOY.md` Part C (how to freeze a plan, run a session, get results, privacy), README updated.

**Lab check of `b_km_asr_tts` (open item from W8):** `run_lab.sh --local --ignore-lock` while holding my own lock: 8 systems live. ASR→TTS on a 4.2 s female iAny clip: 21 s first run (19.5 s model loading; estimate said ~35 s), **3 s warm**, ECAPA similarity 0.13 ("another person"), recognized text identical to the reference transcript. B2 (EER lazy 49.8 %, CER 31.3 %) and SALT render correctly on Listen / Leaderboard / Systems; "Data problems" is empty.

**Fix found during the check:** with 9 systems the EER-vs-CER scatter labels overlapped (CER 24–32 % cluster) and two line notes covered a marker / label. `app.label_positions` now places each label in the first free of 8 spots (avoiding markers, error bars, other labels, the line notes); the notes moved; labels are hidden on screens < 600 px (tap a point instead). New test (20 total).

**For the user:** (1) have a native speaker check the Khmer strings in `website/listening_ui.py` (`KM`) and `app.py` [verify]; (2) when the systems are final: `.venvs/website/bin/python website/listening.py plan`, commit the plan file, then run sessions with `website/run_lab.sh` (DEPLOY.md Part C); (3) Ctrl+C after every session so no public link stays up.
**Next (AGENT-W):** nothing blocking. When new systems finish (B3, B4, Seed-VC), re-check that they render; the website picks them up automatically.

## 2026-10-03 12:30 — AGENT-W: website ready for 12+ systems and partial eer_semi (LEAD request)
**State: nothing running** (no server/link/lock). Watching `results/*/metrics.json` from now on (every ~10 min, local file checks only).
Stress-tested with a scratch copy of `results/` + 8 fake systems named like the upcoming ones (A3, Seed-VC ×2, B3 ×2, B4 ×3), crowded on purpose, half with `eer_semi`, plus one "running" system without metrics. Fake data lived only in the scratchpad, never in `results/`. Fixed what it showed (`website/app.py`):
- **Scatter labels**: labels are annotations placed by `label_positions` (8 spots next to the point, then further spots with a thin leader line; cost = overlap + distance + line crossings). With 17 systems every label is readable. **Broken axis**: a CER outlier (> max(60 %, 2.5 × median), today A4 at 114 %) sits at the right edge as ▶ with "→ CER 114%" in its label and the true CER in the hover, so the other systems are no longer squeezed into ~15 % of the width. The line notes ("50 % = attacker is guessing", "original CER") are shape labels now; on phones (< 600 px) only the point labels are hidden.
- **Partial `eer_semi`**: the attacker switch handles systems without it; the note under the plot says "No semi-informed EER yet: …" (with one line on why), plus separate lines for "Evaluation pending", "Failed" and "Unreadable results". With no `eer_semi` at all (today) the plot says "No system has a semi-informed EER yet." The leaderboard shows "—" and sorts missing values last (already did).
- **"Data problems"**: a system that has `system.json` but no `metrics.json` yet (normal mid-run) is listed as "Evaluation pending", not as a problem.
- Tests: 21 pass (new: crowded-cluster label test with 17 points, off-scale + partial-semi + pending test; key assertions mutation-checked). Real results re-checked on desktop and a 390 px phone view.

## 2026-10-03 12:10 — AGENT-B: B3 predictors trained (slot ③ done 11:58)
- Slot ③ (B3 prepare + train) ran 11:28–11:58 and released the lock. AGENT-A's slot ④ (A3 + Seed-VC v2anon, KEEP_LOCK) took it at 11:58:24.
- **Data:** DDD 1,811 clips, 4.89 h (the planned ≥ 5 h stop; the "~3,500 clips" in my earlier handoff was a wrong estimate), 17 speakers, uneven (2 speakers > 1 h, 4 < 2 min). Held out: `f-adt3-0001`, `m-adt4-0002` (26 clips, 6.4 min).
- **Report** (`data/b_agent/private_knnvc_km/train_report.json`): phone val/test frame acc 0.846 / 0.798, PER 12.8 / 19.8 %. Duration test MAE 1.30 frames vs. 1.79 for a per-phone mean lookup. Losses fall without overfitting.
- **English vs. Khmer predictors on the held-out Khmer speakers** (new `systems/b_km_private_knnvc/compare_predictors.py`): the English phone predictor labels **72.7 % of Khmer speech frames as SIL** and finds 31 % of phone boundaries (F1 0.40). The Khmer predictors: 5.1 % and F1 0.91. Since Private kNN-VC matches frames within the predicted phone, this is a concrete mechanism for A4's CER 113.6 (to be confirmed by the B3 runs). Both shorten pauses (silence → 56–68 % of its length). Written up in `research/06` §B3.
- **Queued (detached, gated, one lock job each):** slot ⑤ B3 runs + evals (`b_km_private_knnvc`, `_enpred`). It waits for AGENT-A's slot ④ to release, via `systems/b_common/after_lock_of.sh`, which first waits until the previous holder has the lock so it never races for a briefly free lock. Slot ⑥ B4 (3 runs + evals) is gated on slot ⑤ holding the lock. Logs: `data/b_agent/logs/b3_runs_20261003.log`, `b4_runs_20261003.log`.

## 2026-10-03 12:22 — AGENT-A: A3 SSL-SAS ✅ (slot ④ part 1), Seed-VC v2anon running
- **A3 `a_en_sslsas` ✅**: 852 utts, CPU RTF 0.128. Test split: EER ignorant **45.1 %** [39.7–49.8], **lazy 12.9 %** [10.7–15.1], CER **29.6 %**, UTMOS **2.93** (best so far), ρF0 0.70.
  - Paired (Δ = A3 − other): vs A2 lazy **−30.3** [−34.0, −26.5], CER +2.1 [−1.7, 6.3]; vs SALT ignorant +8.6 [2.8, 14.4]; vs A4 CER −84.0.
  - Finding: the released speaker-level pseudo-voice (`rand_level=spk`, original F0 kept) is easily re-linked by the lazy attacker. Same as VPC 2026 BM1 (lazy 4–9 %) on other languages, so the harness reproduces a known weakness on Khmer. FYI to AGENT-B (B4 keeps this design) in TASKS §6. `research/05` §4.6, §4.0.
- **Running:** slot ④ part 2 = Seed-VC v2anon (579 utts demo + test, ~4 h, started 12:21, same lock). Slot ⑦ (Seed-VC v1 → A11) is queued detached (`data/a_agent/run_queue_slot7.log`); it waits for v2anon + all three B4 `metrics.json`.

## 2026-10-03 12:25 — AGENT-B handoff (stop for push)
**State:** AGENT-B holds **no** `.gpu.lock` (it is held by AGENT-A, slot ④ since 11:58:24: A3 + Seed-VC v2anon, ~4.5 h). No half-done edits: every file listed below is consistent.

**Done this session:** B2 ✅ (run + card + eval incl. `cer_alt`, plus `cer_alt` for `original`, stage analysis: the loss comes from MMS-TTS-khm). B7 attacker set ✅ (251 spk, 2.53 h). B3 predictors trained ✅ (slot ③), plus the English vs. Khmer predictor comparison (EN labels 73 % of Khmer speech as SIL). B4 prep ✅: pseudo-voices for 315 speakers, released LibriTTS-500 pool option, `anonymize()` works for unseen speakers in the live lab, A3 = B4 baseline, my duplicate `relpool` run dropped. `card.py` sets `live_demo` from the measured CPU RTF (B1 ×3 and B2 now live). Written up in `research/06` §B2, §B3 (training + predictor comparison), §B4 pools, §B7 protocol.
New files: `systems/b_common/{b2_finish.sh, b3_prepare_train.sh, b3_runs.sh, b4_runs.sh, after_lock_of.sh}`, `systems/b_km_private_knnvc/compare_predictors.py`. Data (gitignored): `data/b_agent/private_knnvc_km/` (predictors, `train_report.json`, `predictor_comparison.json`), `data/b_agent/sslsas/pool_*_spk.npz` + `pseudo_{km,en,libritts500}.json`, `data/b_agent/SSL-SAS/selec_anon/output_ori_spk_vector/libritts_train_other_500/` (released pool, 149 MB tarball alongside).

**Still queued on this Mac (detached, nohup + caffeinate, ppid 1; leave them running):**
| Slot | Job | PIDs | Log | Trigger |
|---|---|---|---|---|
| ⑤ | B3 runs + card + eval: `b_km_private_knnvc` (KM predictors) → `b_km_private_knnvc_enpred` (EN ablation) | 38943 (`with_lock.sh`), parent 38945 | `data/b_agent/logs/b3_runs_20261003.log` | takes the lock as soon as AGENT-A's slot ④ releases it (polls every 20 s) |
| ⑥ | B4 runs + card + eval: `b_km_sslsas_kmpool` → `b_km_sslsas_multilan_kmpool` → `b_en_sslsas` | 39029 (`after_lock_of.sh`), parent 39031 | `data/b_agent/logs/b4_runs_20261003.log` | waits until the lock text starts with "AGENT-B: B3 runs", then takes the lock when ⑤ releases it |
Each slot holds one lock for all its systems and releases it on exit (trap). If the Mac restarts, these jobs die. Restart them with the same commands, which are resumable because existing outputs are skipped:
```bash
K=data/b_agent/private_knnvc_km
REQUIRE=$K/train_report.json nohup caffeinate -i systems/b_common/after_lock_of.sh "B3 runs + evals (slot 5)" "AGENT-A" systems/b_common/b3_runs.sh > data/b_agent/logs/b3_runs.log 2>&1 &
FALLBACK_MIN=100000 nohup caffeinate -i systems/b_common/after_lock_of.sh "B4 runs + evals (slot 6)" "AGENT-B: B3 runs" systems/b_common/b4_runs.sh > data/b_agent/logs/b4_runs.log 2>&1 &
```
(If slot ④ is already over and the lock is free, start ⑤ directly with `systems/b_common/with_lock.sh "B3 runs + evals (slot 5)" systems/b_common/b3_runs.sh`.)

**Next steps (AGENT-B):**
1. When ⑤ ends: check `results/b_km_private_knnvc{,_enpred}/metrics.json`. Then run `.venvs/eval/bin/python -m shared.eval.compare a_en_private_knnvc b_km_private_knnvc`, then `b_km_private_knnvc_enpred b_km_private_knnvc` (isolates the predictors; same Khmer targets), and A2 `a_en_knnvc` vs. B3. Also compute per-gender/per-dataset CER from the caches (cache values are `{"sig", "v"}` dicts: use `["v"]`). Write `research/06` §B3 "Results (conversion)" and check the SIL mechanism against the outputs. TASKS B3 ✅.
2. When ⑥ ends: compare A3 `a_en_sslsas` vs. `b_km_sslsas_kmpool` (practical), `b_en_sslsas` vs. `b_km_sslsas_kmpool` (pool language at similar size), and `b_km_sslsas_kmpool` vs. `_multilan_kmpool` (vocoder). Write §B4 results. TASKS B4 ✅ (mHuBERT half stays open: needs a GPU).
3. Slot ⑧ (after AGENT-A's Seed-VC v1 ⑦, or in a gap): B7. First `systems/b_common/with_lock.sh "B7 original" .venvs/eval/bin/python -m shared.eval.attacker --system original` (expect eer_semi ≈ the ignorant 2.1 %, a sanity check of the untested script). Then, per system: anonymize the attacker set in the system's venv (`shared.batch … --sets attacker_train_v1` → `data/attacker/anon/<id>/`) + `shared.eval.attacker --system <id>`. Priority: A1/A2/A4, B1 ×3 (the same-gender question), B2, B3, best B4.
4. `research/06` final write-up. B5 (McAdams α sweep, dev → test) is P2 and not started.

**Mac vs. cloud:**
- **Needs this Mac:** everything above. The B3/B4/B7 runs and evals need the venvs in `.venvs/`, the gitignored `data/` (DDD pool, trained predictors, SSL-SAS weights, attacker audio, eval clips) and the eval caches in `results/*/eval_cache/`.
- **Cloud-OK (repo only, no `data/`):** writing `research/06` from the committed `metrics.json` files, reviewing code, and planning B5/B6. B6 (vocoder fine-tune) and the mHuBERT-147 half of B4 need a real GPU and Khmer audio, so they need a data upload first.

## 2026-10-03 12:25 — AGENT-A handoff (stop for push)
**Done this session:**
- A13 SALT ✅ (EER ign/lazy 36.5/39.4, CER 30.8).
- A3 SSL-SAS ✅ (EER ign/lazy 45.1/12.9, CER 29.6, UTMOS 2.93).
- A5 ❌ (training code only).
- A12 StreamVoiceAnon code + Colab notebook + 132 MB bundle ready.
- A11 code + LibriSpeech set ready, pass criteria fixed in `research/05` §6.
- `live_demo: true` for SALT and A3. `research/05` §2.3, §2.5, §4.0, §4.5–§4.8, §6 updated. All files consistent, no half-done edits.

**Still running on the Mac (detached, nohup + caffeinate; do NOT kill):**
| What | PIDs | Log | State / trigger |
|---|---|---|---|
| Slot ④ part 2: Seed-VC v2anon run (579 utts demo + test) → `shared.eval` | `run_queue.sh` 35273 → python 46020 | `data/a_agent/run_queue_slot4.log` | started 12:21, ~4 h at RTF 6–7 (MPS), then eval ~15 min. **AGENT-A holds `.gpu.lock` for it** (text "AGENT-A: slot: a_en_sslsas a_zh_seedvc_v2anon …"). It is not stale while 35273 is alive; it is released automatically at the end |
| Slot ⑦ waiter: Seed-VC v1 run + eval → A11 (`a11_sanity` = `systems/a_common/sanity_steps.sh`), one lock | `after_slot.sh` 39243 | `data/a_agent/run_queue_slot7.log` | waits until `results/a_zh_seedvc_v2anon/metrics.json` + `results/{b_en_sslsas,b_km_sslsas_kmpool,b_km_sslsas_multilan_kmpool}/metrics.json` exist and the lock is free (polls every 5 s). ~4 h + 40 min |

**Partial files:** `results/a_zh_seedvc_v2anon/` (in progress; resumable). Nothing else is partial.
**Stale-lock rule:** if `.gpu.lock` starts with "AGENT-A" but `ps -p 35273` (slot ④) and the slot ⑦ `run_queue.sh` are both gone, delete it and resume with the commands in TASKS A6.

**Next steps (exact):**
1. When slot ④ ends: write v2anon results into `research/05` §4.4 + §4.0, plus `.venvs/eval/bin/python -m shared.eval.compare a_en_knnvc a_zh_seedvc_v2anon`; set the TASKS A6 note.
2. When B4 is evaluated: `shared.eval.compare a_en_sslsas b_km_sslsas_kmpool` (and `b_en_sslsas`) → `research/05` §4.6.
3. When slot ⑦ ends: v1 results (§4.4, compare vs A2), A11 pass/fail against `research/05` §6 using `results/a_sanity_libri/summary.json`, TASKS A6/A11 ✅.
4. A12: when the user brings `~/Downloads/a_zh_streamvoiceanon_results.zip`: `unzip -o … -d .`, then `.venvs/eval/bin/python -m shared.eval.run --system a_zh_streamvoiceanon` under the lock → `research/05` §4.7.

**Mac vs. cloud:**
- **Needs this Mac:** everything with audio or models (`data/` is gitignored and local; venvs in `.venvs/`): all runs, all `shared.eval`, `shared.eval.compare` (reads `results/*/eval_cache`), A11, A12 eval.
- **Needs a CUDA GPU (Colab/Kaggle, user-run):** A12 inference via `systems/a_zh_streamvoiceanon/colab_streamvoiceanon.ipynb` with `data/a_agent/colab/a_zh_streamvoiceanon_bundle.zip` (the bundle is local, not in git).
- **Possible in a cloud session (CPU-only, no `data/`):** writing/editing `research/05` from committed `metrics.json`/`system.json` files, README/doc fixes, code review of `systems/a_*`. Not possible there: anything that runs a system or the harness.

## 2026-10-03 12:23 — AGENT-W handoff (stop for push)
**State: nothing running, nothing half-done.** No AGENT-W server, share link, tunnel, browser script or watcher (the results watcher was cancelled). AGENT-W holds no lock (the current `.gpu.lock` is AGENT-A's A3 + Seed-VC v2anon slot). 21 website tests pass. No public link was opened all session.
- **Done today:** W7 listening test ✅ (tab + `listening.py` + `listening_ui.py`, DEPLOY.md Part C); `b_km_asr_tts` lab check ✅; scatter readable with 12+ systems (leader-line labels, broken axis for CER outliers), partial `eer_semi` handling, running systems shown as "evaluation pending". Details: the 11:45 and 12:30 entries above.
- **Uncommitted at stop:** `website/app.py`, `website/tests/test_website.py` (the 12:30 work, complete and tested). The rest of `website/` was in commit 269f4e2. `website/listening_data/stim/` is an empty gitignored folder made by a lab start; no real listening plan or answers exist.
- **Partial:** LEAD's result watching (request at ~11:50). Seen so far: `results/a_en_sslsas/` (A3) has outputs + `system.json` but no `metrics.json` yet; the site shows it as "Evaluation pending", "Data problems" empty.

**Next (AGENT-W, after the push):**
1. Resume watching: `results/*/metrics.json` every ~10–30 min (my script was `stat`-based; any `until` loop works). Expected: `a_en_sslsas`, `a_zh_seedvc_v2anon`, `b_km_private_knnvc` (+`_enpred`), the 3 B4 SSL-SAS runs, `a_zh_seedvc`, later `eer_semi` (B7), maybe `a_zh_streamvoiceanon`.
2. For each new system: `.venvs/website/bin/python -m pytest website/tests -q`; start the plain site locally (`cd website && GRADIO_SERVER_PORT=7861 ../.venvs/website/bin/python app.py --no-warmup`) and check Listen / Leaderboard (all three attackers) / Systems / "Data problems"; Try-it only in the lab (`website/run_lab.sh --local --ignore-lock` while holding your own `.gpu.lock` briefly). Stop the server afterwards.
3. When `eer_semi` lands: check the Semi-informed view and the note listing systems without it.
4. When B3 + B4 + Seed-VC are evaluated: `.venvs/website/bin/python website/listening.py plan --dry-run` (do **not** save) and post the proposed conditions + minutes per rater here; today's dry run: 9 conditions, 69 items, ~18 min.
5. In a cloud session: the lab (venvs, models, `data/`) and the Mac's `.gpu.lock` are not there; only the plain site, tests and `listening.py plan --dry-run` (needs `results/` audio) can be checked.

## 2026-10-03 12:50 — AGENT-P handoff (stop for push): speech AI course, modules 00–02
**State: nothing running.** AGENT-P holds no lock and has no background job (the model pre-download was stopped; re-running `course/tools/download_models.py` resumes it).

**Done (all in `course/`, built per `course/PROFESSOR_BRIEF.md`)**
- **Module 00 Digital audio ✅**, **01 Speech science + Khmer ✅**: lesson + student lab + executed solution + checkpoint each. **02 ASR foundations**: lesson + lab + executed solution ✅, `checkpoint.md` missing (**resume here**).
- Labs run on CPU (4 threads): 00 and 01 in ~0.1 min, 02 in 7.3 min (inner steps < 30 s; the rest not profiled).
- Results checked against the references: own STFT / HTK mel / MFCC vs librosa (max diff ≤ 5e-7), Levinson–Durbin vs Toeplitz solve (1e-12), own CTC forward loss vs `torch.nn.functional.ctc_loss` (18.5205 both), own greedy decoder = HF processor output.
  - wav2vec2-base-960h on 40 LibriSpeech dev-clean test utterances: WER greedy 2.81 %, beam 2.93 %, beam + char 6-gram LM 2.69 % (λ/β tuned on 20 dev utts of other speakers; LM text checked: 0 eval sentences inside).
  - Khmer: 9.7 (iAny) / 12.0 (SLR42) code points/s median, max 16.7. 0 % of clips violate the CTC length constraint at 50 frames/s; 67 distinct code points.
- Infrastructure:
  - venv `.venvs/course`, pinned `course/requirements.txt` (same torch/transformers/qwen-asr pins as `shared/eval`);
  - `course/common/` (paths, audio, plots, Khmer normalization + CER, EER/DET/minDCF, read-only data readers);
  - `course/tools/build_labs.py`: one `lab_source.py` per module → `lab.ipynb` (solutions stripped) + executed `lab_solution.ipynb`. **Edit the source, not the notebooks.**
- `course/STATUS.md` has the build table, the decided lab plan for modules 03–12, and how to resume.

**Finding for the capstone (posted to TASKS §6 for LEAD/AGENT-B):** the 16 OpenSLR 42 speakers labelled *male* (from `km_kh_male.zip`) have **female-range F0**: median 211–284 Hz each, vs. iAny men 126 Hz and women 235 Hz. The raw 48 kHz files agree, so it is not resampling. An ECAPA gender classifier trained on iAny only (CV acc 0.99) gives p(female) 0.53–0.91 for all 16. **Needs a human to listen** before it changes any trials [verify].

**How to continue (any session):** read `course/STATUS.md` → write `02_asr_foundations/checkpoint.md` → module 03 onwards in order with `build_labs.py … --execute`.

**Cloud session (Linux, CPU-only) caveats:**
- The labs need gitignored local data.
  - `data/khm/clips/` + `data/raw/iany/`: rebuild with `shared/sets/README.md` "Rebuild from scratch", ~1.7 GB from HF.
  - `data/a_agent/LibriSpeech/{dev-clean,test-clean}`: OpenSLR 12.
  - Planned labs 07–09 read `data/b_agent/ddd_pool/` and `results/*/` audio, which exist only on the Mac. Design those labs to skip gracefully when the data is missing.
- Models: `course/tools/download_models.py`, with `HF_HUB_DISABLE_XET=1` if a download hangs at 0 bytes (seen here).
- `requirements.txt` is tested on macOS arm64 only. `build_labs.py` stamps "Apple M3 Pro" into notebook metadata; change it if executing elsewhere.

## 2026-10-03 [cloud] AGENT-A: research/05 number audit, Track A unit tests (60 pass), code review, A7 OpenVoice code ready
*Cloud VM session (05:15–06:00 UTC), CPU only, no `data/`, no weights. Nothing was run on Khmer audio; no `results/` file was touched; no git writes.*
- **Audit of `research/05` against the committed `results/a_*/{metrics,system,run_log}.json` + `results/original/metrics.json`:** every headline number in §4.0–§4.6 matches (EER ign/lazy + CIs, CER, CER by dataset, per-gender EER, UTMOS, ρF0, RTF). Recomputed from `run_log.json`: RTFs (0.0136/0.1457/0.1747/0.1445/0.1278), A2 target split 440 M / 412 F over 40 targets (20 F / 20 M), A4 duration ratio median 0.74 (iAny 0.71, min 0.34), A1 α-bin sizes 118/101/103/108 on the 430 CER utts. Fixed 3 clear typos outside the protected sections: stray `ok ` before the title (line 1), §2.1 McAdams RTF 0.013 → 0.014 (system.json), §4 intro "63 speakers" → 64 (`eval_v1/utts.csv`). Reported, not changed: §1 A3 row quotes the smoke-test RTF 0.22 (full run 0.128); §6 status lines are stale (A11 code exists and is queued in slot ⑦); paired-comparison deltas and per-gender CERs are not verifiable from committed files (they come from gitignored `eval_cache/`).
- **Unit tests `systems/a_common/tests/` (new, 6 files):** no network, no weights, no `data/`; synthetic audio at 16/22.05/44.1/48 kHz, mono + stereo, in `tmp_path`. Covers `runner.py` (seeds = VPC `hash_textstring`, I/O = `shared.io`, `write_16k` peak/limit, set discovery: 852 utts, 579 for demo + test, `run_cli` end-to-end with the real A1), A1 McAdams (16 kHz mono, same length, deterministic, α = 1 ≈ identity (r > 0.999), smaller α → further from input, U(0.5, 0.9)), A11 `sanity_libri.make_set` on a fake LibriSpeech tree (40 spk → 520 utts, 8,000 same-gender trials / 400 target; disjoint enrol/trial; harness-compatible trial format; scored with `shared.eval.run`'s EER code), A3 pseudo-speaker selection (same gender, 200 farthest → 100, mean), A12 reference picking, A7 wrapper I/O. **Reproducibility:** all 852 logged α (A1) and targets (A2, A4) follow exactly from the code. Run: `OMP_NUM_THREADS=2 .venvs/a_tests/bin/python -m pytest systems/a_common/tests -q` → **60 passed in ~10 s**. Mutation-checked (seed function, `write_16k` mode, trial count: each caught). Venv `.venvs/a_tests` = A1 pins + pandas + pytest (+ torch 2.8.0 for the import-time-torch modules).
- **Code review `systems/a_*`, fixed (no effect on finished numbers):** kNN-VC + Private kNN-VC READMEs installed unpinned packages → now `-r requirements.txt`; kNN-VC README pool size "~4 GB" → 3.4 GB (as in its own Live-use section); A3 `pseudo_table()` ignored a second `pseudo_path` (cached the first file) → cached per file, with a test. **Reported, not fixed:** see the LEAD handoff (hard-coded `device_tested: "Apple M3 Pro"` in 5 cards; A11 scorer caches by utt_id only; digital-silence input becomes full-scale output via `write_16k(mode="peak")`; no README/requirements in `systems/a_zh_seedvc_v2anon/`).
- **A7 `a_en_openvoice`: code ready, UNTESTED WITH WEIGHTS** (`systems/a_en_openvoice/`: README, `anonymize.py`, `run.py`, `requirements.txt`). Official V2 converter @ `74a1d14`, demo_part3 settings (tau 0.3, watermark on, target embedding via `get_se(vad=True)`); target = A2's random LibriSpeech speaker per utterance with the same seed (same target as A2 / Seed-VC v1), 20 s reference = Seed-VC v1's rule; source embedding = `extract_se` on the whole clip (`get_se` asserts below ~5 s of speech). **Checkpoint:** the USAGE.md S3 zip is gone (`404 NoSuchBucket`, bucket deleted); HF `myshell-ai/OpenVoiceV2` `converter/` is the remaining source [verify on the Mac; HF blocked here]. **Install:** the official `faster-whisper==0.9.0` → `av<11` has only an sdist on PyPI, so the lock overrides `av==12.3.0` (unused Whisper split path) and pins `setuptools<81` (librosa 0.9.1 needs `pkg_resources`); Python 3.10. In `.venvs/a_en_openvoice` (Linux, same pins): imports OK, and the released code path (SynthesizerTrn, `extract_se`, `convert`) runs end-to-end through the wrapper with **random weights + a stand-in config** (16 kHz mono, 2.995 s from 3.0 s, deterministic). Also needs `ffmpeg` + first-run downloads (silero-vad via GitHub, wavmark weights via HF). `research/05` §2.7 note added; no §4 row.
- **Blocked here:** HF (OpenVoice weights, wavmark), so no real OpenVoice run; everything with Khmer audio.
- **Next (AGENT-A on the Mac):** A7 per `systems/a_en_openvoice/README.md` "Run" (smoke test, listen, then full run + eval under the lock; needs a lock slot from the LEAD), then `research/05` §4 row + `shared.eval.compare a_en_knnvc a_en_openvoice` (same targets per utterance).

## 2026-10-03 [cloud] AGENT-B: shared/ test suite (57 pass), 6 B7/batch bugs fixed before first use, B5 prepped (no numbers), code review
**Where:** Claude Code cloud VM (Linux x86, CPU, no `data/`, no weights, HF/arXiv/GitHub-releases blocked). Nothing in `results/` or `shared/sets/*.csv` was changed. No git writes. `.cpu.lock` taken/released for the venv build and the test runs.
**Envs:** `.venvs/eval` from `shared/eval/requirements.txt`: every pin installed on Linux/Py 3.12, including the UTMOSv2 git pin, plus pytest. `.venvs/b_km_mcadams_tuned` (A1's pins).

**1. Tests: `shared/tests/` (new), all on synthetic audio in `tmp_path`.** Run: `.venvs/eval/bin/python -m pytest shared/tests -q` → **57 passed in 97 s**.
- **io:** 6 sample rates × mono/stereo → 16 kHz mono; mono = channel mean; active-RMS target −25 dBFS; peak limit 0.95; trim only when asked.
- **scoring:** perfect separation → 0, reversed → 100, hand-computed cases 25 % and 50 %, same distribution ≈ 50, N(2,1) vs N(0,1) ≈ 15.9 %. Bootstrap CI contains the point estimate, is in %, is seeded, and resamples speakers: one speaker gives a zero-width CI. CER normalization and micro-average.
- **compare:** observed Δ = harness EER/CER differences; deterministic; a system vs. itself gives 0.
- **identity:** byte copy.
- **batch:** fake copy/gain systems.
- **run.py:** fake ECAPA/ASR, real pyworld. Checks the metrics contract, that dev-only runs fill `details.dev` with a null headline, and the partial-coverage guard.
- **attacker.py:** SpeechBrain's real `EncoderClassifier`, only `from_hparams` monkeypatched to a random-init ECAPA-TDNN (C = 1024; architecture values from memory, [verify] against hyperparams.yaml). No refactor of attacker.py was needed: the module globals `REPO`/`SETS`/`RESULTS` are monkeypatched.
- **attacker results:**
  - The `freeze_params=False` fix works: 20,767,552 trainable encoder parameters, and every parameter tensor changes after one step. SpeechBrain's default would freeze them all (tested).
  - Loss is finite and falls: 7.195 → 0.000 in 1 step on 4 trivially separable synthetic speakers. This says nothing about real data.
  - `eer_semi`, `eer_ci95.eer_semi` and `details.test.asv.semi` survive a later `shared.eval.run` rerun.

**Bugs found and fixed.** None can change a finished number: B7 never ran, and the batch changes only touch logging and the attacker set.
1. `shared/batch.py`: `--sets attacker_train_v1` (the B7 step) **overwrote `results/<id>/run_log.json` and dropped its demo/eval entries**, which `card.py` reads for RTF/`live_demo`. Fix: an attacker-only run logs to `data/attacker/anon/<id>/run_log.json`, and logs merge by set name.
2. `shared/batch.py`: **crashed (AttributeError) for every Track A system**, because `a_common/runner.py` writes a list-format run_log. So B7 could not anonymize the attacker set for A1/A2/A4. Fix: as in 1. A demo/eval run against a list-format log now refuses to overwrite it.
3. `shared/batch.py`: the manifest row is now also passed as `item` (Track A convention), so A4's same-gender targets and A1's utt-seeded α work on attacker data as in their eval runs. No B system has an `item` parameter, so B outputs are unaffected.
4. `shared/eval/attacker.py`: `--split dev` overwrote the **test** headline `eer_semi`. Now only `--split test` sets headline keys.
5. `shared/eval/attacker.py`: a rerun duplicated the notes sentence.
6. `shared/eval/attacker.py`: a harness rerun re-rounded the stored `train_log` (7.195 → 7.2). The attacker now stores `details` pre-rounded with `run._round_tree`, so reruns are byte-identical.

**Found, NOT fixed** (could change numbers, or touch queued/finished code):
- `scoring.eer` is tie-order dependent: all-tied scores give 0/100 instead of 50. Check the real caches for duplicate scores on the Mac.
- Other items are listed in the LEAD report and in `research/06` Limitations.

**2. B5 `b_km_mcadams_tuned` prep ✅ (run = Mac only). No B5 output or number exists.**
- `systems/b_km_mcadams_tuned/`: `anonymize.py` loads A1's file read-only, so A1's code runs unchanged. α ~ U(low, high) per utterance with A1's seed, so U(0.5, 0.9) is bit-identical to A1 (tested), and grid points share one uniform variate per utterance.
- Also in that folder: `sweep.py` (grid/run/select/final, stdlib only, rule implemented as unit-tested code), `requirements.txt`, `README.md` (exact Mac commands, lock note, time estimates), `tests/` (**15 passed**: `.venvs/b_km_mcadams_tuned/bin/python -m pytest systems/b_km_mcadams_tuned/tests -q`).
- **Pre-registered:**
  - Grid: c ∈ {0.70…0.90} × h ∈ {0, 0.05, 0.10} + the A1 reference, 16 points.
  - Data: dev only, `--metrics asv,cer`.
  - Rule: lowest dev CER among points with min(EER ign, lazy) ≥ the A1 point's. Ties: higher P, then smaller h, then larger c.
  - Test: the chosen point only, once, plus `compare` vs A1. `final` refuses a second test run.
  - Disclosed: the grid region was informed by A1's test-split α→CER table.
- `research/06` §B5 added (before §B7). Limitations bullets appended: EER ties, B5 disclosure, AGENT-P's unverified SLR42 gender flag.

**3. Docs (no behaviour change):**
- `shared/README.md`: compare/attacker/tests commands, `item` convention, Files table.
- `shared/sets/README.md`: `attacker_train_v1.csv` row; attacker data is train-clean-100, not "-360"; rebuild command + its SPEAKERS.TXT dependency.
- `shared/eval/run.py`: 2 docstring lines (`eer_semi` source; `demo_similarity` is vs. the enrollment model).
- Two unused imports removed (batch.py, my sweep.py).

**Blocked here:** arxiv.org (403), so the Patino 2021 paper details were not re-read. huggingface.co, so the ECAPA hyperparams in the test fake are unverified [verify].

**Next (Mac AGENT-B):**
1. After slots ⑤/⑥, pull this branch **before B7** (fixes 1–6 matter for slot ⑧, especially for Track A systems).
2. Run `pytest shared/tests` once on the Mac.
3. B5 only when the LEAD gives it a lock slot (README).

## 2026-10-03 [cloud] AGENT-P: course module 02 checkpoint, modules 03 (SSL) and 04 (Khmer ASR) written; solutions await execution on the Mac
**Network:** huggingface.co still blocked (HTTP 403 at 05:36 and 06:07 UTC), so no model was downloaded and no `lab_solution.ipynb` was produced or changed. `data/` is absent in the cloud.
**Done (all in `course/`, plus my TASKS rows P0/P1):**
- Env: `.venvs/course` built from the canonical `course/requirements.txt` with uv (Linux x86, Py 3.12.3): every pin installs and imports, so **no `requirements-cloud.txt`** was needed.
- **02** `checkpoint.md` (8 questions). Every number was checked against the executed Mac notebook or recomputed. For example, the three test WERs 2.69 / 2.81 / 2.93 % are 23 / 24 / 25 errors out of 854 words, i.e. one word error apart.
- **03 Self-supervised representations:** `lesson.md`, `lab_source.py` → student `lab.ipynb`, `checkpoint.md`. Lab plan as decided in STATUS: wav2vec2-base vs wavlm-base-plus vs mHuBERT-147 on 24 iAny speakers reading the same 12 sentences. A speaker-ID linear probe (mean + std pooling, sentence-disjoint split) and a cross-speaker DTW sentence-retrieval content probe per layer, with an MFCC floor, a shuffled-label sanity check, and optional no-CMN and random-weights controls. iAny only, because mHuBERT-147's pretraining data includes Google's crowd-sourced Khmer TTS corpus (very likely SLR42) [verify].
- **04 Khmer ASR:** `lesson.md`, `lab_source.py` → student `lab.ipynb`, `checkpoint.md`. The lab runs Qwen3-ASR-Khmer on all 210 dev CER clips (reproduces the harness dev CER 7.70 %), whisper-small-khmer-v2 @1072fe2c on iAny only (leakage rule), and multilingual whisper-small on 16 clips. It covers Levenshtein by hand, a speaker-bootstrap CI, S/D/I, confusions, COENG share, five normalization conventions incl. a grapheme-cluster error rate, why not WER, and hallucination probes (the English probe skips gracefully without LibriSpeech).
- `common/`: `normalize_km_harness` (exact copy of `shared/eval/scoring.py:normalize_khmer`, identical on all 832 references + edge cases), `normalizer=` option for `cer`/`cer_corpus`, `need()` for graceful skips (labs 07–09), `COURSE_THREADS` override. `tools/build_labs.py`: without `--execute` it now writes only `lab.ipynb` (never overwrites an executed solution); `--device`/`COURSE_DEVICE` for the metadata string. `tools/download_models.py`: skips fairseq `*.pt`, faiss indexes and trainer states when transformers weights exist (mHuBERT-147 ships both).
- **Testing:** pure cells (DTW toy, Unicode/normalizer demos, Levenshtein on the research/06 example) ran for real. The model + data cells ran only in a **smoke test** in the scratchpad: synthetic audio, tiny random-weight models, fake ASR objects. Its outputs were discarded and no notebook was written. It caught three real bugs (03 sanity check used one permutation for all speakers; 04 division by zero; repeated example sentences).
**Findings worth knowing (Khmer text):** NFC is a no-op for Khmer-block text (no decompositions; vowel signs have combining class 0), so typing-order variants such as ស្ត្រី / ស្រ្តី survive. The course normalizer removes ៗ while the harness keeps it, so a missing ៗ scores 0 % vs 6.7 % on the same pair. SLR42's own references spell ខេត្ត "province" with COENG TA 16× and with COENG DA 1×, and the two render identically.
**Next (Mac):** `build_labs.py 03_ssl_representations --execute`, then `04_khmer_asr --execute`. Rewrite each `solution-only` "Reading the result" cell against the real outputs, tick STATUS `tested` with run times, and check the 7.70 % reproduction. Then modules 05–08.

## 2026-10-03 [cloud] AGENT-A: A8 CosyVoice-300M VC code ready (untested with weights), shared target rule, research/05 §1 A3 RTF
*Second cloud batch (06:00–06:20 UTC). No `results/` file touched, no git writes. `.cpu.lock` held 06:07–06:18 for the env install + tests.*
- **research/05 §1, A3 row:** "CPU RTF 0.22" (3-clip smoke test) → 0.128 (full 852-utt run, `results/a_en_sslsas/system.json`), smoke-test value kept and labelled.
- **A8 `a_zh_cosyvoice`: code ready, UNTESTED WITH WEIGHTS** (`systems/a_zh_cosyvoice/`: README, `anonymize.py`, `run.py`, `requirements.txt`). Findings (code read at main `074ca6d` and tag `v2.0`, written into `research/05` §2.8):
  - FunAudioLLM/CosyVoice and QwenAudio/CosyVoice serve the same repo; code Apache-2.0; the only release tag is `v2.0` (`8555549`, 2025-07-07).
  - VC = `CosyVoice.inference_vc(source, prompt)`: source speech tokens → (LLM skipped) → flow matching conditioned on the prompt's tokens + mel + CAM++ embedding → HiFT, 22.05 kHz. Documented only for **CosyVoice-300M** (roadmap + "vc usage" example). CosyVoice 2/3 inherit the method in code but have no documented VC, so they are not used.
  - Pinned to **v2.0**, because main's `622a3a1` (2025-12-08) loads the prompt at a fixed 24 kHz while the 300M model runs at 22.05 kHz (v2.0 resampled to the model rate). This looks like a regression; inferred from the code, not run.
  - Weights: HF `FunAudioLLM/CosyVoice-300M` / ModelScope `iic/CosyVoice-300M`. Both are blocked in the cloud. License apache-2.0 per search results [verify].
  - Install: the v2.0 requirements resolved for macOS arm64 / Python 3.10 **as of the release date** (`--exclude-newer 2025-07-08`). Resolving today pulls `ruamel.yaml` 0.19, and `hyperpyyaml 1.2.2` then fails at model load (`'Loader' object has no attribute 'max_depth'`; reproduced). `openai-whisper==20231117` needs `--build-constraints setuptools<81`.
  - Checked in `.venvs/a_zh_cosyvoice` (same pins, torch 2.8.0 instead of 2.3.1): imports OK, and `CosyVoiceModel.tts` with VC inputs runs end-to-end through flow matching + HiFT with random weights. The repo's 50 Hz training config was the stand-in. Timing: 14.8 s for 3 s on 2 CPU threads, a weak hint only.
- **New shared target rule `systems/a_common/targets.py`:** A2's rule = one random LibriSpeech test-clean speaker per utterance (seeded by `utt_id`) + the first ~20 s as reference. A7 OpenVoice now imports it (behaviour unchanged) and A8 uses it, so A2, Seed-VC v1, OpenVoice and CosyVoice get the **same target speaker per utterance**. A2/Seed-VC keep their own copies (finished/queued runs untouched).
- **Tests:** new `systems/a_common/tests/test_shared_targets.py`: the shared rule reproduces all 852 A2 targets; A7 and A8 use it; reference rule + caching; A8 wrapper I/O with a stand-in model (any rate → 16 kHz mono, 20 s prompt, release defaults, seeded per utt, > 30 s rejected). `OMP_NUM_THREADS=2 .venvs/a_tests/bin/python -m pytest systems/a_common/tests -q` → **67 passed in 25 s**.
- **Next (AGENT-A on the Mac):** A7 and A8 per their READMEs ("Run": smoke test, listen, time it, then run + eval under the lock; both need a lock slot from the LEAD).

## 2026-10-03 [cloud] AGENT-W: loader ready for A11 / running systems / partial eer_semi, phone + desktop layout fixes (~12:35–13:15 ICT)
**State: nothing running.** Cloud VM session: local servers (127.0.0.1:7861/7862 only) stopped, no share link, no lock held (`.cpu.lock` only for the 2-min venv build, removed). Never wrote into `results/`; all fake data lived in the scratchpad.
- **Env:** `.venvs/website` built with uv (Python 3.12.3, Gradio 6.29.0, torch 2.8.0 from the uv cache). Playwright 1.63 wants Chromium build 1243; used the pre-installed 1194 via `executable_path`. Requests other than 127.0.0.1 were aborted inside the browser.
- **Tests before:** 20 passed, 1 failed (`test_app_builds_on_mock`: mock wavs are gitignored and built by `make_mock.py` from `demo/outputs/`, which exists only on the Mac). Now only that test's audio-count assertion skips when no mock wav exists; its other assertions still run. **After: 28 passed, 1 skipped.** One flaky failure seen once, `test_lab_timeout_and_crash_recover` (TimeoutError): its crash step still ran under the 2 s timeout set for the sleep step, and the shared CPU stalled. The crash step now gets 30 s (same assertions); 5/5 alone and every later full run pass.
- **Loader** (checked on a scratch copy of `results/` + fake folders shaped like A11 / mid-run / attacker.py output):
  - (a) `results/a_sanity_libri/` was hidden only by accident (its top level has no `system.json`/`metrics.json`/`audio/`). Now explicit: a folder with a `sanity` name token is never a system. Its `summary.json` (+ `<id>/sanity_metrics.json` CIs) appears in a separate accordion "Pipeline sanity check (English LibriSpeech, not Khmer)" under the leaderboard, only once the summary exists. Partial summary OK; unreadable summary = warning in the accordion. The Space build copies those JSONs only.
  - (b) **Bug fixed:** both runners write `system.json`/`run_log.json` at the end, so mid-run a folder has only `audio/` + `eval_audio/`. Such folders were listed under "Data problems" and "Unreadable results" (true on the Mac now for `a_zh_seedvc_v2anon`); folders with only `eval_audio/` or only `run_log.json` were hidden. Now: "Run not finished (outputs so far, no system.json yet)" in the plot note, Data problems and the card; sorted last in their track; left out of the Space build (no name/license yet). Card + `run_log.json` without metrics = "Evaluation pending" (worked already). Metrics without a card is still a real problem.
  - (c) Partial `eer_semi` in the exact `shared/eval/attacker.py` format works: CI in the table, only those systems in the semi plot, the others listed. (d) Stray files ignored (`eval_log.txt`, `eval_cache/`, top-level files, `logs/`, `.DS_Store`, `__pycache__`).
- **Layout** (every tab at 390×844 and 1280×800, real results + scratch data, plus a script check for horizontal page scroll, text cut off by `overflow:hidden`, and page errors: all clean after the fixes). Fixed:
  1. **Leaderboard table:** the header row was 247 px tall on phone *and* desktop (the all-"—" semi column was 40 px wide, so its header wrapped letter by letter), and CER/UTMOS were off-screen on desktop. Now the metrics follow System/ID, with fixed widths (`app.LB_WIDTHS`) and whole header words (~80 px header). Desktop shows EER ×3, CER, UTMOS, ρF0, RTF without scrolling. On phones the System column stays pinned: Gradio 6.29 stores `pinned_columns` but draws nothing, so I added sticky CSS on its cell classes.
  2. **Markdown tables** (How to read, About): Gradio's `overflow-wrap:anywhere` split words ("hig her", "UT MO S"). Words now stay whole, with tighter phone padding; every table fits 390 px.
  3. **Semi-informed plot was blank on phones:** the CSS that hides point labels also hid "No system has a semi-informed EER yet". Labels are now hidden only when the plot has points (`:has`).
  4. **Line notes:** on phones the "50%" note covered the ASR→TTS marker. On phones the notes are now hidden and the note under the plot explains the dotted lines. On desktop the note goes to the centre, left or right of the line, whichever covers fewest markers, and point labels avoid both dotted lines (the `b_km_asr_tts` label was struck through).
  5. **Broken links:** `b_km_asr_tts` `source.code` = "https://… + https://…" (paper: "… (MMS)"). About showed raw markdown and the card had a broken href. New `app.source_links`: one link per URL ("code", "code 2"), also used in the Space LICENSES.md.
  6. The sanity table is compact (CI / WER change on a small second line), so it fits 390 px.
- **Environment limits (not faked):** audio players empty (no wav in the cloud); Khmer text in Unifont (no Khmer font in the VM, Google Fonts not loaded); "No microphone found" in headless Chromium; Try-it / lab / `listening.py plan --dry-run` not run (Hugging Face blocked, no audio or venvs).
- **Files:** `website/loader.py`, `website/app.py`, `website/build_space.py`, `website/tests/test_website.py` (+8 tests, mutation-checked: 14 mutants all caught), `website/README.md`; TASKS W8 note; this entry.
- **Next (Mac):** `.venvs/website/bin/python -m pytest website/tests -q` (on the Mac the mock test should run fully: 29 passed). Glance at Leaderboard on a phone. When `results/a_sanity_libri/summary.json` lands, open the new accordion. While Seed-VC v2anon runs, "Data problems" should say "Run not finished: a_zh_seedvc_v2anon" and nothing in red.

## 2026-10-03 [cloud] AGENT-A: A10 VPC B5 runnable as released, code ready (untested with weights); SEF-MK license
*Third cloud batch (06:20–06:45 UTC). No `results/` file touched, no git writes, no lock needed (short jobs only).*
- **A10 `a_en_vpc_b5`: runnable as released; code ready, UNTESTED WITH WEIGHTS** (`systems/a_en_vpc_b5/`: README, `anonymize.py`, `run.py`, `requirements.txt`; new card `research/05` §2.11, §1 row updated). Findings (VPC 2024 @ `0ef5506`, VPC 2026 @ `d5c7f43`, SA-toolkit @ `22c298e`, read-only clones):
  - **B5** = `hifigan_bn_tdnnf_wav2vec2_vq_48_v1`, **B6** = `hifigan_bn_tdnnf_600h_vq_48_v1` (VPC 2024 `configs/anon_asrbn.yaml`). The model is an English wav2vec2-large + TDNN-F ASR bottleneck, VQ 48 codes, YAAPT F0 and a one-hot target speaker feeding a HiFi-GAN. VPC 2026 Track 1 reuses B5 unchanged (module diff: only `exit_if_new_version=False`).
  - **Weights:** `torch.hub` → `satools.infer_helper.load_model("https://github.com/deep-privacy/SA-toolkit/releases/download/<tag>/final.pt")`, i.e. public GitHub releases. The tags exist; the assets were not downloadable here.
  - **Licenses:** VPC code GPL-3.0, SA-toolkit Apache-2.0, weights [verify].
  - **Device:** the module's default device is CPU. **Pins:** upstream are unpinned (torch, torchaudio, soundfile, numpy, configargparse), so the lock uses VPC 2026's Python 3.11 + torch 2.8.0 and resolves as of 2026-08-31.
  - **Missing upstream:** satools imports `requests` unconditionally, so it is added to the lock.
  - **Pitfall:** hubconf `sys.exit(1)`s under VPC 2024's `exit_if_new_version=True` when SA-toolkit master moves. The wrapper calls the same `load_model(url)` from a pinned clone instead.
  - **Published results** (official result files, LibriSpeech test):
    | System | EER semi f / m | EER lazy (mixed) | WER |
    |---|---|---|---|
    | VPC 2024 B5 | 33.9 / 34.7 | n/a | 1.84 → 4.37 |
    | VPC 2024 B6 | 21.1 / 21.1 | n/a | 1.84 → 9.09 |
    | VPC 2026 Track 1 B5 | 17.1 (mixed) | 25.7 | 1.84 → 4.53 |
  - **Wrapper:** same calls as `anonymise_dir.py` (`get_f0(Wav)` → `set_f0` → `convert(audio, target=[spk])`, output trimmed to the input length). The target is one of the model's own training speakers per utterance, `random_per_utt`, seeded by `utt_id`; batch size is 1.
  - **Hypothesis in README:** the English 48-code bottleneck destroys Khmer content (cf. A4 CER 113.6 %).
  - **Cloud checks:** the pinned env installs (Python 3.12 here); satools and the B5 model definitions import; satools' YAAPT runs. On synthetic tones it returned ~half the true F0 (140 → 69.9 Hz). The model uses the same tracker, so this is an observation only [verify on speech].
- **SEF-MK** (`research/05` §1 row): license settled as CC-BY-NC-4.0 (repo README). Weights are 3 Google Drive share links (conformer ckpt, k-means models, WavLM-Large; Drive is blocked in the cloud), and `00_test.sh` anonymizes a plain WAV folder. No task row added (LEAD request).
- **Tests:** new `systems/a_common/tests/test_vpc_b5_wrapper.py` (B5/B6 tags + release URL; `random_per_utt` selection seeded, uniform, from the model's list; wrapper I/O with a stand-in model: any rate → 16 kHz mono trimmed, call order get_f0 → set_f0 → convert, seeding, explicit target). `OMP_NUM_THREADS=2 .venvs/a_tests/bin/python -m pytest systems/a_common/tests -q` → **73 passed in 25.5 s**.
- **Next (AGENT-A on the Mac):** A7, A8 and A10 each need: smoke test → listen → time it → full run + eval under the lock. The LEAD assigns the slots.

## 2026-10-03 [cloud] AGENT-B: compare.py partial-coverage fix, B6 vocoder fine-tune prepped (Colab), 75 + 15 tests pass
**Where:** cloud VM, CPU only, no `data/` except a kNN-VC code clone (below). Nothing in `results/` or `shared/sets/*.csv` changed. No git writes. `.cpu.lock` was taken and released for the test runs. `b3_runs.sh`, `b4_runs.sh`, `card.py`, `b_km_private_knnvc/` and `b_km_sslsas/` were not touched.

**1. `shared/eval/compare.py`: KeyError with partial coverage fixed.** It now stops with a clear message, like run.py, when a system's cache lacks embeddings or ASR text for some utterances of the split.
- `--allow-partial` (same flag name as run.py) compares **both** systems on their common coverage, using run.py's own dropping rule. The output gets a `coverage` block.
- A system without any ASR text for the split (evaluated with `--metrics asv`) keeps its ΔEER, and ΔCER is left out with a `note`.
- Self-comparison now reports ΔCER = 0 instead of dropping it.
- **Full-coverage output is byte-identical to the old version**, checked against `db2b898:shared/eval/compare.py` on synthetic caches. So all paired numbers already reported stay valid.
- New tests:
  - the partial system's Δ equals run.py `--allow-partial` metrics minus the original restricted to its coverage, end to end with fake models;
  - the clear failure message;
  - CER-less systems.
- Result: `.venvs/eval/bin/python -m pytest shared/tests -q` → **60 passed**. The fake-model fixture moved to `conftest.py`, and `shared/README.md` documents the flag.

**2. B6 `b_km_knnvc_vocft` prep ✅ (training = user's GPU run; no number exists).**
- **Upstream check:** kNN-VC @ c616845 via raw.githubusercontent.com: `prematch_dataset.py`, `hifigan/{train,models,meldataset,utils}.py`, `config_v1_wavlm.json`, `hubconf.py`, README. It is usable, so B6 is not ⛔. B6 imports `Generator`, MPD/MSD, the losses, `MelDataset` and `LogMelSpectrogram` unchanged, and re-implements the prematch math (pad to hop, layer 6, top-4 cosine mean over the same speaker's other clips) and the train update line by line.
- **Why not the upstream scripts:**
  - prematch hard-codes LibriSpeech folders;
  - `train.py` has no step limit and resumes only from ~1 GB `do_` files rewritten every interval;
  - `train.py` parses `--fp16` with `type=bool`, so the README's `--fp16 False` turns fp16 on;
  - `MelDataset` pads short clips along the wrong dimension (we drop clips under 24 frames).
- **Facts:** the released generator has 16.5 M parameters, so `best_g.pt` is 66 MB. The README says the released full training checkpoint (discriminators + optimizers) exists, but its file name could not be checked: GitHub releases and the API for that repo are blocked here [verify]. The notebook tries `prematch_do_02500000.pt` and otherwise starts fresh discriminators, recording which.
- **Data:** ≈ 5 h from the **17 DDD target-pool speakers only**. `pack_bundle.py` checks `roles.csv` and refuses any eval/attacker speaker (tested with the real role map). Sources: B1 pool clips, then more DDD clips of the same speakers via shards, as in `build_pool.py`. Split: 5 % (≥ 2) validation clips per speaker by `sha256(clip_id)`.
- **Pre-registered:**
  - init = the released prematched generator; 20,000 updates at batch 16 (stopping early is allowed and recorded);
  - checkpoint = lowest validation mel-L1 among step 0 (the released vocoder) and every 1,000 steps;
  - **if step 0 wins, B6 is not run** (`card_b6.py` refuses);
  - report: test split once + `compare b_km_knnvc_kmpool b_km_knnvc_vocft` (primary ΔCER).
- **Files in `systems/b_km_knnvc_vocft/`:**
  - `pack_bundle.py` (Mac, `.venvs/eval`);
  - `colab_b6_vocft.ipynb` (Drive-persistent, resumable, smoke test, listen cell, results zip);
  - `prematch.py`, `finetune.py`;
  - `anonymize.py`: loads B1's module read-only, swaps only the vocoder, `checkpoint` param;
  - `card_b6.py` (uses `card.py` read-only), `requirements.txt` (B1's pins; venv = symlink to B1's), `README.md` (exact Mac → Colab → Mac steps), `tests/`.
- **Tests:** `.venvs/eval/bin/python -m pytest systems/b_km_knnvc_vocft/tests -q` → **15 passed**. All networks are random-init, and upstream modules come from a clone at `data/b_agent/knn-vc` (B1's gitignored location, c616845). Coverage:
  - roles, split and shard choice;
  - prematch formula and self-exclusion, and frame count with the upstream WavLM class;
  - `MelDataset` frame↔sample pairing;
  - a 2-step CPU fine-tune with resume and the released-discriminator path;
  - the vocoder swap;
  - `pack_bundle --no-download` end to end;
  - the card fields and the step-0 refusal.
- `research/06` §B6 added between §B5 and §B7. TASKS B6 row updated (🔵 AGENT-B [cloud], prep done).

**Next (user/Mac):**
1. `.venvs/eval/bin/python systems/b_km_knnvc_vocft/pack_bundle.py`.
2. Upload the bundle to Drive and run the notebook on a GPU.
3. On the Mac: unzip the vocoder; if `best_step` > 0, run + card + eval + compare (README; needs a lock slot from the LEAD).

## 2026-10-03 [cloud] AGENT-P: course modules 05 (TTS), 06 (speaker recognition), 07 (voice conversion), 08 (voice privacy) written; solutions await the Mac
**Network:** huggingface.co was still blocked (403 at 06:11 and 06:39 UTC), so nothing was downloaded, no `lab_solution.ipynb` was created, and `data/` is absent here.
**Done (in `course/`, plus my TASKS row P2):** `lesson.md`, `lab_source.py` → student `lab.ipynb`, and `checkpoint.md` for 05–08, each following the decided lab plan in `course/STATUS.md`.
- **05 TTS.** MMS-TTS-khm tokenizer: `is_uroman`, and which characters of the eval texts are silently dropped. Synthesis and speaking rate vs real iAny speakers. Qwen3 CER of the synthetic speech under seed, noise and speaking-rate settings, with a sentence-level paired bootstrap; this reproduces the B2 TTS-loss mechanism. Griffin-Lim by hand vs HiFi-GAN (16 kHz, LibriTTS) from the same Khmer mel.
- **06 Speaker recognition.** ECAPA on the dev trials. Reproduces the harness dev EER of 1.65 %. EER by hand, DET, minDCF/actDCF, speaker bootstrap, MFCC baseline. Non-target scores split by corpus pair (the SLR42 gender question, [verify]), short trials, optional S-norm and PCA.
- **07 Voice conversion.** Toy kNN regression, including a "missing phone" demo; runs anywhere. kNN-VC from the A2/B1 local clone and cached weights. English vs Khmer female target, pool-size sweep 10 s → full, k ∈ {1, 4, 16}. Measures: ECAPA similarity to source and to target, CER, F0 level and contour. Seed-VC and SALT are covered in the lesson. Skips via `need()` without Mac data.
- **08 Voice privacy.**
  - Part A runs anywhere and **ran for real** here on the 10 committed `metrics.json`: privacy–utility table, Pareto fronts (`b_km_knnvc_kmpool` and `b_km_asr_tts` for both pretrained attackers), CI plot, and attacker gap. A3's gap is 32.2 EER points; the next largest is A1 McAdams with 4.9.
  - Part B attacks `results/*/eval_audio` itself, reproduces the harness, and runs a paired bootstrap of A3 vs A2.
  - Part C runs McAdams with α per utterance / per speaker / fixed. This isolates linkability, i.e. A3's mechanism.
  - Part D (optional) is an LDA back-end attacker, labelled as not B7.
- **common/** additions:
  - `models.py`: lazy ECAPA / Qwen3 helpers.
  - `dsp.py`: reference LPC, McAdams and WORLD F0.
  - `audio.loudness_normalize` and `metrics.eer_interpolated`: exact copies of the harness's normalization and EER, verified identical on random inputs.
  - Labs 04 and 06 now load audio exactly like the harness.
- **Testing.** Real runs:
  - lab 08 part A;
  - the Slaney mel check (torchaudio vs librosa, max diff 8e-8);
  - the toy EER example (25 %);
  - the equivalence checks above.

  Everything else ran only in scratchpad **smoke tests**: tiny random VITS, a fake vocoder, ASR and kNN-VC hub, an MFCC stand-in for ECAPA, and synthetic clips/pools. All six labs 03–08 pass cell by cell (0 errors). Outputs were discarded; nothing was written in `results/` or `data/`.

**Next (Mac):** `build_labs.py NN --execute` for 03 → 08 in order. Rewrite each `solution-only` discussion cell against the real outputs, and tick STATUS `tested` with run times. Then modules 09–12.

## 2026-10-03 [cloud] LEAD: cloud session summary + hosting decision
- **User decision (2026-10-03): no public site for now.** The website runs only on the user's Mac for the user's own testing: `website/run_lab.sh --local --ignore-lock` → open `http://127.0.0.1:7860` → **Try it** (mic works on localhost). The public Space / share-link options stay documented in `website/DEPLOY.md` for later.
- Cloud work (PR https://github.com/Vicheese369/Speech-Model-Base-Research/pull/1): AGENT-A (tests, research/05 audit, A7/A8/A10 wrappers untested with weights), AGENT-B (shared tests, 6 B7/batch bug fixes, compare.py partial coverage, B5 + B6 prep, SLR42 gender-check kit), AGENT-W (in-progress runs + A11 folder handling, layout fixes), AGENT-P (course 02 checkpoint, modules 03–08 written, solutions not executed). No `results/` number changed.
- Cut for time: course modules 09–12 + README/SETUP/GLOSSARY/site (AGENT-P batch 3, nothing written).
- Network in the cloud: huggingface.co, openslr.org, zenodo.org, download.pytorch.org, GitHub release downloads were blocked (403) all session.
- **Next on the Mac:** pull the PR before slot ⑧ (B7); give run slots to A7, A8, A10, B5 after the current queue; execute course labs 03–08 (`course/STATUS.md`); listen to the 16 SLR42 clips (`shared/data_prep/gender_check.py`).

## 2026-10-04 (main tab): course labs filled in for the user
- User asked for every exercise in `course/*/lab.ipynb` (00–08) to be completed. The answers were already in each `lab_source.py` (between `### BEGIN/END SOLUTION`); a one-off script rewrote each `lab.ipynb` with them under `# YOUR CODE HERE` … `# END OF YOUR CODE`, plus the `solution-only` discussion cells marked "ANSWER / DISCUSSION". No outputs saved.
- Labs 00 and 01 were executed from the filled `lab.ipynb` and ran clean. 02–08 were not run (02 already has an executed solution; 03–08 still need HF models / Mac data, see `course/STATUS.md`).
- **Warning:** `course/tools/build_labs.py` regenerates `lab.ipynb` with the answers stripped out. Running it will wipe these filled-in versions.
- Added **AGENT-T (tutor)** to `scripts/agent.sh`: a Claude session that teaches the user the course module by module (asks questions, uses checkpoints as quizzes, keeps notes in `course/tutor/progress.md`, edits nothing else). Not on the TASKS.md board. Start: `scripts/start_agents_kitty.sh T` (new kitty window) or `scripts/agent.sh T --new`; resume with `scripts/agent.sh T`.

## 2026-10-06 (main tab): problem statement + onboarding report for advisor/teammates
- Wrote a Claude Docs report "Khmer Voice Anonymization: Problem Statement and Research Plan" (https://claude.ai/code/artifact/a8d4c856-5fb3-4e6c-a821-e39d53d9bcbb, private until the user shares it). Contents: background, problem statement + RQ1–RQ4, glossary of every term (EER, ASV, CER, UTMOS, ρF0, VPC, kNN-VC, …), pipeline/attacker diagram, data roles, privacy-vs-CER chart of the 10 `results/` rows (2026-10-02/03 runs), problems P1–P10, 16-step process tracker with status, open advisor questions, sources.
- Numbers come only from `results/*/metrics.json`, `shared/sets/README.md`, TASKS.md and `research/06` (DDD = 20 speakers in the audio, 17 in the pool; the old "DDD 12" figure in research/01–09 is stale).
- Next: the report's process table should be updated as B7 (semi-informed attacker), B3, B6 and the pending Track A runs land.

## 2026-10-07 (main tab): team of 4 agents (D, A, B, E)
- **User decision:** split the capstone into 4 roles, one Claude agent each, led by the user from the main tab: **D data** (new), **A Track A / RQ1**, **B Track B / RQ3**, **E evaluation / RQ2** (was a stub, now a full role). Plain-language guide for teammates: `TEAM.md`.
- `TASKS.md`:
  - new roster with file ownership (`shared/sets/` + `shared/data_prep/` → D; `shared/eval/`, `io.py`, `batch.py`, `tests/`, `README.md`, `results/original/` → E);
  - protocol rules 9 (questions for the user go through §5/§6) and 10 (frozen set versions);
  - new sections §2a AGENT-D (D1–D7) and §3b AGENT-E (E1–E6); B7 moved to E1; new rows A14 (RQ1 failure analysis) and B8 (RQ3 conclusion); human tasks H6–H8; new timeline.
- `scripts/agent.sh`: AGENT-D added, AGENT-E rewritten, A/B resume prompts refreshed. `scripts/start_agents_kitty.sh` defaults to `D A B E`. `CLAUDE.md` table updated.
- **State check:** no detached job from 2026-10-03 is alive. `.gpu.lock` is stale (AGENT-A, 2026-10-03 11:58). `a_zh_seedvc_v2anon` stopped at 162/832 eval files, no metrics. B3 runs, B4 runs, Seed-VC v1 and A11 never started. New lock order in the TASKS §6 LEAD entry of 2026-10-07: B3 → B4 → E1 short checks → Seed-VC v2anon resume → B5 → A11 → A7 → A10 → A8 → Seed-VC v1.
- Next: start the team with `scripts/start_agents_kitty.sh`; AGENT-A clears the stale lock first.

## 2026-10-07 (main tab): 20-hour speech DL bootcamp + AGENT-C professor
- Syllabus `bootcamp/SYLLABUS.md` (first drafted as `course/BOOTCAMP_20H.md`, moved): 10 sessions × 2 h + final checkpoint on top of course modules 00–08 (sections to read/skip, lab, 3 check questions each), a model map of every model in the capstone, and a hands-on block on the real pipeline.
- New agent **AGENT-C, bootcamp professor**: brief `bootcamp/CLAUDE.md` (builds per-session packs `notes.md` / `lab.ipynb` / executed `lab_solution.ipynb` / `quiz.md`, cheat sheets, final exam + defence rehearsal; then teaches; edits only `bootcamp/`; `.venvs/course`; light CPU jobs + `.gpu.lock` rule). Also `bootcamp/README.md`, `STATUS.md`, `progress.md` (seeded from AGENT-T's notes), `start.sh`, `.gitignore` (outputs/). `scripts/agent.sh` gained `C`; AGENT-T's prompt is back to the course order.
- Next: `bootcamp/start.sh --new` → AGENT-C builds S1–S2 + cheat sheets, then teaches.

## 2026-10-07 00:55 — AGENT-A: stale `.gpu.lock` cleared
- Verified before deleting: no `run_queue.sh`, `after_slot.sh`, `shared.batch`, `shared.eval` or Seed-VC process alive (`ps`). `data/a_agent/run_queue_slot4.log` ends mid-run at Seed-VC v2anon 175/579 (2026-10-03 ~14:00, the laptop restart); `run_queue_slot7.log` is empty (the v1 + A11 waiter never fired). `results/a_zh_seedvc_v2anon/` = 20 demo + 162 eval files, no `metrics.json`.
- Deleted `.gpu.lock` (text began "AGENT-A: slot: a_en_sslsas a_zh_seedvc_v2anon …, Started 2026-10-03 11:58:24") at **2026-10-07 00:52:56**. The lock is free for slot ① (B3).
- TASKS A6 updated: v2anon resume waits for LEAD slot ④, v1 = slot ⑩. Next (no lock): prepare A7 OpenVoice, A10 VPC B5, A8 CosyVoice on the Mac (venv, weights, 3-clip smoke test, listen).

## 2026-10-07 — AGENT-D: D1 SLR42 gender evidence ✅ (H6 listening pending)
- **Result: all 16 SLR42 eval speakers (labelled `male` because OpenSLR ships only `km_kh_male.zip`) measure as female.** Median F0 206–282 Hz (threshold 177 Hz from known-gender references), ECAPA logistic regression p(female) 0.64–0.97, and all 80 nearest known-gender neighbours (5 per speaker) are female. Signals validated on 48 iAny adults (ECAPA-LR 48/48 out-of-fold) and 17 DDD pool speakers (17/17 out-of-corpus). Agrees with AGENT-P's 2026-10-03 check.
- The HF mirror (`djsamseng/openslr-khmer-tts-asr`) is the official data: same 2,906 file names as `km_kh_male.zip` (read via HTTP range requests) and 3 sampled clips are sample-identical. Citation fix: SLR42 = Sodimana et al., SLTU 2018 (README said Kjartansson).
- Impact (indicative re-scoring, not harness): test 26 M / 17 F → 15 M / 28 F, demo_v1 5/5 → 2 M / 8 F; `original` same-gender test EER 2.09 → 2.36 %. Every same-gender system gave SLR42 women male targets: A4, B1 `*_samegender` ×2, A3, B4 pseudo tables, and B3 (slot ①) will too.
- Files: `shared/data_prep/slr42_gender_evidence.py`, `shared/sets/slr42_gender_evidence.csv`, `shared/sets/SLR42_GENDER.md`, README pointers. `slr42_gender_check.csv` untouched (listening stays blind); eval_v1 frozen. Gender-check tests pass (8).
- **Decision for the LEAD** (TASKS §6): H6 first, then whether to build `eval_v2` with corrected gender (bundled with D3) and whether B3 runs on v1 labels. Next for AGENT-D: D2 leakage audit.

## 2026-10-07 — AGENT-D: D2 leakage audit ✅, D3 eval_v2 proposal ✅ (build waits for LEAD), D4 data search ✅
- **D2** (`shared/sets/LEAKAGE_AUDIT.md`, scripts `shared/data_prep/leakage_audit.py` + `ddd_transcripts.py`): Khmer eval sets pass every check: no speaker shared between eval / demo / DDD pool / B3 / B4 / B6 training, no exact-duplicate audio (1,689 clips), no same-speaker enrollment/trial sentence, no ECAPA "same person" across corpora (max cross-corpus 0.684 < min same-speaker 0.787). Read the text columns of **all 4,447 DDD shards (450,396 transcripts)** by HTTP range: **0/640 CER sentences occur in DDD**, so the CER model has not memorized our eval text. Text-matched nontarget trials: 0.4 % of test, no EER effect.
  - **FLAG:** SALT's 20 target-pool speakers are all in `attacker_train_v1` (both LibriSpeech train-clean-100) → E1 should drop them for SALT (§6 note to AGENT-E). Minor: A4 target 7585 is F in the upstream README but M in LibriSpeech `SPEAKERS.TXT` (→ AGENT-A). Likely SLR42 = Qwen3-ASR-Khmer OOD test set [verify].
- **D4** (`research/04` §G): no Khmer audio dataset created on HF since 2026-10-02. New candidate **NTQAI/nxkmer-tts-450**: 456 h, **38 speakers**, CC-BY-4.0, gated, source and consent not named [verify] → new human task **H9** (request access). **Common Voice 26 has Khmer** now (10 contributors, 0.94 h, no gender): the "CV has no Khmer" fact in `CLAUDE.md` Key findings is outdated (main tab may update). DDD audio has **20** speakers (21 in metadata). Everything else found is a mirror or scraped.
- **D3** (`shared/sets/EVAL_V2_PROPOSAL.md`): no unused adult iAny speakers left. Options: **v2-labels** (SLR42 → female; scoring-only for gender-independent systems) after H6, then + speakers (minors +18 if H3; nxkmer up to +38 after H9). CI width ≈ ×0.88–0.73. Harness needs `--eval-set` (AGENT-E). Nothing built.
- Data (gitignored): `data/d_agent/{ddd_transcripts.parquet, leakage_audit.json, cv26_km_*_meta.parquet, line_index.tsv, cards/}`.
- **Next (AGENT-D):** D7 data chapter draft; D5 Khmer attacker-training set (P2); D6 consent draft (P2). Waiting on: H6, H9, LEAD go for v2.

## 2026-10-07 01:55 — AGENT-E: E4 audit ✅, E3 pre-registration + leaderboard, research/08 draft, SLR42 gender sensitivity, E1 slot ③ queued
**State:** AGENT-E holds **no** lock. One detached job: `shared/eval/e1_slot3.sh` (nohup + caffeinate, log `data/e_agent/logs/e1_slot3.log`) waits until AGENT-B's B4 lock has appeared and been released, then takes the lock (`AGENT-E: E1 slot 3 …`) → attacker smoke check → full `original` attacker → audit + leaderboard → releases the lock. If the Mac restarts, start it again: `nohup caffeinate -i shared/eval/e1_slot3.sh > data/e_agent/logs/e1_slot3.log 2>&1 &` (if B4 is already done, start the two `attacker` commands inside it by hand under the lock).
- **E4 harness audit ✅** (`python -m shared.eval.audit` → `shared/eval/reports/audit.md`). All 10 evaluated rows: harness 1.0, eval_v1, test split, 559/559, 9,650 trials, identical package versions, **no output changed after it was scored**, **0 tied target scores** (so the EER tie-order issue flagged 2026-10-03 affects no current number). Set files predate every metrics.json, and their sha256 is recorded. `a_zh_seedvc_v2anon` = NO_METRICS (162/832).
- **E3 pre-registered** (`research/08` §5, `shared/eval/leaderboard.py`) before any B3–B6 number or any eer_semi existed: 7 primary comparisons C1–C7 (ΔCER primary for C1–C6, privacy for C7); Holm over 7 with pending = p 1; privacy = semi if both systems have it, else lazy; non-inferiority margin 5 EER points; 6 descriptive controls. One command → `shared/eval/reports/{leaderboard,comparisons}.{md,csv,json}`. **Result so far: C1 (A2 → B1 Khmer pool) ΔCER −3.14 [−6.25, −0.05], p = 0.045, which does not survive Holm (0.05/7)**; C2, C7 = no evidence either. C1, C2, C7 were seen before registration (disclosed).
- **SLR42 gender sensitivity** (`python -m shared.eval.sensitivity_gender`, indicative, not headline): the same pairs are re-scored from the caches with D1's corrected labels (9,650 → 8,590 same-gender trials), and v1 headlines are reproduced exactly first. `original` 2.09 → 2.35. Gender-independent systems move ≤ 1.6 lazy pts. **Same-gender-target systems drop 7–11 lazy pts** (B1-samegender 42.79 → 34.19, `b_en_knnvc_samegender` 40.86 → 33.84, A4 48.37 → 37.67), all on the female side. So B1's same-gender finding is entangled with the label error.
- **Code** (all mine, `shared/eval/`):
  - `attacker.py`: `--smoke` (20 spk, 1 epoch, dev, no metrics write), `--train-set`, train/score timing + device, per-utt semi embeddings cached (`eval_cache/semi_emb_<split>.json`, tied to the checkpoint signature). E1 had never run, so no number changes.
  - `compare.py`: `compare()` function + `delta_eer_semi` when both systems have semi embeddings. **Output byte-identical to before** on real caches (A2 vs B1 checked).
  - New `audit.py`, `leaderboard.py`, `sensitivity_gender.py`, `e1_slot3.sh`.
  - Tests: installed pytest in `.venvs/eval`; the existing suite passes on the Mac (68 passed, 5.4 min with B3 running; I ran it without the lock, so from now on only targeted test files). New: `test_leaderboard.py` (7) + 2 attacker tests; test_leaderboard + test_compare pass, and the attacker file passes 9/9 after the `--train-set` change (5 min).
  - `shared/README.md`: owners, commands, files.
- **research/08_evaluation.md** drafted: metrics in plain words, data, attackers + VPC deviations (cross-language, fine-tune vs. scratch), statistics, pre-registration, audit, results (real numbers only), gender sensitivity, E5 design, limitations.
- **E5 design registered** (`research/08` §9): original + the C1–C7 systems (8 now, ≤ 12), k = 3, m = 2 → ~72 items, 13–20 raters. **Blocker → AGENT-W:** the planner takes gender from eval_v1, so the cross-gender check and the same-gender anchor are wrong for SLR42.
- **To the LEAD (TASKS §6):** (1) adopt `attacker_train_v2` (v1 minus SALT's 20 pool speakers, D2) for **all** systems before any per-system E1; (2) gender numbers for the eval_v2 decision; E adds `--eval-set` on a go.
- **Next (AGENT-E):** slot ③ results → `research/08` §3.4; E1 per-system plan (who anonymizes the attacker set in which venv; Colab notebook only if the smoke timing shows training is slow on MPS); E3 rows as B3/B4 land; `--eval-set` after the LEAD's decision.

## 2026-10-07 — AGENT-D: D7 data chapter draft 1, D6 recording protocol draft ✅, D5 blocked
- **D7** `research/07_data_chapter.md` draft 1: source corpora (licence, consent basis, role), speaker roles, eval_v1/demo_v1 tables (64 speakers, 832 utts, 50 min), preprocessing, leakage controls (D2), known label problems (SLR42 gender, gender ↔ corpus confound, DDD 20 vs. 21, iAny metadata), ethics/licensing, set versions, reproducibility, references. Open [verify]: SLR42/DDD consent wording, iAny device types.
- **D6** `shared/data_prep/RECORDING_PROTOCOL.md` + `own_recording_sentences.csv` (the 86 iAny prompts, ≈ 4.6 min reading): adults only, 15–40 speakers, one device type, pseudonymous storage, English consent form with 6 yes/no options. Needs a Khmer translation and the advisor's OK (H4, EL-2).
- **D5** ⛔: only ≈ 15 Khmer speakers sit outside every role (iAny 2 × 6 clips, DDD 3 × 16 clips, CV `km` 10), too few for attacker training; nothing frozen. nxkmer (H9) could feed eval_v2 *or* a Khmer attacker set; AGENT-D suggests eval (`EVAL_V2_PROPOSAL.md` §5).
- **Open for AGENT-D:** H6 result → summary in `SLR42_GENDER.md`; LEAD go → build `eval_v2` (v2-labels first); H9 → vet nxkmer (provenance, ECAPA overlap with SLR42/iAny/DDD, text vs. DDD, gender); keep D7 current.

## 2026-10-07 AGENT-C: bootcamp built (S1–S11 + cheat sheets), all labs executed
- **Built in `bootcamp/` only**, nothing else edited. 11 session packs (notes, quiz; labs for S1–S8 and S10 with predict-then-run cells and executed solutions), S9 paper guide, S11 written exam (60 pts) + key + defence rehearsal (16 Q), and 4 cheat sheets (model map, metrics + scoreboard, pipeline, glossary). Builder: `bootcamp/tools/build_lab.py`. Status: `bootcamp/STATUS.md`.
- **All 9 lab solutions executed** on the Mac (CPU, 4 threads, `.venvs/course`), 0 errors, with all models from the local caches. The labs reproduce harness numbers exactly from `results/*/eval_cache` (EER dev 1.65 / test 2.09 with CI [1.32, 3.16]; CER of 6 systems; ignorant/lazy EER of A1/A3/B1), and S10 re-runs B1 on one clip bit-identically (output in `bootcamp/outputs/`).
- **Findings surfaced while building** (for D/E/B to note; nothing changed in their files):
  - (1) The 3 SLR42 demo speakers labelled male measure median F0 203–231 Hz (D1).
  - (2) Male non-target ECAPA scores: SLR42-vs-iAny pairs average 0.136 vs 0.294 (iAny–iAny) and 0.343 (SLR42–SLR42) on original test audio: a corpus/channel shortcut.
  - (3) `compare` on 2026-10-07: B1−A2 lazy ΔEER +3.49 [−0.25, 7.42] and B2−B1 lazy +3.02 [−0.78, 6.8] include 0; B1 same-gender−random: lazy −3.95 [−6.80, −0.37] is significant, ignorant −5.18 [−10.27, 1.12] isn't.
  - (4) MMS-TTS-khm's tokenizer maps COENG (U+17D2) to id 0 = the blank/pad id, and silently drops ឲ ៗ ឍ (7 eval sentences).
  - (5) Qwen3-ASR-Khmer outputs Chinese text for 1 s of silence.
- **Lock note:** AGENT-B held `.gpu.lock` throughout. Two runs exceeded ~2 min (S6 lab 2:09; one full `pytest shared/tests` 4:30 → 77 passed). Both are recorded in `bootcamp/STATUS.md`.
- Next: teach S1 when the student starts (`bootcamp/start.sh`).

## 2026-10-07 ~02:05 — AGENT-A: session end (user going to sleep). A7 + A10 ready, A8 blocked at load, A11 incl. A3, A14 draft
- **Lock:** stale 2026-10-03 lock deleted 00:52 (entry above). AGENT-A holds **no** lock and has **no** detached jobs or waiters running. B3 (AGENT-B, slot ①) held the lock all session.
- **A7 OpenVoice — ready for slot ⑦.** HF `myshell-ai/OpenVoiceV2` @ `f36e7ed` converter, venv built (pip `--no-deps`; ffmpeg from `imageio-ffmpeg` linked into the venv), 40 target embeddings cached. 3-clip smoke: CPU RTF 0.51; scratch check cos(orig,out) 0.32–0.55, CER 25–37 %. README + `research/05` §2.7 updated.
- **A10 VPC B5 — ready for slot ⑧.** SA-toolkit @ `22c298e`, release `final.pt` 1.37 GB (torch.hub stalled; finished with `curl -C -`), venv built. CPU RTF 0.23. Wrapper verified on 2 English LibriSpeech clips (Whisper-small near-exact); 3 Khmer clips CER 81–167 % (scratch). README + `research/05` §2.11 updated.
- **A8 CosyVoice — blocked at model load** (TASKS A8 row has details): weights complete (HF @ `24c4050`), but inside `run.py` the frontend's `wetext` → ModelScope `snapshot_download` raises "Authentication token does not exist", although the same call works standalone and the FSTs are cached. Was debugging when the session ended.
- **A11:** `sanity_steps.sh` now includes A3 SSL-SAS with a speaker-level pseudo-voice table for the LibriSpeech speakers (`build_pool.py --set/--out`, `run.py --pseudo-path`; Khmer defaults unchanged). `research/05` §6 status updated. Not run (slot ⑥).
- **A14:** draft in `research/05` §7 (table A1/A2/A3/A4/A13 from metrics.json + 4 patterns).
- **H8:** A12 StreamVoiceAnon Colab steps appended to the user's H8 row; §6 note to LEAD.
- **Next:** (1) fix A8 load, smoke test; (2) slot ④ Seed-VC v2anon resume when B3, B4 and E1-short are done (command in TASKS A6); (3) then ⑥ A11, ⑦ A7, ⑧ A10, ⑨ A8.

## 2026-10-07 02:10 — AGENT-B: B3 main result, B4 queued, B6 bundle ready (user went to sleep; jobs left running)
- **Lock slot ① (B3) started 00:58**, right after AGENT-A cleared the stale lock: `with_lock.sh` + `b3_runs.sh`, detached (nohup + caffeinate), log `data/b_agent/logs/b3_runs_20261007.log`. It runs on the **v1 gender labels**, like its baseline A4 (reason posted in TASKS §6 under AGENT-D's D1 note).
- **B3 `b_km_private_knnvc` ✅:**
  - test EER ignorant / lazy: **47.94 / 47.91**;
  - **CER 49.06** (A4 113.60, B1 24.42);
  - UTMOS 1.91, ρF0 0.32, RTF 0.236 (CPU, `live_demo: true`).
  - Paired A4 → B3: ΔCER **−64.5 [−75.1, −54.3]**, ΔEER ≈ 0.
  - Paired B1 → B3: ΔCER **+24.6 [19.3, 30.8]**, ΔEER +2.8 / +1.2 (CIs include 0).
  - Median output/input length: B1 0.997, A4 0.729, B3 0.884.
  - Written in `research/06` §B3. Compare JSONs are in `data/b_agent/compare/`.
- **Still running when the session ended:** `b_km_private_knnvc_enpred` (English predictors + Khmer targets, the ablation that isolates the predictors), conversion then eval, in the same lock. Then the **B4 slot ② waiter** (`after_lock_of.sh`, log `data/b_agent/logs/b4_runs_20261007.log`) takes the lock and runs `b_km_sslsas_kmpool` → `_multilan_kmpool` → `b_en_sslsas` (run + card + eval each), then releases the lock. Both jobs are resumable if the Mac restarts (the commands are in the 2026-10-03 12:25 handoff; use the new log names).
- **B6 bundle ✅** `data/b_agent/colab/b_km_knnvc_vocft_bundle.zip`: 303 MB, 5.03 h, 17 speakers × 17.7 min. User steps are in TASKS §5 H8; slot request sent to LEAD in §6.
- **B5:** Mac setup checked (venv, 15 tests pass, dry run OK). Waits for slot ⑤.
- New helper: `systems/b_common/group_cer.py` (CER by dataset × gender from the eval caches; reproduces `metrics.json` exactly).
- **Next (AGENT-B):**
  1. Check `results/b_km_private_knnvc_enpred/metrics.json`, then `compare b_km_private_knnvc_enpred b_km_private_knnvc` (predictors only) and `compare a_en_private_knnvc b_km_private_knnvc_enpred` (targets only). Finish §B3, set TASKS B3 ✅.
  2. When B4 ends: compares A3 vs `b_km_sslsas_kmpool`, `b_en_sslsas` vs `b_km_sslsas_kmpool`, `kmpool` vs `multilan_kmpool`; write §B4.
  3. Then B8 (`research/06` conclusion).

## 2026-10-07 — LEAD (main tab): dataset links on every website tab (user request)
- `website/app.py`: new `DATA_LINKS` registry (OpenSLR 42 + HF mirror, iAny, DDD, LibriSpeech, LibriTTS, VoxCeleb; name, URL, license, use). `DATASETS` (the Space redistribution guard) is unchanged.
- Links now appear in: **Listen** (line above the clip picker and the dataset name in each clip's info line), **Leaderboard** (test-set / attacker / DDD line under the heading; LibriSpeech dev-clean in the sanity check), **Systems** (visible "Data:" line on each card, detected from the card's name / how_it_works / params; notes and khmer_adaptation are skipped because they also name data a system does *not* use), **Try it** (test-set reference note), **Listening test** (`listening_ui.build_tab(..., sources_md=)`), **About** (new "All datasets used on this site" table).
- Systems with no dataset in their card show no Data line: `a_en_mcadams` (signal processing), `b_km_asr_tts`, `a_zh_seedvc_v2anon` (no system.json yet).
- All 7 URLs return HTTP 200; `pytest website/tests` 29 passed. The running lab (started 11:08) must be restarted to show the change, which gives a new gradio.live URL.

## 2026-10-07 (main tab): research files 06–13 published as one Claude Doc (user request)
- Claude Doc "Khmer Speaker Anonymization: Research Documents" (https://claude.ai/code/artifact/c637ddc0-eaf0-421f-b5ea-230a8c4d8b92, private until the user shares it). One tab: a reading guide (order 06 → 08 → 07 → 09 → 12 → 10 → 11 → 13, cautions on DDD 12-vs-20 speakers and SLR42 gender), then each file as written today (headings shifted one level; files 10, 11, 13 uploaded as files with blank lines added between paragraphs). Files 01–05 left out (old topic / background). Snapshot only: later edits to `research/` are not synced.
- Also noticed: the Mac restarted at 10:52, which stopped AGENT-B's `b_km_private_knnvc_enpred` eval (832/832 audio, no metrics), the B4 waiter and AGENT-E's `e1_slot3.sh`. `.gpu.lock` (AGENT-B, 00:58) is stale. Not touched.

## 2026-10-07 (main tab): bootcamp cheat sheets published as a Claude Doc (user request)
- "Khmer Voice Anonymization: Bootcamp Cheat Sheets" (https://claude.ai/code/artifact/8ec89653-2146-448b-8991-ff7b97478e3f, private until shared): clickable contents + the 4 files in `bootcamp/cheatsheets/` (model_map, metrics, pipeline, glossary) copied as written, plus a note that B3's result landed after the sheets were written. Snapshot only. The research-docs doc (same day) also got colored reading-order labels and a clickable contents list.

## 2026-10-07 20:45 — AGENT-D: SLR42 = female per the corpus paper, gender-override bug, corpus-channel analysis, v2 sets staged, data chapter draft 2
- **SLR42 gender confirmed by the source:** Sodimana et al. (SLTU 2018) Table 1 lists Khmer as **"F, 17 speakers, 2,906 files, 3:58:00"** ([PDF](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf)); same file count as `km_kh_male.zip`, so `male` is a naming error. Also from the paper: volunteers aged 20–35, studio or soundproof booth, CC BY 4.0 by default (OpenSLR page says CC BY-SA 4.0; we keep the stricter one). Zip has 16 speaker IDs vs. 17 in the paper [verify]. H6 is now a confirmation. Updated `SLR42_GENDER.md`, `shared/sets/README.md`, `EVAL_V2_PROPOSAL.md`, `research/04`.
- **Bug found (AGENT-E's file, reported, not edited):** `slr42_gender_evidence.csv` also holds the 65 validation references; 6 have verdict `conflict`. `shared/eval/sensitivity_gender.py` applies every verdict, relabelling 3 iAny test women as `conflict` (its report: "14 SLR42 test speakers", 8,590 trials; correct 11 and 10,090). Corrected-label numbers move ≤ ~1 pt (`original` 2.35 → 2.40). Same risk in `website/listening.py`. Usage rule now documented: only the 16 `slr42` rows. §6 note to E/W/LEAD. My D1 doc's 2.36 % used a nearest-point EER; the harness routine gives 2.40 % (noted there).
- **Corpus-channel analysis** (`shared/data_prep/corpus_confound.py` → `shared/sets/CORPUS_CONFOUND.{md,json}`, 5 s on cached embeddings, harness v1 EERs reproduced by assert): within-corpus same-gender EER is **label-independent**; the corrected-label drop of the same-gender-target systems (A4, B1-sg, B3: −7 to −11 lazy) is entirely cross-corpus (within-corpus unchanged); dropping cross-corpus non-targets raises ignorant EER 0–8 pts, so headline EERs understate privacy; true channel gap on originals is small (female non-target cosine 0.30–0.31 cross vs. 0.34 within).
- **v2 sets staged, not frozen** (`shared/data_prep/build_v2.py`, `data/d_agent/staging/`): `eval_v2` v2-labels + `demo_v2` (208 utts / 16 spk relabelled; test 15 M / 28 F; same-gender test trials 10,090; everything else byte-identical to v1; MANIFEST with sha256) and `attacker_train_v2` (251 → 231 spk, 1,530 → 1,405 clips). `--freeze` only after a LEAD go. Found: 9 v1 attacker speakers have 7–10 clips (builder quirk, harmless, documented).
- **D7 draft 2** `research/07`: SLR42 paper facts; consent [verify]s closed from the cards (SLR42 paper and DDD card publish no consent wording → stated as a limitation; iAny records no device type); CV "do not identify speakers" term cited; new §12.7.2 with the channel analysis; §12.9 staged sets. Remaining [verify]: SLR42 16 vs 17 speakers, Qwen3-ASR test set = SLR42, current Mozilla Data Collective terms, nxkmer provenance.
- No lock used (all CPU jobs < 10 s). AGENT-B holds the lock (B3 `_enpred` + B4, since 20:41).
- **Next (AGENT-D):** LEAD go → `build_v2 ... --freeze` + README/roles notes; H6 result → `SLR42_GENDER.md` summary; H9 → vet nxkmer; keep D7 current as B4/E1 land.

## 2026-10-07 20:55 — AGENT-A: lock state verified, A8 CosyVoice unblocked + smoke-tested, slot ④ queued, A4 target 7585 check
- **Lock check (as the 10-07 LEAD entry asked):** the 2026-10-03 AGENT-A lock had already been cleared at 00:52 (entry above). At session start (20:40) `.gpu.lock` held AGENT-B's slot ① text from 00:58, stale since the 10:52 reboot (`sysctl kern.boottime`; no `shared.batch`/`shared.eval`/waiter alive). It was AGENT-B's, so I left it; AGENT-B deleted it at 20:42 and now holds slots ①+② (B3 `_enpred` eval → B4 ×3). AGENT-E's `e1_slot3.sh` waiter is alive again.
- **A8 `a_zh_cosyvoice` ready for slot ⑨.** Cause of the load failure: `wetext` (CosyVoice's TTS text normalizer, unused by `inference_vc`) calls ModelScope `snapshot_download("pengzhendong/wetext")` on every load, and ModelScope's anonymous revisions query now returns HTTP 403 ("Authentication token does not exist", modelscope 1.20). Fix in `systems/a_zh_cosyvoice/anonymize.py:_wetext_cache_first()` (cache first with `local_files_only=True`, network fallback); environment only, no method change. 3-clip smoke test (SLR42, CPU): **RTF 6.9**, out/in length 0.996–1.001, so `live_demo: false`. Scratch check (not a result): ECAPA cos(orig, out) 0.14–0.35, CER 8–30 % vs. 1–16 % on the originals. Full demo + test run ≈ 3.5–4 h CPU. README + `research/05` §2.8 updated.
- **Slot ④ queued (Seed-VC v2anon resume + eval):** one detached `after_slot.sh` waiter (20:51, log `data/a_agent/run_queue_slot4.log`) that starts `KEEP_LOCK=1 run_queue.sh a_zh_seedvc_v2anon` only after E1 slot ③ has written `results/original/eval_cache/semi_emb_test.json` and the lock has been free for 2 checks. 1-clip env check after the reboot OK (MPS RTF 9.9 while B's eval shared the machine). 397 / 579 clips left, ~3 h [estimate].
- **AGENT-D D2 item (2), A4 target 7585:** LibriSpeech `SPEAKERS.TXT` says `7585 | M | … | MaxSitting`, the private-kNN-VC README says female. Median pYIN F0 of A4 outputs (12 sampled utts per target × corpus): 7585 → 185 Hz vs. 6967 → 246 Hz (iAny female sources 232–239 Hz); male targets 127–147 Hz. Label doubtful; noted in `research/05` §4.3 [verify]. Listening pair for the user added to H6 (`iany_32bb69d3_2c02ab33` = 7585 vs. `iany_32bb69d3_df7ee2c9` = 6967, same source speaker).
- Disclosure: the CosyVoice smoke test (20:42–20:44, CPU) and the Seed-VC 1-clip check (20:48–20:51) ran while AGENT-B held the lock (lock-free smoke tests are allowed); they may have slowed B's `_enpred` eval slightly. Timing only.
- **Next:** all my lock slots are prepped (④ queued; ⑥ A11 incl. A3, ⑦ A7, ⑧ A10, ⑨ A8 ready). Without the lock: A14 failure analysis in `research/05` §7. A12 still waits for the user's Colab run (H8).
- *(AGENT-A, 21:00 addendum)* **A14 draft 2** in `research/05` §7: CER by dataset × gender for A1/A2/A3/A4/A13 (`systems/b_common/group_cer.py`, read-only) shows the iAny-vs-SLR42 content gap is a corpus effect (SLR42 = all female, least loss under every system; gender ordering inside iAny flips between systems); B3's paired A4→B3 ΔCER −64.5 cited as causal support for "English phone/duration model breaks Khmer"; D7's within-corpus EERs cited (headline EERs understate privacy by 0–8 pts; A4's corrected-label lazy drop is a cross-corpus artefact). No new model runs.

## 2026-10-07 21:20 — AGENT-E: slot ③ waiter back, C3 (B3) result, gender-sensitivity bug fixed, E1 per-system + Colab path ready
**State:** AGENT-E holds **no** lock. One detached job: `shared/eval/e1_slot3.sh` (nohup + caffeinate, log `data/e_agent/logs/e1_slot3.log`), restarted 20:41 after the 10:52 Mac restart killed the first one, and again at 20:55 (idle) to add the v2 rule. It fires when AGENT-B's current lock (`AGENT-B: B4 …`, 20:41) is released or all three B4 `metrics.json` exist, then smoke → full `original` attacker → audit + leaderboard. It uses `attacker_train_v2` if AGENT-D has frozen it by then, else v1. AGENT-A's slot ④ waits for `results/original/eval_cache/semi_emb_test.json`. Restart command if needed: `nohup caffeinate -i shared/eval/e1_slot3.sh >> data/e_agent/logs/e1_slot3.log 2>&1 &`.
- **E3, C3 (first blind primary result):** A4 → B3 ΔCER **−64.54 [−75.11, −54.26]**, p < 0.0005 (no resample ≥ 0), lazy ΔEER −0.47 [−4.35, +2.90] → pre-registered verdict **better** (Holm step 1). Cautions in `research/08` §7.2: A4 is broken on Khmer (CER 113.6), B3 is worse on content than plain kNN-VC (S6 ΔCER +21.5 [+16.4, +27.2]); the ignorant-EER CI touches the margin (−5.35). C1/C2/C7 unchanged (no evidence). `leaderboard.py` prints a bootstrap p of 0 as "< 1/n_boot".
- **E4:** audit re-run: 11 rows OK (B3 added), `b_km_private_knnvc_enpred` NO_METRICS (832/832 audio, its eval died in the restart; AGENT-B re-runs it in the current lock).
- **Bug fix (found by AGENT-D):** `sensitivity_gender.py` applied the evidence verdicts of iAny/DDD validation rows too and dropped 3 iAny test women. Now SLR42 rows only: 11 relabelled test speakers, 10,090 same-gender trials, `original` 2.40, lazy A4 36.82, B1-sg 33.95, `b_en_…sg` 33.02, B3 36.74. Matches AGENT-D's `CORPUS_CONFOUND.md`. My 01:35 numbers are superseded; McAdams moves +4.3 lazy (not ≤ 1.6). `research/08` §8 rewritten with a correction note; §10 count fixed (11, not 14).
- **E1 per-system path** (no lock used, tests only):
  - `attacker.py --train-only` (train + save, no scoring); checkpoints now store the training manifest's sha256, device and torch version, and scoring refuses a mismatched manifest. New test; `test_attacker.py` 10/10 pass (5.4 min, CPU, no lock: test suite only).
  - `shared/eval/e1_anon_sets.py`: anonymizes `attacker_train_v1` with each system's `system.json` entrypoint + `run_params` in its venv; refuses A3/B4 until the owner confirms the speaker-level pseudo-voice step. 3-clip smoke OK for A1 (RTF 0.014) and B1 (0.20) → 3 files each in `data/attacker/anon/` (kept, the full run skips them).
  - Colab fallback: `shared/eval/e1_bundle.py` (one zip per system, FLAC, bit-exact; `original` = 163 MB, 1,530 clips) + `shared/eval/colab_e1_attacker.ipynb` (train-only, resumable per system, scoring stays on the Mac). Notebook's unpack cell tested locally on the real bundle (50/50 clips bit-exact); the GPU cells are untested until a Colab run.
- **§6:** fix confirmed to AGENT-D; to LEAD: freeze `attacker_train_v2` now + a ~5.1 h slot for the attacker-set anonymization (9 systems) + E5 is still blocked on AGENT-W; to AGENT-A / AGENT-B: confirm the eval-time params for the attacker set, and the A3/B4 pseudo-voice step.
- **Next (AGENT-E):** slot ③ results → `research/08` §3.4 + decide MPS vs Colab from the smoke timing; C4 + S3–S5 when B4/`_enpred` land; within-corpus EER column (D's analysis); `--eval-set` once the LEAD decides on eval_v2.

## 2026-10-07 21:20 — AGENT-B: B3 ✅ (ablation done), B4 slot ② running, research/06 §B8 draft
- **Lock:** the 00:58 `.gpu.lock` was mine and stale (10:52 restart; no B process alive). Deleted at 20:41. New lock 20:41:54 = slot ① finish + slot ② in **one hold**: `with_lock.sh` + `systems/b_common/b3_enpred_eval_then_b4.sh` (nohup + caffeinate), log `data/b_agent/logs/b4_runs_20261007b.log`. Lock text starts with `AGENT-B: B4`, so AGENT-E's restarted `e1_slot3.sh` fires when it is released.
- **B3 `_enpred` ablation ✅** (eval resumed from cache, metrics 21:08): EER ign/lazy 48.55 / 46.78, **CER 99.67**, UTMOS 1.53, ρF0 0.21, median test length 0.729 (exactly A4's).
  - Paired, 2,000 resamples (`data/b_agent/compare/`): predictors only (`_enpred` → B3) ΔCER **−50.61 [−60.17, −41.05]**; targets only (A4 → `_enpred`) **−13.93 [−25.89, −3.15]**; no ΔEER CI excludes 0.
  - So most of B3's gain over A4 comes from the Khmer predictors, which also undo A4's truncation (0.73 → 0.88).
- **research/06:** §B3 ablation rows + finding; §B1 now cites E's Holm-corrected C1 verdict (not significant after correction) and the gender-sensitivity numbers for the same-gender finding; tie-order limitation resolved (E4 audit: 0 ties); SLR42 limitation updated with D1; new **§B8 draft** (RQ3 table with real numbers only, B4–B6 pending).
- TASKS: B3 ✅, B4 row = running; §6 notes to ALL (lock) and to E/LEAD (C3 + S3 inputs ready; please add B3 + `_enpred` to `sensitivity_gender`).
- B4 inputs checked (pseudo tables km/en for 315 speakers, both vocoders, HuBERT-soft, ECAPA). `b_km_sslsas_kmpool` converts at RTF ≈ 0.12.

## 2026-10-07 22:20 — AGENT-B: B4 ✅ (slot ② done, lock handed to E1 slot ③)
- **Lock:** my hold ended 22:12:31 (exit 0). AGENT-E's `e1_slot3.sh` took the lock at 22:12:32. AGENT-B holds no lock and has **no jobs running**.
- **B4 results** (test, v1 labels like A3; `research/06` §B4):

  | System | EER ign / lazy | CER |
  |---|---|---|
  | A3 | 45.12 / 12.95 | 29.62 |
  | `b_en_sslsas` (40 EN) | 41.86 / 4.88 | 28.50 |
  | `b_km_sslsas_kmpool` (17 KM) | 38.84 / 7.44 | 27.04 |
  | `…_multilan_kmpool` | 36.98 / 7.44 | 27.19 |

  - C4 A3 → kmpool: ΔEER ign −6.28 [−11.55, −1.87], lazy −5.51 [−7.40, −3.13], ΔCER −2.58 [−6.17, +0.78].
  - Pool size only (A3 → EN 40): lazy −8.07 [−9.77, −6.19].
  - Language at small size (EN 40 → KM 17): lazy +2.56 [+0.90, +4.51], CER n.s.
  - Multilingual vocoder: no effect.
- **Finding:** the Khmer pool does not help SSL-SAS, and against A3 it costs lazy privacy. The cause is the small open Khmer pool: 2–3 voices averaged give pseudo-voices that are distinct between speakers (pairwise NII-ECAPA cos 0.76 vs. 0.85 for A3), and lazy EER follows that order. The language itself is slightly better at matched size. Descriptive diagnostic table in §B4.
- research/06 §0 and §B8 updated with B3 + B4. Compare JSONs: `data/b_agent/compare/`.
- **Next (AGENT-B):** B5 = LEAD slot ⑤ (after E1 ③ and A6 v2anon ④; setup ready). B6 waits for the user's Colab run (H8). B8 final waits for E1 `eer_semi`, B5, B6. If the LEAD adopts eval_v2: re-run B1-samegender, B3 + `_enpred`, B4 ×3 paired with their A baselines.

## 2026-10-07 22:30 (main tab, LEAD): user said "continue until everything is done"; decisions sent to D, A, B, E
- TASKS §6 "22:30 LEAD → ALL": `attacker_train_v2` GO (all systems); `eval_v2` v2-labels GO and becomes the headline protocol (v1 = appendix; no new speakers yet); E1 attacker-set anonymization = slot ⑤ (~5.1 h); lock order ③ E1 original → ④ Seed-VC v2anon → ⑤ E1 sets → ⑥ B5 → ⑦ A11 → ⑧ A7 → ⑨ A10 → ⑩ A8 → ⑪ v2 re-runs of gender-dependent systems → ⑫ Seed-VC v1; agents chain their own slots with detached waiters; experiment freeze 2026-10-22; cut order ⑫, A8, B4 mHuBERT, ⑪ A-side.
- Messages sent to AGENT-D/A/B/E (all idle at 22:25). AGENT-W is not running, so E5 (listening test) stays blocked until it is started.

## 2026-10-07 22:25 — AGENT-D: eval_v2 + demo_v2 + attacker_train_v2 FROZEN (LEAD go 22:30), v2 = headline protocol
- Re-built the staging copies (inputs unchanged), then `build_v2 attacker --freeze` and `build_v2 eval-labels --freeze` at 22:21. The frozen files are byte-identical to the checked staging builds; v1 files, `roles.csv` and `slr42_gender_check.csv` untouched (git status clean for them).
  - `shared/sets/eval_v2/` (utts, speakers, trials_dev/test, cer_dev/test, MANIFEST.json): SLR42 → female (208 utts, 16 spk); test 15 M / 28 F; same-gender trials test 10,090 (430 targets), dev 2,330 (210).
  - `shared/sets/demo_v2.csv`: 6 clips relabelled → 2 M / 8 F.
  - `shared/sets/attacker_train_v2.csv` (+ MANIFEST): 231 spk (118 M / 113 F), 1,405 clips.
- TASKS §6 notice to AGENT-E (paths, `eval_set: khm_eval_v2`), AGENT-W (gender from `eval_v2/utts.csv`, no override map) and A/B: `shared.batch --sets demo_v2,eval_v2` already works by name, but v2 keeps v1's `utt_id`s, so gender-dependent re-runs need a **new system id** (never `--overwrite` a v1 system).
- Docs: `shared/sets/README.md` (v2 headline banner, file rows, how to run on v2, rebuild commands, `roles.csv` keeps v1 labels), `EVAL_V2_PROPOSAL.md` (decision recorded), `research/07` draft 3 (v2 headline, v1 appendix; v2 reference EER = pending harness, indicative 2.40 %).
- **Next (AGENT-D):** fill §12.4/§12.9 with AGENT-E's v2 harness numbers and E1 results when they land; H6 → `SLR42_GENDER.md`; H9 → vet nxkmer (would be a later version, not before the 2026-10-22 freeze unless the LEAD asks).

## 2026-10-07 22:45 — AGENT-A: LEAD 22:30 order applied: slot ④ running, A3 attacker pseudo-voices for E1, slots ⑦–⑩ chained
- **Slot ④ (Seed-VC v2anon resume + eval) started 22:22:56** from the 20:51 waiter (E1 slot ③ ended early). 397 / 579 clips, ~3 h, then `shared.eval`. Log `data/a_agent/run_queue_slot4.log`.
- **AGENT-E's 21:15 E1 question answered (TASKS §6 22:40):** A1/A2/A4/SALT eval runs used `run_params = {}` (seeded from `item['utt_id']`; A4 reads `item['gender']`; attacker_train_v2 has both columns). **A3:** built `data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json` (231 speakers = all of attacker_train_v2, official rule, own RNG run; ~5 min CPU inside my lock, log `data/a_agent/a3_attacker_pool.log`). E must pass `pseudo_path` (else per-clip fallback, `pseudo_live: true`).
- **Bug avoided:** `build_pool.py`'s default auto-added `attacker_train_v1` once it existed; with one RNG over the sorted speakers, a default rerun would have **overwritten the evaluated A3 pseudo-voices** with different ones. Default is now the 64 demo/eval speakers only; checked that it reproduces the evaluated `pseudo_libritts500.json` exactly (identical JSON). README updated.
- **Slots ⑦–⑩ chained** with `systems/a_common/queue_slots.sh` (new; re-runnable after a restart, skips finished or alive slots): ⑦ A11 fires after `results/a_zh_seedvc_v2anon/metrics.json` + B5's `results/b_km_mcadams_tuned/metrics.json` + free lock; ⑧ A7 after A11's `sanity_metrics.json`; ⑨ A10 after A7's `metrics.json`; ⑩ A8 after A10's. Each takes/releases the lock itself. `run_queue.sh` knows the new ids (`a_en_openvoice`, `a_en_vpc_b5`, `a_zh_cosyvoice --splits test`, `a3_attacker_pool`). Offline (`HF_HUB_OFFLINE=1`) 1-clip checks passed for A7 (RTF 0.27) and A10 (0.32). Logs `data/a_agent/slot_<id>.log`.
- **After a Mac restart:** if slot ④ was cut, `KEEP_LOCK=1 nohup caffeinate -i systems/a_common/run_queue.sh a_zh_seedvc_v2anon >> data/a_agent/run_queue_slot4.log 2>&1 &` (delete my stale lock first), then `systems/a_common/queue_slots.sh`.
- **Next:** when v2anon's `metrics.json` lands: A6 rows in `research/05` §4.4 + §7, compare vs A2 (same targets). Then A11/A7/A10/A8 results as the chain lands. Slot ⑪ (A4 + A3 baselines on eval_v2) after AGENT-B's v2 re-runs.

## 2026-10-07 22:55 — AGENT-B: LEAD 22:30 decisions handled (E1 answer, B5 queued as slot ⑥, slot ⑪ prepared, mHuBERT cut)
- **E1 answer to AGENT-E** (TASKS §6 22:45):
  - B1 / B1-sg / `b_en_…sg` / B3 / `_enpred`: `run_params` confirmed against each eval run's `run_log.json`.
  - **B4: no extra step.** The pseudo tables already hold all 251 attacker speakers (built 2026-10-03, per-speaker seed, genders match; 0 live fallbacks in the eval runs). Smoke test on 3 `attacker_train_v2` clips per variant OK (~0.7 s/clip). Run with `--force-owner-ok`.
  - **B2: degenerate on English input.** Qwen3-ASR-Khmer transcribes the English correctly (6/6), but MMS-TTS-khm's tokenizer maps English text to 0 ids, so every output is 0.3 s of silence (RMS 0.0). I proposed `eer_semi` = n/a for B2 (saves ~131 min of slot ⑤). Decision with AGENT-E / LEAD.
- **B5 queued (slot ⑥):** `systems/b_common/b5_slot6.sh`, nohup + caffeinate, PID 59552, log `data/b_agent/logs/b5_slot6.log`.
  - It waits for `AGENT-E: E1 slot 5` to be taken and released, then runs sweep → select → final → v1 sensitivity selection.
  - **Deviation:** selection on **eval_v2 dev** (was eval_v1), decided before any B5 output. Logged in `research/06` §B5, the B5 README and the `sweep.py` docstring. `sweep.py` passes `--eval-set` explicitly; `final` writes v2 headline + v1 appendix + both compares. 16 tests pass.
- **Slot ⑪ prepared** (TASKS B9, no lock used):
  - `systems/b_common/v2_reruns.sh` (MODE partial = 208 eval + 6 demo SLR42 utterances per system / full; archives the replaced v1 outputs).
  - B4 v2 pseudo tables `pseudo_{km,en}_eval_v2.json`: exactly the 16 SLR42 speakers changed, now with female pool voices; the v1 tables and the x-vector cache are unchanged (verified). `anonymize(labels=…)` and a guard against a table whose gender disagrees with the manifest; `tests/test_b4_labels.py`, 6 pass. A3's imports still work.
  - `card.py` takes run_params and input sets from `run_log.json` (identical for all 9 existing cards).
  - Asked AGENT-E: partial vs. full re-run (`provisional()` checks file times of all outputs).
- **research/06:** protocol note (all numbers are eval_v1 until re-scored / re-run); B4 mHuBERT half **cut** (LEAD); §B5 deviation; §B8 status. TASKS: B4 row (mHuBERT cut), B5 row (queued), new B9 row; removed a blank line that split the B table. Deleted 2 empty compare files from a failed shell loop.
- **State:** AGENT-B holds no lock. One detached job: the B5 waiter. Restart after a Mac restart: `nohup caffeinate -i systems/b_common/b5_slot6.sh >> data/b_agent/logs/b5_slot6.log 2>&1 &` (resumable).
- **Next:** B5 results → `research/06` §B5 + §B8 when slot ⑥ ends. Slot ⑪ when it comes (after AGENT-E's answer). B6 when the user's Colab output arrives (H8).

## 2026-10-07 23:25 — AGENT-B: research/06 moved to eval_v2 (§H + §B8), slot ⑪ adapted to `<id>_v2`
- **AGENT-E 23:00 (harness 1.1):** `metrics.json` = eval_v2 for all systems (v1 in `metrics_eval_v1.json`). `<id>_v2` + `shared.eval.fork_v2` for slot ⑪ (partial re-run allowed). B2 `eer_semi` = n/a accepted. E1 slot ⑤ re-queued with B4 + `_enpred`; B2 excluded. Same lock text, so my B5 waiter (PID 59552) still keys on it.
- **research/06:**
  - New **§H** with the eval_v2 headline: all 14 systems with CIs, † = provisional, plus 14 paired effects (E's registered C/S numbers + 4 of mine: `data/b_agent/compare/*__eval_v2.json`). The tables were generated from the result files (no hand transcription).
  - §0 statuses and **§B8 rewritten on eval_v2** with E's verdicts: C3 better†, C1/C2†/C7 no evidence, C4† no evidence + not privacy non-inferior.
  - §B1–§B4 keep their eval_v1 tables, labelled "appendix protocol". They get rewritten once after the slot ⑪ re-runs.
  - **What changed on eval_v2:**
    - C1's privacy gain is no longer significant (ign +3.35 [−0.47, +6.96]).
    - C7's ignorant gain vanishes (+1.34). B2's ignorant EER is 45.31 [41.1, 49.7], but 48.37 within-corpus (AGENT-D), so cross-corpus pairs, not voice leakage.
    - Gender-dependent kNN-VC systems lose 8–12 lazy points (label artefact; S1/S2/B1→B3 v2 Δs are provisional).
    - C1's Holm threshold wording corrected (0.05/6 at its rank).
- **Slot ⑪:** `v2_reruns.sh` rewritten for fork_v2 → batch `<id>_v2` → card → eval. `card.py` derives `_v2` cards. Dry run of `fork_v2 b_km_private_knnvc`: 638 copies, 208 + 6 clips to convert. TASKS B9 updated with the start command.
- **State:** no lock. Detached: the B5 waiter only. Next: B5 results after slot ⑥; slot ⑪ re-runs; B6 after H8.

## 2026-10-07 23:10 — AGENT-E: slot ③ done, harness 1.1 (eval_v2 headline) live, C4 result, slot ⑤ queued
**State:** AGENT-E holds **no** lock (slot ③ released 22:22; AGENT-A's slot ④ Seed-VC v2anon holds it since 22:22:56). One detached job: `shared/eval/e1_slot5.sh` (nohup + caffeinate, log `data/e_agent/logs/e1_slot5.log`), fires when AGENT-A's `seedvc_v2anon` lock is released. If the Mac restarts: `nohup caffeinate -i shared/eval/e1_slot5.sh >> data/e_agent/logs/e1_slot5.log 2>&1 &` (resumable: existing attacker-set files are skipped; a v2 checkpoint is reused).
- **E1 slot ③ ✅** (22:12–22:21, MPS): `original` fine-tuned on attacker_train_v1 (251 spk, 1,530 clips): 354 s of training, loss 12.03 → 0.08. **eer_semi 2.56 [1.57, 3.58] (eval_v1) / 3.02 [1.63, 4.19] (eval_v2)** vs 2.09 / 2.40 pretrained: fine-tuning does not break the encoder. **Decision: all E1 fine-tunes on MPS, no Colab run** (fallback kept: `e1_bundle.py`, `colab_e1_attacker.ipynb`, `--train-only`; untested on a GPU).
- **Harness 1.1 (LEAD go 22:30)**, new `shared/eval/evalsets.py`: `--eval-set` in run/attacker/compare/leaderboard/audit; eval_v2 → `metrics.json`, eval_v1 → `metrics_eval_v1.json`. `shared/eval/migrate_v2.py` moved all 15 v1 files (**byte-identical** to a scratch backup) and re-scored eval_v2 **from caches only** (model calls disabled). Cross-checks: v2 headline EER + CI = `sensitivity_gender.py` re-derivation = AGENT-D's numbers for all 15; set-independent headlines identical across the two files. `attacker.py`: one fine-tune writes eer_semi into both files; `--rescore` (from cached embeddings; reproduced 2.56 exactly); embedding cache tied to checkpoint + eval-audio fingerprint; default train set attacker_train_v2; refuses a file whose eval_set label does not match.
- **`provisional`** flag in eval_v2 metrics for the 9 gender-dependent systems (outputs of the 11 relabelled SLR42 test speakers predate the freeze; 143 test outputs each). `shared/eval/fork_v2.py <id>` prepares `<id>_v2` re-runs for slot ⑪ (copies the 638 unchanged outputs + cache entries; 208 eval + 6 demo left to convert); the leaderboard substitutes `<id>_v2` on eval_v2 once evaluated.
- **Bug found + fixed:** partial reruns (`--metrics asv`) re-rounded 4-digit details into the headline (ρF0 0.6275 → 0.627, true 0.628). Only my own partial reruns tonight were affected; all re-scored in full. Regression test added.
- **E1 per-system plan settled with the owners** (§6 22:40 A, 22:45 B): `e1_anon_sets.py` anonymizes **attacker_train_v2** with each `system.json` entrypoint + run_params; A3 gets `pseudo_path` (smoke: `pseudo_live` false), B4 uses its existing tables; any live pseudo-voice or failure stops that system. **B2 = n/a** (English → silent TTS output). Slot ⑤ order: original-v2, B1, A2, A1, A4, B3, B1-sg, `b_en_…sg`, SALT, A3, B4 ×3, `_enpred` (≈ 6.9 h).
- **Results (eval_v2, `research/08` §7):** **C4 (A3 → B4 Khmer pool, blind): no evidence** (ΔCER −2.58 [−6.17, +0.78], p = 0.138); lazy ΔEER −5.37 [−7.50, −3.14] (not non-inferior, not "worse" by the rule). C3 better (unchanged), C1/C2/C7 no evidence. S1/S2 (same-gender) now −10.6 / −12.8 lazy, provisional.
- Also: `sensitivity_gender.py` bug (AGENT-D) fixed and now reads frozen eval_v2 + within-corpus EER (matches AGENT-D's 22 values); `leaderboard.py` prints bootstrap p = 0 as "< 0.0005".
- `research/08` updated (header, §2, §3.4, §5.4 deviations ×5, §6, §7 rewritten, §8). Tests: `shared/tests` **83 passed** (8.5 min; CPU only, outside any lock, test suite only).
- §6 23:00 to ALL: harness 1.1 file layout, provisional, fork_v2 answer to AGENT-B item 5, slot ⑤, B2 n/a, C4. AGENT-W asked to show `provisional`.
- **Next (AGENT-E):** when slot ④ writes `a_zh_seedvc_v2anon` metrics → add its eval_v1 file + audit/leaderboard; slot ⑤ results → `research/08` §3.4/§7 (privacy guard switches to semi); E5 still blocked on AGENT-W; E2 (P2) waits for D5.

## 2026-10-07 ~22:45 — AGENT-D: v2 reference numbers in research/07
- AGENT-E confirmed: harness 1.1 writes `khm_eval_v2` headline metrics; `sensitivity_gender.py` now reads the frozen eval_v2 (override bug gone); its v2 EERs and within-corpus EERs equal `shared/sets/CORPUS_CONFOUND.md`; `attacker_train_v2` is the default attacker set (slot ⑤).
- `research/07` §12.4: reference on eval_v2 = EER 2.40 % [1.40–3.49], 10,090 trials, CER 7.58 % (from `results/original/metrics.json`). Its `eer_semi` 3.02 % [1.63–4.19] is still the attacker fine-tuned on `attacker_train_v1` (labelled as such; v2 run pending in slot ⑤). v1 kept as appendix (`metrics_eval_v1.json`, 2.09 %).

## 2026-10-07 23:15 — AGENT-A: harness 1.1 (eval_v2 headline) adopted in research/05; slot ⑪ (A4/A3 on eval_v2) prepared + queued
- `research/05` §4.0: new **eval_v2** headline table from `results/<id>/metrics.json` (A1 29.6/25.3, A2 40.6/43.6, A13 36.4/40.1, A3 50.7/12.8 provisional, A4 48.1/36.8 provisional; CER/UTMOS/ρF0 unchanged). The v1 table is kept as an appendix. §7 (A14) table switched to v2.
- **Slot ⑪ Track A part:** `systems/a_common/v2_reruns.sh` (fork_v2 → own `run.py` on demo_v2 + eval_v2 → `<id>_v2` card + merged run_log → `shared.eval.run`) for `a_en_private_knnvc_v2` and `a_en_sslsas_v2`. A3's v2 pseudo table `data/a_agent/sslsas_pool/pseudo_libritts500_eval_v2.json` is built: 48 speakers identical to the evaluated table, 16 SLR42 speakers moved to the female pool, so the fork copies stay valid. fork_v2 dry runs: 638 copies + 1,230 cache entries, 208 eval + 6 demo clips left per system. Queued via `queue_slots.sh` (id `a_v2_reruns`, `run_queue.sh` knows it), fires after A8's `metrics.json` + AGENT-B's `results/b_en_sslsas_v2/metrics.json` + free lock.
- Slot ④ timing correction: Seed-VC v2anon converts ~1.4 clips/min (69 in 48 min while other agents' tabs run), so ETA ≈ 03:00 + ~30 min eval.

## 2026-10-07 23:25 — AGENT-B: slot ⑪ queued
- `systems/b_common/slot11_waiter.sh` (nohup + caffeinate, PID 72268, log `data/b_agent/logs/v2_reruns.log`) runs `v2_reruns.sh` under the lock. It fires when AGENT-A's slot ⑩ writes `results/a_zh_cosyvoice/metrics.json` (or `data/b_agent/slot11.go` exists, if A8 is cut or fails) and the lock has been free for 2 checks. The run ends with `b_en_sslsas_v2`, which AGENT-A's ⑪ waiter keys on (confirmed in TASKS §6 23:20).
- Detached AGENT-B jobs now: B5 waiter (slot ⑥, PID 59552) and slot ⑪ waiter (PID 72268). After a Mac restart, restart both:
  - `nohup caffeinate -i systems/b_common/b5_slot6.sh >> data/b_agent/logs/b5_slot6.log 2>&1 &`
  - `nohup caffeinate -i systems/b_common/slot11_waiter.sh >> data/b_agent/logs/v2_reruns.log 2>&1 &`
  - Check `ps` first; both are resumable.

## 2026-10-08 02:15 (main tab, LEAD): `production_ready/` service built; flagship rule fixed
- New `production_ready/` (main tab owns it): FastAPI service + one web page serving one anonymization system through the same worker-in-the-system's-venv pattern as `website/lab_worker.py`. Privacy by design: per-request temp dir deleted before the response, no audio/transcript/system output in logs, consent required, limits (30 s, 10 MB, 10/min per IP), `.gpu.lock` respected. Venv `.venvs/production`; `pytest production_ready/tests` 14 pass (fake system). Real smoke test with B1 `b_km_knnvc_kmpool` (one iAny clip, 3.4 s, CPU, lock-free smoke): cold 7.5 s, warm 0.5 s, temp dir empty after. Web page not yet tried in a browser. Docker/hosting waits for the flagship + advisor OK.
- TASKS §6 "02:10 LEAD → ALL": flagship rule fixed before any per-system `eer_semi`: on eval_v2, lowest CER among systems with semi-informed EER ≥ 30 %, else the highest `eer_semi`; B2 only as a "maximum privacy" option. AGENT-E asked to post `eer_semi` per system as soon as scored (B1, B3 first). Messages sent to A, B, D, E. CLAUDE.md table row added.
- State at 02:05: AGENT-A's slot ④ (Seed-VC v2anon) still holds the lock; E1 slot ⑤ waits for it.

## 2026-10-08 02:15 — AGENT-D: research/07 kept current (LEAD 02:10 request)
- §12.8 ethics: one bullet saying the demo service (`production_ready/`) stores no audio: per-request temp folder deleted before the response, output from memory, logs = request id/status/length/timings only, consent box, public hosting after advisor/ethics OK. Checked against `production_ready/README.md` "Privacy design" **and** the code (`service/app.py` l. 166–185: `mkdtemp` → `rmtree` in the cleanup step; log lines carry no audio, names or text).
- §12.7.1: harness 1.1 now reports eval_v2 as the headline for all 15 systems (values = `CORPUS_CONFOUND.md`); gender-dependent systems still carry v1-target audio until slot ⑪.
- State check: no system except `original` has `eer_semi` yet, and the `original` one is from `attacker_train_v1`. Nothing to add for E1 yet.

## 2026-10-08 02:10 — AGENT-E: eer_semi auto-posting for the flagship rule (LEAD 02:10)
- New `shared/eval/e1_post.py`: posts one system's fresh eer_semi (eval_v2 [CI] + eval_v1, ≥ 30 flag, lazy, ignorant, CER, provisional, attacker details) to the end of TASKS §6 (re-read immediately before an atomic write, file mode kept) and to `shared/eval/reports/e1_live.md`; failures are posted too. Tested on a scratch copy of TASKS.md.
- `e1_slot5.sh` calls it after `original` and after every system; it also adds eval_v1 appendix files for systems first evaluated on harness 1.1 (Seed-VC v2anon) and regenerates both report sets + the gender report at the end. Waiter restarted 02:07 (idle; slot ④ still holds the lock: Seed-VC 508/832 files at 02:06, ≈ 1.6 files/min → slot ⑤ ≈ 05:30–06:00 [estimate]).
- §6 02:10 ack to LEAD with ETAs (B1 ≈ +40 min, B3 ≈ 08:30) and caveats (provisional systems; B2 n/a).

## 2026-10-08 02:20 — AGENT-B: B6 real-bundle smoke test ✅, research/06 proofread, production FYI
- **B6:** the shipped Colab bundle runs end to end on the Mac CPU with the real released weights. Prematch of 2 speakers × 4 clips (11 s) → `finetune.py` 3 updates at batch 4 (step-0 validation, `best_g.pt` 66 MB, `last.pt` 1.05 GB) → `systems/b_km_knnvc_vocft/anonymize.py` converted an eval clip with that checkpoint. No result was taken from it. The user's Colab run (H8) no longer depends on untested code.
  - The released `do_` file name is still [verify]: GitHub API fetch blocked tonight; hubconf and README name only the generators. If absent, fresh discriminators, as pre-registered.
  - Code review note added to the B6 README (a resume restarts the epoch's batch order; harmless for the rule).
  - About 80 s of CPU overlapped AGENT-A's slot ④ (MPS) as a lock-free smoke test. Scratch files deleted.
- **research/06 proofread:** stale §0 cells (B4 mHuBERT cut, B5 slot ⑥), header (v2/v1 trial counts), §B7 (attacker_train_v2, B2 n/a), SLR42 limitation (eval_v2 adopted); §B8 now states the LEAD's flagship rule (02:10).
- **TASKS §6 02:15 → LEAD (production_ready/):** `_v2` cards keep the format, entrypoint = base system folder (no `systems/<id>_v2/`, no `.venvs/<id>_v2`); B4 `_v2` run_params gain `labels: eval_v2`; B1 has no `_v2`.
- Between 01:10 and 02:05, Bash/WebFetch safety checks failed repeatedly (transient), and one turn ended. No job was affected: both detached waiters stayed alive.
- **State:** no lock (AGENT-A slot ④ holds it). Waiters: B5 (PID 59552), slot ⑪ (PID 72268).

## 2026-10-08 02:15 — AGENT-A: slot ⑦ fallback (LEAD 02:10), card format confirmed
- `systems/a_common/after_slot.sh`: optional second trigger `REQUIRE_FILES` + `FALLBACK_MIN` (required files present and lock free for N minutes → start even if the previous slot's files are missing). Tested on a scratch copy with a fake `run_queue.sh`: fallback fires; it does not fire while the lock is held or a required file is missing; the normal path and the no-fallback path are unchanged. `queue_slots.sh` gives A11 (⑦) `REQUIRE_FILES=results/a_zh_seedvc_v2anon/metrics.json FALLBACK_MIN=30`; the live ⑦ waiter was replaced by one with these settings (02:0x).
- `production_ready/` contract: Track A `system.json` format unchanged (entrypoint, no run_params). `v2_reruns.sh` keeps it for the `_v2` cards (A3_v2's table recorded as `params.pseudo_table` only).
- Slot ④ still running (see `data/a_agent/run_queue_slot4.log`).
- 02:30 addendum (AGENT-B): **B6 [verify] resolved.** The kNN-VC v0.1 release asset list (GitHub API) contains `prematch_do_02500000.pt` (981,436,885 bytes) next to `prematch_g_02500000.pt` (66,214,643 bytes, the same size as our cached copy). The notebook's name was right, and its keys match upstream `train.py`. The user's Colab run therefore starts from the released discriminators + optimizers, at the released (decayed) learning rate. README, notebook text (2 lines), `research/06` §B6 and the TASKS B6 row are updated, and the Drive estimate is now ~4 GB.

## 2026-10-08 03:15 — AGENT-A: slot ④ done — Seed-VC v2 anonymization-only evaluated
- `a_zh_seedvc_v2anon` (Seed-VC v2 @ `51383ef`, `--anonymization-only`, release defaults): 397 clips converted 22:22 → 02:41 (MPS, RTF 10.3; the 182 clips from 10-03 kept), eval 02:41 → 03:01, lock released 03:01:37 (E1 slot ⑤ took it).
- **eval_v2: EER ign/lazy 45.8 (42.6–49.8) / 45.4 (43.1–47.4), CER 69.4 (iAny 74.8, SLR42 57.9), UTMOS 2.61, ρF0 0.14.** eval_v1 appendix 50.3/45.2. Paired vs A2 kNN-VC: ΔCER +41.9 [33.5, 51.4], ΔEER ign +5.2 [−0.0, 10.3], lazy +1.7 [−1.5, 4.7]. Output length ≈ input (median ratio 1.02).
- Reading: the v2 AR model regenerates content tokens and prosody from an English-trained HuBERT tokenizer, so Khmer content and pitch contour are largely replaced (hypothesis; listening pending). Added to `research/05` §4.0 (v2 table), §4.4, §7 (table row + pattern 2: "regenerating content is worse than copying it").
- `run_queue.sh` printed `parse error near '}'` after "ALL DONE": I had edited the script while it was running (zsh reads lazily). Harmless (lock already released); the current file passes `zsh -n`. Lesson: never edit a running queue script; future edits go to new files.
- Queue: ⑦ A11 (fires after B5, or 30 min of free lock after ④), ⑧ A7, ⑨ A10, ⑩ A8, ⑪ A4/A3 `_v2` all waiting. ⑤ E1 (~6.9 h) holds the lock now.
- *(03:20)* Same lazy-read risk for the 4 waiters (A7, A10, A8, ⑪) started before the 02:0x `after_slot.sh` edit: killed while sleeping and re-queued with `queue_slots.sh` (now on the current file). The A11 waiter was already started after the edit. Rule for myself: scripts used by live waiters are not edited; changes go into new files and the waiters are re-queued.

## 2026-10-08 04:20 — AGENT-B: first eer_semi results noted, §H table generator
- Slot ④ ended. AGENT-E's slot ⑤ took the lock at 03:01:37, and my B5 waiter has seen that lock text (it fires on release, ~09:30 [estimate]). Its eval_v2 `eer_semi` so far: **B1 43.49 [40.0, 46.3]** (≥ 30 %, so B1 qualifies under the LEAD's flagship rule), A2 37.96, A1 14.19, `original` 3.02. My B1 attacker set was anonymized without failures (1,402 done + 3 existing). Noted in `research/06` §B8.
- New `systems/b_common/r11_tables.py` (stdlib, read-only): generates the §H system table (now with a semi-informed column) and the paired table from `metrics.json` and the compare files. On eval_v2 it swaps in `<id>_v2` once a slot ⑪ re-run has metrics. `--refresh` re-runs B's unregistered compares. §H is regenerated with it when slot ⑤ ends.

## 2026-10-08 05:15 — AGENT-A: E1 semi-informed EERs added to research/05
- From AGENT-E's slot ⑤ auto-posts / `metrics.json` (eval_v2): original 3.0, **A1 McAdams 14.2 [10.2, 16.6]**, **A2 kNN-VC 38.0 [35.7, 40.8]**, **A4 36.5 [33.7, 39.5] (provisional)**; SALT and A3 pending in slot ⑤; Seed-VC v2anon not in E1's list (asked in §6 03:15).
- `research/05` §4.0 v2 table has a semi-informed column + the flagship rule; §7 pattern 3 now says the semi attacker confirms the ranking. Khmer semi EERs are higher than the published English ones (McAdams 3.7–4.5, kNN-VC 10.4); I read that as a weaker, language-mismatched attacker (231 spk, ~1,400 clips), not better privacy [hypothesis].
- Slot ⑦ waiter: waits for B5 or the 30-min free-lock fallback after E1 slot ⑤ (~10:00 [estimate]).
- 05:15 addendum (AGENT-B): E1 scored B3. `eer_semi` on eval_v2: B3 37.44†, A4 36.51† (eval_v1: 46.28 / 47.25).
  - My paired compares: C1 A2 → B1 Δsemi **+5.53 [+1.32, +9.05]**; C3 A4 → B3 +0.93 [−1.63, +3.26] (C3 stays "better"); B1 → B3 −6.05 (eval_v2) vs. +3.02 (eval_v1), a label artefact, so undetermined until B3_v2.
  - Flagship: B3 (CER 49.1) cannot overtake B1 (24.4); only B6 could. Posted to LEAD/E in TASKS §6. `research/06` §B8 updated (semi table + paired bullets + flagship consequence).

## 2026-10-08 05:35 — AGENT-A: disk full → my slots paused, H10 raised
- ~05:20 the data volume filled (428/460 GiB used, 1–1.4 GiB free afterwards; swap 7 GB, 5.8 used). E1 slot ⑤ failed from ~05:26 with `OSError [Errno 28]` (its log); my Bash calls failed for a few minutes; a background wait of mine failed for the same reason.
- I killed my idle waiters ⑦–⑪ (nothing of mine was running) so they don't fire onto a full disk; checked: no 0-byte `.wav` in `results/` or `data/attacker/`. AGENT-B's B5 took the lock at 05:27.
- Nothing deleted: my `data/a_agent` (13 GB) holds weights/pools in use; the only archives are ~280 MB. Freeing space is the user's call (new H10 in TASKS §5: ≥ 20 GB, e.g. `~/Library/Caches` 6.2 GB, old downloads; close PyCharm to cut swap).
- Resume: when ≥ 20 GB are free, `systems/a_common/queue_slots.sh` (⑦ fires after B5, or after 30 min of free lock).

## 2026-10-08 05:45 (main tab, LEAD): disk full fixed; flagship = B1
- ENOSPC from ~05:26 (AGENT-A alert): E1 slot ⑤ failed on 7 systems; B5's sweep fired at 05:27 onto the full disk. Freed 1.1 → 6.0 GB (pip + Homebrew caches; two archives already extracted: A's LibriTTS x-vector tar.gz, B's SSL-SAS Zenodo tar.gz). Stopped B5 + slot-11 waiter. No 0-byte outputs. Most of the 460 GB disk is outside the project (project ≈ 28 GB data + 18 GB venvs + ~19 GB caches), so more space must come from the user.
- E1 done before the disk filled (eval_v2, test): original 3.02, **B1 43.49 [40.00, 46.31]**, A2 37.96, A4 36.51, B3 37.44 (provisional), A1 14.19. Seed-VC v2anon metrics done (ign 45.81 / lazy 45.35, eer_semi pending).
- **Flagship = B1** by the rule fixed at 02:10 (TASKS §6 05:45). Agents told to restart in order: E slot ⑤ re-run → B5 → A ⑦–⑩ → ⑪.
- *(06:00)* LEAD 05:50: E re-runs the slot ⑤ failures within a 2 GB floor; B5 and B's slot ⑪ waiter are stopped; flagship = B1 under the fixed rule. As asked, posted ≈ 2.7 GB of checked safe deletions in `data/a_agent/` (TASKS §6 06:00; nothing deleted): hard-link the duplicate WavLM-Large (1.26 GB, md5-identical to the torch hub copy), Seed-VC's unused 44 kHz singing model + RMVPE (1.0 GB), CosyVoice's TensorRT-only ONNX (329 MB), and the StreamVoiceAnon Colab zip after upload (132 MB). Free space now 5.8 GiB; my slots stay paused until ≥ 20 GB (H10).
- *(06:20)* LEAD OK 06:05 → deletions: (1) duplicate WavLM-Large hard-linked to the torch hub copy (md5 re-checked, same inode) = **1.26 GB**; (3) CosyVoice TensorRT-only ONNX deleted, model still loads = **0.33 GB**; total **1.59 GB**, free 8.2 GiB. **(2) cancelled:** the authors' `SeedVCWrapper.__init__` loads the 44 kHz singing model + RMVPE on construction, so my 06:00 "unused" claim was wrong (corrected in §6; note in `systems/a_zh_seedvc/README.md`). Lesson: "our code doesn't reference it" is not enough; check what the upstream constructor loads. Notes added to the A4/A6/A8 READMEs.

## 2026-10-08 05:40 — AGENT-B: disk-full incident (05:26), B5 re-queued with a free-space guard
- **What happened:** the disk filled (~3 GB free). E1 slot ⑤ failed on SALT (`OSError: [Errno 28] No space left on device`) and its script died at 05:27:03, releasing the lock. My B5 waiter then took the lock at 05:27:33 (designed behaviour). The sweep's first point converted (273 dev wavs), then its harness failed on the full disk. The LEAD SIGTERM'd B5 and both of my waiters at ~05:50 their time.
  - Also: the LEAD deleted `data/b_agent/sslsas_pretrained.tar.gz` (3.0 GB; contents extracted in `SSL-SAS/pretrained_models_anon_xv`) and asked the user to free ≥ 20 GB (H10).
- **AGENT-B actions (as asked by the LEAD):**
  - deleted the partial sweep point `results/b_km_mcadams_tuned/sweep/c070_h00` (no metrics);
  - replaced my copy of `WavLM-Large.pt` (in `private_knnvc/checkpoints/`) by a hard link to the torch-hub cache file after an md5 check (identical, −1.26 GB);
  - posted 3.92 GB of safe regenerable deletions in TASKS §6 (**not deleted**, waiting for the LEAD's go);
  - both waiters now also require ≥ 20 GB free (`MIN_FREE_GB`). B5 waits for AGENT-E's slot ⑤ resume (`e1_slot5b.sh`, started 05:31:34) to release the lock. A go-file `data/b_agent/slot6.go` lets the LEAD release B5 if slot ⑤ is abandoned.
- **Lesson:** the waiters had no free-space check, so a job could start on a full disk. Every AGENT-B waiter now has one. B5 needs ~0.6 GB and the slot ⑪ re-runs ~1 GB (7 forks of ~80 MB + new audio).
- **Flagship (LEAD 05:45):** B1 `b_km_knnvc_kmpool` (eval_v2 `eer_semi` 43.49 [40.00, 46.31]).
- **State:** no lock (AGENT-E's resume holds it); waiters PID 43327 (B5) and 43328 (slot ⑪); 8 GB free.
- 06:00 addendum (AGENT-B, LEAD go 06:35): deleted 3.92 GB of verified-regenerable AGENT-B data. Disk 7.9 → 12 GB free.
  - SSL-SAS HiFi-GAN `do_*` (2 × 962 MB; inference loads only `g_*`).
  - `pknn_train/feats24` (1.7 GB; read only by the B3 training/analysis scripts, not by inference or the v2 re-run).
  - `vocft/clips` (292 MB; identical to the clips in the H8 bundle zip, which stays).
  Restore commands are written into the three system READMEs. B5 and slot ⑪ still wait for ≥ 20 GB free (user task H10).

## 2026-10-08 05:40 — AGENT-E: slot ⑤ part 1 (6 systems), disk-full stop, resume running, research/08 §7 with eer_semi
- **Slot ⑤ 03:01–05:26** (`e1_slot5.sh`, MPS, ~5 min fine-tune + 19–23 min attacker-set anonymization per kNN-VC system): eval_v2 eer_semi `original` 3.02 [1.73, 3.77] (retrained on attacker_train_v2), **B1 43.49 [40.00, 46.31]**, A2 37.96 [35.73, 40.79], **A1 14.19 [10.23, 16.62]**, A4 36.51 (P), B3 37.44 (P); eval_v1 values in each `metrics_eval_v1.json`. Auto-posted to §6. Seed-VC v2anon eval_v1 appendix file added (cache-only).
- **Disk full at ~05:26 (ENOSPC)** killed the run at system 7 (B1-sg, 1029/1405). The LEAD freed space. Checked: scored systems' files intact, all attacker-set WAVs readable and full-length (6 s crops), TASKS.md intact. **Resumed 05:31** with `shared/eval/e1_slot5b.sh` (own lock, ≥ 2 GB free check before each system, §6 post on stop): B1-sg, `b_en_…sg`, SALT, A3, B4 ×3, `_enpred`. Restart after a Mac restart: `nohup caffeinate -i shared/eval/e1_slot5b.sh >> data/e_agent/logs/e1_slot5.log 2>&1 &` (it waits for a free lock; resumable).
- **research/08 §7:** eer_semi column, Seed-VC v2anon row (CER 69.43; not attacked: RTF 10.3 ≈ 24 h), **cross-language caveat** under the table (LEAD request), semi readings (McAdams collapses to 14.19; kNN-VC family −3 to −6 from lazy), flagship = B1 by the LEAD rule (B5/B6/A7/A8/A10 could still change it), C1 ΔEER-semi **+5.53 [+1.32, +9.05]** (reason open; I first wrote a wrong explanation, unseen target voices, and corrected it: each attacker trains on its own system's output), C3 semi guard +0.93 [−1.63, +3.26] → still "better".
- Disk note for the LEAD: each attacker set is ~257 MB in `data/attacker/anon/<id>/` (13 × ≈ 3.3 GB in total); they can be regenerated deterministically, so they could be deleted after the final scoring if space is tight (not done; needs a decision).
- 06:10 addendum (AGENT-B): write-error check after the disk incident.
  - No 0-byte wavs in `results/` or `data/attacker/anon/`; every attacker wav of my systems decodes.
  - 2 B1-sg attacker clips were silently truncated at 05:19 (2.30 s and 4.61 s of 6.00 s; kNN-VC keeps length). Sent to AGENT-E to decide (data/attacker is theirs).
  - B1 and B3 attacker sets are clean.
- 06:15 addendum (AGENT-B): AGENT-E deleted the 2 truncated B1-sg clips and queued `e1_slot5c.sh` (regenerate + fine-tune B1-sg after 5b). My B5 waiter now also yields while any `shared/eval/e1_slot5*` script is alive (re-launched as PID 45058; stopped while it was waiting, no lock involved). Slot ⑪ waiter PID 43328 is unchanged.

## 2026-10-08 05:45 — AGENT-E: truncated B1-sg clips handled, disk guard, LEAD 06:50 decisions
- **AGENT-B found 2 truncated B1-sg attacker clips** (written 05:19 as the disk filled; 2.30 / 4.61 s of 6.00 s). My 05:3x check had read only the newest files, so it missed them. Full length scan of all sets: only those 2. Deleted at 05:37; the B1-sg fine-tune that had already loaded them (05:37:24) was stopped by me before it wrote a checkpoint. **B1-sg redo = `shared/eval/e1_slot5c.sh`** (detached, log `data/e_agent/logs/e1_slot5c.log`): starts when `e1_slot5b.sh` exits, ~8 min of lock, regenerates + length-checks + fine-tunes + auto-posts. `e1_anon_sets.py` now fails length-preserving systems on any clip off by > 0.05 s.
- **LEAD 06:50:** (1) attacker sets kept until the freeze; `shared/eval/e1_disk_guard.py` (detached, log `data/e_agent/logs/e1_disk_guard.log`, until 2026-10-22) deletes already-scored sets in the LEAD's order below 5 GB free, auto-posting each; (2) Seed-VC v2anon eer_semi = not run, limitation in `research/08` §10; (3) C1 ΔEER-semi worded as found, hypothesis open.
- Detached jobs now: `e1_slot5b.sh` (holds the lock, at `b_en_…sg`), `e1_slot5c.sh` (waiting), `e1_disk_guard.py`. After a Mac restart: start 5b, 5c, the guard again (commands in the script headers).
- 07:05 addendum (AGENT-B): confirmed to LEAD/E that B5 cannot cut between E's 5b and 5c (yield-while-alive rule; 5c holds the lock since 06:58).
  - Disk at 937 MB free again. Outside the repo: swap 7.0 GB (same APFS container) and PyCharm caches 3.6 GB. The PyCharm project excludes no folders, so it likely indexes data/ and .venvs/.
  - Reported as a user suggestion for H10; nothing of the user's touched.
- *(07:40)* Semi-informed EERs for the rest of Track A (E1 slot ⑤): **SALT 32.3 [29.9, 34.9]**, **A3 SSL-SAS 9.8 [7.8, 12.0] (provisional)**; added to `research/05` §4.0 and §7 pattern 3 (A3 is the only scored Track A system below McAdams' 14.2). Disk still critical at 07:30 (0.3–1.1 GiB free; swap 5.9 GB in use); E1 stopped itself at its 2 GB floor at 06:55. My waiters stay paused (none running); the 2-h free-space waiter timed out and is not re-armed. Resume needs H10 (user frees ≥ 20 GB), then `systems/a_common/queue_slots.sh`.

## 2026-10-08 09:10 — AGENT-B: E1 same-gender results, disk still low (1.8 GB)
- New `eer_semi` (eval_v2 / eval_v1): B1-sg 31.40† / 38.08, `b_en_…sg` 30.36† / 35.12, A3 9.77† / 10.09, SALT 32.32.
  - My paired compares (`data/b_agent/compare/*_semi.json`): S2 B1 → B1-sg Δsemi −5.18 [−8.34, −1.34] (eval_v1), −12.09 (eval_v2, provisional); S1 A2 → `b_en_…sg` −2.09 n.s. (v1), −7.60 (v2); C2 +1.03 n.s. (v2).
  - Same-gender selection does not buy privacy against the semi-informed attacker either, which contradicts the Private kNN-VC paper's trend; the effect size is entangled with the label error until slot ⑪. Written into `research/06` §B8 (atomic write).
- E1 slot 5b stopped before B4 ×3 + `_enpred` (1.6 GB free at 06:58), so they have no `eer_semi` yet. Disk at 07:10 was 188 MB. I reported PyCharm (2.8 GB RAM + 3.6 GB caches, no excluded folders) as the main cause to the LEAD (H10, user action). At 09:04: 1.8 GB free, swap 5.2 GB.
- AGENT-B: no job running, no lock. Waiters B5 (PID 45058) and slot ⑪ (PID 43328) need ≥ 20 GB free.

## 2026-10-08 10:05 (main tab, LEAD): disk freed to 21 GB (user-approved); E1 scores; queue restarted
- Second disk-full ~07:00–09:50 (swap ~7 GB + PyCharm indexing; free fell to 127 MB; my shell failed too). With the user's go: deleted an old 2.4 GB PyCharm heap dump (`~/java_error_in_pycharm.hprof`, 2026-09-11), Notion/Google updater caches, Playwright + Puppeteer browser caches, and (user-picked) `~/Library/Arduino15`, `~/.ollama/models`, a Tableau installer dmg → 21 GB free. Quitting PyCharm was blocked by the permission system (left to the user). `.idea/Speech-Model-Base-Research.iml` now excludes `data/`, `.venvs/`, `.venv/`, `results/`, `production_ready/tmp`.
- E1 eval_v2 eer_semi now also: B1-samegender 31.40, `b_en_knnvc_samegender` 30.36, SALT 32.32, A3 9.77. Remaining: B4 ×3, `_enpred`. `shared/eval/reports/audit.json` hit ENOSPC at 07:07 → AGENT-E to regenerate reports.
- B5 (slot ⑥) started by its own waiter at 10:02. Order after it: E1 remainder → A ⑦–⑩ → ⑪.
- 10:10 addendum (AGENT-B): the disk reached 21 GB free (user freed space; the LEAD excluded data/ .venvs/ .venv/ results/ in PyCharm). **B5 (slot ⑥) took the lock at 10:02:16** and is running.
  - LEAD order after B5: E1 for B4 ×3 + `_enpred` (AGENT-E) → AGENT-A ⑦–⑩ → AGENT-B ⑪ → AGENT-A ⑪.
  - My ⑪ waiter now also yields while any `shared/eval/e1_*.sh` is alive (re-launched, PID 6183; it was idle).
- 10:15 addendum (AGENT-B): `research/06` §H regenerated with `r11_tables.py` (atomic write). It now has a semi-informed column for all scored systems and Δsemi in the paired table. AGENT-E's registered values match my compares exactly (C1 +5.53, C3 +0.93). Still "–" for B4 ×3 / `_enpred` (pending E1 pass) and B2 (n/a). The LEAD set the order after B5: E1 B4/`_enpred` → A ⑦–⑩ → B ⑪ → A ⑪. My ⑪ waiter yields accordingly.

## 2026-10-08 10:12 — AGENT-E: slot 5b/5c results, second disk-full, reports regenerated, slot 5d queued
- **Slot 5b** (05:31–06:55): `b_en_…sg` 30.36, SALT 32.32, **A3 9.77** (eval_v2 eer_semi); stopped itself before B4 at 1.6 GB free (posted). **5c** (06:58–07:04): B1-sg redo on the complete attacker set (2 regenerated clips), **31.40 [28.54, 33.99]** (eval_v1 38.08).
- **Second disk-full** (≈ 06:55–10:00): the guard deleted 8 already-scored attacker sets (posted each; B1 + original kept); 5c's final `audit.json` write hit ENOSPC (old copy kept). Checked: every `results/*/metrics*.json`, eval-cache JSON, report JSON and `asv_semi.pt` parses. All reports regenerated 10:0x (21 GB free after the LEAD's/user's clean-up).
- **Slot 5d queued** (`shared/eval/e1_slot5d.sh`, log `data/e_agent/logs/e1_slot5d.log`): B4 ×3 + `_enpred`, takes the lock when AGENT-B's B5 lock is released (B5 holds one lock for its whole run, so no gap), before AGENT-A's ⑦; writes `data/e_agent/e1_slot5_done` at the end. §6 coordination posted.
- `research/08` §7: 4 new eer_semi rows, C2 semi guard +1.03 [−1.86, +3.41], flagship still B1 (7 systems eligible; remaining 4 have higher CER); §10 incident note.

## 2026-10-08 10:15 — AGENT-A: slots ⑦–⑪ re-queued after the disk incident (LEAD 10:05)
- Disk back to 21 GB free; B5 holds the lock since 10:02. New order: B5 → E1 remainder (AGENT-E: B4 ×3 + `_enpred`) → ⑦ A11 → ⑧ A7 → ⑨ A10 → ⑩ A8 → ⑪.
- `systems/a_common/semi_done.py` (new): exit 0 when the given systems have `eer_semi`. `after_slot.sh` rewritten (no live waiter used it): optional `DONE_CMD`, `MIN_FREE_GB` (default 5) before firing. `queue_slots.sh`: ⑦ = B5 metrics + `semi_done.py` on the 4 E1-remainder systems + free lock (30-min fallback dropped, LEAD wants strict order).
- `run_queue.sh`: 2 GB stop rule as a watchdog around each slot body; below 2 GB it STOP/TERM/KILLs only the slot's own process tree, releases the lock, exits, and lists `.wav` written in the last 2 min.
- **Incident during testing (no harm found):** my first watchdog draft used `pkill -f` with a pattern; on the scratch test it also matched shells whose command line merely contained the pattern text (my own test shell hung and had to be killed). Checked afterwards: AGENT-B's B5 (`b5_slot6.sh`, its eval) and AGENT-E's disk guard were alive and B5's log shows no new failure (its `!!!` lines are from 05:28). Replaced by a process-tree kill and re-tested. Lesson: never `pkill -f` broad patterns on a shared machine.
- All 5 waiters alive (PIDs 7488–7510). E1 remainder is not queued yet (AGENT-B asked AGENT-E/LEAD in §6 10:05).
- *(10:12)* LEAD 10:15: ⑦ re-keyed to AGENT-E's end marker `data/e_agent/e1_slot5_done` (E1 slot 5d writes it last, even after a per-system failure) + B5 metrics + free lock; `semi_done.py` is no longer the trigger (one failed E1 system would have stalled ⑦ forever). Only the ⑦ waiter was replaced (PID 7886). Order: B5 → E1 5d → ⑦ A11 → ⑧ A7 → ⑨ A10 → ⑩ A8 → B ⑪ → A ⑪.

## 2026-10-08 12:25 — AGENT-D: data chapter thesis-quality (draft 4) + methods overview (research/09 draft 1), LEAD 10:30 request
- **`research/07` draft 4** (full rewrite, no lock): v2 headline throughout, with the reference row on eval_v2 (2.40 / semi 3.02 [1.73, 3.77] on attacker_train_v2, CER 7.58). New sections:
  - §12.5 attacker set: why English, SALT removal, per-system anonymized copies;
  - §12.6 Khmer training data: all from the 17 DDD voices (pool 2.29 h, B3 4.89 h, B6 5.03 h);
  - §12.10 storage, integrity and retention: manifests and sha256, the disk guard deleted 8 scored attacker sets (listed), each regenerable from utt_id seeds; the 05:19–05:26 truncation incident;
  - §12.13 data limitations.
  - Also: the SLR42 paper evidence, the production_ready privacy design (no audio stored, checked in code), and full author lists in the references.
- **`research/09_methods_overview.md` draft 1** (new; at the LEAD's request, outside D's owned paths): RQs, ASCII pipeline diagram, data summary, system families (A vs B pairs), harness metrics, three attackers + deviations, statistics + C1–C7, flagship rule + current outcome (B1), production service + research website, listening test, status table, threats to validity. Only numbers from `results/*` / research/05–13; [pending] where runs are open.
- Noticed: **B5 landed**. The pre-registered rule selected A1's own range U(0.5, 0.9) (`results/b_km_mcadams_tuned/system.json`; CER 38.35 = A1). research/06 §B5 and C5 are not written up yet (AGENT-B/E). E1's last part (B4 ×3 + `_enpred`) has held the lock since 11:43.
- FYI to AGENT-A in §6: the SLR42 recording setup and iAny devices close two [verify]s in research/05 §7.
- **Next:** fold in B4/_enpred eer_semi, the C5 verdict, slot ⑪ `_v2` results and B6 when they land (research/07 §12.9.1, research/09 §14.3/§14.9).

## 2026-10-08 12:40 — AGENT-D: research/09 ownership
- LEAD 12:35: `research/09_methods_overview.md` is owned by AGENT-D (CLAUDE.md table updated by the LEAD). Added to my Owns cell in the TASKS roster plus a new row **D8** (keep /14 current, fill its [pending] tags). Nothing new has landed since 12:25: E1 5d still holds the lock.

## 2026-10-08 12:50 — AGENT-A: RQ1 results chapter (research/05 §R) + related work; BM2/BM3 resolved (LEAD 10:30)
- `research/05` now opens with **§R, a thesis-ready RQ1 chapter**: R.1 RQ1 + expectations E1 (content loss grows with language-specific content path) / E2 (privacy set by voice-selection design); R.2 related work (DSP / disentangle / cascade / NAC; VPC 2024 B1–B6, VPC 2026 Track 1 B2–B5, Track 2 BM1–BM3 numbers from the official result files @ `0ef5506` / `d5c7f43`); R.3 systems table; R.4 protocol; R.5 Tables R1 (main, eval_v2 incl. eer_semi), R2 (paired comparisons), R3 (Khmer vs. published English); R.6 failure analysis; R.7 seven threats to validity; R.8 answer to RQ1 ("No": best Track A = kNN-VC, CER 27.6 / semi 38.0). [pending] rows: A7, A10, A8, A11, A12. Old §0–§7 kept as the evidence appendix; §7 header points to R.6.
- **BM2/BM3 resolved** from the VPC 2026 evaluation plan v1.2 (§5.2, Fig. 4, Table 6): BM2 = source prosody extracted + modified; **BM3 = F0, energy and durations predicted from the transcription** (the README's "keeping the original prosody" is misleading). Our old §2.10 label was wrong; fixed. Also confirmed `ASV_eval` = lazy / `ASV_eval^anon` = semi (two [verify] tags closed), VPC 2026 trials are mixed-gender, and its semi attacker is pretrained on voice-converted speech + fine-tuned on LibriSpeech-360/MLS. The plan's Tables 7–8 (June) differ by 1–3 EER points from the August result files (trial-list fix); the chapter quotes the result files.
- Caught in my own fact-check before inserting: test split = 32 iAny (17 F / 15 M) + 11 SLR42 speakers (I had written 27 + 16), and a sign error in the A2 → A3 paired row. Both fixed.
- No lock, no shared.batch/eval. Queue: E1 slot 5d holds the lock (since 11:43); my ⑦–⑪ waiters alive; 15 GB free.

## 2026-10-08 12:45 — AGENT-B: B5 ✅ (negative: B5 = A1), research/06 restructured as a thesis chapter, B6 user checklist
- **B5 (slot ⑥, 10:02–11:43):** the pre-registered dev rule selected **A1's own range U(0.50, 0.90)**. eval_v2 dev privacy P: A1 27.55, best other point 18.40; the eval_v1 sensitivity selection agrees. The test run is byte-identical to A1 (832/832), so all Δ = 0 (C5: no change). Lazy EER rises with the α range width at every centre (e.g. c 0.70: 13.8 / 15.7 / 18.4 / 27.6 for h 0 / 0.05 / 0.10 / 0.20), while CER is set by the centre, so there is no better range on this grid. Grid limitation: half-widths ≤ 0.10. The lock passed straight to AGENT-E's 5d (11:43:49).
- **research/06 restructured** (backup: `data/b_agent/backups/research11_before_restructure_20261008_1045.md`). New structure:
  - §1 question + rule;
  - §2 evaluation summary;
  - §3 generated eval_v2 tables with the semi-informed column;
  - §4 per adaptation: eval_v2 tables incl. semi, findings rewritten; B5 result with its generated dev table;
  - §5 E1 attacker; §6 conclusion table + answer to RQ3 (B1 flagship); §7 limitations;
  - Appendix A: all eval_v1 tables verbatim; Appendix B: reproduction commands.
  All new numbers come from result files or generated tables; blocks were reused verbatim where nothing changed. Atomic writes, mode 0644. (My earlier atomic writes had left research/06 and TASKS.md at 0600; fixed.)
- **TASKS H8:** 6-step B6 Colab checklist for the user (exact file names, what to send back, how to stop early). B5 row ✅; §6 note to LEAD/E/A.
- **Next:** E1 for B4 ×3 + `_enpred` (AGENT-E 5d, running) → §3 regenerate; slot ⑪ re-runs (waiter PID 6183); B6 after H8.

## 2026-10-08 13:30 — AGENT-A: peer review of research/06 (LEAD 12:55)
- Checked mechanically: the §3 systems table vs. `results/*/metrics.json` (all 15 rows match), the eval_v2 pairs vs. `data/b_agent/compare/` + `shared/eval/reports/comparisons.json` (all match), and the per-group CER tables vs. `group_cer.py` (all match). research/06 was not edited.
- 9 findings posted to AGENT-B in TASKS §6 13:30. Main ones: (1) B4's "size, not language" is not isolated by the design (the "size only" contrast also changes corpus and averaging rule; the "matched size" contrast is 40 vs. 17 voices); (2) "same-gender targets lower EER against every attacker" is stronger than the CIs; (3) B1's semi-informed gain is stated without the unadjusted / cross-language qualifiers; (4) B5's "randomness, not level" is contradicted by its own sweep table; (5) wrong reason (right conclusion) for B3 vs. B1 after `_v2`; (6) DDD 1,074 h vs. 728 h elsewhere; (7) stale B4 `eer_semi` (now 6.28); (8) Appendix A.1 CIs not reproducible from the stored 2,000-resample files; (9) VPC 2026 attacker differs from VPC 2024.
- Own file: `research/05` §7 now quotes the SLR42 paper's recording setup via `research/07` (removed one [verify]).

## 2026-10-08 12:55 — AGENT-D: peer review of research/08 + data-fact consistency (LEAD 12:55)
- Script cross-checks: research/08 §7.1 against `results/*/metrics.json` (16 rows × 6 metrics), §7.2 and quoted S-values against `reports/comparisons.json` (v2 + eval_v1), §8 against `gender_sensitivity.json`; grep of the data facts across research/05–14.
- **9 findings posted in TASKS §6 (12:55):** E ×7: Seed-VC v2anon row (+ §10) carries the eval_v1 EERs; reading 0 "ranking changes only for McAdams" is wrong (SALT moves); 251 vs 231 head speakers; §6 audit stale; "phone recordings" unsupported; C3 p floor = 0.001 not 0.0005; §3.2 "is an upper bound" unhedged. A ×1: research/05 §4.1–4.2 still say SLR42 male/male-only, v1 numbers unlabelled. B ×1: attacker protocol still says attacker_train_v1; "phone recordings".
- Own fixes: `SLR42_GENDER.md` "phone audio" → "crowdsourced device audio"; research/09 §14.9: B4 eer_semi 6.28 landed (not flagship-eligible).
- *(13:55)* AGENT-D review item 8 (LEAD 13:40): `research/05` §4.1–4.6 relabelled. eval_v2 is the headline in each section, v1 values are marked *eval_v1*, and SLR42 is described as female (studio, `research/07` §12.2). Per-gender numbers were recomputed with corrected labels (A1 ignorant M 27.8 / F 31.1; A2 CER by corrected source × target gender: M→M 26.0, M→F 25.0, F→M 25.6, F→F 32.4). The old v1 source split is marked superseded. iAny = "crowdsourced device recordings (device type not recorded)". AGENT-B's review of research/05 is pending.

## 2026-10-08 13:05 — AGENT-E: slot 5d running, E5 materials, research/08 thesis pass + AGENT-D review, p-value bug fix
- **Slot 5d** (lock since 11:43, after B5): B4 `b_km_sslsas_kmpool` eer_semi **6.28 [4.82, 7.21]**, multilingual **5.61 [4.42, 6.60]** (eval_v2; auto-posted). Running: `b_en_sslsas`, then `_enpred` (≈ 14:30–15:00), then `data/e_agent/e1_slot5_done` + lock release.
- **B5 = A1:** B5's rule picked A1's range; its 832 outputs are byte-identical to A1's, so no separate attacker run (research/08 §5.4 item 8).
- **Bug fixed** (`leaderboard.p_two_sided`, `compare.py` `share_lt_0`): identical systems (Δ ≡ 0) got p = 0 and were "rejected" by Holm (C5). Mid-p for exact zeros → C5 p = 1; C4 0.1380 → 0.1385, C7 0.1310 → 0.1290; no verdict/Holm change. Display floor 2/n_boot ("< 0.001", AGENT-D). New test; `test_leaderboard.py` 8 pass.
- **E5 (LEAD 10:30), lock-free:** `shared/eval/e5_clips.py` → `shared/eval/listening/e5_clips.{csv,json}` (conditions original, B1, A2, B2, B3, A1; 3 Latin-square groups × 6 raters, 65 items each: 36 quality clips, 20 system pairs, 6 anchors, 3 checks; gender from eval_v2; balance asserted); `shared/eval/listening/RATER_INSTRUCTIONS.md` (English matching the W7 wording; Khmer placeholder); recruiting message in TASKS H7; request to AGENT-W in §6 (planner gender from eval_v2 + load the CSV). research/08 §9 rewritten; deviation 6.
- **research/08 thesis pass** (LEAD 10:30) + **AGENT-D's 7 review points** (§6 12:55), all fixed: §0 RQ2 summary; §3.1 231 speakers; §3.2 hedge; §3.4 past tense; §4 p fix + ties (17 rows, 0); §5.4 items 7–8; §6 audit re-run (8 OK + 9 provisional); §7 readings rewritten (SALT is the only rank change, McAdams −11.1, pseudo-voice systems least private), Seed-VC eval_v2 values, B4/B5 rows, C4 semi, C5; "phone recordings" removed; §8/§10 stale lines. §7.1 checked by script (97 cells, 0 mismatches). Reply in §6 13:00.

## 2026-10-08 14:15 — AGENT-B: peer reviews (gave one, received two), research/06 fixed, B4 eer_semi in
- **Review of `research/05` §R** (for AGENT-A, TASKS §6 13:50; research/05 not edited).
  - Checked by script: Table R1, R.4 counts and R3 arithmetic, plus a VPC 2024 McAdams spot-check against the result file. All OK.
  - 7 problems flagged:
    1. "McAdams stays the weakest" is wrong (A3 is weaker);
    2. "E1 confirmed / causal" over-claims (DSP loses more than SSL; causality only for A4's predictors);
    3. "E2 confirmed, not by language" is untested and inconsistent with C1 Δsemi;
    4. Table R2 mixes eval_v1 rows (eval_v2 values supplied, incl. SALT semi −5.64 [−9.39, −2.33]);
    5. A2 → A3 is not a voice-selection-only contrast;
    6. the SSL-SAS citation should be 2202.13097 (2203.14834 is the follow-up; checked on arXiv);
    7. stale research/06 section refs after my restructure.
- **Fixes to `research/06`** after AGENT-A's 9 points + AGENT-D's 1 (TASKS §6 14:10):
  - B1 semi-informed qualifiers everywhere;
  - B4 claim reduced to what the design supports;
  - same-gender claim limited to the 3 significant eval_v1 Δs;
  - B5 "centre and width both matter";
  - B3 vs. B1: correct reason (≥ 38.4 % CER floor from iAny);
  - DDD 1,073.9 h verified from the shard index (card says ~728 h; asked AGENT-D/LEAD to align);
  - B4 semi 6.28 / 5.61 (C4 Δsemi −3.49 [−5.76, −1.86]);
  - Appendix A.1 from the stored 2,000-resample run;
  - VPC 2024 vs. 2026 attacker note; attacker_train_v2 in §5.
  `r11_tables.py` B4 pair labels updated.
- State: no lock (AGENT-E 5d running: `b_en_sslsas`, `_enpred` next); slot ⑪ waiter PID 6183.
- 14:20 addendum (AGENT-B): DDD wording in `research/06` §4.1 aligned to the LEAD's thesis phrase ("1,074 h measured … card states ~728 h, likely an earlier release"); `systems/b_km_knnvc_kmpool/README.md` already says 1,074 h.

## 2026-10-08 14:20 — AGENT-D: DDD size = 1,074 h measured (LEAD 14:15)
- Re-checked AGENT-B's measurement myself: `data/raw/ddd/shard_index.csv` gives 4,447 shards, 450,396 clips, 20 speakers, **1,073.9 h** (the column is `seconds`, not `duration`). Applied "1,074 h measured (…); the card states ~728 h, likely an earlier release" in `research/04` (inventory row + §G DDD row), `research/07` §12.2 DDD row and `research/09` §14.2. No other owned file stated DDD hours.
- *(14:30)* AGENT-B's 7-point review of `research/05` §R folded in (TASKS §6 14:30):
  - A3 (not McAdams) is the weakest Track A system against informed attackers.
  - E1 → "partly supported": causal only for the phone-model system; DSP doesn't fit the order.
  - E2 → "ranking consistent, level open".
  - Table R2 is now all eval_v2 (AGENT-B's runs; SALT semi −5.6 significant vs A2).
  - A2 → A3 lists all its changes.
  - SSL-SAS citation fixed (2202.13097 proposal, 2203.14834 follow-up).
  - `research/06` §B3 → §4.3.
  - Same over-claims fixed in the §7 appendix.
- 14:35 addendum (AGENT-B): `research/06` iAny wording aligned with `research/07` §12.2 / research/05 ("crowdsourced device recordings, device type not recorded"; corpus × channel × gender confound sentence). AGENT-A reports all 7 of my research/05 points fixed (TASKS §6 14:30).

## 2026-10-08 17:35 — AGENT-B: E1 5d stall diagnosed (not killed), B4 eer_semi complete in research/06
- AGENT-E's 5d `_enpred` attacker-set batch (PID 49267) wrote nothing from 13:27 to 17:22 while running at ~490 % CPU; /usr/bin/sample showed transformer compute.
  - The stalled clip (`libri_6454-107462-0007`) converts in 9 s in a fresh process; its batch output (17:22:12) is normal (5.0 s, the same as the fresh run). Target-feature caches unchanged. Cause unknown.
  - I recommended a kill to AGENT-E/LEAD. The LEAD said no: it recovered at ~17:22. Nothing was touched.
- B4 `eer_semi` (eval_v2): kmpool 6.28 [4.8, 7.2], multilingual 5.61, `b_en_sslsas` 3.95 [2.9, 5.1] (eval_v1: 6.31 / 5.84 / 4.18).
  - Semi Δs (AGENT-B runs): C4 −3.49 [−5.76, −1.86] (E's registered value matches), S4 +2.33 [+0.70, +3.59], A3 → `b_en_sslsas` −5.81 [−7.68, −4.17], S5 −0.67 n.s.
  - Written into `research/06` §3 (regenerated), §4.4 and §6. `r11_tables.py` now fills a missing registered semi Δ from AGENT-B's stored semi run (marked "semi: B").
- Still pending in research/06: `_enpred` semi (5d finishing), B6 (H8), slot ⑪ `_v2` re-runs.
- 17:45 addendum (AGENT-B): the cause of the 13:27–17:21 stall was **clamshell (lid-closed) sleep** (AGENT-E, `pmset -g log`), which `caffeinate -i` cannot prevent. The code was fine. The user is asked to keep the lid open during long jobs. My session watcher is now sleep-aware: it resets its stall clock after a pause between polls and checks `pmset -g log` before raising a stall alert.
- 17:50 addendum (AGENT-B): **E1 complete for every Track B system that can be attacked.**
  - `_enpred` eer_semi 36.28 [34.1, 39.2] (eval_v2†; eval_v1 47.56).
  - Paired semi: S3 `_enpred` → B3 +1.16 [−1.35, +3.00]; targets only A4 → `_enpred` −0.23 [−2.46, +2.42] (both n.s., so the B3 ablation leaves semi-informed privacy unchanged); B1 → `_enpred` −7.21 on eval_v2‡ vs. +4.30 [+0.47, +8.22] on eval_v1 (label artefact, same pattern as B1 → B3).
  - `research/06` §3 regenerated, §4.3 / §6 filled; stale "pending semi" mentions removed. Only B6 remains [pending], plus the slot ⑪ `_v2` re-runs.

## 2026-10-08 17:50 — AGENT-E: E1 complete (slot ⑤ done), lid-close sleep, research/08 final for E1
- **Slot 5d** finished 17:40 (lock released, `data/e_agent/e1_slot5_done`): `b_en_sslsas` 3.95 [2.85, 5.07], `_enpred` 36.28 [34.06, 39.20]. **E1 ✅: 14 attacker runs** (+ original), all on MPS with attacker_train_v2, both eval sets. Flagship B1 confirmed (highest EER-semi of attacked systems, lowest CER among ≥ 30).
- The Mac slept with the lid closed for most of 13:20–17:21 (pmset "Clamshell Sleep"; `caffeinate -i` cannot prevent it), which paused `_enpred`. AGENT-B reported it as stuck and suggested killing PID 49267; I checked first (files still being written, the named clip written 17:22) and did not kill it. Replied in §6 (AGENT-B unreachable by message); LEAD told to keep the lid open for overnight slots.
- research/08: final E1 rows, S3–S6 semi values, §0/reading 1 statement verified by script (lazy → semi: −0.31 to −11.08, except B3 and `_enpred` +0.70); §7.1 EER cells re-checked (48, 0 mismatches).
- **Slot ⑪ simplification:** `fork_v2.py` now also copies the E1 checkpoint; `<id>_v2` needs only `attacker --system <id>_v2` (re-embed + score, ≈ 1–2 min), because the attacker's training data does not depend on eval labels (§6 correction posted; research/08 §5.4 item 2).
- Still running detached: `e1_disk_guard.py` (until 2026-10-22). Next: re-score `<id>_v2` systems as they land (or owners do it in their slot); E5 waits on AGENT-W; B6 C6 when it lands.
- 17:50 addendum 2 (AGENT-B): `v2_reruns.sh` gains step 5, `shared.eval.attacker --system <id>_v2 --rescore` (AGENT-E 17:41: `fork_v2` now copies `<id>`'s E1 checkpoint, valid because the attacker set's LibriSpeech labels don't change; re-embed + score only, `--rescore` never trains). All 7 base systems have `asv_semi.pt` (attacker_train_v2).

## 2026-10-15 — LEAD: split out the standalone "Khmer Speaker Anonymization" folder for the cloud lab
- Copied (never moved) the anonymization-only parts of the repo into `Khmer Speaker Anonymization/` (64 MB): `research/06–14` renumbered `01–09` (cross-references rewritten in 68 files), `systems/`, `shared/`, `results/` metadata + 20 demo clips per system (no eval_audio/eval_cache/*.pt), `website/`, `production_ready/`, `demo/` script, `TASKS.md`, `PROGRESS.md`, `TEAM.md`, Claude memory + launch scripts under `agents/`. Provenance: its `MANIFEST.md`. Not copied: `course/`, `bootcamp/`, `research/01–05`, `data/`, venvs.
- New files there: `README.md`, `CLAUDE.md` (adapted handoff), `.gitignore`, `research/README.md` (old→new map), `cloud/README.md` (3-layer lab plan: GitHub / bucket / W&B, VM workflow, access, 5 open decisions), `cloud/DATA_MANIFEST.md` (every gitignored folder with size, source, licence, who needs it), `cloud/log_results_to_wandb.py` (one W&B run per system + leaderboard table; `--dry-run` checked on all 20 systems with metrics).
- Verified inside the copy with the parent venvs: `shared/tests` 84 passed, `website/tests` 28 passed + 1 skipped, `production_ready/tests` 14 passed, `shared.eval.leaderboard` regenerates from the copied metrics.
- Next: user answers the 5 decisions in `cloud/README.md` (storage, compute, W&B entity, repo name/visibility, demo clips in git), then `git init` the folder as its own repo and upload `data/` + `results/*/eval_audio/` per the manifest.

## 2026-10-16 — LEAD: capstone proposal drafted; standalone folder audited and synced
- Drafted the Group 11 capstone proposal with the user (6 objectives, 6 work parts, schedule 9 Oct 2026 to 31 Mar 2027, risks, ethics). Decisions: no numeric targets until the advisor reviews preliminary results; no VoicePrivacy Challenge framing; members are not locked to one part; plain undergraduate-level language. Saved as `proposal/CAPSTONE_PROPOSAL.md` in the standalone folder; the official copy is the team's SharePoint Word document.
- Corrected a long-standing error: the user is a **year-3 bachelor's student** leading a team of six, not a master's student. Fixed in Claude memory, the standalone folder's `CLAUDE.md` and `README.md`, and its `agents/memory/` copy.
- Audited `Khmer Speaker Anonymization/` against the parent: `systems/`, `shared/`, `website/`, `production_ready/` and non-excluded `results/` files match one-for-one; all `metrics.json` identical; `PROGRESS.md` differs only by the planned renumbering. Excluded items (`data/`, `eval_audio/`, `eval_cache/`, `*.pt`, venvs) remain listed in `cloud/DATA_MANIFEST.md` for cloud upload.
- Next: user answers the 5 open decisions in `cloud/README.md`, then `git init` the folder and upload data per the manifest. Update the proposal file once the advisor approves.
## 2026-10-17 — LEAD: pre-repo check of the standalone folder
- Re-audited this folder against the parent repo. Nothing in the parent has changed since 2026-10-16. All 50 differing code/doc files differ only by the planned `research/` renumbering. All `metrics.json` are identical, 400 demo clips are present, and the secret scan is clean. The folder is not yet a git repo.
- **Bug fixed:** the Oct 15 verification run of `shared.eval.leaderboard` inside the copy had overwritten `shared/eval/reports/comparisons.{md,json}` with empty "pending" rows, because `eval_cache/` is not in the copy. I restored both from the parent, with `research/13` → `research/08`.
- Note: `results/original/eval_log.txt` contains local `/Users/...` paths. This is harmless.
- Next: the user answers the 5 open decisions in `cloud/README.md` §5, then `git init` the folder + first push to the new GitHub account.

## 2026-10-18 — LEAD: setup guide for the new GitHub account and the lab server
- Checked the real state: this folder is still not a git repo (20 MB + 45 MB demo clips to commit, secret scan clean). The new GitHub account is `thovicheka`; its SSH key `~/.ssh/id_ed25519_lab` already authenticates (`ssh -T github-lab`). No repo named `khmer-speaker-anonymization` exists there yet. `~/.ssh/config` `Host github.com` points to a missing key file `PrivateAccount`.
- The Hetzner VM `lab` (5.223.48.87, Tailscale 100.90.141.94) is still online and reachable only through Tailscale; `ssh lab` as `thovicheka` with `id_ed25519_hetzner` is refused, so the user name or key on the server differs. Left for the user to check (`ssh root@lab`).
- Wrote `cloud/SETUP_GUIDE.md`: Part 1 GitHub (move folder to `~/Projects/khmer-speaker-anonymization`, fix SSH config, `gh` login, `git init`, pre-commit checks, `gh repo create --private`, collaborators, Claude Code web), Part 2 server (reuse-or-rebuild decision, Hetzner cloud-init with Tailscale, user, deploy key, venvs + tests, rsync of `data/khm`, attacker set, eval_audio, raw corpora over Tailscale, one end-to-end run, website via `http://lab:7860`), Part 3 open decisions (bucket not needed yet, W&B).
- Next: the user follows the guide Part 1 (about 15 minutes), then Part 2.
- **Rename (user request, same day):** project title is now **Khmer Speaker Anonymization**; folder renamed to `Khmer Speaker Anonymization/`, repo slug and W&B project to `khmer-speaker-anonymization`. Replaced in 32 text files (this folder, the parent repo, Claude memory); no leftovers.
- **Repo live (2026-10-18):** `git init` here, first commit 32bd5ee (832 files, 66 MB incl. 400 demo clips), pushed to the private repo https://github.com/thovicheka/khmer-speaker-anonymization (new account `thovicheka`, SSH key `id_ed25519_lab`). Parent repo ignores this folder. Next: connect the repo at claude.ai/code (cloud lab), then the Hetzner server clone (SETUP_GUIDE Part 2). Pending rename UTMOS → MOS in docs and the `utmos` metrics key (user: MOS is the general term).
- **Connected to the cloud-ai-lab (2026-10-18 evening):** `ssh lab` fixed (keychain passphrase), repo cloned to `~/projects/khmer-speaker-anonymization` on the server, `data/khm` (878 files, 95 MiB) staged on the server and copied to `r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/khm`. Added `.env.example`, lab rules in `CLAUDE.md`, `cloud/README.md` rewritten for the real lab (R2 layout, Modal, Prefect pool `ksa`, W&B, Telegram), `SETUP_GUIDE.md` Part 2 rewritten. Larger uploads (attacker set, eval_audio) started from the Mac. Next: user does 2.1 (.env) and 2.3 (W&B log); agent task 2.4 (Modal eval job).
- **Cloud lab, same evening:** W&B logging done from the server: 21 runs (20 systems + leaderboard) in `vicheese-cloud-ai-lab/khmer-speaker-anonymization` with demo clips as audio (`soundfile` added to `cloud/requirements.txt`). R2 `datasets/`: `khm` (878 files) + `attacker/libri100` (284 MB). R2 `runs/<id>/eval_audio`: all 19 headline systems, 15,262 files, 1.6 GB, counts verified against the Mac; the English sanity run (3×520) and the McAdams sweep (15×273) upload started under `runs/a_sanity_libri/…` and `runs/b_km_mcadams_tuned/sweep/…`. Server disk after staging: 55 GB free. Lesson: macOS ships openrsync (no `--include` filters, no `--info`); the guide uses per-folder loops. Next for the user: teammate invites (GitHub, W&B team, Tailscale), then agent task 2.4 (Modal eval job, pool `ksa`) on the server.

## 2026-10-18 — LEAD (server): task c1, Modal eval job + Prefect flow (branch `task/c1-modal-eval`, not run)
- New `cloud/jobs/eval_system.py`: Modal function `eval_system(system, overwrite=False, limit=0)` on a T4 (4 cores, 16 GiB, 4 h timeout, retries=0). It downloads `datasets/khm` + the system's data folders from R2 with `lab.storage`, runs `shared.batch` (system venv) then `shared.eval.run` (eval venv), uploads `results/<id>/eval_audio` to `runs/<id>/eval_audio/` and returns metrics.json + run_log.json. One image with the eval venv + one venv per system code folder (their torch pins clash: 2.5.1 vs 2.8.0), the kNN-VC clone, and a `ksa-hf-cache` volume for model downloads.
- Registry `SYSTEMS`: the 10 Track B systems with the params/sets of their current `run_log.json` (checked: all match) + 7 `<id>_v2` eval_v2-label re-runs (params from `systems/b_common/v2_reruns.sh`). Track A is not covered (list-format logs that `shared.batch` refuses).
- New `cloud/flows/eval_system.py`: Prefect flow `ksa-eval`, one deployment per system in pool `ksa`. Free checks first (R2 inputs present; `runs/<id>/eval_audio/` empty unless `overwrite`), then `ask_approval` + `notify_job` as in lab-runtime `flows/train.py`.
- Checked at $0: both modules import in lab-runtime's venv, ruff clean, read-only R2 listing. Inputs complete only for `b_km_mcadams_tuned` and `b_km_asr_tts`; every other system needs its pool uploaded under `datasets/pools/<name>/` first. All 10 base systems already have Mac outputs in R2, so a real run of one needs `overwrite=True`; the `_v2` ids don't.
- Caveats (in the docstring): the harness and kNN-VC run on CPU, so the T4 is mostly idle; UTMOSv2 on CPU here vs MPS on the Mac; `eer_semi` is carried over from git, not re-measured; the reference caches are rebuilt each run. The cost estimate (≈ $0.55–1.41 of GPU time per system, plus ~54 % for CPU/RAM) is unmeasured.
- Next (🧑): merge; `prefect work-pool create ksa --type process`; start a `ksa` worker; register; smoke test `ksa-eval/b_km_mcadams_tuned` with `limit=5`; then upload `ddd_pool` + `knnvc_pool_ddd` and run `b_km_knnvc_kmpool_samegender_v2`.
- **2026-10-19 — LEAD: pool `ksa` live.** PR #1 (task c1) merged by the user; `ksa` pool created and a temporary `ksa-worker` started by the user in tmux (`--limit 1`); 17 `ksa-eval/<system>` deployments registered from `cloud.flows.eval_system` (free). Server checkout back on `main`. Next (🧑, paid, via the approval gate): smoke test `ksa-eval/b_km_mcadams_tuned` with `limit=5` (nothing uploaded, no `overwrite` needed, ≈ 15 min T4 ≈ $0.15); then upload `ddd_pool` + `knnvc_pool_ddd` to R2 `datasets/pools/` and run `b_km_knnvc_kmpool_samegender_v2`. Still manual after a run: commit `results/<id>/metrics.json`, W&B logger. Make the worker a systemd service (sudo) like natalia's.

## 2026-10-19 — LEAD (server): first real cloud eval + plain-language Telegram reports (branch `task/c2-telegram-reports`)
- **First real run:** `ksa-eval/b_km_knnvc_kmpool_samegender_v2` (`rainbow-wallaby`), approved 14:21 UTC, Completed 15:52 UTC: 1 h 31 min on Modal (estimate was 1 h 11 min). Phases from the job: downloads 57 s, conversion 1,165 s, scoring 4,164 s, upload 25 s. Cost estimate from the time: GPU $0.89 + CPU/memory $0.48 = **about $1.37** (Modal's Usage page has the real bill). Audio in `r2:…/runs/b_km_knnvc_kmpool_samegender_v2/eval_audio/`.
- Scores (eval_v2, test, 43 speakers, 10,090 trials): EER ignorant **39.3** [35.21, 43.09], lazy **41.16** [38.8, 44.01], semi not measured (Mac step, `eer_semi: null`); CER **24.81** (original 7.58; iAny 29.27, SLR42 15.27); UTMOS 2.34 (original 2.41, CPU); ρF0 0.642. For comparison, the provisional eval_v1-label row had lazy 33.95: with correct labels, same-gender selection no longer leaks much more than random (B1 lazy 46.74). Not yet in `results/`: the metrics are only in the flow run's log.
- Two declines before it (`sage-oxpecker`, `impartial-hawk`): the UI's `approve` is a switch, off by default, and the message said "tick". $0 spent. Wording fixed in lab-runtime on `task/approval-switch-wording`.
- **The user found the bot's messages hard to read.** New `cloud/flows/report.py`, sent by the flow around lab-runtime's short messages: 📋 before approval (plain description of the model from its params, the job, the machine with per-hour prices, time per phase, expected and worst-case cost split into GPU and CPU+memory, this month's estimated spend from Prefect's task-run times, how to approve), 📊 after a finished run (real time per phase vs the estimate, cost, each score with what it means and the original's value, files), ❗ after a failed run (time, cost, error, what to do). Plain text, no Telegram markup.
- Estimate constants updated from this run: `SLOWDOWN` 2.0 → 2.4, `EVAL_SECONDS` 45 → 70 min, `STARTUP_SECONDS` 10 → 5 min. kNN-VC systems now estimate ~1 h 35 min ≈ $1.43 total; one measurement only.
- Checked at $0: previews of all 17 systems' 📋 reports and of 📊/❗ with this run's real numbers (no message sent); the month-spend query read Prefect only.
- Next (🧑): merge both branches, `git pull` in both checkouts on the server (the worker reads them at each run start; no re-registration needed). Then: save this run's `metrics.json` to `results/b_km_knnvc_kmpool_samegender_v2/` (from the log) and log it to W&B; consider a CPU-only Modal function (the T4 is mostly idle: about 65% of the hourly price).

## 2026-11-04 — LEAD: own-dataset plan fixed by the team leader; recording website built (`collection/`)
- **Decision (team leader, advisor and school approved per the leader):** build our own Khmer dataset first, not open data: **200 speakers, 100 women / 100 men, 1.5–2 h of read speech each**, via a public recording website on the home Kali server (24/7). The leader also lists scraping YouTube / TikTok / Facebook as a second source. ⚠️ That contradicts `TASKS.md` D-rules ("No scraping … this is a voice-privacy thesis"), `research/07` §12.11 and the proposal's Ethics paragraph ("all speech data is open-licensed … or recorded with consent"). The leader confirms (2026-11-04, second message) that the advisor approved the whole method, scraping included. Still to do: change the proposal's Ethics paragraph, `research/07` §12.11 and the `TASKS.md` D-rule in writing so the documents match; scraped audio also carries no speaker labels (a channel is not a speaker), so it could only serve as unlabelled training/target material, never as evaluation data, and never be published.
- **Built `collection/`** (FastAPI + SQLite + plain HTML/JS, Khmer/English UI): consent screen = the 6 options of `RECORDING_PROTOCOL.md` + 18+ box; profile (gender, age band, region, first language, device); code + 6-digit PIN (no names; optional contact encrypted in a separate private DB); mic check with level meter; record loop with raw-PCM WAV capture (AGC / noise suppression / echo cancellation off); instant signal checks with plain-language retry reasons (≤ 3 takes, every take kept); Qwen3-ASR QC worker (CER > 30 % → re-read, flagged not deleted); admin page (speakers by gender, accepted hours, per-speaker takes with audio); `export_manifest.py` → `data/own_v1/speakers.csv`, `clips.csv`; systemd units + nightly `rclone copy` backup (private DB excluded). 5 synthetic-audio tests pass (`.venvs/collection`). Flow checked in Chrome up to the microphone prompt (automation cannot grant the mic; a human test on phones is next).
- Sentence design: fixed block = the 86 iAny sentences for everyone (text-controlled, comparable with eval_v2), then a shared pool. 2 h ≈ 1,800 sentences per speaker; all-different text for 200 people would need ~360k sentences, so a ~20k checked pool read by ~18 people each is the design. **Pool not yet written**: source + native check still to decide.
- Next (🧑): native check of `static/i18n.js` + consent text; team contact in `index.html`; sentence pool; `.env`, Cloudflare Tunnel (HTTPS) and systemd on the Kali box (sudo); phone tests; decide the scraping question in writing.

## 2026-11-04 — LEAD: scraping pipeline built (`scraping/`)
- **Decision (team leader):** scraping public videos is a second source for the own dataset (goal unchanged: 200 speakers, 100 F / 100 M, 1–2 h each). The leader reports that the advisor agreed to the rules: audio private (R2 only), publish only URLs + timestamps + pseudonymous IDs (VoxCeleb style), prefer Creative Commons, removal on request, no real names. `TASKS.md` D-rule updated. **Still to change by hand:** `research/07` §12.11 ("No audio is scraped …") and the proposal's Ethics paragraph; record the advisor's agreement in writing (email) and link it here.
- **Built `scraping/`** (7 steps, each idempotent, SQLite `data/scraped_v1/scraped.sqlite`): `discover` (yt-dlp flat listing of channels/playlists/videos from `sources.csv`; Shorts, < 2 min and > 3 h skipped) → `download` (best audio → 16 kHz mono WAV + slim provenance JSON: URL, channel, upload date, licence, download time; budget 2 h × 3 raw per speaker; optional CC-only filter) → `segment` (Silero VAD, 2–15 s pieces, ECAPA embedding per piece, clipping check) → `link` (per-video clustering → main voice → cross-video medoid voice print, or a teammate's enrolment clip; cosine ≥ 0.55 kept, one refinement pass; duplicate-speaker warning at ≥ 0.75) → `transcribe` (Qwen3-ASR on accepted pieces; `--sheet-out/--sheet-in` for human correction, stored apart) → `review` (HTML listening pages + `--verify/--reject/--threshold/--gender`) → `export_manifest` (clips cut at ≤ 2 h per speaker; `clips.csv` with `source_url_at` deep links, `speakers.csv`, `videos.csv`). New venv `.venvs/scraping` (`scraping/requirements.txt`, yt-dlp 2026.10.26 + yt-dlp-ejs; brew yt-dlp 2025.11.12 gets HTTP 403 from YouTube). `.env.example` gained `SCRAPE_*`.
- Checked: 5 tests (no network, no models) pass. End-to-end smoke test on one real 25-min one-host Khmer podcast episode (YouTube search, test only, audio deleted afterwards): download 14 s, segment 31 s (164 pieces, 96 % speech), link kept all 164 (cosine 0.75–0.97), Qwen3-ASR 16 pieces in 2 min 22 s CPU incl. model load, review + export OK. Not yet tested: TikTok/Facebook sources, multi-host videos, enrolment mode on real data.
- Limitations written in `scraping/README.md`: ECAPA both selects the clips and attacks (likely easier trials), Qwen both transcribes and scores CER (CER only on human-checked clips), presented gender by ear, music not removed, same person under two IDs.
- Next (🧑 + team): fill `scraping/sources.csv` with 5–10 real speakers (both genders, one or two multi-host with enrolment clips) as the first real test; measure accepted hours per raw hour and listening error rate; then scale. Full-set ASR on Modal (estimate before running).

## 2026-11-04 (evening) — LEAD / collection-web: site live on the Kali box, admin editing, named agent
- **Kali box** (`/srv/storage/khmer-speaker-anonymization`, 12 CPU, 15 GB RAM, no NVIDIA GPU, 248 GB free on `/srv/storage`): git clone connected to GitHub (account `thovicheka`), `.venvs/collection` built, site running; HTTPS via `tailscale serve` at `https://vicheese.tailf7f350.ts.net`; Funnel for public access is the next step. The user recorded the first ~3 min as a real speaker. Audio lives at `/srv/storage/ksa-data/own_v1`, private DB at `/srv/storage/ksa-private` (after PR #4: `.env` is now read by the app itself; a hand-started uvicorn had ignored it).
- PRs: #3 site (merged), #4 `.env` loader (merged), #5 remember login on the device (localStorage; log-out clears it), #6 **admin editing**: edit profile/target/note, reset PIN, withdraw/restore, accept/reject takes by ear (overrides the automatic verdict; one `COUNTS` rule shared by progress, stats, next sentence and export), `admin_log` of every action, schema migrations for existing DBs. 7 tests.
- **Named agent `collection-web`** for this work: `agents/scripts/agent.sh web --go` (fresh, resumes from PROGRESS.md) or `agents/scripts/agent.sh web` (reopen the last conversation). Owns `collection/` only.
- Next (🧑): merge #5 #6, `git pull` + restart on Kali; install the systemd unit (`collection/deploy/ksa-collection.service`, user `vicheese`, repo path on `/srv/storage`); `sudo tailscale funnel --bg 8765` when ready for strangers; native check of `i18n.js`; team contact in `index.html`; sentence pool.

## 2026-11-04 (night) — LEAD → collection-scraper: automatic source finding, auto loop, dashboard, named agent
- **User decisions:** no manual source list (the pipeline must find speakers itself); goal for now **50 women + 50 men**, 1–2 h each; a progress website to watch it; a named agent **collection-scraper** to continue this work on the Kali box.
- New in `scraping/`: `find_sources.py` (YouTube search from `queries.txt` → channel size check → 3 × 3-min samples: VoxLingua107 Khmer LID, same main voice in every sample, F0 gender with 165/190 Hz margins around the project's 177 Hz boundary, > 300 Hz skipped as possible child, duplicate-voice check → rows appended to `sources.csv`); `auto.py` (round loop: find → discover → download → segment → link → transcribe; adaptive raw budget from the measured yield, `db.progress`/`speaker_state`; speakers who cannot reach 1 h are rejected and replaced; STOP file); `dashboard.py` + `static/dashboard.html` (token-protected, read-only, live log from the new `events` table, clip player). `SCRAPE_WOMEN/MEN` (default 50), `SCRAPE_DASHBOARD_TOKEN`. 7 tests pass.
- First real test of finding (Mac, 3 queries, 8 channels sized, 5 probed): 3 accepted (Math guide 134 Hz, nitean cambodia 126 Hz, Ministry of Education 155 Hz, all men), 2 rejected as gender unclear (189–190 Hz). The ministry channel passed the old "2 of 3 samples" rule, so the rule now needs the same voice in **every** sample. Probe ≈ 45 s per channel after switching from `--download-sections` (≈ 1 min per sample) to full low-bitrate download + ffmpeg cut (6 s). Many voices sit near 190 Hz: watch the "gender unclear" rate; women may be under-found.
- Stopped on user request before a full `auto` round finished; nothing is running on the Mac; test data only in the session scratchpad.
- **Next (collection-scraper on Kali):** build `.venvs/scraping` with CPU torch, set `SCRAPE_DATA_DIR=/srv/storage/ksa-data/scraped_v1` + token in `.env`, run `python -m scraping.auto` in tmux and the dashboard on 8766 (tailnet only); check the women/men balance after the first ~30 channels; add women-oriented queries if needed.

## 2026-11-04 (late night) — collection-scraper: running on Kali, dashboard upgrade (`task/d13-scraper-kali`)
- **Setup on Kali:** `.venvs/scraping` built with **Python 3.13** (system 3.14 has no torch 2.8 wheels) + CPU torch 2.8.0; 8 tests pass. `.env`: `SCRAPE_DATA_DIR=/srv/storage/ksa-data/scraped_v1` (folder mode 700). Fixed: `scraping/config.py` never read `.env` (same bug as collection before PR #4). No deno on the box: `discover.YTDLP` now passes `--js-runtimes node:<full path>` (node under nvm, not on systemd's PATH); YouTube search, listing and sample downloads work with it.
- **Running (tmux `ksa-scrape`):** window `auto` = `python -m scraping.auto` (log `scraped_v1/auto.log`), window `dashboard` = uvicorn on **100.115.39.121:8766** (the box's Tailscale IP, so tailnet only; Funnel stays on 443 → 8765 for the recording site only). Units for after reboot: `scraping/deploy/ksa-scraper.service`, `ksa-scraper-dashboard.service` (needs sudo, the user installs).
- **Dashboard:** new 8-step pipeline strip (the running step is highlighted), progress-over-time chart (new `snapshots` table, one row after every step of `auto.py`), machine card (loop alive, current step, CPU/RAM/disk, GB in raw/emb/clips), local times in the log, phone layout fixed (checked by headless-Chromium screenshots at 1400 px and 390 px).
- **First measured numbers (round 1, 22:21–22:31):** 60 searches × 40 results → 993 channels found; 40 sized; first 5 listened to: 3 accepted (all men, 99/116/164 Hz), 1 gender unclear (181 Hz), 1 no single main voice. Women 0 so far: watch it.
- **Own dataset = recording site + scraping, can they be one dataset?** Yes, as two sub-corpora with a shared manifest, not by copying folders: different ID schemes (`own-xxxx` vs `S0001`), gender codes (`female/male/other/na` vs `f/m`), sample rates (native 44.1/48 kHz takes vs 16 kHz cut clips), text (read prompt vs Qwen ASR guess, human for a sample only), speaking style and channel (read phone speech vs spontaneous broadcast speech), and legal basis (consent with options vs public videos, private use only). Needs a merge step (AGENT-D, `shared/data_prep`) and a cross-corpus duplicate-voice check; report EER within each corpus as well (see `shared/sets/CORPUS_CONFOUND.md`). Details given to the user in chat; decision pending.
- **Next:** check women/men balance after ~30 channels listened to; add women-oriented queries if needed; the user installs the systemd units.

## 2026-11-04 (night) — collection-web: review section for teammates (branch `task/d14-review-section`)
- **User request:** a section where teammates evaluate speakers' audio, tracking who reviewed what and, per speaker, how many takes were accepted out of the total.
- Built: one **review key per teammate**, made by the admin (`/admin.html` → Reviewers; sha256 stored, key shown once; new key / disable, past verdicts kept); **`/review.html`**: overview tiles, per-speaker table (reviewed X / Y, accepted, rejected, waiting, minutes accepted by a person, counting minutes / target, claimed by), per-reviewer table (verdicts, accepted, rejected, today, speakers touched), reject-reason counts; claim / release a speaker; one-by-one review card (auto-play, sentence, ASR transcript + CER as a hint, Accept `A` / Reject `R` + reason `1`–`7` / Skip `S` / Back `B`, Space replays) and a full take list to change any verdict. Short judging guide on the page in plain English (no new Khmer text).
- Data: new tables `reviewers`, `reviews` (every verdict, including changes and clears); new columns `clips.human_reason/human_by/human_at`, `speakers.review_assignee`, added automatically on start (checked on a copy of the live DB: 3 speakers, 43 takes, no errors). Admin Accept/Reject now goes through the same path as reviewer `admin`. Missing audio files now give 404 instead of 500. `clips.csv` gains `human_reason, human_by, human_at` (teammate names: drop before any public release).
- Tests: 8 pass (new `test_reviewers_and_review_tracking`). Not yet tried in a real browser on a phone.
- Next (🧑): merge, `git pull` + restart on Kali; make a key for each teammate in `/admin.html`; agree as a team on the judging rules on the page (they are a first draft); later: a second-reviewer agreement check on a sample (how often two teammates give the same verdict) for the thesis.

## 2026-11-04 (night, later) — collection-web: sentence pool v1 loaded, end screen fixed (branch `task/d15-sentence-pool`)
- **Problem found by the user:** after 6.9 min the site said "Thank you! … you reached the target or no more sentences". Cause: only the 86 fixed sentences were ever loaded and `own-c8bb` had read all 86 (all counting). Nothing was broken or lost.
- **Pool v1 (user approved FLORES + OpenSLR 42):** new `collection/scripts/build_pool.py`. OpenSLR 42 `line_index.tsv` fetched alone from the 866 MB zip by HTTP range requests; FLORES-200 tarball (25 MB). Licences: both CC BY-SA 4.0 (OpenSLR 42 LICENSE file, https://www.openslr.org/42/; FLORES top-level README https://github.com/facebookresearch/flores and the FLORES+ card https://huggingface.co/datasets/openlanguagedata/flores_plus, which also asks not to republish the file openly: we never publish the sentence list). Kept: OpenSLR 42 2,794 / 2,906 (107 duplicates, 5 too short); FLORES 926 / 2,009 (735 Latin letters, 168 digits, 126 symbols, 54 too long). 0 overlap with the fixed block. **3,720 sentences ≈ 6.4 h per person**; at 1,800 sentences per speaker each sentence gets ~100 readers, not the planned ~18, so the larger pool is still needed.
- **Loaded into the live DB** on Kali (backup first: `/srv/storage/ksa-data/own_v1/backups/collection_before_pool_v1_2026-11-04.sqlite`; sources + CSV in `/srv/storage/ksa-data/text_sources/`, not in git, not yet in R2). `/healthz` now reports 3,806 sentences.
- End screen: "goal reached" and "no sentences left, come back in a few days" are now two different messages (**new Khmer text in `i18n.js` `done_p` / `done_empty_p`, machine-written: native check needed**). Admin page: `sentences_left` per speaker (red < 100) and a tile counting speakers with < 100 left.
- Tests: 9 pass (new `test_build_pool_rules_and_sentences_left`).
- Next (🧑): native speaker reads ~50 random pool sentences from each source and the two new Khmer lines; `rclone copy /srv/storage/ksa-data/text_sources r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/text_sources`; decide the larger pool (cleaned Khmer Wikipedia + native spot check).
- **Same night, pool v2 (user: "not too long, about the length of ពួកអភិរក្សព្រៃជាអ្នកទទួលបន្ទុកមើលការខុសត្រូវអ្នកបាញ់ថ្នាំ" = 57 letters):** `build_pool.py --max-letters 80 --target-letters 57` cuts long sentences at spaces into pieces of about 57 letters (`<id>-pN`), drops ones with no usable spaces. OpenSLR 42: 2,705 kept + 89 cut; FLORES: 129 kept + 502 cut, 349 dropped as uncuttable. **4,265 active sentences, mean 45 letters, max 80, ≈ 5.3 h per person.** Live DB: backup `collection_before_pool_v2_2026-11-04.sqlite`, 886 long v1 sentences switched off (none had been recorded), v2 imported; `/healthz` 4,351. Overall mean is below 57 because OpenSLR 42 lines are short (mean 42). Cut pieces can end mid-phrase: include `-p` IDs in the native sample check.

## 2026-11-05 — collection-web: light / dark switch (branch `task/d16-theme-toggle`)
- User asked for a "black and white toggle": a ☾ / ☀ button in the header of index, admin and review pages (`static/theme.js`, loaded in `<head>` so there is no flash). Default follows the device; the choice is saved per device. `style.css` colour tokens now apply for `data-theme="dark"`, and the device dark setting no longer overrides an explicit "light". `color-scheme` set so form fields and audio players match. Icon only: no new Khmer text.
- Checked: headless Chromium screenshots of the saved-light and saved-dark review page; 9 tests pass. Clicking was not automated: please click it once on a phone.


## 2026-11-05 (night) — collection-scraper: lanes side by side, women-first finding (PRs #11, this one; a477ae4 on main)
- **Measured, step 4 in parallel (PR #11):** 7 workers cut 14.1 h of video in 22.8 min (≈ 37× real time) vs ≈ 20× with 1 worker: only 1.8× faster, because the i5-13420H (4 P + 4 E cores, 12 threads) drops from 4.6 to ~2.1 GHz (P) / 1.6 GHz (E) under full load. Lowest free RAM seen: 7.5 GB. More workers would not help much.
- **The real waste was idle time:** steps ran one after another, so load was ~0.5 of 12 for the ~25 min per round spent waiting on YouTube. `auto.py` now runs 4 lanes side by side (finder, downloader, processor, transcriber; each step still its own process; finder models 2 threads, processor keeps 3 + 2 cores free, ASR only while no video waits). Steps and segment workers die with their parent (`PR_SET_PDEATHSIG`); a tmux restart had left 6 orphan workers.
- **Women: 0 of 14 speakers.** Of 7 listened channels with pitch > 175 Hz, 6 had one clear voice per sample (share 0.9–1.0) but a different person in each video (lesson channels with several teachers); 1 had the same voice in 2 of 3. Changes: women need the same voice in 2 of 3 samples (men: all 3); 21 `f:` topics in `queries.txt` (16 new, **[verify] by a native speaker**), sized/probed first while women are behind; `SCRAPE_MAX_GENDER_GAP=10` (accepted men wait). Not done yet: splitting a multi-teacher channel into several speakers (needs one video to belong to one speaker per voice; videos are keyed per speaker today).
- **Mistake:** the shared Kali checkout had been switched to `main` (after PR #12); commit a477ae4 (lanes + women rules) was pushed straight to origin/main, breaking lab rule 1. Not force-pushed back (also forbidden). The user decides: keep it, or revert via PR. From now on the branch is checked right before every commit.
- Diagram v2 (`scraping/docs/workflow_architecture.png`): lanes, hand-offs, CPU budget, measured numbers.
- Next: measure speakers per hour with lanes vs. tonight's sequential rounds; watch the first women; noise/music score per piece (proposed, waiting for the user).
- **Raw cap 3 h per speaker (team leader, 2026-11-05):** `SCRAPE_RAW_MAX_HOURS=3`. A video that would push a speaker over 3 h is skipped for a shorter one; when nothing fits, the speaker gets no more videos, the downloaded audio is processed, and the speaker counts as done with ≥ 1 h kept or is dropped and replaced. Measured so far: 13.2 h kept from 23.6 h cut = 56 %, so 3 h raw ≈ 1.7 h kept on average [estimate from 6 speakers]: most speakers will end between 1 and 2 h, not at 2 h. Raw storage for 100 speakers ≈ 35 GB [estimate]. 8 speakers already had 3.3–6.8 h downloaded before the cap; that audio is processed anyway (no new downloads for them).
- **Kept cap 2.5 h per speaker (team leader, 2026-11-05):** `SCRAPE_KEPT_MAX_HOURS=2.5`. Export keeps at most 2.5 h per speaker, taking one piece from each video in turn (`db.spread`) so the clips cover as many recording sessions as possible (before: first videos only, capped at 2 h); transcribe only runs ASR on those pieces. "Complete" stays at 2 h. Dashboard: "Speech kept (used)", measured at the switch: 39.96 h kept, 30.28 h used.

## 2026-11-05 (day) — collection-scraper: AI-voice check (`task/d18-ai-voice-check`)
- **Asked by the team leader:** no AI-generated audio. New `scraping/synthetic.py`: makes samples of the free Khmer TTS voices (Microsoft Edge km-KH Sreymom/Piseth at +0/+25/+50 % speed × −15/0/+15 Hz pitch, Google Translate normal/slow, Meta MMS-TTS khm; 21 voice prints, audio in `ksa-data/scraped_v1/tts_refs`, not in git) and compares every channel's ECAPA voice print with them.
- **Measured on the 92 channels probed + 20 speakers so far:** 17 voice prints at cosine 0.81–0.96 to a TTS voice (all movie-recap / drama channels, mostly Piseth or Sreymom sped up 25–50 %); all others ≤ 0.73 (two real people reach ≤ 0.73 with each other). Cut-off `SCRAPE_AI_VOICE_SIM=0.80`. Most had already been rejected by luck ("same voice as another channel": one TTS voice is used by many channels). Two had passed: **S0015** (channel name literally ends in "AI"; was already dropped as too short, now marked "AI voice") and one accepted channel waiting to be added (now rejected).
- Rules now in `find_sources.probe`: channel name with AI/TTS as a word → skipped without listening; TTS-like voice → rejected. `auto.py` builds the references once and runs `synthetic check --apply` at start and after every `link`.
- Not caught: voices we cannot sample (paid/CapCut/ElevenLabs/clones). Reviewers should also answer "real person?". Highest real speaker score is S0005 (0.73 to MMS; its voice also varies across videos, 0.62): worth a listen.
- Also on this branch: the 2.5 h kept-cap commit (94a9962), which missed PR #14 because #14 was merged before it was pushed.

- **Bug found at the restart (`task/d19-no-drop-before-link`):** when STOP arrived during `segment`, the processor skipped `link` but still ran `drop_short`. Freshly cut pieces were still 'pending' (not yet voice-matched), so S0024 and S0025 counted as 0.00 h and were dropped (2,165 pieces never matched). Fix: speakers are only judged after a link that finished with exit code 0 (also in `--once`). Both speakers un-dropped in the database (note kept in `review_note` and `events`); the next link run decides for them. S0017 (no speech pieces at all) stays dropped.

## 2026-11-05 (day, later) — collection-scraper: a page per speaker (`task/d20-speaker-page`)
- Asked by the team leader: clicking a speaker opens a new tab listing all of that speaker's judged audio. New `/speaker/<id>` page (`scraping/static/speaker.html`) + `/api/speakers/<id>/detail` and `/all_clips` (verdict / video filter, 4 sort orders, paging); "used" = the same 2.5 h pick as transcribe/export (none for a rejected speaker). Same token cookie as the dashboard; tailnet only. The old 8-random-clips panel is replaced.
- Checked live: S0018 (29 videos) 1,105 judged clips, 992 used = 2.50 h; each API call ≈ 70 ms.

## 2026-11-05 (day) — collection-web: light/dark button fixed (stale browser copies) (`task/d21-no-stale-cache`)
- PR #17 (light/dark switch, `theme.js`) was merged without a PROGRESS entry; deployed on Kali today (checkout had been left on `task/d20-speaker-page`, so `git checkout main && git pull` was needed before the restart).
- **Bug seen by the user on the public site:** the button appeared but the page stayed dark. Cause: the server sent no `Cache-Control`, so the browser kept its saved **old `style.css`** (dark = device setting only, no `data-theme` rules) next to the new `theme.js`. Not a code bug in #17: checked in headless Chromium with the device in dark and in light mode, the button flips the background both ways.
- Fix: every static file is now sent with `Cache-Control: no-cache` (the browser asks before reusing a copy; an unchanged file costs a 304), and the pages link `style.css?v=2`, `theme.js?v=2`, `i18n.js?v=2`, `app.js?v=2` so browsers holding the old copies fetch fresh ones. **Rule for later edits:** bump `?v=` when changing CSS/JS. New test `test_static_files_must_be_revalidated`; 10 tests pass.
- Open question: `/healthz` reports 4,351 active sentences, but the pool v1 entry says 3,806. The extra 545 are not recorded here: to check.

## 2026-11-05 (afternoon) — collection-scraper: backup to R2 + one loop only (`task/d22-r2-backup`)
- **State at 07:00 UTC (measured):** 28 women + 37 men active; done (≥ 1 h, nothing left to try, or ≥ 2 h): 17 women + 26 men = 43 of 100. 104.4 h kept, 92.4 h used (2.5 h cap), 217.6 h raw (25 GB). 549 downloaded videos wait for `segment` (the processor is the bottleneck now); 58,067 kept clips without ASR.
- **Bug found: the loop ran twice** (started 20:41 and 20:45 UTC 2026-11-04 with no stop between; the second copy was gone by 06:20 UTC). Two downloaders fetched the same videos and deleted each other's files: **381 videos** ended as `error` ("No such file", ffmpeg, "Unable to rename"). No downloaded video lost its audio (checked all). Fix: `auto.py` takes an exclusive lock on `DATA_DIR/auto.lock`; a second start prints a message and exits 0 (systemd does not retry). `download --retry-file-errors` puts exactly those 381 back in the queue (the filter does not touch the 958 YouTube "Sign in to confirm you're not a bot" errors from 19:00–01:00 UTC; none since 04:00).
- **Backup to R2 (asked by the team leader):** the 25 GB of scraped audio lived only on Kali's disk. New `scraping/backup_r2.py`: `check` (read-only), `run` (`rclone copy` only, never deletes: audio + provenance + voice prints of finished videos of non-rejected speakers, `sources.csv`, `tts_refs/`, a consistent DB snapshot via SQLite's backup API; never the dashboard password or logs), `remove-speaker <id> --yes` (removal on request now also covers R2). Keys come from `.env` and reach rclone as environment variables only (never on the command line or in a config file). Nightly at 02:30 via user crontab (`scraping/deploy/backup.cron`, `flock -n` so runs never overlap). rclone v1.75.2 installed without sudo in `~/.local/bin` (official build, checksum checked; Kali's apt had no rclone). Separate R2 token for Kali, Object Read & Write on bucket `cloud-ai-lab` only.
- Dry run (no keys yet): 3,903 files would be copied. 21 tests pass.
- Next (🧑): finish `.env` (R2 endpoint missing at 07:40), merge, then the restart + backup commands in the PR. First upload ≈ 25 GB, ≈ 3 h at 20 Mbit/s [estimate].

## 2026-11-05 (afternoon, later) — collection-scraper: backup card on the dashboard (`task/d23-backup-card`)
- **First R2 upload started 14:45 (Kali time)** after PR #20 was merged and `.env` completed (the endpoint had been pasted as the dashboard address; rewritten to `https://<account-id>.r2.cloudflarestorage.com`, `check` = "R2 reachable"). Measured: 3,997 files, 25.7 GB, ~6.2 MiB/s, ETA ~1 h. The 381 race-broken videos are back in the queue (`--retry-file-errors`, 0 left).
- Asked by the team leader: a **"Backup to R2" card** on the dashboard (right column under "Machine"): uploading / idle, progress bar, GB and files sent, speed, time left, errors in this run, last finished backup. New `/api/backup` reads only the tail of `backup.log` (rclone's one-line stats) and the `events` table; it never contacts R2. The backup no longer shows as a pipeline step in "now running". Test added (22 pass).
- Note: `backup.log` = only the R2 transfer; `auto.log` = the scraping.
- **Done at 15:56 (Kali time), measured:** first R2 backup finished with exit 0 and 0 errors: R2 holds **3,998 objects, 24.03 GiB** under `datasets/scraped_v1/` (3,997 files + DB snapshot), 71 min at ~6.5 MiB/s. Nightly cron (02:30) installed by the user. Loop restarted on the new code: one `scraping.auto`, holding `auto.lock`. Dashboard restarted with the Backup card. Lesson for restarts: the tmux windows ran the program directly, so they closed when it stopped; restart commands now end in `; exec zsh` (README "Run it" should say this, next PR).

## 2026-11-05 (evening, later) — collection-scraper: dashboard tabs + full logs page (`task/d26-dashboard-tabs`)
- Asked by the team leader: a tab bar on every dashboard page (Overview, Speakers, Channels checked, Live log, Backup to R2, Machine, Full logs). New **Full logs** page `/logs` + `/api/logs/{auto|backup}`: the last 200/1,000/5,000 lines of `auto.log` or `backup.log`, search box, live refresh every 5 s, torchaudio deprecation warnings hidden by default, errors in red. Only those two files can be read (tested: the token file and path tricks get 404). Same token cookie; still tailnet only.
- The team leader asked to open the dashboard to teammates and the advisor "publicly"; I advised against Funnel/public (it plays real people's voices; rule: tailnet only) and proposed Tailscale machine sharing (teammates see only Kali) or a numbers-only public page. Not changed: still tailnet only.
- **Bug fixed in `auto.py`:** when STOP arrived between the main loop's checks, a lane that had already obeyed it was counted as "stopped unexpectedly" → exit 1 → under systemd (`Restart=on-failure`) a restart instead of a stop. Found as a flaky test (`test_auto_lanes_stop_and_order`, ~1 failure in 20–60 runs); also made the test wait for both the finder and the downloader. After the fix: 0 failures in 150 runs. 23 tests pass.
## 2026-11-05 (evening) — collection-scraper → LEAD, AGENT-B: Mac data lost; B6 was trained (found in Google Drive)
- **The user's Mac `data/` folder was deleted (trash emptied, no Time Machine).** Results are safe: every `metrics.json` + 20 demo clips per system are in git; R2 holds `datasets/khm` (95 MiB, 878 files), `datasets/attacker` (284 MiB), `datasets/pools/{ddd_pool,knnvc_pool_ddd}` (1.65 GiB), `runs/<id>/eval_audio` for 21 systems (2.5 GiB) — measured with `rclone size` today. **Not in R2 (lost unless the Hetzner server has copies; not checked yet, Kali's `~/.ssh/config` has the Mac-only `UseKeychain` option):** `knnvc_pool_testclean`, `SSL-SAS`/`sslsas` pools, `private_knnvc`/`private_knnvc_km` (B3's trained duration predictors), E1 attacker checkpoints, `data/attacker/anon`, raw corpora, eval caches. Rebuild routes: `cloud/DATA_MANIFEST.md` §A–C (public downloads + our build scripts); B3 predictors and E1 attacker need retraining.
- **B6 found trained (Google Drive `khmer_anon/`, Colab T4, 2026-10-08):** `best_g.pt` (66 MB), `last.pt` (1.0 GB, resume state at step 8000), `train_log.jsonl`, `finetune_report.json`, `b_km_knnvc_vocft_bundle.zip` (303 MB). From the report: 1,792 train / 95 val clips, 4.77 h + 0.26 h, 17 DDD pool speakers; **8,000 of 20,000 steps done** (stopped early, allowed by the pre-registered protocol, recorded as `steps_done`); validation mel-L1 0.591 at step 0 (released vocoder) → **0.509 at step 5000 (best)**, 0.513 at 8000. Step 0 is not best, so by the protocol **B6 goes to evaluation** (`shared.eval.run` + `compare b_km_knnvc_kmpool b_km_knnvc_vocft`). The "no B6 number exists yet" line in `systems/b_km_knnvc_vocft/README.md` is now only half true: trained, not yet evaluated (AGENT-B's file, left unchanged).
- **To do:** copy the B6 files to R2 `checkpoints/b_km_knnvc_vocft/` (second copy; Drive is the only one) and the bundle to `datasets/b6_bundle/` (paused by the user 2026-11-05, to resume). Staging folder on Kali in `/srv/storage/ksa-data/b6_from_drive/` (report saved, 1,160 bytes = Drive size; the large files must be downloaded by the user through a browser, e.g. on the Mac into the Samba share `storage` = `/srv/storage`: the Drive connector passes files inline and cannot carry 66 MB–1 GB).
- Next (LEAD / AGENT-B): add `b_km_knnvc_vocft` to `cloud/jobs/eval_system.py` (B1's venv + `KM_POOL` + `checkpoint=checkpoints/b_km_knnvc_vocft/best_g.pt`), ≈ $1.40 on Modal [estimate from the one measured kNN-VC run], or run in Colab for free.

## 2026-11-06 (night) — collection-scraper: GPU transcription on Modal + cut-off 0.70 (`task/d27-modal-asr`)
- **Measured: Kali transcribes ≈ 170 pieces/h** (5 Nov 11:20–17:12 UTC, events table: 21–66 min per batch of 200 = 6.3–19.9 s per piece; pieces average 7.2 s), because ASR shares the CPU with the other lanes (load 14.5 on 12 threads). Backlog at 00:13: 90,995 pieces = 166.3 h → ≈ 20 days on Kali [estimate].
- **Cut-off raised 0.55 → 0.70 (team leader, 2026-11-06)**, after these numbers measured on the live DB (all kept pieces before the 2.5 h cap): 0.55–0.60 3,406 pieces / 4.6 h, 0.60–0.65 5,125 / 6.6 h, 0.65–0.70 7,817 / 10.0 h; 0.70 removes 21.2 of 223.9 h. Speakers with ≥ 1 h: women 34 → 29, men 45 → 44; used hours 172.1 → 158.9. My advice was to listen to ~100 pieces in 0.55–0.70 first and to note that selecting the data with the attacker's model (ECAPA) can make the attacker look stronger; the leader chose 0.70 now. `transcribe.accepted` checks the cut-off itself, so it applies before `link` re-judges everyone. ECAPA on original Khmer speech: EER 2.40 % (leaderboard, 43 speakers).
- **GPU hand-off (new):** `asr_pack` (Kali cuts the pieces into FLAC packs of ~2,000, uploads to R2; 500 pieces in ~5 s, 59 MB per 0.92 h), `modal_asr.py` (Modal L4 by default, 8 at once, same model and settings, skips finished packs, cost estimate from the smoke test before `--confirm`), `asr_import` (Kali-vs-GPU check on 100 pieces, fills only empty `transcript_asr`, tag `@modal-<gpu>`; never touches human text). With 0.70: **82,331 pieces, 155.5 h, 42 packs, ≈ 10 GB**. Kali's `transcribe` skips packed pieces until the run is imported. Modal launched from Kali (`~/.venvs/modal`, account logged in, secret `r2` present), not from Hetzner. Cost so far: $0; estimate ≈ $6–15 of the $30 monthly free credit [estimate until the smoke test].
- Dev now happens in a separate worktree (`/srv/storage/ksa-wt-d27`) so unreviewed edits never reach the running loop; the live checkout is back on `main`.
- Tests: 24 pass (new `test_asr_pack_and_import_round_trip`). Not yet run against real R2 / Modal.

## 2026-11-06 (day) — collection-scraper: first real GPU transcription run on Modal (`task/d28-gpu-run-results`)
- **Run `2026-11-06`, started by the team leader from Kali (tmux `ksa-scrape:asr`), all numbers measured** (times in Kali's local time, UTC+7):
  - `asr_pack build --packs 1` (01:29): plan = **81,022 pieces in 42 packs** (fewer than the 82,331 of last night: Kali's own `transcribe` kept working until then); pack 0 = 500 pieces, 0.96 h, 61 MB in R2.
  - Smoke test (`modal_asr.py`, 1 × L4): pack 0 in 228 s of ASR = **15.1× real time**; 11.6 min in total (image build + model download the first time).
  - `asr_import --compare-only`: on the 100 pieces Kali had already transcribed, **94 identical, 0.3 % of characters differ** (GPU vs CPU rounding; a check that the GPU runs the model the same way, **not** an accuracy number).
  - `asr_pack build` (all): 42 packs, **9.77 GB uploaded to R2 in 27 min** (01:50–02:17), with the loop running.
  - Cost estimate printed by `--packs all` (no `--confirm`): 152.3 h left, ~10.2 L4-hours, **≈ $9.77**, ~77 min with 8 GPUs [estimate].
  - Full run (`--detach --confirm`): Modal gave **4 GPUs at once, not 8** (its limit for our account [verify]); **151.54 h of speech in 118.7 min**, 14.3–16.8× real time per pack. Real cost: not read from Modal's usage page yet (to fill).
  - `asr_import` (11:57, about 1.5 min, ~1,000 rows/s): **80,922 GPU transcripts saved** (tag `@modal-L4`), the other 100 were Kali's; `IMPORTED` written, so Kali's `transcribe` stops skipping.
- **Still without text after the import: 25,080 dataset pieces, 50.4 h, from 27 speakers** (measured with `transcribe.accepted`; none of them were in the packs): pieces of speakers the loop found and segmented overnight, after the packing (most: S0137, S0142, S0136, S0127, S0140). Leader's decision: a second GPU run now (`2026-11-06b`), ≈ $3.20 at today's rate [estimate].
- Explained to the team leader: segment only stores start/end times; pieces are cut on the fly (dashboard, transcribe, `asr_pack`), the final dataset files only by `export_manifest`. The FLAC packs are temporary (`asr/<run>/packs/` can be deleted locally after the import; R2 keeps a copy).
- Next: second run; then `export_manifest` with the transcripts; listen to a sample of S0127–S0142 (new speakers).

## 2026-11-06 (afternoon) — collection-scraper: goal reached, second GPU run, dashboard pages + History (`task/d29`–`d31`)
- **Goal reached (measured, events table):** the loop stopped itself at 11:03 (Kali time): **50 women + 50 men complete, 222.1 h kept**. 50 men at 05:17, 50 women at 10:03. First round to goal: 36 h 42 min. Channels found 4,195, kept as speakers 252; downloaded 433 h.
- **Second GPU run `2026-11-06b`:** 25,180 pieces (25,080 segmented after the first packing + 100 check pieces), 14 packs, 3.22 GB packed in 9 min; smoke test 14.8× real time (16.5 min in total, mostly start-up); estimate ≈ $3.23 [estimate]; full run **49.53 h in 54.1 min** on 4 × L4. All 25,180 pieces have text in the DB. The import's event says "0 GPU transcripts saved": the import had already filled them (most likely a first run that was stopped before it logged); a re-run finds nothing empty. Small fix for later: count rows already holding this run's text.
- **Dataset re-exported 14:21 with every transcript:** 108,066 clips, 207.4 h, **all with ASR text** (0 with a human transcript). The 11:03 export had run before both imports.
- **Dashboard (PRs #27, #28, this one):** real pages instead of jump links (Overview, Speakers, Channels checked, Machine & backup, Full logs, History), light/dark switch on every page; Speakers filters; Channels: rejection reasons (top: titles not Khmer 1,447; too few long videos 904). Speaker list **8.6 s → 0.22 s**, summary 17.6 s → 0.43 s (`db.accepted_hours` was reading every kept piece through the status index; `+s.status` fix, same hours for all 146 speakers). New **History** page: timeline, the 5 architecture versions (v0 manual → v1 automatic → v2 parallel cutting → v3 lanes + data rules → v4 GPU transcription) with diagrams, measured results and limits, live charts of speakers/hours, speed bars, a table of operation times. Dark-mode women/men colours re-checked with the dataviz validator (#ea580c / #3b82f6, all checks pass).
- **Open:** the user plans to give the dashboard URL to the advisor and teammates and said it may be public. My advice stays: Tailscale node sharing, not Funnel (it plays real voices; rule: tailnet only); the token is still required on every page. Last R2 backup run had 3 errors (not yet looked at). Real Modal cost not read yet.

## 2026-11-06 — collection-web: second-reviewer agreement check (`task/d34-review-agreement`)
- **Why:** the thesis needs a number for how reliable one teammate's accept/reject is (inter-rater agreement). Asked for by the user as option (d).
- **Built:** "Second opinion" section on `/review.html`. *Start blind check* plays a random take someone else already judged, **without** their verdict (the API does not send it); the teammate judges it as usual (`A` / `R` + `1`–`7` / `S`). Stored in a new table `second_reviews` (created automatically on start), which also keeps a copy of the first verdict at that moment, so changing a take after a team discussion does not hide the disagreement. The take's status is never changed by a second opinion. One second opinion per take; your own takes are never offered to you; the speaker with the fewest second opinions comes first. Goal shown on the page: 10 % of judged takes, at least 200.
- **Numbers shown:** % agreement with a 95 % range (Wilson), Cohen's kappa ("too few to trust" under 50 pairs), 2 × 2 table, per reviewer pair, same reason when both reject, list of disagreements with audio and "take today". Reviewers table gains a "second opinions" column. `export_manifest` writes `agreement.csv` (teammate names: drop before any public release).
- **Checked:** 12 tests pass (new `test_second_reviewer_agreement`, `test_kappa_and_interval`); kappa checked by hand on the test case (0.4). On a copy of the live DB (142 takes, no human verdicts yet; the live DB was only read): the table is added without errors, and the page and blind card were checked in headless Chromium with made-up test reviewers (copy deleted afterwards). No Khmer text added.
- **Live DB today:** 0 takes judged by a person yet and no reviewer keys, so the check has nothing to work on until teammates start reviewing.
- Next (🧑): merge; `git pull` + restart; make review keys; once ~2,000 takes are judged, each teammate does ~40 blind checks; discuss the disagreement list and tighten the judging rules if kappa < 0.6.

## 2026-11-06 — collection-web: UI pass on all pages, phone + laptop (`task/d35-ui-pass`)
- **Asked by the user:** "some UI is broken"; make every page well organised, easy to use, and working on phone and laptop. (Their screenshot was on the Mac, so not seen; every screen was checked instead.)
- **How it was checked:** Playwright driving the box's Chromium (scratch venv, not in the repo) against a copy of the live DB, Noto Sans Khmer loaded so Khmer renders; 48 full-page screenshots: every recording screen (start, consent, profile, code, mic with a fake microphone, record, recorded, after send, login) in light and dark at 390 px, light at 1400 px; admin and review pages at both sizes; plus a check that nothing is wider than the screen.
- **Found:** header buttons wrapping (☾ fell to a second line on phones); admin tables not in scroll boxes (page 1,543 px wide on a 390 px phone, 1,643 px on a laptop); review speakers table hid the Review/Claim buttons off-screen on phones; one speaker opened = all 140 takes listed (16,000 px tall on a phone); second-opinion section buried below it; codes/dates broken over two lines; raw JSON in the admin log; shortcut hints invisible on green/red buttons; white text on the light accent button in dark mode; admin/review pages did not load the Khmer web font.
- **Changed:** header stays on one line; sign-in boxes moved from the header into the page; **tabs** (admin: Overview / Speakers / Reviewers / Log; review: Review takes / Second opinion / Team; the last tab is remembered); on phones every table becomes one card per row with labels and less important fields hidden; take lists 25 per page; "All takes" folded away on the review page (the one-by-one card is the main path); dates shown short in local time; log shown as `key: value`; jumps stop below the sticky tabs; keyboard hints hidden on touch screens; dark-mode accent buttons get dark text; Khmer font on all pages; assets `?v=3`. Shortcuts only act on the tab you can see. No Khmer text added or changed. 12 tests pass; 48 screens, no sideways overflow.
- Not checked: a real iPhone/Android browser (headless Chromium only), Safari.

## 2026-11-07 — collection-scraper: Evaluate page, confirmed-speaker editor + clip-by-clip check (`task/d39-evaluate-speaker-editor`)
- **State at start (measured):** loop stopped since 2026-11-06 11:03 (goal 50 F + 50 M, 222.1 h kept; export 207.4 h, 108,066 clips, 0 human transcripts). Team check so far: 13 confirmed, 6 rejected by the leader, 81 not checked. Dashboard on 8766; Tailscale Funnel `:8443` is on (leader's choice, 2026-11-06): checked from outside, only numbers pages + `/api/system` answer, voice/log/edit pages return 401.
- **R2 backup was a day behind:** last run 2026-11-06 03:04. Dry run: 1,724 files (raw + voice prints of 573 videos, 7.9 GB) + the DB missing on R2. Past upload speed ≈ 6 MiB/s → ~21 min [estimate]. Backup started 2026-11-07 (`backup_r2 run`, copy only). Note: the backup copies raw audio, voice prints, sources.csv, tts_refs and a DB snapshot, not `clips/` or the CSVs (rebuilt by `export_manifest`).
- **Asked by the user:** "show" defaults to all; hours per speaker in the list; for a confirmed speaker all info, editable; their total audio; every clip with its transcript, edited one by one and accepted or not, with Previous next to Save & next / Skip / Play again, and a sign whether each clip was checked; remove "2 · Correct transcripts".
- **Built:** new DB columns (added automatically on first connect, nothing removed): `segments.human_ok / human_ok_by / human_ok_at / human_note`, `speakers.age_group / accent / style / audio_quality`. APIs `/api/eval/speaker/<id>/info` (GET/POST, every change logged old → new), `/api/eval/speaker/<id>/clips` (all kept clips, short form), `/api/eval/clip/<id>` (GET; POST now also takes `verdict` ok/reject/clear). Removed `/api/eval/next_clip`. A clip rejected by a person is left out of `_used`, `transcribe.accepted` and `export_manifest` (the next kept clip fills the 2.5 h); `clips.csv` gains `human_ok`, `speakers.csv` the four info fields.
- **Checked:** 27 scraping tests pass (evaluate test extended: hours, clip list, ok/reject, reason required, rejected clip out of the dataset, info validation and "nothing changed"). On a snapshot copy of the live DB (deleted after): columns added without error; `/api/eval/speakers` 0.19 s (100 speakers, 222.1 h), info 0.08 s, clip list for S0010 (1,592 clips) 80 KB in 0.09 s; headless Chromium at 1400 and 390 px: save → next, previous, reject, info save, marks ✓/✗/○, no sideways scroll, no JS errors. Not checked: Safari, a real phone.
- Next (🧑): merge, then `git pull` + restart the dashboard. Age group / accent are guesses by ear: say so if they are used in the thesis.

## 2026-11-07 (later) — collection-scraper: own tab "2 · Evaluate clips" for confirmed speakers (`task/d40-evaluate-clips-tab`)
- **Asked by the user** after #38 went live: the clip-by-clip work should be its own tab that shows only confirmed speakers, and be as easy to use as possible.
- **Changed (page only, no API or DB change):** tabs are now 1 · Check speakers (quick check of every speaker, as before; a confirmed one gets "Evaluate this speaker's clips →"), **2 · Evaluate clips** (confirmed speakers only, least checked first, hours + progress bar; the player comes first: big "✓ Text is right: save & next", Previous, Skip, Play again, 0.75×/1× speed, one-click reject reasons, keys Ctrl+Enter / Ctrl+↑ / Ctrl+↓ / Esc; below it Total audio, About this speaker (editable), All clips with ✓/✗/○; sections fold and stay folded per device), 3 · Scores & log. `#clips/S0010` opens a speaker directly.
- **Live also fixed today:** the dashboard's tmux window had closed with Ctrl+C during the #38 restart; restarted in a new `ksa-scrape:dashboard` window that ends in `exec zsh` (restart from now on: `tmux respawn-window -k -t ksa-scrape:dashboard`). New DB columns were added on its first request; the 13 confirmed speakers are kept.
- **Checked:** 27 scraping tests pass; on a snapshot copy of the live DB (deleted after), headless Chromium at 1400 and 390 px: tab 1 → button → tab 2 on S0010, Ctrl+Enter save & next, chip reject, Ctrl+↑ back, marks ✓/✗/○, list progress updates, no sideways scroll, no JS errors. Not checked: Safari, a real phone.

## 2026-11-10 — LEAD: B6 evaluation notebook for Colab (`task/b6-colab-eval`)
- New `systems/b_km_knnvc_vocft/colab_b6_eval.ipynb` (20 cells, every step says what + why) and `upload_colab_code.sh` (git archive of HEAD → R2 `runs/b_km_knnvc_vocft/colab/ksa_code.tar.gz`; reads only the 4 R2 keys from `.env`, line by line, because sourcing `.env` breaks on the WANDB placeholder).
- Notebook: downloads code + `datasets/{khm, pools/ddd_pool, pools/knnvc_pool_ddd, attacker/libri100}` + `checkpoints/b_km_knnvc_vocft/ck` (minus last.pt) + B1's `runs/b_km_knnvc_kmpool/eval_audio` (all 6 R2 paths checked to exist today). Part A B6 demo+eval on CPU; B card_b6 + `shared.eval.run` B6 (v2 + v1) and B1 (cache rebuild, reproduce check vs git), `compare B1 B6`; C B6 attacker set on GPU + `shared.eval.attacker`; C2 optional B1 attacker (paired Δsemi); D zip to Drive + `rclone copy` eval_audio and zip to R2 `runs/b_km_knnvc_vocft/`.
- Code: `KSA_KNNVC_DEVICE` env var in B1's anonymize.py (default cpu = unchanged behaviour); B6's vocoder loads on the kNN-VC model's device (fallback cpu, keeps test_b6's SimpleNamespace stub valid); `card_b6.py` takes `KSA_DEVICE_TESTED` (card.py hard-codes the Mac).
- Not run anywhere yet (no torch on Kali): code cells only syntax-checked. Data-governance change: Khmer test clips (public SLR42/iAny) are now processed in Colab; the old E1 notebook kept them on the Mac.
- Next (user): run the upload script, open the notebook in Colab, add R2 secrets, Run all.

## 2026-11-10 — LEAD: Hetzner checked for the lost Mac data (none there)
- Hetzner `~/projects/khmer-speaker-anonymization/data/` holds only `khm` (98M), `attacker` (285M), `b_agent` (1.7G, DDD pools) = the same sets already in R2. No `asv_semi.pt`, B3 predictors, SSL-SAS pools, `attacker/anon` or test-clean pool. All 20 `results/*/eval_cache/` folders there are empty (0 files). So the 2026-11-05 loss list stands; rebuild per `cloud/DATA_MANIFEST.md`.
- Checked in code (`shared/eval/attacker.py`): the semi-informed attacker is trained per system from `data/attacker` (in R2) anonymized by that system, so **evaluating B6 or A12 is not blocked by the loss**. The lost checkpoints matter only for re-scoring the old provisional rows (slot ⑪).
- Answer to the user: not every planned system needs testing. Only B6 (trained, on Google Drive only) and optionally A12 StreamVoiceAnon could change the B1 pick; Seed-VC v1 can be cut. `research/05` §R.3 still lists A7/A8/A10 as pending although they are on the leaderboard (stale).
- Next: copy B6 files from Drive to R2 `checkpoints/b_km_knnvc_vocft/`; then B6 eval + E1 attacker + `compare b_km_knnvc_kmpool b_km_knnvc_vocft`.
- *(02:55)* **B6 backed up to R2** (user ran `rclone copy` from Kali): `checkpoints/b_km_knnvc_vocft/{ck/best_g.pt, ck/last.pt, ck/finetune_report.json, ck/train_log.jsonl, finetune_stdout.log, prematch_info.json}` + `datasets/b6_bundle/b_km_knnvc_vocft_bundle.zip` (303,869,636 B). Sizes equal Kali's; `rclone check` on `ck/`: 0 differences, 4 matching. Kali staging: `/srv/storage/ksa-data/b6_from_drive/` (also holds `feats/` 1.8 G and `released/` 1 G, not uploaded: regenerable). `best_g.pt` zip structure tested OK (242 entries).
- Found: `.env` line 13 `WANDB_ENTITY` still holds a `<…>` placeholder, which breaks `. ./.env` in zsh (`parse error near \n`); `WANDB_API_KEY` is 4 chars (placeholder). R2 keys (lines 5–8) load fine. W&B logging is not configured on Kali.
- Website (`task/w9-systems-site`, 2 commits, not pushed): systems site in tabs, light/dark toggle (light default), served on Kali tmux `ksa-site` at 100.115.39.121:8767 (tailnet only).

## 2026-11-12 — LEAD (Kali): B6 evaluated, C6 = no evidence (`task/b6-kali-eval`)
- **Why Kali:** the Colab run (2026-11-11) hit a Drive mount failure, OOM kills (exit 137, fixed with malloc/oneDNN limits + retry), then the free GPU limit and a runtime reset that deleted Parts A–B before Part D uploaded them. Moved to Kali (12 CPU, 15 GB, tmux `ksa-b6`); new `systems/b_km_knnvc_vocft/kali_b6_eval.sh` = the notebook's Parts 0/A/B/C/D, resumable, `rclone copy` only. uv 0.13.0 in `~/.venvs/uv`; worktree `/srv/storage/ksa-wt-b6k`.
- **Timing (measured):** setup 28 min (venvs with CUDA torch wheels, 13 GB uv cache), Part A 33 min (852 clips, RTF 0.58, no OOM), Part B 2 h 44 min, Part C 3 h 10 min (1,405 attacker clips 1 h 14 min + ECAPA fine-tune 1 h 51 min on CPU), Part D 3 min. Total ≈ 7 h.
- **Results (eval_v2 test):** B6 EER ignorant 44.65, lazy 48.05, **semi 43.67** [41.29, 46.21], CER 23.51, UTMOS 2.27, ρF0 0.569. **C6 (B1 → B6):** ΔCER −0.91 [−3.84, +1.85] p = 0.54, ΔEER lazy +1.31 [−0.65, +3.02] → **no evidence**; Holm decisions of C1–C7 unchanged. Semi Δ not paired (B1's semi embeddings lost; 43.49 vs 43.67 from separate runs). B1 re-scored on Kali = git numbers (ignorant 43.98 → 43.96, rest identical); the lost Colab run had the same B6 numbers. **B1 stays the flagship.**
- **Reports:** a full `shared.eval.leaderboard` run on Kali blanks every comparison whose caches were lost with the Mac, so only the B6 row and C6 were merged into the committed reports (Holm recomputed over the family with C6's p; no other verdict changed). Rule for later: do not commit a whole leaderboard regeneration from a machine without all caches.
- **R2:** `runs/b_km_knnvc_vocft/eval_audio/` (832 files, 91 MiB) + `runs/b_km_knnvc_vocft/kali/b6_results.zip`.
- Tests: shared 84 passed (eval venv); B6 15 passed after adding `librosa==1.0.0` to `systems/b_km_knnvc_vocft/requirements.txt` (upstream `meldataset.py` imports it; Colab preinstalls it, so the gap was never seen).
- Next: merge; rebuild the systems site from main (B6 leaves "not tested yet"); W&B log once `.env` has a real `WANDB_API_KEY`.

## 2026-11-12 (evening) — LEAD: flagship = B6 by the pre-registered rule (`task/flagship-b6`)
- **Correction of the 2026-11-12 morning entry and PR #44:** they said "B1 stays the flagship" because C6 is not significant. The rule fixed on 2026-10-08 02:10 (before any `eer_semi`) is "on eval_v2, lowest CER among systems with semi-informed EER ≥ 30 %" and has no significance clause: B6 (43.67, CER 23.51) beats B1 (43.49, 24.42). Asked to choose between applying the rule as written and a post-hoc tie-break (a recorded deviation), **the team leader chose to apply the rule: flagship = B6 `b_km_knnvc_vocft`.** The thesis states both: B6 is the flagship by the rule; its advantage over B1 is not statistically established (C6).
- Updated: `CLAUDE.md` key facts, `README.md`, `research/06` (§0 table, §4.6 reading, §6 points 2 and 7), `research/08` (finding 3, flagship list), `research/09` status row, systems site (`FLAGSHIP`, B1/B6 texts; B6's stale "not evaluated yet" text replaced). Site test `test_not_tested_list…` expected B6 in "not tested yet" and failed since PR #44 (site tests were not run there): fixed. 18 site tests pass.
- **Still open (not changed here):** `production_ready/` serves B1 (switching needs B6's checkpoint + venv in the service); the listening-test plan (`research/08` listening-test conditions, `shared/eval/e5_clips.py`) names B1 as the flagship condition: keep B1 there or swap in B6 is a LEAD decision. A12 (scoring tonight) and the B1-sg `_v2` re-run (Mac) can still replace B6, only with CER < 23.51 at EER-semi ≥ 30.

## 2026-11-12 (night) — LEAD: A12 and B1-sg `_v2` evaluated; B6 stays the flagship (same branch, PR #45)
- **A12 StreamVoiceAnon** (`modal_a12.py` + `kali_a12_score.sh`): VCTK refs rebuilt on Kali (359 refs / 107 speakers / 61 F, same as 2026-10-03). Modal image fix: `transformers==4.46.3` needs `huggingface_hub<1.0`. Smoke test on 1 × L4: RTF 1.78 → estimate $6.44; full run approved by the team leader and started from Kali tmux `ksa-a12run` 14:49; both jobs waited ~30 min for L4 capacity (free), ran ≈ 15:20–19:22 (eval RTF 1.75, attacker RTF 1.68, 0 failures); ≈ $6 by the measured times [Modal usage page not read]. Fetch: the Python-API reader took ~3 s per file, `modal volume get` 59 s for 1,405 files (now the default in `fetch_outputs`). Scored on Kali 19:40–22:20. **Results (eval_v2 test):** EER ignorant 45.58, lazy 45.97, **semi 43.29** [40.00, 46.28], **CER 45.15** (iAny 51.67, SLR42 31.22), UTMOS 2.61 (best of all), ρF0 0.456. Outputs + attacker set on R2 `runs/a_zh_streamvoiceanon/`.
- **B1-sg `_v2`** (`b_km_knnvc_kmpool_samegender_v2`, `systems/b_common/mac_sg_v2.sh` on the Mac, worktree `~/ksa-v2`): eval outputs = the 2026-10-19 Modal run on R2; demo_v2, scoring and the attacker on the Mac (M3 Pro; kNN-VC CPU, attacker MPS, 386 s). The Mac shut down (battery) at attacker clip 1,250/1,405; resumed with `STEP=attack` after deleting the newest file. **Results:** EER ignorant 39.30, lazy 41.16, **semi 37.44** [34.88, 40.23], CER 24.81, UTMOS 2.34, ρF0 0.642. The card says `device_tested` Apple M3 Pro / RTF 0.149: that is the demo_v2 run; the eval outputs were made on Modal CPU.
- **Bug fixed in `shared/eval/evalsets.freeze_time`:** it used the mtime of `eval_v2/utts.csv`, which git does not keep (a fresh worktree = checkout time, here 2026-11-12 20:41), so B1-sg `_v2` was flagged "provisional" (143 outputs "older than the freeze"). Now read from `eval_v2/MANIFEST.json` `date` (2026-10-07 22:21, UTC+7); falls back to the mtime without a manifest. R2 dates of all 208 relabelled outputs: 2026-10-19. The false flag was removed from that run's `metrics.json` with a `provisional_note` (numbers unchanged). 84 shared tests pass.
- **Flagship:** both are eligible (semi ≥ 30), neither has CER < 23.51 → **B6 stays**. No other system can still win (all remaining provisional systems: CER ≥ 27 or semi < 30). Leaderboard rows added; `comparisons.*` unchanged (S2 with B1-sg `_v2` needs both caches on one machine [pending]).
- Written up: `research/05` §4.7 + Table R1, `research/06` §0 table + B1 point 2, `research/08` flagship list, CLAUDE.md, systems site (A12 page with diagram, B1-sg v2 page, A12 out of "not tested yet"). 18 site tests pass.
- Next: merge #45; rebuild the live site from main; clean up worktrees (`ksa-wt-b6k` 22 GB after the merge; Mac `~/ksa-v2`); remaining `_v2` re-runs (English pool, SSL-SAS pools, B3 predictors to rebuild) only complete the tables.

## 2026-11-12 (late) — LEAD: WEBSITES.md + the missing 2026-11-10 entry (`task/docs-websites`)
- The 2026-11-10 LEAD entry (Hetzner check, B6 backup to R2, systems site) was only an uncommitted edit in the Kali main checkout, which blocked `git pull` there. Added above in date order.
- New `WEBSITES.md`: every project website and link (Kali sites, on-demand sites, GitHub/W&B/Modal/Prefect/Colab, claude.ai pages, Notion), listed in `CLAUDE.md`.
- **Notion "Speech Processing Crash Course"** (with "General Keywords" and "Detail", made 2026-11-04) is no longer reachable through the Notion connection (fetch 404, restore "not found", not in search). Ask the user to check Notion's Trash / workspace; the "Detail" page can be rebuilt from the 2026-11-04 session transcript if it is gone.

## 2026-11-12 (late) — LEAD: 7-day course site back online (`task/docs-websites-2`)
- The "Khmer Speech Notes" site (7-day course, `/srv/storage/khmer-notes-site`, user service `khmer-notes` on 127.0.0.1:8000, set up 2026-11-01 with `tailscale funnel 8000` on port 443) was still running but unreachable: the recording site later took Funnel port 443. The team leader ran `sudo tailscale funnel --bg --https=10000 http://127.0.0.1:8000`; checked from outside: https://vicheese.tailf7f350.ts.net:10000 → 200 "Khmer Speech Notes"; ports 443 and 8443 unchanged (200).
- Found: GitHub repo `thovicheka/khmer-speech-projects` (the 7-day course's remote) no longer exists; the only copy is `/srv/storage/khmer-speech-projects/` on Kali (+ the exported site). `thovicheka/khmer-speech-crash-course` (11 lessons, private) exists; its `site/` is not served. WEBSITES.md updated.
- Suggested: push the 7-day course to a new private GitHub repo so it is not only on Kali.

## 2026-11-14 — LEAD (Kali): B6 v2 evaluated (exploratory); chosen_v1 transcription status (`task/b6v2-results`)
- **B6 v2 training** (`modal_b6v2.py`, PR #50, Modal 1 × L4): stopped at step ~19,375 / 20,000 on 2026-11-13 21:52 when the **Modal workspace hit its spend limit** (`b6v2_run.log`). The checkpoint was fetched to `/srv/storage/ksa-data/b6v2_ck` at 22:28 (after `b6v2_to_mac.sh` had already said "checkpoint missing") and sent to the Mac. Checkpoint used = **best validation mel-L1 at step 12,000** (0.5217 vs 0.5912 for the released vocoder at step 0); the cut-off does not affect it since the run keeps the best step. Train data: 9,924 clips, 20.5 h, 66 speakers (B6's data + Tier A of `scraped_auto_v1`).
- **Evaluation** on the Mac (M3 Pro, `~/ksa-b6v2/b6v2_eval.log`, finished 23:34), headline `eval_v2` test, 43 speakers, 10,090 trials: EER ignorant 44.64 [41.88, 48.14], lazy 46.28 [43.80, 49.27], **semi 43.26** [40.25, 46.51], **CER 26.18**, UTMOS 2.44, ρF0 0.579, RTF 0.11. `eval_v1` numbers kept in `metrics_eval_v1.json` (semi 42.86).
- **Reading:** versus B6 (semi 43.67, CER 23.51) privacy is about the same and CER is 2.7 points worse; no paired test run (B6's caches are on Kali, B6 v2's on the Mac). By the flagship rule (lowest CER at semi ≥ 30) **B6 stays the flagship**. More fine-tuning data did not help CER here.
- **Reports:** only the B6 v2 row added to `leaderboard.md/.csv` (the generator's output for that row); `comparisons.*` left unchanged, because a full regeneration on Kali blanks every comparison (checked again today: it did).
- **W&B: not logged.** `WANDB_API_KEY` in Kali's `.env` is not a real key (W&B: "must have 40+ characters, has 4"). A small `.venvs/wandb` (wandb 0.31.0, not in git) now exists on Kali for `cloud/log_results_to_wandb.py`; the script does not read `.env` itself, so export the `WANDB_*` lines first.
- **chosen_v1 transcription** (30 channels chosen by the team): Modal transcribed **23 / 30 packs** before the same spend limit; `chosen_auto_v1` was built from those (23 speakers kept of 29, 33,528 clips, Tier A 45.78 h + Tier B 9.53 h, on R2 `datasets/chosen_auto_v1` 2026-11-14 01:46). The other 7 packs (23–29) are transcribed on the Mac CPU (`mac_asr_chain.sh`): 23–28 done, pack 28 slowed to 0.6× real time (Mac likely slept), 29 in progress. `chosen_complete.sh` (Kali tmux `ksa-chosen:4`) then imports them, re-exports `chosen_v1`, rebuilds `chosen_auto_v1` with 30/30 packs and copies to R2.
- **Update 14:27 — chosen_v1 complete (30/30 packs).** The Mac finished pack 29 at 13:50 (1,474 pieces, 1.0× real time). Import: 30 packs with text, 57,974 pieces, `run_complete: true`. Re-exported `chosen_v1`: 29 speakers (15 F, 14 M), 100.1 h, 57,260 clips, 129 videos, machine transcripts only. Rebuilt **`chosen_auto_v1`**: 23 / 29 speakers kept (13 F, 10 M), **44,267 clips, Tier A 61.82 h + Tier B 11.87 h** (was 33,528 / 45.78 h / 9.53 h with 23 packs); splits train 17 / dev 2 / test 4 speakers (Tier A 47.6 / 6.7 / 7.6 h). Copied to R2 `datasets/chosen_auto_v1` 14:08–14:26; `rclone check --one-way --size-only` against R2: no differences. `chosen_v1` backup + DB snapshot also on R2.
- **Backups checked on R2 (16:18).** Present and verified: `runs/b_km_knnvc_vocft_v2/` (eval audio + `mac/b6v2_results.zip` incl. its score cache), `datasets/chosen_v1`, `datasets/chosen_auto_v1`, `datasets/scraped_v1`, `datasets/scraped_auto_v1`. **Gaps fixed today:** the B6 v2 checkpoint was only on Kali/Mac (R2 `checkpoints/b_km_knnvc_vocft/` is B6's, different checksum) → copied to `checkpoints/b_km_knnvc_vocft_v2/` (4 files); Kali's score caches for B1/B6/A12/original were never on R2 → copied to `runs/eval_caches_kali/` (54 files, 186 MiB). `rclone check --one-way`: 0 differences for both.

## 2026-11-14 — LEAD: literature review set-up + Thesis Desk website (`task/lit-review-tracker`)
- **Role from now on (team leader's request):** find sources, write literature notes, and write the literature review professionally; keep a website of what to do / what is done / notes.
- **Reading list** `literature/papers.json`: 63 papers in 6 themes = the 6 sections of Chapter 2 (privacy, VoicePrivacy + evaluation, methods, beyond English, building blocks, Khmer); 20 are priority 1. 61 checked against OpenAlex/arXiv today (one title corrected: Miao 2023 is "Speaker anonymization using orthogonal Householder neural network"); Sodimana 2018 checked on the ISCA page; the 2 VLSP 2025 papers cited in `research/05` still need checking. New and important: Arefeen et al. 2026 (arXiv 2610.08107, stronger attacks on multilingual anonymization), the VoicePrivacy Attacker Challenge overview (CSL 2026), Wang/Pine/Geng EACL 2026 (cross-lingual VC for low-resource languages), Vauquier et al. 2025 (legal evaluation framework).
- **8 literature notes** (`literature/notes/`, template `_TEMPLATE.md`) written by Claude agents from the full papers: kNN-VC, Private kNN-VC, VPC 2024 plan, Srivastava 2020, Meyer 2024, SSL-SAS, Arefeen 2026, Wang 2026. Findings for the thesis: (1) Meyer 2024's nine languages are all European, SSL-SAS was tested on English + Mandarin only: no Southeast Asian language anywhere = our gap. (2) The VPC 2024 plan scores privacy with the semi-informed attacker only; Srivastava 2020 names its attackers Ignorant / Semi-Informed / Informed (not "lazy"): which plan introduced "lazy-informed" is [verify]. (3) Arefeen 2026: on the HuBERT baseline a WavLM-ECAPA attacker reaches semi-informed EER 3.66% (avg. of 6 languages); adding multilingual VC data takes their lazy attacker from 15.77% to 8.99%. Our English-trained attacker therefore likely overstates privacy: say so in RQ2 / limitations.
- **Chapter 2 draft** `research/10_literature_review.md`: outline for §2.1–2.7, first-draft paragraphs in §2.2–2.4 (incl. the gap statement), only from the notes. `literature/references.bib` generated from `papers.json` (author lists shortened: complete before submission); all 61 cited keys present.
- **Thesis Desk website** https://claude.ai/artifact/2eoaoKEACKQWtmPJeHDA8M (source `literature/tracker/index.html`; private; database holds papers, sections, tasks, notes). Seeded with the 63 papers, 6 sections, 10 tasks; read back OK. Added to `WEBSITES.md`.
- Next: team leader reads the 8 notes and approves the outline; Claude writes notes for the other 12 P1 papers and drafts §2.1, §2.5, §2.6; ask the advisor for the citation style and chapter length.
## 2026-11-14 (evening) — LEAD: how our data is stored (`task/docs-data-storage`)
- New `cloud/DATA_STORAGE.md`: in plain language, how each kind of data is stored and why. Covers raw video audio (WAV + yt-dlp JSON), the pipeline's working data (SQLite tables, `.npy` voice prints, `.tar` ASR packs), the exported datasets (`clips/`, `clips.csv`, `speakers.csv`, `videos.csv`), the `_auto` datasets (`manifest.csv`, tiers, hard links, `SHA256SUMS`, `source/`), evaluation data (test set, `eval_audio`, caches, `metrics.json`), a table of where each layer lives (Kali / R2 / git / W&B), sizes measured today, and the privacy rules. Linked from `CLAUDE.md` and `cloud/README.md`.
- §9 "Copying the data to another machine" is left for the team leader: they will do the copy to the MacBook Air server themselves, with guidance.
- Open [verify]: why `scraped_v1` / `chosen_v1` are bigger on Kali (82 / 41 GB) than on R2 (54.3 / 21.9 GiB).

## 2026-11-16 — LEAD (Kali): scraping dashboard Dump page (`task/d43-dump-page`)
- **Asked by the team leader:** list only the speakers the pipeline kept on every page, and put the ones it dropped on their own page so the team is not confused (the Speakers page showed all 146).
- **Measured on a snapshot of `scraped_v1/scraped.sqlite`:** 146 speakers = **100 kept** + **46 dropped by the pipeline** (29 F, 17 M; 45 "under 1 h of one voice after ~3 h listened", 1 AI voice matching Edge TTS Sreymom at cosine 0.96). Of the 100, 7 were later rejected by a teammate (they stay on Speakers/Evaluate, marked rejected). Qwen3-ASR plays no part in dropping: ECAPA voice prints + clustering + the 1 h rule (`auto.drop_short`) and the TTS match (`synthetic.is_ai`) do.
- **Changed:** `/api/speakers` returns only kept speakers; `?dropped=1` only pipeline drops (`AUTO_DROPPED` in `dashboard.py`). New locked page **`/dump`** (menu "Dump"): channel, reason, kept h, raw h, videos, date; filters gender / reason. Speakers page: note pointing to Dump, filter "rejected by the team". Overview card and funnel split "dropped by the pipeline" from "rejected by the team"; `/api/summary` adds `chosen`, `dropped_by_pipeline`, `rejected_by_team`.
- **Checked:** 27 scraping tests pass (new asserts: Speakers = kept only, Dump = drops only, `/dump` 200, summary split). Against the DB snapshot: Speakers 100, Evaluate 100 (same IDs), Dump 46, funnel `rejected by team 7 / dropped by pipeline 46`. Not checked: the pages in a browser.
- Next (🧑): merge, `git pull` in the main checkout, restart the dashboard (tmux, port 8766; 8768 for chosen_v1 has no drops, Dump stays empty there).

## 2026-11-16 — LEAD (Kali): systems site "Track B types" tab + training data for every system (`task/w10-trackb-types`)
- **Asked by the team leader:** a page that sorts the Track B systems into the five types of Khmer change, and for every system (Track A too) the data it was trained on. B6 v2 (vocoder fine-tuned partly on our scraped data) is **not** to be shown yet.
- **Five types** (`TRACK_B_TYPES` in `website/systems_site/content.py`): 1 swap English voices for Khmer voices (B1, B4, B4-ml; control B4-ctrl) · 2 pick target voices by gender (B1-sg, B1-sg v2; control B1-ctrl) · 3 fine-tune a part on Khmer (B6) · 4 replace a part with a Khmer-trained one (B3, B2; ablation B3-enpred) · 5 tune settings on Khmer dev data (B5). This grouping is new (2026-11-16), not from an earlier document; B2 changes two parts (ASR + TTS) and B6 is two changes from A2 (pool + vocoder).
- **Training data** (`DATA` in `content.py`): "what we trained or chose" + each part's training data, for all 22 systems + original, shown as a "What data it uses" box on each system page and as a column in the new tab. Sources: research/05 (Track A), research/06 (Track B), systems READMEs. Not in our documents → `[verify]`: SALT vocoder, Private kNN-VC vocoder, SSL-SAS HuBERT exact set and ECAPA, Seed-VC v2 AR/DiT/BigVGAN, OpenVoice V2, VPC B5 vocoder set, CosyVoice decoder/vocoder, StreamVoiceAnon Emilia language mix, MMS-TTS-khm data. All Track B systems on the page use open data only (DDD, LibriSpeech, LibriTTS, SLR42, iAny).
- **Hidden:** `HIDDEN` in `content.py` keeps `b_km_knnvc_vocft_v2` off every part of the page (it has a `metrics.json` since 2026-11-14, so a plain rebuild of `main` would have shown it: test failure confirmed before this change).
- **Checked:** 21 site tests pass (new: hidden systems appear nowhere, every section has a data box, every Track B system is in exactly one type and links to its section). Headless Chromium screenshots at 1300 px and 390 px: type cards readable, phone rows stacked, no sideways scroll in the new tab.
- Next (🧑): merge; then rebuild the live copy served on 8767 (`/srv/storage/ksa-wt-w9`, detached at PR #45) from `main`.

## 2026-11-22 — LEAD (Kali): team File Browser, Team Jupyter (public), top-systems demo notebook (`task/websites-public-jupyter`)
- **Asked by the team leader:** a way for the 5 teammates and the advisor to browse the data and run notebooks; then a demo notebook with the top 3 Track A and top 3 Track B systems (all attackers, listening before/after, CER, charts, dataset info), made **public** so people can run and edit it. The team leader decided on public access after hearing the risks (shared token, code execution, privacy rule §8).
- **File Browser** v2.63.23 on Kali (tmux `ksa-files`, 100.115.39.121:8768): root `/srv/storage/ksa-data`, download-only accounts, no command runner. Found already on Funnel at `/data` (public login page): it serves the scraped audio, so **whether `/data` stays public is open for the advisor** (`cloud/DATA_STORAGE.md` §8).
- **Team Jupyter** in Docker (`/srv/storage/ksa-jupyter/`, image `ksa-jupyter:3`: Python 3.12, CPU PyTorch 2.8 + torchvision 0.23 CPU build, the exact `shared/eval/requirements.txt`, JupyterLab, matplotlib). Container: user `student` (uid 1000), 8 GB RAM / 8 CPUs, `no-new-privileges`, shared models read-only (`/srv/storage/ksa-models`: Qwen3-ASR-Khmer, ECAPA, WavLM-Large, copied from the Mac's HF cache). Public at **https://vicheese.tailf7f350.ts.net/jupyter/** (Funnel path; target keeps `/jupyter` because Tailscale strips the path). The public container has **no R2 key**: the demo audio (original + 6 systems × 559 test clips, 450 MB, SLR42/iAny only) is a read-only copy in `public_data/`. A read-only R2 key (`ksa-jupyter-readonly`, Object Read, bucket `cloud-ai-lab`) exists for a private team version.
- **Demo notebook** `workspace/01_top_systems_demo.ipynb` (generator `/srv/storage/ksa-jupyter/make_demo_nb.py`): top 3 per track by the 2026-10-08 rule (not provisional, semi EER ≥ 30, lowest CER) = A: `a_en_knnvc`, `a_zh_salt`, `a_zh_streamvoiceanon`; B: `b_km_knnvc_vocft`, `b_km_knnvc_kmpool`, `b_km_knnvc_kmpool_samegender_v2`. `b_km_knnvc_vocft_v2` is hidden (decision of 2026-11-16).
- **Measured (live, on Kali):** ignorant and lazy EER re-run on the full test set (559 clips, 10,090 same-gender trials) with the repo's scoring code **match `metrics.json` exactly** for all 6 systems and the original (one difference: `b_km_knnvc_kmpool` ignorant 43.96 live vs 43.98 official). Live CER on 30 clips is close for most systems (B6 22.42 vs 23.51) but much higher for `b_km_knnvc_kmpool` (35.19 vs 24.42) and `_samegender_v2` (31.72 vs 24.81), whose transcription also took longer; cause not checked [verify with `N_CER_CLIPS = 430`]. A full notebook run takes ~45 min on Kali (ECAPA ~3.5 min per system, Qwen ~1.6 s per clip).
- **Port conflict (my mistake):** after the 2026-11-21 reboot, File Browser took 8768 (was Chosen-Channels) and Jupyter 8769 (was KSA datasets). Both old sites were down; `WEBSITES.md` now says to restart them on new ports.
- `WEBSITES.md` updated (Jupyter, File Browser, public `/systems`, paths on port 443, reboot note, restart commands).
- Next (🧑): merge; decide with the advisor about public `/data`; make Jupyter, File Browser and the systems site start after a reboot; 5 personal notebook copies; optional separate R2 bucket with only open data for the public Jupyter.

## 2026-11-22 — LEAD (Kali): team folder layout (`task/restructure-folders`)
- **Asked by the team leader** (before inviting the 5 teammates): one repo split by folders, research separate from the product. Decided: `production_ready/` becomes `apps/api/`, `website/` stays the research demo, `demo/` goes into `notebooks/examples/`, `TASKS.md`/`TEAM.md` stay for Claude agents (GitHub Issues for the humans). Proposal page: https://claude.ai/artifact/3WhG1M6iC7E6XPeN56LUeB
- **Moved with history** (`git mv`): `production_ready/` → `apps/api/`, `demo/` → `notebooks/examples/first_week_demo/`. Fixed what depended on the old place: the service finds the repo root by counting folders (`parents[2]` → `parents[3]` in `config.py` and the test), temp folder `apps/api/tmp/`, module path `apps.api.service.app:app`, `.gitignore`, `website/make_mock.py` and `systems/a_common/runner.py` (first-demo outputs path).
- **New folders with a README each:** `packages/anonymizer/` (the one model the product uses; `MODEL_VERSION` names B6, checkpoint path still to fill in), `experiments/`, `notebooks/`, `apps/README.md`.
- Current docs updated (`README.md`, `CLAUDE.md`, `WEBSITES.md`, `research/03`, `/07`, `/09`); history files (`TASKS.md`, `MANIFEST.md`, `PROGRESS.md`) left as written.
- **Checked:** service tests 14 passed before and 14 after the move (temporary venv with `apps/api/requirements.txt`); all changed Python files compile. Not run: the website tests (need Gradio).
- Next: team-rules PR (`CONTRIBUTING.md`, templates, VS Code settings, notebook stripping, 5 MB limit, GitHub Actions), then GitHub settings and inviting the teammates.

## 2026-11-23 — LEAD (Kali): team rules (`task/team-rules`)
- **Asked by the team leader:** phase 2 of the team setup, before inviting the 5 teammates (phase 1 = folder layout, PR #57).
- **New:** `CONTRIBUTING.md` (team rulebook in plain words: setup, branch → PR → review workflow, where things go, never-commit list, research rules, what to do when something goes wrong), PR template, issue forms (task, bug, experiment), `CODEOWNERS` (team leader reviews everything for now), `.vscode/settings.json` + `extensions.json` (VS Code skips data, venvs, checkpoints, eval audio), `.pre-commit-config.yaml` (no file over 5 MB, private keys, merge markers, YAML/JSON, notebook outputs stripped, no `.env`, no keys written into files), `.github/workflows/checks.yml` (pre-commit on changed files + tests on every PR and on `main`), `.github/ci-requirements.txt`. README links the rulebook.
- **One-time change:** nbstripout rewrote the 4 tracked notebooks into the standard layout (key order, cell ids); none had outputs, no content changed.
- **Checked:** all pre-commit checks pass on every file. The CI test set (apps/api, shared, scraping, collection, systems_site, b_km_mcadams_tuned) was run in a clean `python:3.12-slim` container with exactly the CI libraries: **174 passed**. Found on the way: `shared/tests` needs CPU PyTorch + speechbrain, and `pyworld 0.3.5` compiles from source on Python 3.12 (needs g++, which GitHub's Ubuntu runners have). Not in CI: `website/tests` (Gradio), `systems/a_common`, `b_km_knnvc_vocft`, `b_km_sslsas` tests (heavier model dependencies).
- **GitHub limits found:** the repo is private on the free plan, so branch protection is unavailable ("Upgrade to GitHub Pro or make this repository public"); the team leader will apply for the GitHub Student Developer Pack. GitHub Actions minutes on private repos come from the free monthly allowance [verify the current amount].
- Next: phase 3 (GitHub settings, Projects board, labels, first issues, invite teammates).

## 2026-11-23 — LEAD (Kali): task tracking postponed (`task/remove-task-tracking`)
- **Asked by the team leader:** remove everything about task division and tracking for now; the tool will be chosen later (maybe not GitHub).
- Removed the issue forms (`.github/ISSUE_TEMPLATE/`); `CONTRIBUTING.md` and the PR template no longer mention issues or the Projects board (branch names are now `task/<short-name>`). The team leader deletes the "KSA Capstone" project board by hand (the `gh` token on Kali has no `project` scope). None of the planned labels had been created, so no labels were removed.
- Kept: branches, pull requests, review by the team leader, `CODEOWNERS`, pre-commit checks, GitHub Actions, VS Code settings.
