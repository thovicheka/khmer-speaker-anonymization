# 02 — Requirements Analysis: Khmer Speaker Anonymization

*Date: 2026-10-01 · Project window: Oct 1 – Oct 31, 2026 · Advisor: Mr. HIM Soklong (CADT/IDRI)*
*Companion to `06_anonymization_project_plan.md`. Facts marked ✔ were verified on 2026-10-01; **[verify]** = still open; **[estimate]** = author's planning estimate.*

---

## 1. Scope

### 1.1 Goal (from the advisor's brief)
Develop and evaluate a voice-anonymization pipeline that **conceals speaker identity** while **preserving intelligibility, linguistic content and naturalness** in spoken Khmer. Privacy is measured with speaker-verification **EER**, following the VoicePrivacy methodology.

### 1.2 In scope
- Applying and adapting **existing** anonymization systems to Khmer (McAdams, kNN-VC, Private kNN-VC, SSL-SAS; optionally a zero-shot VC model).
- **One Khmer-specific adaptation** (target pool, duration anonymization, or vocoder fine-tuning).
- A **Khmer evaluation protocol**: speaker splits, trial lists, attacker models, metrics.
- A small human listening test, a demo, and the thesis.

### 1.3 Out of scope (explicitly, to protect the 1-month timeline)
- Training a new anonymization architecture from scratch.
- Emotion preservation measured with a Khmer emotion model (none exists; listed as a limitation).
- Real-time / streaming anonymization (optional mention only).
- Multi-speaker recordings (conversations). Input is one speaker per utterance.
- Attacks beyond the VoicePrivacy attacker model (e.g., voice-reconstruction or inversion attacks). Future work.

### 1.4 Use cases (they drive the requirements)
| ID | Use case | What matters most |
|---|---|---|
| UC1 | Sharing Khmer speech datasets for research (e.g., ASR corpora) | content preserved (low CER) + strong privacy |
| UC2 | Public-service recordings (call centers, hotlines) stored or shared for analysis | strongest privacy; naturalness secondary |
| UC3 | Anonymized data used to **train** downstream Khmer ASR | content + acoustic realism (stretch experiment) |

---

## 2. Threat model (privacy requirements)

The attacker has anonymized speech from a speaker and tries to link it to that person's known (enrollment) voice with an automatic speaker-verification (ASV) system.

| Attacker level | Enrollment audio | Trial audio | Attacker's ASV model | Required? |
|---|---|---|---|---|
| **Ignorant** | original | anonymized | pretrained ECAPA (VoxCeleb) | ✅ must report |
| **Lazy-informed** | anonymized (same system) | anonymized | pretrained ECAPA | ✅ must report |
| **Semi-informed** (VPC standard, strongest) | anonymized | anonymized | ECAPA **fine-tuned on anonymized training speakers** | ✅ must report (primary privacy number) |

Higher EER means more privacy; 50% is chance level. VPC 2024 used an ECAPA-TDNN attacker trained on anonymized LibriSpeech-360 ([eval plan](https://arxiv.org/pdf/2404.02677)).

---

## 3. Functional requirements (the pipeline)

| ID | Requirement | Priority |
|---|---|---|
| FR-1 | Take a Khmer utterance (WAV/FLAC, any sample rate) and output an anonymized WAV at 16 kHz mono with the same linguistic content | Must |
| FR-2 | Batch mode: anonymize a whole dataset from a manifest (CSV/JSON with `utt_id, path, speaker_id, gender, text`) | Must |
| FR-3 | Support ≥ 3 anonymization systems behind one common interface (`anonymize(wav) -> wav`), so they can be swapped in evaluation | Must |
| FR-4 | Configurable **target-speaker selection**: random / same-gender / cross-gender; speaker-level vs. utterance-level pseudo-speaker | Must |
| FR-5 | Configurable target pool: Khmer pool vs. English pool (for RQ3a) | Must |
| FR-6 | **Speaker-level consistency** option: all utterances of one speaker map to the same pseudo-speaker (needed for dataset sharing, UC1) | Should |
| FR-7 | One Khmer-specific adaptation (duration anonymization with [kfa](https://github.com/seanghay/kfa) alignments, **or** a Khmer target pool, **or** vocoder fine-tuning) | Must (one of them) |
| FR-8 | Log the configuration and random seed of every run, so anonymized outputs are reproducible | Must |
| FR-9 | Demo UI (Gradio): upload or record Khmer audio → hear the anonymized version + speaker-similarity score | Should |
| FR-10 | CLI entry points: `anonymize.py`, `evaluate.py`, `make_trials.py` | Should |

---

## 4. Evaluation requirements

| ID | Metric | Tool | Requirement |
|---|---|---|---|
| ER-1 | **EER** (privacy) at 3 attacker levels | [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), cosine scoring | Report per system, per attacker level, by gender, with **bootstrap 95% CIs** |
| ER-2 | **CER** (content) | [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) + `jiwer` | CER is primary because **Khmer has no word spaces**. WER optional after segmentation with [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk) |
| ER-3 | ⚠️ **ASR-test leakage rule** | — | Qwen3-ASR-Khmer was trained on the DDD dataset ✔, so **CER must not be measured on DDD audio** (inflated). Use FLEURS km_kh, SLR42 or your own recordings |
| ER-4 | Naturalness, automatic | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) | Report as a *proxy* (English-trained) |
| ER-5 | Naturalness, human MOS | Google Form, 1–5 scale | 10–15 native listeners × ~20–30 clips; include original + all systems; randomized order |
| ER-6 | Prosody preservation (ρF0) | pyworld / CREPE F0 + Pearson correlation | Report per system (VPC 2022 metric) |
| ER-7 | Voice distinctiveness (GVD) | ECAPA similarity matrices | Should (VPC 2020/22 metric) |
| ER-8 | Reference row | — | Every metric is also computed on **original (unanonymized)** audio |
| ER-9 | Baselines | — | ≥ McAdams (B2) + kNN-VC as baselines against the proposed system |
| ER-10 | Trial lists | — | Fixed and versioned in git. Same-gender trials (VPC standard) + mixed-gender trials. Enrollment/trial utterances disjoint |

---

## 5. Data requirements

### 5.1 Verified Khmer data inventory (✔ checked 2026-10-01)
| Source | Distinct speakers | Speaker IDs? | Notes | Can be used for |
|---|---|---|---|---|
| [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) (renamed from DDD-Cambodia) | **12** (5F/7M) | ✔ yes (`f-adt1-0002`…) | ~728 h, read speech, CC-BY-SA-4.0. **Also Qwen3-ASR's training data** | ASV eval or target pool or attacker fine-tuning (not CER) |
| [Digital-Divide-Data/khm-asr-cultural](https://huggingface.co/datasets/Digital-Divide-Data/khm-asr-cultural) | 8 | ✔ yes | **Same speaker IDs as above, so no new speakers** ✔ | — |
| [OpenSLR 42](https://www.openslr.org/42/) | **16** ✔ | ✔ yes (filename prefix) | 2,906 utts, ~4 h, studio quality, CC-BY-SA-4.0; gender [verify] | ASV eval + CER eval |
| [FLEURS km_kh](https://huggingface.co/datasets/google/fleurs) | unknown | ❌ no ✔ | 1,675 / 326 / 771 utts (train/dev/test), CC-BY-4.0 | CER eval only |
| Common Voice Khmer | — | — | **Does not exist** ✔ | — |
| km-speech-corpus, mpwt/grkpp speech | unknown | ❌ | no speaker labels | CER eval / naturalness only |
| **Own recordings** (proposed) | 20–40 | ✔ | needs consent forms | ASV eval + CER eval (cleanest) |
| **Advisor / CADT-IDRI data** | ? | ? | ask the advisor | potentially everything |
| English: [LibriSpeech](https://www.openslr.org/12/) / LibriTTS (CC-BY-4.0) | 1,000+ | ✔ | standard VPC data | attacker pre-training; English target pool |

**Open Khmer data gives only ~28 distinct speakers (12 DDD + 16 SLR42).** VPC evaluation sets use about 40 speakers each (LibriSpeech dev-clean / test-clean), so open data alone is borderline.

### 5.2 Speaker budget (requirement DR-1: the three roles must be **disjoint**)
| Role | Minimum | Target | Option A: open data only | Option B: + own recordings (recommended) |
|---|---|---|---|---|
| **Evaluation speakers** (enrollment + trials) | 20 | 30–40, gender-balanced | SLR42 (16) + 6 DDD = **22** | own 20–30 + SLR42 16 = **36–46** |
| **Khmer target pool** (pseudo-voices) | 5 | 10+ | 6 DDD | 12 DDD |
| **Attacker training** (semi-informed) | 100+ speakers | 250+ | anonymized LibriSpeech subset (English) | same + Khmer DDD speakers if not used as targets |

### 5.3 Other data requirements
| ID | Requirement |
|---|---|
| DR-2 | ≥ 10 utterances per evaluation speaker (≥ 3 for enrollment, the rest for trials), ≥ 2 s each |
| DR-3 | ≥ 5 min of speech per target-pool speaker (kNN-VC quality saturates around 5 min ✔ per its README) |
| DR-4 | All audio converted to 16 kHz mono, loudness-normalized, leading/trailing silence trimmed |
| DR-5 | Text transcripts available for every CER-evaluation utterance |
| DR-6 | Stream / partially download DDD. **Do not download all ~496 GB** |
| DR-7 | One manifest per split, versioned in git (no audio in git) |
| DR-8 | **Own-recording spec** (if Option B): per speaker, read 30 Khmer sentences (~3–4 min) + 1 min free speech. Quiet room, phone or USB mic, ≥ 16 kHz. Signed consent. Record gender, age band, province. ~15 min per speaker, so ~8–10 h of researcher time for 30 speakers **[estimate]** |

---

## 6. Compute and hardware requirements

| ID | Requirement | Notes |
|---|---|---|
| HW-1 | GPU ≥ 16 GB VRAM | Free option: Kaggle T4 ×2 (~30 h/week). Better: CADT server or RTX 3090/4090 (24 GB) |
| HW-2 | ⚠️ T4 has **no native bfloat16** | Load Qwen3-ASR in `float16` on T4 (its model card example uses bf16) |
| HW-3 | Disk ~100–150 GB **[estimate]** | LibriSpeech train-clean-360 ≈ 23 GB; SLR42 ≈ 0.9 GB; FLEURS km ≈ 2.6 GB; DDD subset 5–20 GB; models ≈ 5 GB (WavLM-Large ~1.3 GB, Qwen3-ASR ~1.6 GB); anonymized copies × number of systems |
| HW-4 | RAM ≥ 16 GB (32 GB comfortable) | WavLM feature matching on long target pools |
| HW-5 | GPU time budget ~40–60 GPU-hours total **[estimate]** | Dominated by anonymizing attacker-training data for each system → **use a 50–100 h LibriSpeech subset**, not all 360 h |
| HW-6 | Local Mac is for code, analysis and the demo only | MPS works for small inference tests |

---

## 7. Software requirements

| ID | Component | Version / note |
|---|---|---|
| SW-1 | Python 3.10–3.11; PyTorch ≥ 2.0 + torchaudio | kNN-VC needs Python ≥ 3.10 and PyTorch ≥ 2.0 ✔ |
| SW-2 | **Separate environments per system** (conda/venv) | SSL-SAS uses Kaldi-style data dirs, sox and GNU parallel, Python 3.8-era deps ✔. These may conflict with `qwen-asr` |
| SW-3 | kNN-VC via `torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True)` | ✔ inference needs only torch, torchaudio, numpy |
| SW-4 | Private kNN-VC + SpAnE evaluation framework | [private_knnvc](https://github.com/carlosfranzreb/private_knnvc) · [SpAnE](https://github.com/carlosfranzreb/spane) |
| SW-5 | SSL-SAS + pretrained models (Zenodo) | [SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS), CC-BY-NC-4.0 |
| SW-6 | McAdams (B2) | VPC 2024 repo, or a small standalone LPC implementation |
| SW-7 | SpeechBrain (ECAPA), `qwen-asr`, `jiwer`, `khmer-nltk`, UTMOSv2, pyworld/librosa, `soundfile`, `pandas`, `scikit-learn` (EER), `gradio` | — |
| SW-8 | Experiment tracking | CSV/JSON results per run, or Weights & Biases (free) |
| SW-9 | Repo layout | `src/` (pipeline), `scripts/` (data prep), `configs/`, `manifests/`, `results/`, `notebooks/`. Data and checkpoints gitignored |

---

## 8. Non-functional requirements and success targets

Targets are set from the English VPC 2024 reference numbers (`06_…` §1) **[estimate]**. Δ = change from the original audio.

| ID | Quality | Minimum (pass) | Target (good) | Stretch |
|---|---|---|---|---|
| NFR-1 | Privacy: semi-informed EER | ≥ 20% | **≥ 30%** | ≥ 40% |
| NFR-2 | Privacy: ignorant / lazy EER | ≥ 30% | ≥ 40% | ~50% |
| NFR-3 | Content: CER (Δ vs. original) | ≤ +10 points | **≤ +5 points** | ≤ +2 points |
| NFR-4 | Naturalness: MOS (1–5) | ≥ 2.5 | **≥ 3.0** | ≥ 3.5 |
| NFR-5 | Prosody: ρF0 | ≥ 0.3 (VPC 2022 used a threshold like this [verify]) | ≥ 0.5 | ≥ 0.7 |
| NFR-6 | Speed | batch processing of the eval set in < 1 h | real-time factor < 1 on GPU | — |
| NFR-7 | Reproducibility | fixed seeds + configs + versioned trial lists | one-command rerun of the evaluation | — |
| NFR-8 | Licensing | every dataset/model license recorded in a table | — | — |

**Project-level success:** at least one system meets the **Target** column on privacy (NFR-1) *and* content (NFR-3) on Khmer, with honest reporting of all trade-offs.

---

## 9. Human requirements

| ID | Need | Size / effort |
|---|---|---|
| HR-1 | Listening-test participants (native Khmer) | 10–15 people × ~15 min |
| HR-2 | Recording participants (Option B) | 20–40 people × ~15 min |
| HR-3 | Advisor check-ins | weekly, ~30 min; one milestone review per week |
| HR-4 | Your own time | ~6–8 h/day for 4 weeks **[estimate]** |

### Skills you need (and where to learn them fast)
| Skill | Why | Learn from |
|---|---|---|
| Audio basics (sample rate, resampling, VAD, F0) | data prep, ρF0 | librosa / torchaudio docs |
| SSL speech models (WavLM, HuBERT) | kNN-VC, SSL-SAS | kNN-VC paper: [arXiv 2305.18975](https://arxiv.org/abs/2305.18975) |
| Speaker verification (embeddings, cosine scoring, trial lists, EER) | the core privacy metric | SpeechBrain speaker-recognition tutorial; ECAPA paper |
| VoicePrivacy methodology (attacker levels, protocol) | evaluation design | [VPC 2024 eval plan](https://arxiv.org/pdf/2404.02677) |
| ASR evaluation (CER) | content metric | `jiwer` docs |
| Statistics (bootstrap CIs) | small speaker count | any bootstrap tutorial |
| GPU / Linux / conda | running systems | Kaggle notebooks |

---

## 10. Ethics, legal and licensing requirements

| ID | Requirement |
|---|---|
| EL-1 | **Consent forms** for your own recordings and the listening test: purpose, storage, anonymized release, right to withdraw |
| EL-2 | Ask the advisor whether CADT requires **ethics approval** for recording human voices [verify] |
| EL-3 | Voice is biometric data. GDPR (Art. 9) treats biometric data used for identification as a special category. Use it as the reference framework, and check Cambodia's status on personal-data-protection law [verify] |
| EL-4 | Respect dataset licenses: DDD and SLR42 **CC-BY-SA-4.0** (share-alike applies to derived audio); FLEURS, LibriSpeech, LibriTTS CC-BY-4.0; SSL-SAS **CC-BY-NC-4.0** (research only); Qwen3-ASR-Khmer Apache-2.0 |
| EL-5 | Never publish the raw recordings of your own participants unless they consented to it. Publish anonymized samples + trial lists + code |
| EL-6 | **Dual-use statement:** voice conversion can be misused for impersonation. State the intended use, and don't release a target-voice cloning tool aimed at real people |

---

## 11. Deliverables

| ID | Deliverable | Due |
|---|---|---|
| D-1 | Khmer anonymization pipeline code (GitHub) with README | W4 |
| D-2 | Khmer voice-privacy evaluation protocol: manifests, trial lists, scripts | W2 (v1), W4 (final) |
| D-3 | Results tables + privacy–utility plots (EER vs. CER, EER vs. MOS) | W3–W4 |
| D-4 | Listening-test materials + results | W4 |
| D-5 | Gradio demo | W4 |
| D-6 | Thesis / capstone report (+ slides) | W4 |
| D-7 (optional) | Short paper draft (e.g., an SPSC / VoicePrivacy-style workshop or a regional conference) | after W4 |

---

## 12. Requirement → week traceability

| Week | Requirements addressed | Exit criterion |
|---|---|---|
| **W1** (Oct 1–7) | DR-1…8, ER-8, ER-10, SW-1/2/7, FR-1/2 (McAdams) | Manifests + trial lists done; **reference EER/CER/UTMOS on original audio**; McAdams evaluated end to end |
| **W2** (Oct 8–14) | FR-3/4/5, ER-1 (ignorant/lazy), ER-2/4/6, ER-9 | kNN-VC (KH vs. EN pool), SSL-SAS, Private kNN-VC evaluated |
| **W3** (Oct 15–21) | ER-1 (semi-informed), FR-6/7, NFR-1…5 | Attacker fine-tuned; Khmer adaptation evaluated; best config chosen |
| **W4** (Oct 22–31) | ER-5, FR-9, D-1…D-6 | MOS test done, demo works, thesis drafted |

### Week 1, day by day (suggested)
| Day | Task |
|---|---|
| 1 | Advisor meeting (questions in §13). Set up repo/envs. Request Kaggle/CADT GPU |
| 2 | Download SLR42 + FLEURS km + DDD subset (stream). Build manifests |
| 3 | Check SLR42 speaker genders. Build splits (disjoint roles) + trial lists |
| 4 | ECAPA EER on original audio (ignorant baseline = original vs. original) |
| 5 | Qwen3-ASR CER on original FLEURS/SLR42. UTMOS on original |
| 6 | McAdams anonymization + full evaluation |
| 7 | Buffer + write the methods chapter draft. (Start recruiting recording participants if Option B) |

---

## 13. Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Too few speakers (~28 open), so EER is unreliable | High | High | Own recordings (Option B), advisor data, bootstrap CIs, report N honestly |
| R2 | CER inflated by ASR training overlap | High if ignored | Medium | ER-3: no CER on DDD |
| R3 | Dependency conflicts (SSL-SAS vs. qwen-asr) | Medium | Medium | SW-2: separate environments |
| R4 | GPU quota runs out (Kaggle 30 h/week) | Medium | High | Subset LibriSpeech for the attacker; ask CADT for a server early |
| R5 | English-trained components hurt Khmer content | Medium | Low (it's a finding) | Measure it (RQ1) and propose the Khmer adaptation (RQ3) |
| R6 | Privacy overestimated by target-selection choice | Medium | High | Report same-gender *and* random selection (`06_…` §1 caveat) |
| R7 | Listening-test recruitment slips | Medium | Medium | Online form, classmates, keep it ≤ 15 min |
| R8 | No emotion metric | Certain | Low | Declared out of scope; optional emotion2vec+ proxy |
| R9 | Scope creep (training new models) | Medium | High | §1.3 out-of-scope list; advisor sign-off |

---

## 14. Open questions for the advisor (blockers first)
1. **Data:** does CADT/IDRI have multi-speaker Khmer recordings (≥ 30 speakers, speaker-labelled) I can use? If not, is recording 20–40 volunteers acceptable?
2. **Ethics:** is formal ethics approval needed for recordings and the listening test?
3. **Compute:** can I get a CADT GPU server account?
4. **Deliverable:** is a benchmark of existing systems + one Khmer adaptation enough, or do you expect a newly trained model?
5. **Attacker:** semi-informed (VPC standard) as the primary privacy metric, agreed?
6. **Format:** thesis template / page count; is a paper submission expected?
