# 01 — CONFIRMED PROJECT: Khmer Speaker Anonymization

*Date: 2026-10-01. This topic was proposed by the advisor and **supersedes** the deepfake recommendation in files 02/03/05.*

## Project brief (from the advisor's proposal)
- **Advisor:** Mr. HIM Soklong. Lecturer-researcher at CADT / IDRI (Institute of Digital Research & Innovation). Research interests: speech processing, speaker verification, speaker diarization, low-resource Khmer. Master's in NLP at Université de Lorraine. ([LinkedIn](https://www.linkedin.com/in/soklong-him-754b0b165/) · [GitHub](https://github.com/himsoklong))
  - The VoicePrivacy Challenge is co-organized by researchers at Inria Nancy (Lorraine), so the advisor likely knows that protocol well.
- **Problem:** voice recordings carry biometric identity, so sharing Khmer speech data (research, public services, ASR) creates privacy risks.
- **Objective:** develop and evaluate a voice anonymization pipeline that hides speaker identity while preserving intelligibility, linguistic content and naturalness in spoken Khmer.
- **Technical scope:** speech processing, deep learning, voice-privacy benchmarking, speaker-verification (EER) evaluation, Python.

## Why this is novel
- No Khmer voice-anonymization work exists (see `01_landscape_review.md` §5, `04_language_topic_catalog.md` §1D).
- VoicePrivacy 2024 is English-only. VoicePrivacy 2026 Track 2 covers only FR/ES/EN/DE.
- The VPC 2024 results paper explicitly highlights **language dependence** as an open problem ([arXiv 2601.11846](https://arxiv.org/pdf/2601.11846)).
- **Re-checked 2026-10-02:** web searches for Khmer anonymization/voice conversion (arXiv, ISCA) and for Cambodian voice-privacy products found nothing. Khmer speech services found are ASR/TTS only (e.g. [Khmer ASR app](https://mwm.ai/apps/khmer-asr/1561386259), [ElevenLabs Khmer STT](https://elevenlabs.io/speech-to-text/khmer), [Narakeet Khmer TTS](https://www.narakeet.com/languages/khmer-text-to-speech/)). Wording for the thesis: "to our knowledge, no published work…", not "does not exist". Whether commercial voice changers (e.g. ElevenLabs speech-to-speech) accept Khmer is **[verify]**; even if they do, they are not privacy-evaluated.
- **Policy motivation:** Cambodia released a draft Law on Personal Data Protection on 2025-07-23 (GDPR-like; biometric data = sensitive personal data) ([Hogan Lovells](https://www.hoganlovells.com/en/publications/cambodia-moves-to-enact-comprehensive-data-privacy-law), [draft text, ODC](https://data.opendevelopmentcambodia.net/laws_record/draft-law-on-personal-data-protection)). Whether voice is explicitly covered as biometric data is **[verify]** against the draft text.
- **Khmer is non-tonal**, unlike Thai, Vietnamese and Mandarin. Pitch-based anonymization may therefore hurt intelligibility less than in tonal languages, which is worth testing and discussing.

---

## 1. Background: how anonymization systems work (and which ones transfer to Khmer)

| System | How it works | Language-dependent part | Usable on Khmer as-is? | Code |
|---|---|---|---|---|
| **B2 McAdams** (VPC baseline) | LPC signal processing, shifts formant poles; no training | none | ✅ yes (weak privacy) | [VPC 2024 repo](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024) |
| **B1** x-vector + NSF | ASR bottleneck + F0 + pseudo x-vector → neural source-filter | English ASR bottleneck | ⚠️ degraded content | VPC repo |
| **B3** ASR+TTS (FastSpeech2) | phonetic transcript → TTS with GAN speaker | English phone recognizer + English TTS | ❌ | VPC repo |
| **B4** NAC LM (HuBERT + EnCodec + Bark) | semantic tokens → codec LM with random prompt | HuBERT-base (English), Bark | ⚠️ untested | VPC repo |
| **B5/B6** ASR-BN + VQ + HiFi-GAN | wav2vec2 (West-Germanic) ASR bottleneck, vector quantized | ASR front-end | ⚠️ degraded. A **Khmer ASR front-end** is a possible contribution | VPC repo |
| **kNN-VC** | WavLM features; each frame replaced by the average of its k nearest frames from a target-speaker pool → HiFi-GAN | none (needs ~5 min per target speaker) | ✅ yes | [bshall/knn-vc](https://github.com/bshall/knn-vc) |
| **Private kNN-VC** (Interspeech 2025) | kNN-VC + anonymized phone durations + reduced phonetic variation (clustering) | phone duration predictor trained on **English** (LJSpeech/CMUdict) | ⚠️ the clustering part yes; the duration part needs a **Khmer** aligner/predictor | [private_knnvc](https://github.com/carlosfranzreb/private_knnvc) · eval: [SpAnE](https://github.com/carlosfranzreb/spane) |
| **SSL-SAS** (NII) | HuBERT-soft content + F0 + pseudo ECAPA → HiFi-GAN | claims language independence | ✅ yes | [SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS) · [multilingual-SSL-SAS](https://github.com/nii-yamagishilab/multilingual-SSL-SAS) |
| Zero-shot VC (Seed-VC, OpenVoice v2) | general voice conversion to a random target | mostly none | ✅ (privacy usually weak) | [Seed-VC](https://github.com/Plachtaa/seed-vc) · [OpenVoice](https://github.com/myshell-ai/OpenVoice) |

**Reference numbers** (VPC 2024 English setup, semi-informed attacker; from the Private kNN-VC paper, [arXiv 2505.17584](https://arxiv.org/pdf/2505.17584)). Higher EER = more privacy; 50% = attacker is guessing.

| System | Emotion UAR ↑ | WER ↓ | EER ↑ |
|---|---|---|---|
| Original (no anonymization) | 71 | 1.8 | 4.6 |
| B1 | 43 | 2.9 | 6.1 |
| B2 McAdams | 53 | 10.0 | 4.5 |
| B3 | 38 | 4.4 | 27.3 |
| B4 | 43 | 5.9 | 30.3 |
| B5 | 38 | 4.4 | 34.3 |
| B6 | 36 | 9.1 | 21.1 |
| kNN-VC | 50 | 2.9 | 10.4 |
| Private kNN-VC (best configs) | ~40 | 4–4.7 | ~49 |

Caveat from the same paper: the EERs near 50% were obtained with **same-gender target selection**. Under fully random target selection, privacy saturated around 27% EER. **Target-selection strategy must be reported carefully.**

**Lessons**
- Plain voice conversion (kNN-VC) changes timbre but leaks identity through **prosody** (rhythm, phone durations).
- Every system trades privacy against utility. No system wins on all three axes (VPC 2024 conclusion).

---

## 2. Proposed research questions
- **RQ1 (benchmark):** How well do language-independent anonymization systems (McAdams, kNN-VC, SSL-SAS, Private kNN-VC clustering) protect Khmer speakers, and how much intelligibility (CER) and naturalness do they cost?
- **RQ2 (attacker strength):** How does privacy change from a weak attacker (pretrained ASV) to a stronger one (ASV fine-tuned on anonymized Khmer speech)?
- **RQ3 (Khmer adaptation):** Does adapting a component to Khmer improve the privacy/utility trade-off? Options:
  - (a) a **Khmer target-speaker pool** vs. an English pool for kNN-VC
  - (b) a **Khmer phone-duration anonymizer** built with the Khmer forced aligner [kfa](https://github.com/seanghay/kfa)
  - (c) a vocoder fine-tuned on Khmer
- (Optional) **RQ4:** Is Khmer (non-tonal) affected differently by pitch/F0 modification than tonal languages?

**Contributions**
1. The first Khmer voice-privacy evaluation protocol: speaker splits, trial lists, attacker models, Khmer CER metric. A "Khmer VoicePrivacy benchmark".
2. A benchmark of existing anonymization systems on Khmer.
3. A Khmer-adapted pipeline with an improved trade-off.

---

## 3. Evaluation protocol (adapted from VoicePrivacy 2024)

| Axis | Metric | Tool | Notes |
|---|---|---|---|
| **Privacy** | **EER** (target ≥ 30–40%) | ECAPA-TDNN ([SpeechBrain](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)) | Report 3 attacker levels: **ignorant** (original enrollment vs. anonymized trials), **lazy-informed** (both anonymized, pretrained ASV), **semi-informed** (ASV fine-tuned on anonymized training speakers, the VPC standard) |
| **Intelligibility / content** | **CER** (primary). WER only after word segmentation | [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) (CER 1.96% in-domain); optionally Whisper-Khmer | ⚠️ **Khmer writes no spaces between words**, so WER needs a segmenter such as [khmer-nltk](https://github.com/VietHoang1512/khmer-nltk). Report CER as the main number |
| **Naturalness** | predicted MOS + small listening test | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) (English-trained, so a *proxy*) + 10–15 native listeners × ~20 clips/system | The listening test makes the naturalness claim credible |
| **Prosody** | F0 Pearson correlation (ρF0) | pitch extractor (e.g., pyworld/CREPE) | VPC 2022 metric |
| **Voice distinctiveness** | GVD (gain of voice distinctiveness) | ASV similarity matrices | VPC 2020/2022 metric; optional |
| **Emotion** | ❌ not measurable (no Khmer SER exists) | (proxy: emotion2vec+ zero-shot agreement) | State as a limitation / future work |

**Target-speaker selection:** report both same-gender and random selection (see the caveat in §1).

---

## 4. Data plan (the main constraint is **number of speakers**)

EER needs many distinct speakers, but Khmer open corpora are small per corpus.

| Source | Speakers | Use |
|---|---|---|
| [DDD khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) | 12 (5F/7M), lots of audio each | evaluation speakers (enrollment + trials) and/or Khmer target pool |
| [DDD khm-asr-cultural](https://huggingface.co/datasets/Digital-Divide-Data/khm-asr-cultural) | 8, **same speaker IDs as above (subset, no new speakers)**, checked 2026-10-01 | — |
| [OpenSLR 42](https://www.openslr.org/42/) | **16 speakers** (counted from filename IDs, 2,906 utts; gender [verify]) | extra evaluation speakers |
| [FLEURS km_kh](https://huggingface.co/datasets/google/fleurs) | **no speaker IDs** (1,675 train / 326 dev / 771 test utts) | utility (CER) evaluation only |
| Common Voice Khmer | **does not exist** (only a [GitHub request](https://github.com/common-voice/common-voice/issues/3666)) | — |
| **Advisor / CADT-IDRI internal data** | ? | **Ask**: the advisor works on Khmer speaker verification and diarization and may have a multi-speaker Khmer set |
| English pool (LibriTTS / LibriSpeech-360) | thousands | attacker pre-training on anonymized data; English target pool (RQ3a contrast) |

Rules:
- Evaluation speakers, target-pool speakers and attacker-training speakers must be **disjoint**.
- Report the speaker count and confidence intervals (bootstrap over trials) because the speaker count is small.

---

## 5. Four-week plan (Oct 2026)

| Week | Goal | Concrete outputs |
|---|---|---|
| **W1** (Oct 1–7) | Data + evaluation pipeline first | Pool speakers, build splits and trial lists. Run ECAPA EER, Qwen3-ASR CER and UTMOS on **original** audio (reference numbers). Run **B2 McAdams** end to end. Read VPC 2024 eval plan, kNN-VC, SSL-SAS, Private kNN-VC |
| **W2** (Oct 8–14) | Benchmark existing systems | kNN-VC (English pool vs. Khmer pool), SSL-SAS, Private kNN-VC clustering-only. Ignorant + lazy-informed EER, CER, UTMOS, ρF0 for each |
| **W3** (Oct 15–21) | Strong attacker + Khmer adaptation | Fine-tune the semi-informed ECAPA attacker on anonymized data. Khmer adaptation (duration anonymization with kfa alignments **or** vocoder fine-tune). Ablations, same-gender vs. random targets |
| **W4** (Oct 22–31) | Human evaluation + writing | MOS listening test, figures (privacy–utility plots), demo (Gradio: upload Khmer audio → anonymized audio), thesis write-up, release code + protocol |

**Compute:** WavLM-Large/kNN-VC inference runs on a single GPU (even a free Kaggle T4). ECAPA fine-tuning takes a few GPU-hours. Training a full new anonymization model from scratch is **out of scope**: adapt, don't build from zero.

**Main risks and mitigations**
| Risk | Mitigation |
|---|---|
| Too few speakers, so EER is unreliable | Pool corpora, ask the advisor for data, bootstrap confidence intervals, report the speaker count honestly |
| VPC repo dependency trouble (Kaldi-style) | Use standalone tools (SpeechBrain ECAPA, kNN-VC, SSL-SAS, SpAnE) instead of the full VPC pipeline. Use only B2 from VPC |
| English-trained components degrade Khmer content | That is a *finding* (RQ1). Measure with CER |
| No emotion metric | State the limitation, optionally use an emotion2vec+ proxy |
| Listening-test recruitment | Keep it small (10–15 classmates, 15-minute online form) |

## 6. Questions to ask the advisor

> **Advisor answers (2026-10-02, relayed by the student):**
> - Q1 / data: combine **existing open datasets + our own new recordings** (hybrid, Plan A+B). The number of new speakers is not fixed yet.
> - Q3 / deliverable: **build on existing models/tools** (modify or extend them). Not a new model trained from scratch.
> - Q2, Q4, Q5: still open.

1. Does CADT/IDRI have multi-speaker Khmer data (ideally 50+ speakers) usable for ASV training and evaluation?
2. Which attacker scenario do you expect? Semi-informed (VPC standard) or simpler?
3. Is the deliverable a benchmark of existing systems plus a Khmer adaptation, or must it be a newly trained model?
4. Is a small human listening test acceptable or required? Is ethics approval needed?
5. Compute available through CADT (GPU server)?

---

## 7. Total effort estimate (added 2026-10-01) [estimate]
Person-days of focused work (~8 h/day). "‖" = can run in parallel with other work.

| Phase | Steps | Days |
|---|---|---|
| Data | open-data manifests (1.5), splits + trial lists (1), recording prep + consent (1), recording 20–30 spk ‖ (1–1.5 active), process recordings (1–1.5) | 5.5–6.5 |
| Eval pipeline | ECAPA EER (1), Qwen3-ASR CER (1), UTMOS + rhoF0 (0.5–1), reference on original (0.5) | 3–3.5 |
| Systems | McAdams (0.25, prototype done), kNN-VC KH vs EN pool (1, prototype done), ASR→TTS cascade (1), SSL-SAS (2, optional), Private kNN-VC clustering (1–1.5, optional) | 2.25 core / 5.5–6 full |
| Khmer adaptation | duration anonymization with kfa alignments | 4–6 |
| Strong attacker | anonymize LibriSpeech subset per system + fine-tune ECAPA (GPU-bound ‖ writing) | 2–3 |
| Full eval | all systems × 3 attackers, bootstrap CIs, ablations | 2 |
| Listening test | prep 0.5 + analysis 0.5 (collection ‖) | 1 |
| Demo | Gradio | 0.5–1 |
| Writing | thesis + slides (lit review mostly drafted in Speech-Model-Base-Research/research/01–08) | 6–8 |
| **Total** | **Core scope** | **~26–30 days** |
| | **Full scope** (+ SSL-SAS, Private kNN-VC) | **~30–35 days** |

Verdict: the core scope fits Oct 1–31 only at 6–7 days/week with overlapping work (write during GPU runs, record in the background). The full scope needs ~5 weeks. Cut order if behind: SSL-SAS → Private kNN-VC clustering → own recordings reduced to 15–20 spk → Gradio demo. Never cut: the semi-informed attacker, CER, the Khmer adaptation, writing.
