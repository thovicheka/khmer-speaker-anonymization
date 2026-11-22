# 03 — Khmer Voice Anonymization: Big Problems, Datasets, Architecture, Demos

*Date: 2026-10-01. Companion to `06_…` (project plan) and `07_…` (requirements).*

---

## 1. How voice anonymization works (intuition)

Speech carries three kinds of information:

| Layer | Example | Keep or change? |
|---|---|---|
| **Content**: *what* is said | the Khmer words and phonemes | **keep** (intelligibility) |
| **Prosody**: *how* it is said | intonation (F0), rhythm, phone durations, energy | mostly keep (naturalness, emotion), **but it leaks identity** |
| **Timbre / voice**: *who* says it | vocal-tract shape, formants, voice quality | **change** (privacy) |

An anonymizer pulls these layers apart, replaces the **voice** with a *pseudo-speaker* (a voice that belongs to nobody), optionally blurs identity cues in the **prosody**, and re-synthesizes audio.

---

## 2. Architecture

### 2.1 Generic anonymization pipeline
```mermaid
flowchart LR
    A[Original Khmer speech] --> B[Content encoder<br/>WavLM / HuBERT / mHuBERT-147 / ASR bottleneck]
    A --> C[Prosody extractor<br/>F0, energy, phone durations]
    A --> D[Speaker encoder<br/>ECAPA / x-vector]
    D --> E{Anonymize identity}
    P[(Pseudo-speaker pool<br/>Khmer or English voices)] --> E
    C --> F{Anonymize prosody<br/>F0 shift/normalize,<br/>duration modification}
    B --> G[Vocoder / decoder<br/>HiFi-GAN]
    E --> G
    F --> G
    G --> H[Anonymized Khmer speech]
```

### 2.2 The three system families (all candidates for Khmer)
| Family | How | Khmer pros | Khmer cons | Example |
|---|---|---|---|---|
| **A. Signal processing** | warp formants directly (LPC McAdams) | no training, language-independent, fast | **weak privacy** (VPC 2024: EER only 4.5%) | VPC B2 |
| **B. Voice conversion (disentangle + resynthesize)** | content features + new speaker → vocoder | good quality, no Khmer training strictly needed | content encoder/vocoder trained on English, so Khmer phones may blur; prosody leaks identity | **kNN-VC**, SSL-SAS, Private kNN-VC, VPC B1/B5/B6 |
| **C. ASR → TTS cascade** | transcribe with Khmer ASR, re-speak with Khmer TTS in another voice | near-perfect privacy (the original voice is gone entirely) | ASR errors become content errors; prosody/emotion lost; all speakers sound the same (no voice distinctiveness); Khmer TTS voices are few | [Qwen3-ASR-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) → [MMS-TTS-khm](https://huggingface.co/facebook/mms-tts-khm) (≈ VPC B3) |

**A Khmer-specific idea:** family C is *uniquely feasible for Khmer right now*, because a strong Khmer ASR (CER ~2–8%) and a Khmer TTS both exist. It makes a good "maximum privacy" upper-bound baseline to compare against.

### 2.3 Proposed project architecture (recommended)
```mermaid
flowchart TB
    subgraph DATA[Data layer]
        D1[SLR42 16 spk] --> M[Manifests + splits<br/>eval / target pool / attacker-train]
        D2[DDD 12 spk] --> M
        D3[Own recordings 20-40 spk] --> M
        D4[FLEURS km: CER only] --> M
        D5[LibriSpeech subset: attacker pre-train] --> M
    end
    subgraph ANON[Anonymization systems, common interface anonymize]
        S1[B2 McAdams]
        S2[kNN-VC<br/>Khmer vs English target pool]
        S3[SSL-SAS]
        S4[Private kNN-VC<br/>+ Khmer duration anonymization via kfa]
        S5[ASR to TTS cascade<br/>upper bound]
    end
    subgraph EVAL[Evaluation]
        E1[ECAPA attacker<br/>ignorant / lazy / semi-informed → EER]
        E2[Qwen3-ASR-Khmer → CER]
        E3[UTMOSv2 + listening test → MOS]
        E4[rhoF0, GVD]
    end
    M --> ANON --> EVAL --> R[Privacy–utility plots + thesis]
```

The **contribution** sits in three places:
1. The Khmer evaluation protocol (data layer + eval).
2. The benchmark of S1–S5.
3. One Khmer adaptation: the Khmer target pool and/or Khmer duration anonymization in S4, and/or swapping the English WavLM for **[mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147)**, whose pretraining data **includes Khmer** ([paper](https://arxiv.org/abs/2406.06371)). The last option needs vocoder retraining, so it's a stretch goal.

---

## 3. Big problems (Khmer-specific), ranked

| # | Problem | Why it matters | What to do |
|---|---|---|---|
| **P1** | **Too few speakers** (~28 open: DDD 12 + SLR42 16; verified) | EER from 20–30 speakers has wide error bars; attacker training needs hundreds of speakers | Record 20–40 volunteers; ask CADT; bootstrap CIs; pre-train the attacker on English (LibriSpeech) |
| **P2** | **English-centric components** | WavLM (English pretraining), HiFi-GAN (LibriSpeech), English phone/duration predictors. Khmer sounds such as implosives /ɓ ɗ/, aspiration, a large vowel and diphthong inventory, and consonant clusters may come out blurred | Measure CER loss (this is a finding). Try a Khmer target pool, mHuBERT-147, or a vocoder fine-tuned on Khmer |
| **P3** | **Prosody leaks identity** | Rhythm and phone durations identify people. Plain kNN-VC reaches only ~10% EER against a strong attacker in English | Duration/F0 anonymization (Private kNN-VC idea) + Khmer forced alignment ([kfa](https://github.com/seanghay/kfa)) |
| **P4** | **Weak attackers overestimate privacy** | The demo below shows McAdams looking "safe" against a naive attacker, yet VPC 2024 shows it fails (EER 4.5%) against a semi-informed attacker | Always report the **semi-informed** attacker |
| **P5** | **Evaluation tools are not Khmer-native** | ECAPA (VoxCeleb), UTMOS (English MOS data); no Khmer SER | Use them as proxies and validate with a small human listening test |
| **P6** | **Khmer writing has no word spaces**; the ASR was trained on DDD | WER is ill-defined; CER on DDD is inflated | CER as primary metric; never compute CER on DDD |
| **P7** | **Small target-voice pool** (≈12 Khmer voices) | Few pseudo-voices, so anonymized speakers may become linkable to each other, or everyone maps to one voice (loss of voice distinctiveness) | Pool mixing / averaging of targets, English pool comparison, report GVD |
| **P8** | **Accent / dialect leakage** | Regional accents (Phnom Penh, Battambang, northern Khmer…) survive voice conversion and narrow down identity ([accent-leakage study](https://arxiv.org/pdf/2603.26843)) | Discuss as a limitation; test if time allows |
| **P9** | **Recording-condition shortcuts** | Studio SLR42 vs. phone recordings: the attacker can link by channel, not voice | Normalize audio; keep trials within the same corpus; report per corpus |
| **P10** | **Ethics & licenses** | Voice is biometric data; CC-BY-SA share-alike; SSL-SAS is non-commercial | Consent forms, license table (see `07_…` §10) |

---

## 4. Datasets: do we have one, and what is acceptable?

**Key insight:** anonymization does **not** need a special labelled "anonymization dataset". Most systems are pre-trained (kNN-VC, SSL-SAS). The data you need is for **evaluation**, the **target-voice pool**, and **attacker training**.

### 4.1 What makes a dataset acceptable (for the evaluation side)
| Must have | Why |
|---|---|
| **Speaker ID per utterance** | needed to build verification trials and compute EER |
| **Many speakers** (≥ 20 for evaluation, ideally 40+) | EER reliability |
| **Multiple utterances per speaker** (≥ 10, ≥ 2 s each) | enrollment + trial utterances |
| **Transcripts** | CER (content preservation) |
| Single speaker per file, clean-ish, 16 kHz+ | anonymizers assume one speaker |
| Known license allowing derivatives | you will publish anonymized versions |
| *Nice to have:* gender, age, region | gender-balanced trials, accent analysis |

### 4.2 Status (verified 2026-10-01)
| Dataset | Acceptable for… | Gap |
|---|---|---|
| [OpenSLR 42](https://www.openslr.org/42/): 16 spk, transcripts | ✅ eval speakers + CER | studio-only, short clips (~2–5 s) |
| [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset): 12 spk, 728 h | ✅ target pool / attacker fine-tune / eval | ❌ not for CER (ASR training data) |
| [FLEURS km_kh](https://huggingface.co/datasets/google/fleurs) | ✅ CER only | no speaker IDs |
| **Own recordings** (20–40 volunteers) | ✅ everything; the cleanest option | needs consent + ~8–10 h of your time |
| LibriSpeech / LibriTTS (English) | ✅ attacker pre-training, English pool | not Khmer |

**Verdict:** there is no ready-made Khmer anonymization benchmark (that is your gap). There is enough open data to *start*. A **credible** result needs ~20–40 more speakers (own recordings or advisor data).

---

## 5. See and hear it: demos and sources

### 5.1 Local hands-on demo (built for this project, runs on your Mac)
`notebooks/examples/first_week_demo/khmer_anonymization_demo.py` (was `demo/`) downloads real Khmer clips (SLR42), anonymizes them with **McAdams** and **kNN-VC**, and attacks them with **ECAPA**. It writes `notebooks/examples/first_week_demo/outputs/index.html` for side-by-side listening.

```bash
cd ~/Downloads/Speech-Model-Base-Research
.venv/bin/python notebooks/examples/first_week_demo/khmer_anonymization_demo.py      # ~3–5 min on M3 Pro (first run downloads ~1.3 GB)
open notebooks/examples/first_week_demo/outputs/index.html
```

**First results (2026-10-01; 4 trials, ignorant-style attacker, illustration only):**

| Speaker/clip | Original vs. own voice | McAdams | kNN-VC | kNN-VC vs. target voice |
|---|---|---|---|---|
| 7548/883571 | 0.577 | 0.262 | 0.330 | 0.561 |
| 7548/642620 | 0.585 | 0.151 | 0.235 | 0.538 |
| 3154/412961 | 0.592 | 0.306 | 0.287 | 0.608 |
| 3154/380942 | 0.675 | 0.301 | 0.272 | 0.673 |
| *Two different real speakers* | *0.257* | | | |

Reading the numbers:
1. Both systems push similarity down to about stranger level (~0.26) for this naive attacker.
2. kNN-VC output matches the *target* speaker about as well as that speaker's own voice (0.54–0.67): the voice really was replaced.
3. **Lesson (P4):** McAdams looks safe here, yet it fails against a semi-informed attacker in VPC 2024 (EER 4.5%). Attacker strength changes the conclusion, which is why the project must use the semi-informed attacker.
4. Clips are short (1.5–3 s), so ECAPA scores are noisy. This is not an EER.

### 5.2 Online demos (no install)
| What | Link | Status (2026-10-01) | Try this |
|---|---|---|---|
| **IMS Stuttgart speaker anonymization** (ASR → TTS pipeline, GAN pseudo-speakers) | [HF Space](https://huggingface.co/spaces/sarinam/speaker-anonymization) · [code](https://github.com/DigitalPhonetics/speaker-anonymization) | ✅ running (CPU) | Record English → anonymized. **Then record Khmer and hear it fail**: an English ASR+TTS pipeline can't handle Khmer (problem P2, live) |
| **OpenVoice V2** (zero-shot voice conversion) | [HF Space](https://huggingface.co/spaces/myshell-ai/OpenVoiceV2) · [code](https://github.com/myshell-ai/OpenVoice) | ✅ running | Convert your voice to a reference voice |
| **SA-toolkit** (Inria Nancy / Université de Lorraine; VPC B5/B6 models) | [Colab notebook](https://colab.research.google.com/github/deep-privacy/SA-toolkit/blob/master/SA-colab.ipynb) · [code](https://github.com/deep-privacy/SA-toolkit) · [HF Space](https://huggingface.co/spaces/Champion/SA-toolkit) | Space ❌ runtime error; **Colab works without a local install** | Run B5/B6 anonymization in Colab (uses an English ASR bottleneck) |

### 5.3 Listening pages (audio samples)
| What | Link |
|---|---|
| **kNN-VC demo**: samples, comparisons, *cross-lingual* (es↔de, de↔ja, zh↔es) | https://bshall.github.io/knn-vc/ |
| **Multilingual SSL-SAS**: anonymized Mandarin/Japanese samples (non-English, like Khmer) | https://nii-yamagishilab.github.io/multilingual-SSL-SAS-samples/ |
| **MUSA**: multilingual anonymization samples | https://yaoxunji.github.io/musa/ |
| **VoicePrivacy 2020**: original vs. anonymized LibriSpeech/VCTK | https://www.voiceprivacychallenge.org/vp2020/ |

### 5.4 Code to study (in this order)
1. [kNN-VC](https://github.com/bshall/knn-vc): simplest neural approach (~200 lines); used in the demo.
2. [Private kNN-VC](https://github.com/carlosfranzreb/private_knnvc): adds prosody anonymization; eval framework [SpAnE](https://github.com/carlosfranzreb/spane).
3. [SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS): pseudo-speaker embedding + HiFi-GAN.
4. [VoicePrivacy 2024](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024): official baselines + evaluation scripts.
5. [SA-toolkit](https://github.com/deep-privacy/SA-toolkit): research toolkit from the VPC organizers' lab.
