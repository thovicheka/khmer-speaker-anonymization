---
id: wang2026crosslingualvc
title: Exploring Cross-Lingual Voice Conversion Methods for Anonymizing Low-Resource Text-to-Speech
authors: Wang et al. (Shenran Wang, Aidan Pine, Mengzhe Geng)
year: 2026
venue: EACL 2026, Volume 2 (Short Papers), pp. 225-231
link: https://doi.org/10.18653/v1/2026.eacl-short.16 (PDF: https://aclanthology.org/2026.eacl-short.16.pdf)
theme: multiling
read_by: Claude (agent)
date: 2026-11-14
---

# Cross-lingual VC for anonymizing low-resource TTS (Wang 2026)

**One-line takeaway:** For two Canadian Indigenous languages with very few speakers, training a StyleTTS2 voice model together with English (LibriTTS-R) data and then speaking with an English speaker's style gave the most consistent drop in voice similarity, but without a language embedding the output picks up a strong English accent, and privacy was measured only by a speaker-similarity score, not by an attacker.

Page numbers are the proceedings page numbers printed on the PDF (225-231).

## 1. Problem
Indigenous-language communities in Canada want text-to-speech (TTS) for language teaching, but the few people who recorded the training data are well known in their communities. A TTS model that can say anything in their voice puts their reputation at risk and could make scams more believable (§1, p. 225). The paper asks which voice-conversion strategy best hides the original speaker's identity in a low-resource TTS system while keeping the speech natural.

Note: this is anonymization of a **TTS voice** (the synthetic voice must not sound like the donor), not anonymization of recorded speech, which is what our project does.

## 2. Method
All experiments use **StyleTTS2**, a TTS model that learns a "style embedding" (speaker and prosody) from a reference audio clip (§1, p. 225; §3, p. 226). Three families of methods (§1, p. 225):
1. **Inference-time edits of the style embedding, no retraining (§3.2, p. 226):** on a model trained only on nêhiyawêwin:
   - *Average*: the mean style embedding of all of a speaker's clips.
   - *Gender Steering*: add the (mean female minus mean male) offset to male embeddings, and the reverse.
   - *Gender Average*: replace each embedding with the mean of all speakers of that gender.
   - *Noise*: add Gaussian noise to the embedding.
   - *Custom*: use style embeddings from 5 male and 5 female LibriTTS-R (English) speakers; results averaged over the 10 runs.
   - On SENĆOŦEN only the baseline and Custom settings were run.
2. **Off-the-shelf voice conversion (§3.3, p. 226):** four pre-trained **Seed-VC** models (v1-base, v1-small, v1-xlsr, v2) applied to the no-conversion TTS output, with the same 10-speaker Custom procedure; for v2, accent/similarity settings varied (Appendix A, Tables 4-5).
3. **Training-time cross-lingual speaker transfer (§3.4, pp. 226-227):** train multilingual StyleTTS2 models from scratch on the low-resource language(s) plus English LibriTTS-R, then use English LibriTTS-R speakers (5 male, 5 female, averaged) as the style reference. Two variants: **with** language embeddings (added to style encoders, prosodic text encoder and text encoder, Fig. 1, p. 227) and **without**. 6 multilingual models in total: CRK-ENG, STR-ENG, CRK-STR-ENG, each with and without language embedding.

A "no conversion" baseline uses each speaker's own clip as reference (§3.1, p. 226).

## 3. Data and evaluation
- **Languages (Table 1, p. 226; §2, pp. 225-226):**
  - **nêhiyawêwin (Plains Cree, CRK)**, an Algonquian language: train 5,516 utterances, 8.17 h, 8 speakers; validation 100 / 0.16 h / 7; test 100 / 0.15 h / 7.
  - **SENĆOŦEN (STR)**, a Salish language with a large consonant inventory: train 6,931 utterances, 3.94 h, **2 speakers**; validation 100 / 0.05 h / 2; test 100 / 0.06 h / 2.
  - **English, LibriTTS-R** (train-clean-100 subset): train 31,358 / 52.69 h / 247 speakers; validation 100 / 0.16 h / 72; test 100 / 0.18 h / 76.
  - Total train: 43,801 utterances, 64.58 h, 257 speakers.
- Only the nêhiyawêwin and SENĆOŦEN test sets are evaluated, and **all their test speakers were seen in training** (§2, p. 226).
- **Metrics (§4, p. 227):** quality = predicted PESQ and SI-SDR (torchaudio-squim) and predicted MOS (UTMOS); identity = **SECS**, the mean cosine similarity of Resemblyzer speaker embeddings between generated audio and ground truth (lower = better anonymization); accent = **CRK-Conf**, the MMS-LID confidence that the audio is nêhiyawêwin (no language-ID model exists for SENĆOŦEN, so only CRK).
- **No EER, no attacker (ignorant/lazy/semi-informed), no WER/CER, no human listening test.**

## 4. Key results
**nêhiyawêwin (Table 2, p. 228)** — PESQ / SI-SDR / MOS / SECS (lower better) / CRK-Conf:
| Setting | PESQ | SI-SDR | MOS | SECS | CRK-Conf |
|---|---|---|---|---|---|
| Ground Truth | 3.58 | 25.48 | 3.27 | 1.00 | 0.53 |
| CRK No Conversion | 3.83 | 27.28 | 3.43 | 0.87 | 0.67 |
| CRK Average | 4.09 | 30.40 | 4.02 | 0.64 | 0.70 |
| CRK Steering Male to Female | 3.74 | 25.92 | 3.73 | 0.81 | 0.61 |
| CRK Steering Female to Male | 3.82 | 27.11 | 3.70 | 0.85 | 0.63 |
| CRK Gender Average | 4.01 | 28.43 | 3.89 | 0.72 | 0.64 |
| CRK Noise | 3.78 | 26.74 | 3.76 | 0.86 | 0.69 |
| CRK Custom | 3.91 | 27.56 | 4.06 | 0.63 | 0.62 |
| + SeedVC-v1-base Default | 2.46 | 7.99 | 2.34 | 0.54 | 0.12 |
| + SeedVC-v1-xlsr Default | 3.71 | 25.62 | 3.98 | 0.58 | 0.51 |
| + SeedVC-v1-small Default | 3.45 | 19.76 | 3.76 | 0.55 | 0.25 |
| + SeedVC-v2 Similarity = 0 | 3.33 | 19.00 | 3.84 | 0.53 | 0.02 |
| + SeedVC-v2 Similarity = 0.3 | 3.32 | 18.96 | 3.79 | 0.53 | 0.02 |
| + SeedVC-v2 Similarity = 0.5 | 3.29 | 18.98 | 3.77 | 0.52 | 0.03 |
| + SeedVC-v2 Similarity = 1 | 3.23 | 18.07 | 3.64 | 0.53 | 0.02 |
| + SeedVC-v2 Not converting style | 3.23 | 17.98 | 3.67 | 0.54 | 0.17 |
| CRK-ENG Custom (with lang. emb.) | 3.92 | 29.57 | 4.03 | 0.63 | 0.67 |
| CRK-STR-ENG Custom (with lang. emb.) | 3.92 | 28.81 | 3.76 | 0.61 | 0.55 |
| CRK-ENG Custom (no lang. emb.) | 3.91 | 30.03 | 4.25 | 0.52 | 0.003 |
| CRK-STR-ENG Custom (no lang. emb.) | 4.05 | 29.98 | 4.23 | 0.54 | 0.06 |

**SENĆOŦEN (Table 3, p. 228)** — PESQ / SI-SDR / MOS / SECS. The PDF text extraction merged the rows of this table; values below were re-aligned by hand **[verify row alignment against the PDF]**:
| Setting | PESQ | SI-SDR | MOS | SECS |
|---|---|---|---|---|
| Ground Truth | 3.29 | 23.05 | 3.17 | 1.00 |
| STR No Conversion | 3.40 | 23.75 | 3.21 | 0.87 |
| STR Custom (inference-time) | 3.55 | 24.64 | 3.29 | 0.74 |
| STR-ENG Custom (with lang. emb.) | 3.53 | 24.50 | 3.43 | 0.69 |
| CRK-STR-ENG Custom (with lang. emb.) | 3.57 | 25.16 | 3.40 | 0.69 |
| STR-ENG Custom (no lang. emb.) | 3.82 | 28.26 | 3.93 | 0.56 |
| CRK-STR-ENG Custom (no lang. emb.) | 3.87 | 28.37 | 3.87 | 0.56 |

**Main findings stated by the authors (§4, p. 228; §5, pp. 228-229):**
- Most inference-time edits keep high naturalness but also high similarity (poor anonymization); Average and Custom are the exceptions on nêhiyawêwin, but Custom works less well on SENĆOŦEN (SECS 0.74).
- Seed-VC lowers similarity but costs quality (e.g. v1-base MOS 2.34) and destroys the nêhiyawêwin accent (CRK-Conf as low as 0.02).
- Models without a language embedding score slightly better on quality and similarity but have a strong English accent (CRK-Conf 0.003 and 0.06).
- Models trained with language embeddings are judged "the most robust solution"; adding more languages is not always better (CRK-ENG beats CRK-STR-ENG on most metrics).
- Appendix C (Table 7, p. 231): picking the top 32 style dimensions by PCA or logistic regression gave results similar to the other inference-time methods (e.g. PCA-top32/Custom SECS 0.63).

## 5. Limits
**Admitted by the authors:** no human evaluation because of the small number of speakers; all metrics are predicted by pre-trained models "which could contain bias or errors" (Limitations, p. 229); a need for better metrics for cross-lingual VC (§5, p. 229).

**What we notice:**
- **Privacy is not measured with an attacker.** SECS from Resemblyzer is only a similarity score; there is no EER, no ignorant/lazy/semi-informed attacker, and no threat model. A SECS of 0.52-0.63 says nothing about whether a trained attacker could still re-identify the speaker.
- Very few speakers (2 for SENĆOŦEN, 8 for nêhiyawêwin), 100 test utterances per language, all test speakers seen in training, and no confidence intervals.
- No intelligibility measure (WER/CER), so "preserving ... intelligibility" in §5 is not backed by a number in the paper **[verify: no WER/CER table found]**.
- UTMOS, PESQ and SI-SDR predictors and Resemblyzer are English-centric, a point the paper only partly raises.
- TTS-voice anonymization, not speech anonymization: the method changes the voice of a synthesizer, not of a given recording.

## 6. What this means for our Khmer project
- **Closest published setting to ours** (low-resource, non-English language, few speakers, anonymization through voice conversion), and it shows the same core trade-off we see: borrowing voices from a large English pool lowers similarity, but can carry English accent/language into the output. This matches our choice of a **Khmer target pool** for kNN-VC (B1/B6) instead of an English one, and supports RQ3 (Khmer adaptations). It is a useful citation for why we measure Khmer intelligibility (CER) and do not rely only on an English quality predictor.
- **Contrast for RQ2 / evaluation:** they measure privacy only with a speaker-similarity score, while we use EER under three attacker models with bootstrap CIs. We can cite it as an example of low-resource anonymization work that lacks attacker-based evaluation, which is part of the gap our evaluation fills.
- Their language-ID accent check (MMS-LID) is an idea we could borrow: check that our anonymized speech is still recognised as Khmer **[idea, not yet tested; MMS-LID Khmer support: verify]**.
- **Chapters:** literature review (multilingual / low-resource theme), `research/06_khmer_adaptation_methods.md` (target pool language), `research/08_evaluation.md` (why attacker-based EER instead of SECS).

## 7. Quotes worth keeping
> "cross-lingual speaker transfer via multilingual training with English data produces the most consistent results across both languages." (Abstract, p. 225)

> "While models trained without language embeddings gave slightly better measures in terms of quality and similarity compared to models with language embeddings, we find them having a strong English accent due to the entanglement of speaker and language." (§4, p. 228)

> "off-the-shelf voice conversion systems sacrifice too much quality for lower similarity." (§4, p. 228)

> "Due to the limited number of speakers, we were unable to perform human evaluations on our models." (Limitations, p. 229)

## 8. Sentences ready for the literature review
Wang et al. compared inference-time style-embedding edits, off-the-shelf Seed-VC conversion and multilingual training with English LibriTTS-R data for anonymizing StyleTTS2 voices in two Canadian Indigenous languages, nêhiyawêwin and SENĆOŦEN, and concluded that multilingual training with language embeddings gave the most robust trade-off between naturalness and reduced speaker similarity (Wang et al., 2026). They further reported that models trained without language embeddings produced speech with a strong English accent, attributing this to the entanglement of speaker and language information (Wang et al., 2026). Their privacy evaluation, however, relied solely on a speaker-embedding cosine similarity rather than on the verification error rate of an attacker, which leaves the robustness of these anonymized voices against informed attackers unexamined (Wang et al., 2026).
