---
id: tomashenko2024plan
title: The VoicePrivacy 2024 Challenge Evaluation Plan
authors: Tomashenko et al. (Tomashenko, Miao, Champion, Meyer, Wang, Vincent, Panariello, Evans, Yamagishi, Todisco)
year: 2024
venue: arXiv preprint 2404.02677 (version 2.0, v2 dated 12 Jun 2024)
link: https://arxiv.org/abs/2404.02677
theme: vpc
read_by: Claude (agent)
date: 2026-11-14
---

# VoicePrivacy 2024 evaluation plan (Tomashenko 2024)

**One-line takeaway:** VoicePrivacy 2024 judges a voice anonymizer by one privacy number (EER of a semi-informed attacker who anonymizes the enrollment speech and retrains ECAPA-TDNN on anonymized LibriSpeech-360) and two utility numbers (WER from a fixed English ASR, UAR from an emotion recognizer), and ranks systems only among those that pass a minimum EER of 10, 20, 30 or 40 %.

Read in full: all 19 pages of arXiv v2 (text extracted through alphaXiv), including Tables 1-12 and the references. Page numbers below are the PDF page numbers printed at the bottom of each page.

## 1. Problem
Speech recordings reveal who is speaking, and privacy law (GDPR) treats that as personal data (§1, p. 2). The VoicePrivacy Challenge asks teams to build a "voice anonymization" system: change the voice so the speaker cannot be recognised, but keep the words and, new in 2024, the emotion (§1, p. 2). This document is the rule book for the 2024 edition: what the system must do, which data and models may be used, how privacy and usefulness are measured, and how systems are ranked. It matters because almost every recent anonymization paper, including our evaluation protocol, follows these rules.

## 2. Method
This is an evaluation plan, not a new model. Its "method" is the evaluation game.

**The game (§2, p. 2).** A *user* shares speech (called *trial* utterances) for two downstream jobs: speech recognition (ASR) and speech emotion recognition (SER). An *attacker* wants to find out who spoke each trial utterance.

**What an anonymization system must do (§2.1, p. 2):**
- (a) output a speech waveform;
- (b) hide the speaker *per utterance*: each utterance gets a pseudo-speaker chosen independently of the other utterances, by the same process for all utterances, without using speaker labels. If the choice uses random numbers, they must differ per utterance. Giving every utterance the same single pseudo-speaker is also allowed;
- (c) not distort the words or the emotion.

**Attack model (§2.2, p. 3; §4.2, p. 6).** The attacker has (a) several enrollment utterances of each speaker and (b) the anonymization system itself. The attacker:
1. anonymizes the enrollment utterances with the same system (same per-utterance pseudo-speaker process as the trial data, §4.2, p. 6);
2. anonymizes LibriSpeech-train-clean-360 and retrains the speaker verification (ASV) model on it from scratch, called ASV_eval^anon (§4.2, p. 6);
3. averages all enrollment utterances of a speaker into one speaker vector, compares it with each trial vector by cosine similarity, and decides same / different speaker by a threshold (§4.2, p. 6).

The plan calls this attacker **semi-informed** (§4.2, p. 6, citing [3, 9]; [9] is Srivastava et al. 2020, see `srivastava2020informed.md`) and says "This attack model is the strongest known to date" (§2.2, p. 3).

**How each attacker type is defined in this document (precisely).**
- **Semi-informed:** defined as above (§2.2, §4.2). This is the *only* attacker this plan uses for scoring.
- **Ignorant:** *not defined in this document.* The word does not appear in the 2024 plan. It comes from Srivastava et al. 2020 and the 2020/2022 VoicePrivacy plans [verify in the 2022 plan, arXiv 2203.12468]. The 2024 submission package still asks for scores of an ASV trained on original data (`exp/asv_orig`, §8.2, p. 14), but the plan does not say what enrollment/trial data that model is scored on [verify in the 2024 GitHub scripts].
- **Lazy-informed:** *not defined in this document.* The term does not appear. It comes from earlier VoicePrivacy work (anonymized enrollment, ASV trained on original data) [verify source: VPC 2020 plan or Srivastava et al. 2022 TASLP].

**Six baseline anonymizers (§5, pp. 7-12):**
- **B1** (§5.1, pp. 8-9): x-vector + bottleneck (BN) features + F0, then a neural source-filter (NSF) vocoder. The pseudo x-vector is the average of N* = 100 vectors chosen at random among the N = 200 farthest (by PLDA) in a pool from LibriTTS-train-other-500. Same as VPC 2022 B1.b but per utterance.
- **B2** (§5.2, p. 9): McAdams coefficient, pure signal processing (LPC pole phases raised to the power α, α ~ U(0.5, 0.9) per utterance). No training data.
- **B3** (§5.3, p. 10): phone transcription + GAN-generated artificial speaker embedding (cosine distance to the original must exceed 0.3) + FastSpeech2/HiFi-GAN (IMS-Toucan); pitch and energy per phone multiplied by random values in [0.6, 1.4).
- **B4** (§5.4, pp. 10-11): neural audio codec language model: HuBERT semantic tokens + a random acoustic prompt from a pseudo-speaker pool, Bark decoder-only transformers, EnCodec decoder.
- **B5 / B6** (§5.5, p. 12): ASR bottleneck features with vector quantization (VQ) + F0 + a one-hot target speaker (247 LibriTTS-train-clean-100 speakers), HiFi-GAN. B5's ASR model = wav2vec2 + 3 TDNN-F layers; B6's = 12 TDNN-F layers only.

## 3. Data and evaluation
**Language:** English only.

**ASV / ASR test data (Table 2, p. 5):**

| Subset | | Female | Male | Total | #Utterances |
|---|---|---|---|---|---|
| LibriSpeech dev-clean | Enrollment | 15 | 14 | 29 | 343 |
| | Trial | 20 | 20 | 40 | 1,978 |
| LibriSpeech test-clean | Enrollment | 16 | 13 | 29 | 438 |
| | Trial | 20 | 20 | 40 | 1,496 |

Trial pairs (Table 5, p. 7): test-clean has 997 same-speaker (548 F, 449 M) and 20,653 different-speaker pairs (11,196 F, 9,457 M); dev-clean 1,348 same-speaker and 27,362 different-speaker pairs. Trials and EERs are given separately for female and male (Tables 5, 9), and the reported figure is the average of the two (Table 9). The plan does not state in words that cross-gender pairs are excluded [verify in the scripts].

**SER test data (§3.2, p. 5; Table 3, p. 5):** IEMOCAP, 12 h, 5 female + 5 male English actors, 4 emotions (neutral, sadness, anger, happiness; excitement merged into happiness), leave-one-conversation-out 5-fold cross-validation.

**Evaluation models (§4.1, p. 5; Table 4, p. 6):**
- ASV (privacy): ECAPA-TDNN, 512 channels, SpeechBrain VoxCeleb recipe adapted to LibriSpeech (§4.2, p. 6), trained on LibriSpeech-train-clean-360: 363.6 h, 921 speakers (439 F, 482 M), 104,014 utterances (Table 4). Retrained by each participant on *their own anonymized* train-clean-360.
- ASR (utility): wav2vec2-large-960h-lv60-self fine-tuned on LibriSpeech-train-960 (960.9 h, 2,338 speakers, Table 4), SpeechBrain; **fixed and trained on original data** (§4.3.1, p. 7).
- SER (utility): wav2vec2-based SpeechBrain IEMOCAP model, one per fold, trained on original data (§4.3.2, p. 7).

**Metrics:**
- **Privacy = EER** (§4.2, pp. 6-7): the threshold where false-alarm rate = miss rate. Higher EER = more privacy.
- **Utility 1 = WER** (§4.3.1, p. 7): (substitutions + deletions + insertions) / reference words. Lower = better.
- **Utility 2 = UAR** (§4.3.2, p. 7): mean of per-class recalls over the 4 emotions, averaged over 5 folds. Higher = better.
- **Removed compared with 2022:** voice distinctiveness (G_VD) and intonation (ρF0) "are no longer used"; all data are anonymized per utterance; only objective evaluation (executive summary, p. 1).

**Minimum-privacy conditions and ranking (§4.1, p. 6; §6, p. 13; §8.2, p. 14):**
- N = 4 conditions with minimum target EERs: EER1 = 10 %, EER2 = 20 %, EER3 = 30 %, EER4 = 40 % (§4.1, p. 6).
- A submission to condition i must have an *average EER on the evaluation set* greater than EER_i (§4.1, p. 6). §6 (p. 13) words it as intervals: [10,20), [20,30), [30,40), [40,100).
- Inside each condition, systems are ranked separately by (1) increasing WER and (2) decreasing UAR (§4.1, p. 6; §6, p. 13).
- With three or more submissions in a condition, only the one with the lowest WER and the one with the highest UAR are ranked (§8.2, p. 14).
- Participants must not change the ASV architecture or hyper-parameters, nor retrain the ASR or SER models (§6, p. 13). Only resources in Table 1 (pp. 3-4) are allowed.

Note: §6 and §8.2 point to "Section 4.2" for the conditions, but they are defined in §4.1 (a cross-reference slip in the document).

## 4. Key results
Baseline results (all numbers in %; Tables 9-11, pp. 13-14).

**EER (Table 9, p. 13):**

| Dataset | Gender | Orig. | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|---|---|
| LibriSpeech-dev | female | 10.51 | 10.94 | 12.91 | 28.43 | 34.37 | 35.82 | 25.14 |
| | male | 0.93 | 7.45 | 2.05 | 22.04 | 31.06 | 32.92 | 20.96 |
| | Average dev | 5.72 | 9.20 | 7.48 | 25.24 | 32.71 | 34.37 | 23.05 |
| LibriSpeech-test | female | 8.76 | 7.47 | 7.48 | 27.92 | 29.37 | 33.95 | 21.15 |
| | male | 0.42 | 4.68 | 1.56 | 26.72 | 31.16 | 34.73 | 21.14 |
| | Average test | 4.59 | 6.07 | 4.52 | 27.32 | 30.26 | 34.34 | 21.14 |

**WER (Table 10, p. 14):** dev: Orig. 1.80, B1 3.07, B2 10.44, B3 4.29, B4 6.15, B5 4.73, B6 9.69. test: Orig. 1.85, B1 2.91, B2 9.95, B3 4.35, B4 5.90, B5 4.37, B6 9.09.

**UAR (Table 11, p. 14):** IEMOCAP-dev: Orig. 69.08, B1 42.71, B2 55.61, B3 38.09, B4 41.97, B5 38.08, B6 36.39. IEMOCAP-test: Orig. 71.06, B1 42.78, B2 53.49, B3 37.57, B4 42.78, B5 38.17, B6 36.13.

**Authors' reading (§5.6, pp. 12-13):** B3-B6 protect privacy better than B1 and B2; the highest EER is B5's; the best WER is B1's; the best UAR is B2's.

What we notice in these tables (our reading, not the authors' words):
- No baseline reaches the 40 % condition; the best average test EER is B5's 34.34 (Table 9).
- Against the semi-informed attacker, B2 (McAdams) gives an average test EER of 4.52, slightly below the original data's 4.59 (Table 9): signal-processing anonymization gives almost no protection against this attacker.
- Every baseline loses a lot of emotion: UAR drops from 71.06 (Orig.) to between 36.13 and 53.49 on IEMOCAP-test (Table 11).

## 5. Limits
Admitted by the authors:
- A badly trained ASV_eval^anon "can overestimate the EER and give a false sense of privacy"; the organizers keep the right to modify scripts or mark such submissions (footnote 6, p. 6).
- The plan is the rules only; results of participants are in the later challenge paper (`tomashenko2026third`).

What we notice:
- English only (LibriSpeech, IEMOCAP); nothing about tonal or non-spaced languages.
- Only one attacker is scored. Ignorant and lazy-informed attackers, which earlier editions and many papers report, are not defined here.
- Utility is ASR/SER-centred: no naturalness score and no intonation score (ρF0 was removed, executive summary p. 1). A system can keep words and emotion while sounding robotic and still rank well.
- Only 29 enrollment / 40 trial speakers per set (Table 2): confidence intervals are not given in the plan.
- Ranking inside an EER band ignores how far above the threshold a system is.

## 6. What this means for our Khmer project
This is the source protocol for `eval_v2` and the main citation for `research/08_evaluation.md` (RQ2) and for the method chapter `research/09_methods_overview.md`. Our "B" baseline names are our own and must not be confused with VPC's B1-B6.

Where our Khmer protocol is the same:
- ECAPA-TDNN as attacker ASV; EER as the privacy metric; enrollment anonymized by the same system; average enrollment vector + cosine scoring; per-gender trials.
- A semi-informed attacker that has seen anonymized speech of *other* speakers.

Where our Khmer protocol differs (state each one in the thesis):
1. **CER instead of WER.** Written Khmer has no spaces between words, so word boundaries are ambiguous and WER is unreliable. We use CER from Qwen3-ASR-0.6B-Khmer. Like VPC 2024 (§4.3.1), the ASR is fixed and was trained on original (not anonymized) speech. Our CER numbers cannot be compared with VPC WER numbers.
2. **English-trained attacker.** VPC trains the semi-informed ASV **from scratch** on anonymized LibriSpeech-train-clean-360 (363.6 h, 921 speakers, Table 4) and tests in the **same language**. We **fine-tune** a pretrained ECAPA on 2.33 h of anonymized English LibriSpeech (`attacker_train_v2`, 231 speakers) and test on **Khmer**. By the plan's own warning (footnote 6, p. 6), a weaker attacker can overestimate EER, so our EER-semi is probably an upper bound on privacy [hypothesis].
3. **No emotion metric for Khmer.** VPC's second utility metric is UAR on IEMOCAP. No Khmer speech emotion recognizer exists, so we cannot measure emotion preservation; this is a stated gap.
4. **Three attackers, not one.** We report ignorant, lazy-informed and semi-informed EER. Only the semi-informed one is from this plan; cite Srivastava et al. 2020 and earlier VPC plans for the other two.
5. **Extra utility metrics.** We keep ρF0 (which VPC dropped in 2024) and add UTMOSv2 naturalness. Both are our additions, not VPC 2024 metrics.
6. **Statistics.** We add speaker-bootstrap confidence intervals; the plan reports point EERs only.
7. **Pseudo-speaker rule.** VPC requires per-utterance pseudo-speakers (§2.1b). Some of our systems (e.g. speaker-level pseudo-voice systems) break this rule; when comparing to VPC, say which systems follow it.
8. **Condition bands.** We could place our systems in VPC's 10/20/30/40 % EER bands to give a familiar reading, but because of points 1-2 the bands are not strictly comparable.

## 7. Quotes worth keeping
> "The task is to develop a voice anonymization system for speech data which conceals the speaker's voice identity while protecting linguistic content and emotional states." (executive summary, p. 1)

> "In line with the considered application scenarios, the requirements that anonymization preserves voice distinctiveness and intonation are removed, hence the associated G_VD and ρF0 metrics are no longer used." (executive summary, p. 1; subscripts flattened from the PDF)

> "Using this information, the attacker anonymizes the enrollment utterances to reduce the mismatch with the trial utterances, and trains an ASV system adapted to that specific anonymization system. This attack model is the strongest known to date, hence we consider it as the most reliable for privacy assessment." (§2.2, p. 3)

> "It is critical that the ASV_eval^anon system is well trained, indeed a badly trained system can overestimate the EER and give a false sense of privacy [46]." (footnote 6, p. 6; sub/superscripts flattened from the PDF)

> "Unlike the 2022 challenge edition, this ASR evaluation model is fixed, and trained and fine-tuned on original (unprocessed) data." (§4.3.1, p. 7)

## 8. Sentences ready for the literature review
The VoicePrivacy 2024 Challenge formulates voice anonymization as a game between a user who shares utterances for downstream speech and emotion recognition and an attacker who seeks to re-identify the speakers, and it requires anonymization to be performed independently for each utterance (Tomashenko et al., 2024).

Privacy is measured as the equal error rate of a semi-informed attacker who anonymizes the enrollment data with the system under evaluation and retrains an ECAPA-TDNN verifier on anonymized LibriSpeech-train-clean-360, whereas utility is measured by the word error rate of a fixed ASR model and the unweighted average recall of a speech emotion recognizer, both trained on unprocessed data; systems are ranked by utility within minimum-EER conditions of 10, 20, 30 and 40% (Tomashenko et al., 2024).

The present study adopts this protocol with three deviations imposed by the target language: character error rate replaces word error rate because written Khmer does not delimit words, the semi-informed attacker is fine-tuned on anonymized English rather than in-language speech, and emotion preservation is not measured because no Khmer speech emotion recognizer is available (cf. Tomashenko et al., 2024).
