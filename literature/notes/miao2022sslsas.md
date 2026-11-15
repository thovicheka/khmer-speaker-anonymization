---
id: miao2022sslsas
title: Language-Independent Speaker Anonymization Approach using Self-Supervised Pre-Trained Models
authors: Miao et al. (Xiaoxiao Miao, Xin Wang, Erica Cooper, Junichi Yamagishi, Natalia Tomashenko)
year: 2022
venue: Odyssey 2022 (The Speaker and Language Recognition Workshop), pp. 279-286
link: https://arxiv.org/abs/2202.13097
theme: methods
read_by: Claude (agent)
date: 2026-11-14
---

# SSL-SAS: language-independent anonymization (Miao 2022)

**One-line takeaway:** SSL-SAS replaces the English speech recogniser in the VoicePrivacy baseline with a self-supervised HuBERT "soft content" encoder, so no language-specific model is needed; it matched the baseline's privacy on English with lower WER and still worked, with some loss, on Mandarin without retraining. Those two languages are the only ones tested.

Version read: arXiv v3 (27 Apr 2022). Page numbers are pages of the arXiv PDF, estimated from the extracted text [verify page]. Proceedings pages 279-286 come from the citation in Meyer et al. (2024), ref. [11].

## 1. Problem
The main VoicePrivacy 2020 baseline (B1) is complicated (F0 extractor, x-vector speaker encoder, ASR acoustic model, synthesis acoustic model, NSF vocoder) and its ASR part is trained on English, so "The system cannot be directly applied to another language" (§1, p. 1). The authors want a simpler anonymizer with **no explicit language-dependent model**, so it can be used for other languages "easily" (Abstract).

## 2. Method
Four parts (Figures 2-3, §3, pp. 2-3):
- **Content encoder: HuBERT-soft.** HuBERT is a model trained on lots of unlabelled audio. Plain HuBERT features still carry the speaker's voice; turning them into hard "units" with k-means removes the voice but causes mispronunciations. "Soft" units are the middle way: a linear layer on top of HuBERT predicts a probability over 200 discrete units (cosine similarity, temperature 0.1, Eq. 1, §3.1). Output: one 200-dimensional vector every 20 ms (T'/T = 1/320 at 16 kHz). Fine-tuned on LibriSpeech-train-clean-100 (§4.2.2). The HuBERT Base model itself was pre-trained on LibriSpeech-train-960 (§4.2.1), i.e. English audio.
- **Speaker encoder: ECAPA-TDNN** (192-dim embedding). Two versions: F-ECAPA (input = 80-dim filterbanks) and S-ECAPA (input = weighted HuBERT layers). Both trained on VoxCeleb2 dev (5,994 speakers) (§4.1).
- **Pitch: YAAPT** F0 extractor (§3.3).
- **Decoder: HiFi-GAN vocoder** that takes content + F0 + speaker vector directly, with no separate synthesis acoustic model (§3.4). Trained on LibriTTS-train-clean-100 (§4.2.2), i.e. English.
- **Anonymization step:** the same scheme as VPC B1. From an external pool of x-vectors (LibriTTS-train-other-500, English), pick the 200 farthest same-gender vectors and average 100 random ones of them to make a pseudo-speaker (§2.1). Difference: they use cosine distance, not PLDA (§4.2.2).

In short: "language-independent" here means no ASR, phone set or lexicon is needed. Every trained part (HuBERT, HiFi-GAN, speaker pool) is still trained on English data.

## 3. Data and evaluation
**Languages: English and Mandarin only** (Abstract; §4.3; §4.4). The systems were trained on English and applied to Mandarin "without training or fine tuning them on Mandarin data" (§4.4, p. 6). No other language is evaluated in this paper. Footnote 4 says wav2vec 2.0 as content encoder gave "similar results"; not shown.

- **English:** VoicePrivacy 2020 dev and test sets (LibriSpeech and VCTK speakers). Attacker ASV_eval^eng and ASR_eval^eng from VPC 2020, trained on LibriSpeech-train-clean-360 (§4.3, p. 5).
- **Mandarin:** a test set from AISHELL-3: 4,267 utterances from 44 speakers, split into 88 trial and 4,179 enrollment utterances, giving 10,120 trials (§4.4, p. 6). Attacker ASV_eval^mand = F-ECAPA trained on CN-Celeb 1 & 2. ASR = SpeechBrain Transformer trained on AISHELL-1 (150 h), scored with **CER** instead of WER (§4.4).
- **Attack scenarios (§4.2.1, Figure 5):** OO (unprotected), OA (ignorant attacker), AA (lazy-informed attacker, enrollment anonymized with different pseudo-speakers). Mandarin adds OR: original enrollment vs. resynthesis with the original speaker vector (§4.4). No semi-informed attacker (one retrained on anonymized data).
- **Naturalness:** predicted MOS from a MOS-prediction network (Cooper et al., 2022), shown only as box plots (Figure 6).

## 4. Key results
Speaker encoders alone on VoxCeleb1 test (Table 1, p. 4): EER F-ECAPA 1.10 %, S-ECAPA 0.87 %, original ECAPA 1.01 %, TDNN x-vector 2.23 %.

English, VPC 2020 **test** set EER % (Table 3, p. 5), OA / AA:
| System | Libri-F | Libri-M | VCTK-F | VCTK-M |
|---|---|---|---|---|
| VPC2020 B1 | 47.26 / 32.12 | 52.12 / 36.75 | 48.05 / 31.74 | 53.85 / 30.94 |
| S-ECAPA + HuBERT (continuous) | 20.99 / 14.42 | 12.92 / 14.52 | 26.03 / 16.72 | 17.57 / 16.30 |
| S-ECAPA + HuBERT-km | 46.17 / 36.13 | 44.99 / 38.98 | 48.51 / 33.64 | 52.81 / 32.61 |
| S-ECAPA + HuBERT-soft | 41.42 / 31.02 | 39.87 / 36.97 | 48.10 / 31.22 | 47.59 / 35.94 |
| F-ECAPA + HuBERT-soft | 41.24 / 29.74 | 42.54 / 33.18 | 50.31 / 29.32 | 48.11 / 30.71 |

OO (unprotected) test EER: 7.66, 1.11, 4.88, 2.06 for Libri-F, Libri-M, VCTK-F, VCTK-M (Table 3 caption). Dev-set numbers are in Table 2.

English WER % (Table 4, p. 5), Libri test / VCTK test: ground truth 4.15 / 12.82; B1 6.73 / 15.23; HuBERT continuous 4.47 / 13.89; HuBERT-km 7.80 / 21.74; S-ECAPA + HuBERT-soft 4.70 / 14.57; F-ECAPA + HuBERT-soft 4.69 / 14.86.
- Reading: continuous HuBERT keeps the voice (low EER = poor privacy); k-means hides the voice but raises WER; soft units balance the two (§4.3, p. 6).
- Predicted MOS: both HuBERT-soft systems "are expected to have higher naturalness" than B1 and B2 (Figure 6, §4.3). Only a figure, no exact numbers.

Mandarin (Tables 5-6, p. 6):
- EER % (OO / OR / OA / AA): F-ECAPA-HuBERT-soft 2.04 / 9.13 / 37.58 / 22.98; S-ECAPA-HuBERT-soft 2.04 / 13.45 / 40.81 / 23.26.
- CER %: ground truth 10.36; F-ECAPA resynthesis 14.81, anonymized 18.86; S-ECAPA resynthesis 14.95, anonymized 21.18.
- The authors' explanation of why anonymized CER is higher than resynthesis CER: "The increased CER is likely to be caused by the pseudo x-vectors obtained from the English x-vector pool, while used to generate Mandarin speech" (§4.4, p. 6). They suggest "Fixing the data mismatch" as future work.

## 5. Limits
Admitted by the authors:
- The English speaker pool likely hurts Mandarin content (§4.4).
- Future work is robustness to unseen acoustic conditions (§5).

What we notice:
- Only two languages; Mandarin is tonal, high-resource, and very different from Khmer. No Southeast Asian or low-resource language.
- "Language-independent" is a design claim (no language-specific module), not a measured property across many languages. All trained components are English-trained.
- Privacy on Mandarin drops clearly from English levels (OA about 37-41 % and AA about 23 % vs. near 50 % / 30-37 % on English), but there is no B1 baseline on Mandarin to compare against (B1 cannot run on Mandarin).
- Weak attackers only (ignorant and lazy-informed); no attacker retrained on anonymized speech, which later work shows is much stronger [verify: VPC 2024 results].
- Mandarin test: only 44 speakers and 88 trial utterances; no confidence intervals.
- MOS is predicted by a network trained on English-centric data and only shown for English.

## 6. What this means for our Khmer project
- **System source:** this is the paper behind our SSL-SAS systems (Track A). Cite it in `research/09_methods_overview.md` and `research/05_existing_systems_survey.md` when describing the architecture.
- **RQ1:** its "language-independent" claim is exactly what we test on Khmer. The paper itself only supports it for English -> Mandarin, so our Khmer results are new evidence, not a replication.
- **RQ3 (strong support):** the authors blame the English pseudo-speaker pool for the Mandarin CER rise and propose fixing the data mismatch. That is the same idea as our Khmer target pool (B1 `b_km_knnvc_kmpool`) and Khmer-fine-tuned vocoder (B6 `b_km_knnvc_vocft`). Cite in `research/06_khmer_adaptation_methods.md`.
- **RQ2 / evaluation:** they switched to CER for a language without word spaces (Mandarin). Same reasoning as our CER-not-WER choice for Khmer (`research/08_evaluation.md`). Their OR (resynthesis) condition matches our "resynthesis vs. anonymization" comparison and separates vocoder damage from anonymization damage.
- Their attackers are weaker than our semi-informed attacker, so their EERs are not directly comparable with ours.

## 7. Quotes worth keeping
> "Moreover, as an ASR AM is language-dependent, trained on English data, it is hard to adapt it into another language." (Abstract, p. 1)

> "we propose a simpler self-supervised learning (SSL)-based method for language-independent speaker anonymization without any explicit language-dependent model, which can be easily used for other languages." (Abstract, p. 1)

> "We directly used the proposed same anonymization systems from Section 4.3 on a Mandarin speaker anonymization task without training or fine tuning them on Mandarin data." (§4.4, p. 6)

> "The increased CER is likely to be caused by the pseudo x-vectors obtained from the English x-vector pool, while used to generate Mandarin speech." (§4.4, p. 6)

## 8. Sentences ready for the literature review
Miao et al. proposed a speaker anonymization system that replaces the language-dependent ASR bottleneck features of the VoicePrivacy 2020 baseline with HuBERT-based soft content units, combined with an ECAPA-TDNN speaker encoder, a YAAPT F0 extractor and a HiFi-GAN vocoder, and thereby avoids any explicit language-specific model (Miao et al., 2022). The system was evaluated only on English (VoicePrivacy 2020) and Mandarin (AISHELL-3) data; applied to Mandarin without retraining, it reached an ignorant-attacker EER of 37.58-40.81% while the CER of anonymized speech rose from 10.36% to 18.86-21.18% (Miao et al., 2022). The authors attributed part of this degradation to the mismatch between the English pseudo-speaker pool and the Mandarin input, which motivates the use of a target-language speaker pool in the present work (Miao et al., 2022).
