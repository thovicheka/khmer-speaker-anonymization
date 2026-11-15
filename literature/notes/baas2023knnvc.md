---
id: baas2023knnvc
title: Voice Conversion With Just Nearest Neighbors
authors: Baas et al. (Matthew Baas, Benjamin van Niekerk, Herman Kamper)
year: 2023
venue: Interspeech 2023 (arXiv 2305.18975)
link: https://arxiv.org/abs/2305.18975
theme: methods
read_by: Claude (agent)
date: 2026-11-14
---

# kNN-VC (Baas 2023)

**One-line takeaway:** You can change whose voice is speaking without training a conversion model: swap every WavLM frame of the source for the average of its 4 most similar frames from the target speaker, then turn the result back into audio with a HiFi-GAN vocoder trained on "prematched" features.

Page numbers refer to the arXiv v1 PDF (5 pages).

## 1. Problem
Voice conversion (VC) makes speech from person A sound like person B while keeping the words. The hardest version is "any-to-any": neither A nor B was seen during training, and only a few recordings of B are available. Recent systems did this well but became very complex, which makes them hard to reproduce and build on. The paper asks whether that complexity is needed at all (§1).

## 2. Method
kNN-VC has three parts: encoder, converter and vocoder (§3, Figure 1).

- **Encoder (WavLM-Large, layer 6).** A large self-supervised speech model, WavLM, turns audio into one 1024-number vector every 20 ms (§4.1). The model is never trained further, only used to extract features (§3.1). The authors chose layer 6 because later layers (22, 24) gave worse pitch and energy, and layer 6 is strongly linked to speaker identity, which helps the output sound like the target (§4.1).
- **Matching set.** All frames from the target speaker's recordings are thrown into one big "bag of vectors" (§3.1).
- **Converter (k-nearest neighbours).** For each source frame (the "query"), find the k = 4 most similar target frames by cosine distance and replace the source frame by their average (§3.2, §4.1). Because WavLM puts frames of the same sound (phone) close together, the chosen target frames should say the same sound, but in the target's voice. There is nothing to train here.
- **Vocoder (HiFi-GAN V1).** A neural network that turns feature vectors back into a waveform (§3.3, §4.1). It was trained on LibriSpeech train-clean-100 (§4.1).
- **Prematched vocoder training.** At inference time, the vocoder receives averaged frames picked from different places, which do not join smoothly and cause artifacts. So the authors train the vocoder on training utterances that were themselves rebuilt with kNN from other utterances of the same speaker. The vocoder then learns from inputs that look like what it will see later (§3.4).

The authors note this is close to older "concatenative" or "unit selection" VC, but using self-supervised features instead of hand-made units (§2).

## 3. Data and evaluation
- **Data:** English only. LibriSpeech dev-clean and test-clean, 40 speakers each, about 8 minutes of 16 kHz speech per speaker (§4). Vocoder training: LibriSpeech train-clean-100 (§4.1).
- **Objective test set:** 200 test-clean utterances (5 per speaker), each converted to the 39 other speakers, giving 7800 outputs per model (§4.3).
- **Intelligibility:** WER and CER from Whisper-base ASR (§4.3).
- **Speaker similarity (EER):** an x-vector speaker verification system tries to tell converted speech apart from real speech of the *target* speaker. Higher EER (max 50%) = converted speech is harder to distinguish from the real target = better similarity (§4.3). **Important: this EER measures similarity to the target, not privacy of the source.** It is not the same EER we report.
- **Subjective:** Amazon Mechanical Turk MOS (naturalness, 1-5; 2144 ratings from 61 listeners) and SIM (similarity, 1-4; 1636 ratings over 208 listeners) (§4.3).
- **Baselines:** VQMIVC, FreeVC, YourTTS (text-free mode), all using speaker embeddings averaged over the target's utterances (§4.2).
- **No privacy / anonymization evaluation, no attacker.**

## 4. Key results
Table 1 (LibriSpeech test-clean, about 8 min target data, prematched HiFi-GAN; p. 3):

| Model | WER ↓ | CER ↓ | EER ↑ | MOS ↑ | SIM ↑ |
|---|---|---|---|---|---|
| Testset topline | 5.96 | 2.38 | - | 4.24±0.07 | 3.19±0.09 |
| VQMIVC | 59.46 | 37.55 | 2.22 | 2.70±0.11 | 2.09±0.12 |
| YourTTS | 11.93 | 5.51 | 25.32 | 3.53±0.09 | 2.57±0.12 |
| FreeVC | 7.61 | 3.17 | 8.97 | 4.07±0.07 | 2.38±0.11 |
| kNN-VC | 7.36 | 2.96 | 37.15 | 4.03±0.08 | 2.91±0.11 |

- kNN-VC matches the best baseline (FreeVC) on naturalness and intelligibility and is clearly better on target-speaker similarity (§5.1, Table 1).
- Prematched vocoder training gives higher EER and lower WER at every amount of target data (§5.2, Figure 2, dev-clean). Figure 2 values are only shown as a plot; we do not quote numbers from it.
- Less target data hurts both intelligibility and similarity; gains level off: 5 minutes performs very similarly to the full ~8 minutes (§5.2).
- With less than 30 s of target data, the more complex baselines do better (§5.2).
- k = 4 is robust; with ≥10 minutes of reference audio, larger k (around k = 20) may help (§4.1).
- Inference with 8 minutes of reference audio is faster than real time on a consumer 8 GB VRAM GPU (§4.1).
- Cross-lingual conversion (German source to Japanese target) is shown only as a demo, not measured (§5.1).

## 5. Limits
- **Authors admit:** quality drops with little target data (below 30 s the baselines win, §5.2); out-of-distribution references (other languages, whisper, non-speech) left to future work (§5.1, §6).
- **We notice:**
  - English only; the "cross-lingual" claim is a demo page, not a measured result. Nothing about tonal or non-English phone sets, and nothing about Khmer.
  - It is a *voice conversion* paper, not an anonymization paper. No attacker, no privacy EER. Copying target frames gives good target similarity but says nothing about whether the source speaker can still be recognised (rhythm, timing and prosody come from the source, since every source frame is kept in place).
  - Only 40 test speakers; ASR is Whisper-base, speaker verifier is an x-vector model.
  - The vocoder is trained on English LibriSpeech only.

## 6. What this means for our Khmer project
- **Core method of our flagship.** B1 `b_km_knnvc_kmpool` and B6 `b_km_knnvc_vocft` are kNN-VC: WavLM layer 6 features, k-NN matching, HiFi-GAN. B1 changes the *matching set* (a Khmer target-speaker pool instead of English targets); B6 also fine-tunes the HiFi-GAN vocoder on Khmer. This paper is the reference for every design choice we did not change (layer 6, k = 4, cosine distance, prematched vocoder).
- **Why B6 makes sense.** §3.3-3.4 show the vocoder is sensitive to what it is fed and that training it on data that looks like inference data helps. The original vocoder only saw English. Fine-tuning it on Khmer (B6) follows the same logic; our B6 result (semi-informed EER 43.67%, CER 23.51% on 43 Khmer test speakers) is our evidence it works on Khmer, not this paper's.
- **Why a Khmer pool makes sense.** §5.2 shows quality depends on how well the matching set covers the phones in the source. An English target pool cannot contain Khmer-specific sounds, so a Khmer pool (B1/B6) should give better content. This supports RQ3 (Khmer adaptation).
- **Do not mix up EERs.** Their EER (37.15 for kNN-VC) is target-similarity EER computed with an x-vector verifier; ours is a privacy EER from an ECAPA-TDNN attacker on the *source* speaker. The numbers are not comparable. Say this explicitly in `research/08_evaluation.md`.
- **Motivates Private kNN-VC.** Because each source frame keeps its position, kNN-VC keeps the source speaker's timing; later work (franzreb2025privateknnvc) shows this leaks identity. That is why we also test Private kNN-VC.
- **Cite in:** `research/09_methods_overview.md` (method description), `research/06_khmer_adaptation_methods.md` (B1/B6 rationale), `research/05_existing_systems_survey.md` (foreign baseline), literature review.

## 7. Quotes worth keeping
> "Instead of training an explicit conversion model, we simply use k-nearest neighbors regression" (§1, p. 1)

> "Specifically, we replace each query frame with the average of its k-nearest neighbors in the matching set." (§3.2, p. 2)

> "we found that using a layer with high correlation with speaker identification – layer 6 in WavLM-Large – was necessary for good speaker similarity and retention of the prosody information from the source utterance." (§4.1, p. 2)

> "However, with limited target data (less than 30s), intelligibility and target speaker similarity decrease to a point where the more complex baselines perform better" (§5.2, p. 4)

## 8. Sentences ready for the literature review
k-nearest neighbours voice conversion (kNN-VC) replaces each frame of a source utterance's WavLM representation with the mean of its k closest frames from a target speaker's reference audio and synthesises the result with a HiFi-GAN vocoder, without training a dedicated conversion model (Baas et al., 2023). On LibriSpeech test-clean, kNN-VC achieved intelligibility comparable to FreeVC (WER 7.36% versus 7.61%) while substantially improving target-speaker similarity, and training the vocoder on prematched features further improved both intelligibility and similarity (Baas et al., 2023). However, its evaluation was restricted to English and addressed voice conversion rather than anonymization, so its ability to conceal the source speaker was not assessed (Baas et al., 2023).
