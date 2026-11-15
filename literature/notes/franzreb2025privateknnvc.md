---
id: franzreb2025privateknnvc
title: "Private kNN-VC: Interpretable Anonymization of Converted Speech"
authors: Franzreb et al. (Carlos Franzreb, Arnab Das, Tim Polzehl, Sebastian Möller)
year: 2025
venue: arXiv 2505.17584 (Interspeech 2025 [verify])
link: https://arxiv.org/abs/2505.17584
theme: methods
read_by: Claude (agent)
date: 2026-11-14
---

# Private kNN-VC (Franzreb 2025)

**One-line takeaway:** Plain kNN-VC hides the speaker badly (VPC 2024 EER 10.4%) because it keeps the speaker's phone timing and fine phonetic detail; replacing phone durations with predicted ones and snapping each frame to a few per-phone cluster centres raises EER to about 49-50%, but that number falls to 18-29% when target speakers are chosen fully at random, so part of the "privacy" comes from how targets are picked.

Page numbers refer to the arXiv v1 PDF (5 pages).

## 1. Problem
kNN-VC is a very good voice converter but, according to several earlier studies, a weak anonymizer under the VoicePrivacy Challenge (VPC) 2024 attack (§1). People suspected that prosody (rhythm and intonation) was leaking the speaker's identity, but nobody had shown it. The paper adds simple, understandable ("interpretable") parts to kNN-VC that each hide one aspect of prosody, so it can test which aspects the attacker actually uses (§1).

## 2. Method
Start from kNN-VC (WavLM features, replace each source frame with the average of its 4 nearest target frames, HiFi-GAN vocoder trained on prematched data) and add two trained predictors (§2, Figure 1). Both use the same small convolutional design as the variance predictors in FastSpeech2 (§2).

- **Phone predictor.** Labels every WavLM frame with one of 41 English phones (CMU dictionary, no stress) (§2.1). Trained on LibriSpeech train-clean-100 with phone alignments from a g2p model (the SUPERB phone-recognition data), with two losses: cross-entropy (each frame right) and CTC (clean phone sequence). Test accuracy 92%, PER 2% (§2.1). The phone transcript is the frame labels with repeats removed (§2).
- **Phonetic-variation control (clustering).** Group the *target* speaker's frames by predicted phone, then run k-means inside each phone group. Conversion uses the cluster centres instead of the raw target frames, and each source frame is replaced by its single nearest centre (not the average of 4). Fewer clusters = fewer versions of each phone = less of the speaker's individual detail can pass through (§2.2).
- **Duration predictor.** Predicts how long each phone should last from the phone transcript. Trained FastSpeech2-style with MSE on 24 hours of one speaker (LJSpeech); test MSE = 4.4 (§2.3). New durations are applied by evenly dropping or duplicating source frames inside each phone (§2.3). It is not conditioned on the target speaker (§2.3).
- **Two knobs.** Duration weight w in [0,1]: final duration d = w·p + (1−w)·t, where p is predicted and t is the true duration (Equation 1). Number of clusters per phone. A configuration is written (w×10 - clusters), e.g. (7-8) = w 0.7, 8 clusters; 0 clusters means no clustering (§2.4, §4).
- **Target selection.** 100 LibriTTS train-other-500 target speakers, balanced by gender; per utterance a random target of the same gender as the source (§3).

## 3. Data and evaluation
- **Framework:** official VPC 2024 evaluation (§3). English only.
- **Privacy:** EER of a speaker-recognition attacker trained on anonymized LibriSpeech train-clean-360 and tested on LibriSpeech test-clean (an attacker that knows the anonymization system and retrains on its output; VPC 2024 calls this "semi-informed" [verify]). Male and female EERs are averaged; EERs above 50 are replaced by 100−EER (§3).
- **Utility:** intelligibility = WER of an ASR model trained on LibriSpeech; emotion preservation = UAR of an emotion recogniser on IEMOCAP (§3). Authors stress these are objective measures only (§3).
- **Grid:** clusters ∈ {0 (none), 32, 16, 8}; w ∈ {0, 0.3, 0.7, 1} (§4). Compared with original kNN-VC and VPC 2024 baselines B1-B6 (§4, Table 1). About 5 hours per experiment on an RTX A6000 (§4).
- **Extra target-selection experiments:** cross-gender (suffix c), fully random (r), and two disjoint gender-balanced target sets (d) (§5, Table 1); number of targets vs. privacy (Figure 4, §5.2).

## 4. Key results
Selected rows of Table 1 (VPC 2024; p. 3):

| Model | UAR % ↑ | WER % ↓ | EER % ↑ |
|---|---|---|---|
| Original | 71 | 1.8 | 4.6 |
| VPC B1 | 43 | 2.9 | 6.1 |
| VPC B5 | 38 | 4.4 | 34.3 |
| kNN-VC | 50 | 2.9 | 10.4 |
| Ours (0-32) | 44 | 3.5 | 22.5 |
| Ours (0-8) | 41 | 4.7 | 49.6 |
| Ours (3-16) | 42 | 4.0 | 49.9 |
| Ours (7-8) | 39 | 5.7 | 48.5 |
| Ours (0-8) c | 38 | 4.7 | 49.3 |
| Ours (0-32) r | 42 | 3.7 | 17.8 |
| Ours (0-8) r | 39 | 4.8 | 18.3 |
| Ours (7-8) r | 37 | 5.7 | 26.6 |
| Ours (10-8) r | 35 | 7.3 | 29.4 |
| Ours (0-8) d,1 | 40 | 4.7 | 48.4 |
| Ours (0-8) d,2 | 40 | 4.8 | 49.4 |

- **Duration alone:** w = 0.3 lifts kNN-VC's EER "from 10% to 15%", higher w up to 22.5%; (7-0) reaches 22.2% EER with WER 4% and UAR 43% (§4.1, text; (7-0) is not in Table 1).
- **Clustering alone is stronger:** (0-32) = 22.5%, and 8 clusters reach 49.6%, with max WER 4.7% (§4.1).
- **Both together are complementary:** (3-16) EER 49.9% with the same utility as (0-16) (WER 4%, UAR 42%) (§4.1).
- **Cross-gender targets:** privacy not significantly affected; emotion UAR drops 2-3 points (§5).
- **Fully random targets:** configurations near 50% under same-gender drop by over 20 points; best is 29.4% for (10-8) r (§5).
- **Disjoint target sets (d):** EER stays near 50% even though each set has both genders, so the attacker is confused by two disjoint target sets, not by gender (§5.1).
- **Number of targets (Figure 4, (7-8)):** fully random selection saturates at about 27% EER with 100 targets; with same-gender selection privacy nears 50% already with 25 targets (§5.2).
- Phone predictor ACC 92%, PER 2% (§2.1); duration predictor test MSE 4.4 (§2.3).

## 5. Limits
- **Authors admit (§6):** the large EER change with target selection suggests personally identifiable information is still in the output; only phone duration can be ruled out as the leak (timbre and phonetic variation might still carry identity); unclear whether some targets anonymize better than others; clustering may not constrain variation equally for every target; emotion of the source is ignored, so emotion preservation drops.
- **We notice:**
  - English only: the phone predictor uses 41 English phones and the duration predictor learned the rhythm of one English speaker. Neither transfers to Khmer as is.
  - Phone durations are predicted from one speaker, so every output gets that speaker's rhythm; good for privacy, but it is not the target's rhythm (authors accept this, §2.3).
  - The headline ~50% EERs are under one attacker type and one target-selection rule; the random-selection results (≤29.4%) are the more cautious numbers.
  - No CER, no subjective tests; WER only from an English ASR.
  - Which WavLM layer feeds the phone predictor is not stated in the paper (our code uses layer 24 from the released repo [verify against the repo]).

## 6. What this means for our Khmer project
- **Basis of our Private kNN-VC systems.** A4 `a_en_private_knnvc` runs the released English predictors; `b_km_private_knnvc_enpred` keeps English predictors with our 17-speaker Khmer pool; B3 `b_km_private_knnvc` retrains both predictors on Khmer phones (kfa-derived labels). Our settings (w 0.7, 16 clusters, same-gender random target per utterance) are a (7-16) configuration in this paper's naming.
- **Explains a known gap of B1/B6.** B1/B6 are plain kNN-VC with a Khmer pool, so they keep the source speaker's phone timing, which this paper shows the attacker exploits (§4.1). Our B6 semi-informed EER of 43.67% is already much higher than the 10.4% this paper reports for kNN-VC on English; possible reasons (different attacker training data, our ECAPA-TDNN attacker trained on English LibriSpeech, a 17-speaker Khmer pool, a different language) should be discussed, not assumed.
- **The predictors are the Khmer problem (RQ3).** The paper's method depends on an English phone set and English rhythm. Our A4 result on Khmer (CER 113.60%) shows the English predictors destroy Khmer content; B3 (Khmer predictors) brings CER to 49.06% (provisional, eval_v1 labels), still about twice B6's 23.51%, with lower semi-informed EER (37.44%) than B6 (43.67%). So on Khmer the extra privacy steps have not yet paid off. This is a result for `research/06_khmer_adaptation_methods.md`.
- **Target selection warning for RQ2 (evaluation).** §5 shows privacy EER can swing by over 20 points depending only on how targets are picked, and that two disjoint target sets confuse the attacker. Our gender-dependent rows (same-gender variants, Private kNN-VC) and our small 17-speaker pool must be read with this in mind; `research/08_evaluation.md` should cite it when explaining why same-gender targeting changes EER (compare B1 43.49 vs. B1-sg v2 37.44 semi-informed).
- **Cite in:** `research/09_methods_overview.md`, `research/06_khmer_adaptation_methods.md`, `research/05_existing_systems_survey.md` (A4), `research/08_evaluation.md` (target-selection caveat), literature review.

## 7. Quotes worth keeping
> "These components increase privacy significantly, proving that the studied prosodic factors encode speaker identity and are exploited by the privacy attack." (Abstract, p. 1)

> "Reducing the phonetic variation of the anonymized speech is more effective at protecting the source speakers' identities than altering phone durations." (§4.1, p. 3)

> "Thus, it is not gender that is confounding the attacker, but having two disjoint sets of target speakers, each of them being used to anonymize roughly half of the training and evaluation samples." (§5.1, p. 4)

> "Unexpectedly, our experiments demonstrate that target selection significantly influences objective privacy evaluations, indicating that residual PII persists in the anonymized speech." (§7, p. 4)

## 8. Sentences ready for the literature review
Franzreb et al. (2025) extended kNN-VC with a phone-duration predictor and per-phone k-means quantisation of the target features, raising the VPC 2024 equal error rate from 10.4% for kNN-VC to 49.9% for their (3-16) configuration at a word error rate of 4.0%, which indicates that phone duration and phonetic variation carry speaker identity exploited by the attacker. The same study showed that replacing same-gender target selection with fully random selection reduced the best achievable equal error rate to 29.4%, demonstrating that objective privacy estimates are highly sensitive to the target-selection strategy (Franzreb et al., 2025). Both predictors were trained on English data, the phone predictor on 41 CMU-dictionary phones from LibriSpeech and the duration predictor on a single LJSpeech speaker (Franzreb et al., 2025), so applying the method to Khmer requires retraining these components.
