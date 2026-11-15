---
id: srivastava2020informed
title: Evaluating Voice Conversion-based Privacy Protection against Informed Attackers
authors: Srivastava et al. (Srivastava, Vauquier, Sahidullah, Bellet, Tommasi, Vincent)
year: 2020
venue: ICASSP 2020, pp. 2802-2806 (page range as cited in tomashenko2024plan ref. [9])
link: https://arxiv.org/abs/1911.03934
theme: vpc
read_by: Claude (agent)
date: 2026-11-14
---

# VC privacy against informed attackers (Srivastava 2020)

**One-line takeaway:** How private an anonymized voice looks depends on what the attacker knows: voice conversion that fools an attacker who does not know it was applied (Ignorant, EER up to 50.55 %) offers almost no protection against an attacker who knows the method and its settings (Informed, EER as low as 0.20 %), so anonymization must be tested against informed attackers.

Read in full: arXiv v2 (13 Feb 2020), 4 pages + references, text extracted through alphaXiv. Page numbers refer to the arXiv PDF (p. 1 = first page).

## 1. Problem
Earlier anonymization studies tested only an attacker who does not know that the voice was changed (§1, p. 1). That makes privacy rest on keeping the method secret ("security by obscurity", which security experts reject, §1, p. 1). In practice an attacker could read the open-source code or the app on the user's phone. The paper asks: how well do voice conversion (VC) methods protect speakers when the attacker knows more and more about the method?

## 2. Method
**Threat model (§1, p. 1; §3, p. 2).** Users convert their voice on their own device and upload it to a public database. An attacker has a little "found" speech of a target person and tries to find which uploaded utterances are theirs (a *linkage attack*). The attacker can also use public datasets to train speaker models.

**Three VC methods (§2, p. 2)**, chosen because they are non-parallel, many-to-many, and do not need source-speaker enrollment or a language-specific ASR:
- **VoiceMask** (§2.1): warps the frequency axis with a bilinear + quadratic function (parameters α and β) and shifts pitch statistics to a target speaker. Strictly a voice *transformation*, since the spectrum is not tied to a target speaker (footnote 2).
- **VTLN-based VC** (§2.2): clusters each speaker's frames into k pseudo-phonetic classes and warps each class toward the closest class of the target speaker, plus pitch conversion.
- **Disentangled-representation VC** (§2.3): a neural network with a speaker encoder and a content encoder (one-shot VC of Chou and Lee 2019); the only parameter is the target speaker.

**Three target-selection strategies (§3.1, p. 2):**
- **const:** one target (and fixed α, β) for all users and utterances.
- **perm:** each user picks one personal target once, used for all their utterances.
- **random:** a new random target for every utterance.

**Three attacker types (§3.2, pp. 2-3; implementation §4.3, p. 3):**
- **Ignorant:** "is not aware that VC has been applied at all" (§3.2). Implementation: trains x-vector / i-vector models on the original training set and enrolls with original (unconverted) enrollment speech (§4.3).
- **Semi-Informed:** knows the VC method and the target-selection strategy, but not the actual target chosen for each speaker (§3.2). Implementation: converts both the training set and the enrollment set with the same method and strategy, drawing random targets from the same subset of 100 target speakers, then retrains the x-vector / i-vector model on the converted training set (§4.3). Its enrollment speakers are therefore usually mapped to a different target than the same speakers in the trial set.
- **Informed:** knows the method and the exact parameters (target speaker, α, β) used on the trial data, and converts training and enrollment data accordingly (§3.2, §4.3).
- **Not reported (but important for us):** an attacker who converts only the enrollment set and keeps the speaker model trained on original data. The authors tried it in preliminary experiments and found it gives "significantly larger" EER (a weaker attack) than retraining, so they left it out (§4.3, p. 3). This is the attack later VoicePrivacy work calls "lazy-informed" [verify: the term "lazy-informed" does not appear in this paper; it comes from later VPC papers].

## 3. Data and evaluation
- **Data (§4.1, p. 3):** LibriSpeech, English only. Training: 460 h clean set (train-clean-100 + train-clean-360), 1,172 speakers. Test: from test-clean, an enrollment set (438 utterances) and a trial set (1,496 utterances) from the same 29 speakers (13 male, 16 female). The converted trial set is the "public database"; the enrollment set is the attacker's found data.
- **Targets (§4.2, p. 3):** random subset of 100 target speakers for perm / random; one target for const. VoiceMask is run with strategy random only. VTLN uses k = 8.
- **Privacy metric:** EER of x-vector and i-vector speaker verification (Kaldi sre16 recipe adapted to LibriSpeech, with a smaller x-vector network, §4.1). Higher EER = more privacy.
- **Utility metric:** WER of an end-to-end hybrid CTC-attention ASR (ESPnet), **trained on the converted 460 h training set** (§4.1, p. 3). Lower WER = more useful.
- No listening test (§1, p. 1); some audio samples are online.

## 4. Key results
**Baselines on original speech (§4.4, p. 4):** EER 4.61 % (i-vector) and 4.31 % (x-vector); WER 9.4 %.

Column order in Tables 1-3: VoiceMask random | VTLN const, perm, random | Disentangled const, perm, random. (Column alignment reconstructed from extracted PDF text; the 7 values per row match the 7 column headers [verify against the PDF layout].)

**Table 1, x-vector EER (%) (p. 4):**

| Attacker | VM random | VTLN const | VTLN perm | VTLN random | Dis. const | Dis. perm | Dis. random |
|---|---|---|---|---|---|---|---|
| Informed | 5.01 | 4.71 | 3.91 | 6.32 | 4.71 | 0.20 | 5.52 |
| Semi-Informed | - | 12.84 | 23.37 | 6.32 | 13.64 | 43.03 | 5.42 |
| Ignorant | 28.69 | 24.27 | 30.99 | 27.38 | 27.68 | 32.20 | 30.59 |

**Table 2, i-vector EER (%) (p. 4):**

| Attacker | VM random | VTLN const | VTLN perm | VTLN random | Dis. const | Dis. perm | Dis. random |
|---|---|---|---|---|---|---|---|
| Informed | 8.22 | 6.22 | 10.23 | 9.84 | 4.71 | 0.20 | 11.03 |
| Semi-Informed | - | 18.25 | 31.49 | 18.76 | 15.65 | 43.93 | 10.53 |
| Ignorant | 50.55 | 26.08 | 49.15 | 49.15 | 49.95 | 47.74 | 49.85 |

**Table 3, WER (%) on test-clean (p. 4):** VM random 18.1 | VTLN const 19.8, perm 18.4, random 15.9 | Dis. const 41.5, perm 23.7, random 115.1.

**Authors' conclusions (§4.4, §5, p. 4):**
- The Informed attacker gets "similar or even slightly lower EER than the baseline": no method protects identity against it.
- Against the Semi-Informed attacker, strategy perm protects best (largest EER gains); random barely helps because the attacker's random mapping averages out; const helps a little.
- The Ignorant attacker is weakest: the paper says privacy can be protected "completely" against it.
- VoiceMask and VTLN keep reasonable WER; the disentangled VC's WER is "unreasonably high".
- Overlap between genuine and impostor score distributions shrinks from Ignorant to Informed (Figure 1, p. 4, i-vector, VTLN random).

## 5. Limits
Admitted by the authors:
- Finding the "best" attacker of each type is hard; they test one instance per type and leave a fuller study for future work (§3.2, p. 3).
- No formal listening test (§1, p. 1).
- WER is from an ASR trained only on converted data; other set-ups could lower it (§4.4, p. 4).
- Future work: intra-gender VC, supervised phonetic classes for VTLN, standard unlinkability metrics (§5, p. 4).

What we notice:
- English only, 29 test speakers, no confidence intervals.
- Old speaker models (x-vector, i-vector); no ECAPA-TDNN.
- Only one VoiceMask strategy, so its attacker comparison is incomplete (Semi-Informed cell is "-").
- The "Informed" attacker knows each speaker's exact target, which the authors call "not very realistic in most practical cases" (§4.4).
- Note the naming: in this paper "Semi-Informed" retrains the speaker model on converted data. That is the same idea as the VoicePrivacy 2024 "semi-informed" attacker (`tomashenko2024plan` §4.2 cites this paper as [9]).

## 6. What this means for our Khmer project
- **RQ2 (evaluation chapter, `research/08_evaluation.md`):** this is the origin of the idea behind our three EER columns. Our *ignorant* attacker matches their Ignorant. Our *semi-informed* attacker matches their Semi-Informed (system known, attacker model retrained / fine-tuned on speech anonymized by that system, other speakers). Our *lazy-informed* attacker is the "convert the enrollment only, keep the original model" attacker that they tried but did not report (§4.3). Correct `papers.json`: this paper names Ignorant / Semi-Informed / Informed, not "lazy-informed".
- **Their main lesson is visible in our results:** per-speaker fixed pseudo-voices look private to an ignorant attacker and collapse against informed ones (our A3 / B4, `research/08` §7.1), just as their const / Informed cells collapse here.
- **Their perm strategy result** (Semi-Informed EER 43.03 / 43.93 for the disentangled VC, Tables 1-2) suggests that the target-selection strategy matters as much as the VC model. Useful context for RQ3 design choices (per-utterance vs per-speaker targets).
- **Differences from us:** English LibriSpeech in train and test (we test on Khmer with an English-trained attacker); WER from an ASR trained on converted speech (we use CER from a fixed Khmer ASR trained on original speech); x-vector / i-vector (we use ECAPA-TDNN); no naturalness or F0 metric (we add UTMOSv2 and ρF0).
- Cite in: `research/08_evaluation.md` (attacker definitions), `research/09_methods_overview.md`, and the literature review.

## 7. Quotes worth keeping
> "Crucially, all past studies assumed a weak attack scenario where the attacker is unaware that an anonymization method has been applied to the found data [12]." (§1, p. 1)

> "An Ignorant attacker is not aware that VC has been applied at all. In contrast, an Informed attacker knows the VC method and its exact parameter values (i.e., the chosen target speaker and the values of α and β)." (§3.2, p. 2)

> "In our preliminary experiments, we also considered attackers who convert the enrollment set only and use x-vector/i-vector models trained on the untransformed training set. Unsurprisingly, we found that this leads to significantly larger equal error rates (EER) than retraining the x-vector/i-vector model (which can easily be done by the attacker using public benchmark data)." (§4.3, p. 3)

> "Our results show that voice conversion schemes are unable to effectively protect against an attacker that has extensive knowledge of the type of conversion and how it has been applied, but may provide some protection against less knowledgeable attackers." (Abstract, p. 1)

## 8. Sentences ready for the literature review
Srivastava et al. (2020) showed that the privacy afforded by voice conversion depends strongly on the attacker's knowledge: against an Ignorant attacker unaware of the conversion, x-vector equal error rates reached up to 32.20%, whereas an Informed attacker with knowledge of the method and target speakers achieved error rates comparable to, or below, those on unprocessed speech (Srivastava et al., 2020).

They further defined a Semi-Informed attacker, who knows the conversion method and target-selection strategy but not the specific targets and retrains the speaker verification model on converted public data, a design that later became the reference attacker of the VoicePrivacy Challenge (Srivastava et al., 2020).

The same study observed that an attacker who merely converts the enrollment data while retaining a verifier trained on unprocessed speech yields substantially higher error rates than one who retrains the verifier, indicating that such weaker attackers overestimate privacy (Srivastava et al., 2020).
