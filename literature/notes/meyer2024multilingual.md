---
id: meyer2024multilingual
title: Probing the Feasibility of Multilingual Speaker Anonymization
authors: Meyer et al. (Sarina Meyer, Florian Lux, Ngoc Thang Vu)
year: 2024
venue: Interspeech 2024
link: https://arxiv.org/abs/2407.02937
theme: multiling
read_by: Claude (agent)
date: 2026-11-14
---

# Multilingual speaker anonymization (Meyer 2024)

**One-line takeaway:** Swapping the English-only speech recogniser and speech synthesiser of an anonymizer for multilingual ones protects speakers in nine European languages about as well as in English, but the output gets harder to understand, mainly because the multilingual synthesiser is weaker. Khmer and every other Southeast Asian language are missing from the test.

Page numbers below are the pages of the arXiv v1 PDF (4 pages of text plus references). They come from the extracted text, so treat them as approximate [verify page].

## 1. Problem
Almost all speaker anonymization research uses English speech only, so the tools leave out "billions of people" (§1, p. 1). The authors ask whether an anonymizer built for English still works when its language-dependent parts are replaced by multilingual ones, and whether the privacy part itself needs changing. They call it "the first multilingual study across nine languages for speaker anonymization" (§1, p. 1).

## 2. Method
The starting point is the authors' own English system, "Prosody Is Not Identity" (Meyer et al., ICASSP 2023), shown in Figure 1 (p. 1). It does not use hidden "latent" features. It turns speech into things a human can read:
- **Speech recogniser (ASR)**: writes down what was said as phonemes (the content). Here the English ASR is replaced by **Whisper large-v3**, which "supports 99 languages" (§2.2, p. 2). Whisper also guesses the language and passes it to the synthesiser.
- **Prosody extraction**: pitch, energy and duration for each phone, normalised by the utterance mean so the speaker's personal pitch range is removed (§2.1).
- **Speaker embedding**: a voice fingerprint from a Global Style Token (GST) model trained together with the synthesiser (§2.1).
- **Anonymization**: the real speaker embedding is replaced by an artificial one made by a Generative Adversarial Network (GAN), with a cosine-distance rule so the fake voice is far enough from the real one (§2.1). **This part is not changed for other languages.**
- **Speech synthesis (TTS)**: a FastSpeech-2-like model plus a HiFi-GAN vocoder from the IMS Toucan toolkit. The English TTS is replaced by Toucan's multilingual TTS, which uses language embeddings and a GST model with 2000 style tokens (§2.3, p. 2).

So the anonymizer is a "recognise, then re-speak in a fake voice" pipeline (ASR + TTS), not a voice converter like kNN-VC. Size: about 1.6 billion parameters, almost all of it Whisper (1.5B); one 10-second utterance takes 2 minutes on CPU and 35 seconds on an RTX 3090 GPU (§2.4, p. 2).

## 3. Data and evaluation
**Languages (exact list, §3.1, p. 2; Figure 2; Table 2):**
- Multilingual LibriSpeech (MLS): German (de), Italian (it), French (fr), Spanish (es), Portuguese (pt), Dutch (nl).
- Common Voice 16.1 (CV): the same six plus English (en), Polish (pl), Russian (ru).
- English also on the VoicePrivacy Challenge test splits of LibriSpeech (LS) and VCTK.
- So the nine languages are **en, de, fr, it, es, pt, nl, pl, ru**. All nine are Indo-European, and the authors say so: "The conclusions of this work are limited by using only common Indo-European languages and only monolingual audios" (§6, p. 4).
- **No Khmer, no Southeast Asian language, no tonal language and no non-Latin/Cyrillic script language is tested.** (Russian uses Cyrillic; the rest use Latin script.)

**Speakers:** for CV, per language and gender, 10 enrollment speakers plus 5 trial speakers (Polish: 10 enrollment + 4 trial per gender). For MLS, all test speakers are used (German: 10 + 5). The smallest set is Dutch MLS with 3 speakers per gender. CV is capped at 70 utterances per speaker; 15% of each speaker's utterances (at least 5) go to enrollment (§3.1, p. 2). Trial counts per language are in Figure 2 (bar chart, no exact numbers printed).

**Metrics (§3.2, pp. 2-3):** VoicePrivacy Challenge 2022 protocol.
- Privacy: EER of ECAPA-TDNN attackers. Three attackers: ASV_orig^LS (trained on original LibriSpeech train-clean-360, i.e. the "ignorant" attacker), ASV_anon^LS (trained on anonymized LibriSpeech, i.e. the "lazy-informed / semi-informed" attacker), and ASV_orig^Vox (SpeechBrain model on VoxCeleb 1+2, which is multilingual). If EER > 50 they report 1 - EER. Scores are the mean of female and male trials.
- Utility: WER from three ASRs: ASR_libri^eval (English, LibriSpeech), ASR_Wh^eval (the same Whisper used inside the anonymizer) and ASR_MMS^eval (MMS, 1162 languages).
- Phone Error Rate (PER) in the ablation (§5.3).
- No naturalness (MOS) and no pitch-correlation metric are reported.

## 4. Key results
English, effect of switching to Whisper (Table 1, p. 2), EER ignorant / EER lazy-informed / WER Whisper:
- LS: Original 4.59 / 11.43 / 2.8; Anon-en 46.82 / 34.29 / 6.26; Anon-whisper 47.50 / 34.77 / 6.67.
- VCTK: Original 2.37 / 13.68 / 1.58; Anon-whisper 44.22 / 39.92 / 12.28.
- CV: Original 5.08 / 12.44 / 6.80; Anon-whisper 40.38 / 29.56 / 21.35.

Multilingual (Table 2, p. 3), Anon-whisper speech, EER with ASV_orig^LS / ASV_anon^LS / ASV_orig^Vox, then WER (Whisper) original -> anonymized:
- Libri en 47.50 / 34.77 / 45.22; WER 2.80 -> 6.67.
- Libri de 46.55 / 24.94 / 46.70; WER 5.45 -> 13.54.
- Libri pt 40.53 / **14.16** / 40.28 (lowest lazy-informed EER in the table); WER 8.50 -> 21.41.
- Libri nl 45.41 / 24.42 / 35.99.
- CV pl 42.77 / 43.31 / 46.00; WER 6.06 -> 28.09.
- CV ru 48.21 / 39.81 / 46.39; WER 6.05 -> **42.24** ("Russian increases by a factor of 7", §4.2.3, p. 4). MMS WER on original Russian is 101.75 (Table 2).
- Finding (§4.2.1, p. 3): English-trained attackers often verify *original* non-English speech better than English; on anonymized speech the ignorant-attacker EER is similar for all languages. Lazy-informed EER is lower than English on Libri but higher on CV.
- Finding (§4.2.2, p. 3): the multilingual VoxCeleb attacker is better on original speech, but the authors attribute this to more training data rather than to multilinguality (MLS-trained multilingual attackers gave "similar trends, but overall worse scores").
- Whisper WER is about "twice to thrice as high" after anonymization for most languages (§4.2.3, p. 4).

Ablation (Table 3, p. 4), EER / WER:
- Disabling anonymization (resys) drops EER sharply, e.g. Italian MLS 9.49 (gold-resys) vs 46.76 (gold-anon) (§5.2).
- Synthesis alone (gold-resys) moves Polish CV EER from 4.18 to 31.64 and WER from 6.06 to 18.16 (§5.3, Table 3). The TTS is the main cause of utility loss; ASR errors matter little (§5.1).
- PER is much lower than WER (e.g. Polish CV PER original 1.99, anon 11.54, gold-resys 7.92; Table 3), so intelligibility is better than WER suggests.

## 5. Limits
Admitted by the authors:
- Only "common Indo-European languages" and only monolingual audio (§6).
- The multilingual TTS is lower quality than their English TTS (§4.1), which causes most of the utility loss.
- Attackers are English-trained (or VoxCeleb); a language-specific attacker trained on anonymized data "would perform better even on CV" is possible (§4.2.1).
- Whisper is used both inside the anonymizer and for evaluation (possible bias; they test MMS to check, §4.2.3).

What we notice:
- No tonal, no Southeast Asian, no low-resource language, and no non-Latin script apart from Russian Cyrillic. Khmer (Austroasiatic, its own script) is outside everything tested.
- Small speaker counts per language (as low as 3 per gender for Dutch MLS).
- No semi-informed attacker in the VPC 2024 sense: the strongest attacker is trained on anonymized LibriSpeech (English), the same English-attacker limitation we have.
- No naturalness (MOS/UTMOS) or prosody (F0 correlation) measures.
- The pipeline depends on an ASR that knows the language. Whisper large-v3 lists Khmer among its languages, but its Khmer accuracy is reported to be poor [verify; not stated in this paper], so this design would likely transfer badly to Khmer.

## 6. What this means for our Khmer project
- **Gap statement (thesis Introduction and Literature Review):** this is the widest multilingual anonymization study we know of, and it covers nine European languages only. It is direct evidence that Khmer and Southeast Asian languages have not been tested. Cite it when stating the research gap.
- **RQ1 (foreign systems on Khmer, `research/05_existing_systems_survey.md`):** their finding that the GAN anonymization part did not need any change for new languages is a hypothesis we test on Khmer with different, ASR-free systems (kNN-VC, SSL-SAS).
- **RQ3 (Khmer adaptation, `research/06_khmer_adaptation_methods.md`):** their ablation says the synthesis/vocoder is what hurts utility most. That supports our choice to adapt the vocoder to Khmer (B6 `b_km_knnvc_vocft`).
- **RQ2 (evaluation, `research/08_evaluation.md`):** they also use English-trained ECAPA attackers, report 1 - EER above 50, and show English attackers can still work on other languages. Useful to justify (and to state the limit of) our English-trained `attacker_train_v2`. Their PER-vs-WER point supports measuring CER rather than WER for Khmer.
- Their system is ASR + TTS based. We did not build it; if asked why, the reason is that it needs a good Khmer ASR and a Khmer TTS inside the anonymizer.

## 7. Quotes worth keeping
> "current tools support almost only English speech and thus exclude privacy protection for billions of people." (§1, p. 1)

> "In this work, we present the first multilingual study across nine languages for speaker anonymization." (§1, p. 1)

> "The conclusions of this work are limited by using only common Indo-European languages and only monolingual audios." (§6, p. 4)

> "We conclude that it is not necessary to modify the actual anonymization part but only the language-dependent components in the system in order to open voice privacy technology to non-English-speaking communities." (§1, p. 1)

> "This reveals that the synthesis has by far the most influence on utility scores, and also a large impact on the privacy." (§5.3, p. 4)

## 8. Sentences ready for the literature review
Meyer et al. extended a controllable ASR-TTS speaker anonymization system to nine languages (English, German, French, Italian, Spanish, Portuguese, Dutch, Polish and Russian) by replacing its recognition and synthesis components with multilingual counterparts, and reported privacy protection comparable to that obtained for English (Meyer et al., 2024). Their ablation study attributed most of the loss in utility to the multilingual speech synthesis component rather than to the anonymization module (Meyer et al., 2024). Because the authors themselves restrict their conclusions to "common Indo-European languages", the behaviour of such systems on Southeast Asian languages such as Khmer remains untested (Meyer et al., 2024).
