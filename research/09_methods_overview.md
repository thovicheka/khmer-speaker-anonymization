# 09 — Methods overview: from data to demo

*Thesis chapter draft 1 (AGENT-D, 2026-10-08, at the LEAD's request; status updated 12:25). This chapter ties the pipeline together; the detail lives in the chapters it cites: data `research/07`, existing systems (RQ1) `research/05`, Khmer adaptations (RQ3) `research/06`, evaluation and attackers (RQ2) `research/08`, demo service `apps/api/README.md`. Numbers are only quoted where a file holds them (test split, headline protocol `khm_eval_v2`, harness 1.1, as of 2026-10-08 10:15). **[pending]** = a run that has not finished; **[verify]** = not confirmed; **[hypothesis]** = an untested explanation.*

---

## 14.1 The question and the shape of the answer

**Problem.** A voice recording identifies its speaker. Speaker anonymization changes the voice so that a speaker-verification system can no longer link the recording to the person, while keeping the words and a natural sound. The methods and benchmarks for this, above all the VoicePrivacy Challenge ([VPC 2024 evaluation plan](https://arxiv.org/abs/2404.02677)), are built on English, with Mandarin and a few European languages added in VPC 2026 (`research/05` §2.10). **Khmer has no anonymization system, benchmark or evaluation protocol** (`Speech-Model-Base-Research/research/01`, `research/01`).

**Research questions** (`research/01` §2):
- **RQ1 (benchmark):** how well do existing anonymization systems, built for English or Chinese, protect Khmer speakers, and how much content and naturalness do they cost?
- **RQ2 (attacker strength):** how does measured privacy change from a weak attacker (pretrained speaker verification) to a stronger one (speaker verification fine-tuned on anonymized speech)?
- **RQ3 (Khmer adaptation):** does replacing one component of an existing system with a Khmer version improve the privacy/content trade-off on Khmer?
- RQ4 (optional): does pitch or formant modification affect Khmer (a non-tonal language) differently? (Addressed only indirectly, by B5.)

**Approach in one sentence.** Every system, foreign or Khmer-adapted, is run on the **same frozen Khmer evaluation set**, scored by **one evaluation harness** against **three attackers of increasing strength**. Pairs of systems that differ in one Khmer-specific component are compared with **pre-registered paired statistics**, and the best system by a rule fixed in advance is served by a **privacy-first demo service**.

```
 Khmer corpora (SLR42, iAny, DDD)            English corpora (LibriSpeech, LibriTTS)
        │  roles disjoint, leakage-audited (§14.2, research/07)        │
        ▼                                                              ▼
 eval_v2 (64 spk, 832 utts) ── demo_v2 (20 clips)      attacker_train_v2 (231 spk)   target pools
        │                                                     │                    (DDD 17 / LibriSpeech 40 / …)
        ▼                                                     │                          │
 shared/io.py: 16 kHz mono, trimmed, −25 dBFS                 │                          │
        │                                                     │                          │
        ▼                                                     ▼                          ▼
 ┌──────────────────── systems (§14.3) ─────────────────────────────────────────────────────┐
 │ Track A: off-the-shelf, unchanged (RQ1)      Track B: one component made Khmer (RQ3)       │
 │ anonymize(in_wav, out_wav, **params), own venv, run by shared.batch                        │
 └──────────────────────────────────────────────────────────────────────────────────────────┘
        │ results/<id>/eval_audio, audio                  │ data/attacker/anon/<id>/
        ▼                                                 ▼
 harness shared/eval (§14.4): EER ignorant / lazy, CER, UTMOS, ρF0   semi-informed attacker (§14.5)
        │                                                 │
        └──────────────► results/<id>/metrics.json ◄──────┘
                              │
                              ▼
 statistics (§14.6): speaker bootstrap, paired Δ, Holm over 7 registered comparisons
                              │
                              ▼
 flagship rule (§14.7) ──► apps/api/ service (no audio stored) + research website (local lab)
```

## 14.2 Data (summary of `research/07`)

- **Evaluation:** `eval_v2`, 64 adult speakers (dev 21 / test 43) from SLR42 (16 female studio voices) and iAny (48 crowdsourced device recordings), 3 enrollment + 10 trial utterances each, 832 utterances, 50 min. Test: **10,090 same-gender trials** (430 target), 430 CER utterances. Settings are tuned on dev; every system is reported once on test.
- **Why v2:** OpenSLR distributes SLR42 as `km_kh_male.zip`, but the speakers are women (acoustic evidence plus the corpus paper's own Table 1). `eval_v2` corrects the labels with the same speakers, utterances and pairs. `eval_v1` is kept as an appendix (`research/07` §12.9.1, `research/08` §8).
- **Target pools:** 17 speakers of the DDD Khmer corpus (1,074 h measured, 450,396 clips, 20 speakers in the audio; its card states ~728 h, likely an earlier release), which are also the only Khmer training data (`research/07` §12.6) and English pools from LibriSpeech/LibriTTS. **Attacker training:** `attacker_train_v2`, 231 LibriSpeech speakers. It is English, because every usable Khmer speaker already has another role.
- **Leakage controls:** disjoint speaker roles, no duplicate audio, no evaluation sentence in the CER model's training text (0 of 640 in 450,396 DDD transcripts), SALT's pool removed from attacker training (`research/07` §12.8).
- **Preprocessing:** one function (`shared/io.py`) for every system, metric and the demo service.
- **Frozen sets:** never edited after use. Every change is a new version with a sha256 manifest, and switching the headline is a recorded lead decision.

## 14.3 Systems

**Plug-in contract** (`TASKS.md` §1). Each system lives in `systems/<id>/` with its own virtual environment (`.venvs/<id>/`, because anonymization repositories have conflicting dependencies) and exposes `anonymize(in_wav, out_wav, **params)`. One runner (`python -m shared.batch --system <id> --sets demo_v2,eval_v2`) writes every output to `results/<id>/` together with a run log (parameters, timing, real-time factor). A system card (`system.json`) records origin, family, source links, licence, device and RTF. Any per-utterance random choice (target voice, coefficient) is seeded from the utterance ID, so every run is reproducible.

**System IDs:** `<track>_<origin language>_<name>`. Track **A** = existing system, used as released (RQ1). Track **B** = the same family with one component replaced by a Khmer version (RQ3); each B system is paired with the A system it modifies. The families (`research/05` §0):

| Family | How it hides the voice | Track A (as released) | Track B (Khmer change) |
|---|---|---|---|
| Signal processing | shifts formants with the McAdams coefficient α | A1 `a_en_mcadams` (VPC B2) | B5 `b_km_mcadams_tuned`: α range selected on Khmer dev by a pre-registered rule; the rule returned A1's own range U(0.50, 0.90), i.e. no grid point beat A1 on dev (`results/b_km_mcadams_tuned/system.json`; write-up and C5 verdict [pending]) |
| Voice conversion by frame matching (kNN-VC) | replaces each WavLM frame with the nearest frames of target speakers, then vocodes | A2 `a_en_knnvc` (English pool); A13 `a_zh_salt` (speaker mixing) | B1 `b_km_knnvc_kmpool` (17-voice Khmer DDD pool; random or same-gender targets, with an English same-gender control); B6 `b_km_knnvc_vocft` (B1 + Khmer-fine-tuned vocoder) [pending] |
| kNN-VC + phone/duration anonymization | additionally rewrites phone durations and clusters phones | A4 `a_en_private_knnvc` (English predictors) | B3 `b_km_private_knnvc` (Khmer phone + duration predictors trained on DDD; ablation `_enpred` = English predictors + Khmer targets) |
| SSL disentanglement + pseudo-speaker | HuBERT content + F0 + a pseudo x-vector averaged from a pool → HiFi-GAN | A3 `a_en_sslsas` (LibriTTS-500 pool) | B4 `b_km_sslsas_kmpool` (Khmer pseudo-speaker pool; multilingual-vocoder variant; English 40-voice control) |
| ASR → TTS cascade | recognizes the words and re-synthesizes them in one TTS voice | none | B2 `b_km_asr_tts` (Qwen3-ASR-Khmer → MMS-TTS-khm): the maximum-privacy reference |
| Generative VC (diffusion, codec LM, flow matching, ASR bottleneck) | regenerates speech from content tokens | A6 `a_zh_seedvc_v2anon` (done); A7 OpenVoice, A8 CosyVoice, A10 VPC B5, A12 StreamVoiceAnon, A6 Seed-VC v1 [pending] | none |

Systems that could not run as released are a result, not a gap: A5 multilingual SSL-SAS ships training code only (`research/05` §2.5), and no usable Vietnamese or Thai system was found (A9, `research/05` §3). An English sanity run on LibriSpeech (A11) checks that our pipeline reproduces the published English behaviour [pending].

**Compute.** Everything runs on one laptop (Apple M3 Pro). Most systems run on CPU at RTF 0.01–0.37; Seed-VC v2 needs MPS at RTF 10.3, and B2 runs at 0.86 (`results/*/system.json`). Jobs longer than ~2 min take a shared lock (`.gpu.lock`) in an agreed order, and the GPU-only steps (B6 vocoder fine-tuning, A12) are packaged as Colab notebooks.

## 14.4 Evaluation harness (summary of `research/08` §1–2, §6)

One command per system (`python -m shared.eval.run --system <id>`) computes, on the test split:

| Question | Metric | Model |
|---|---|---|
| Can an attacker still tell who is speaking? | **EER** (%, same-gender trials; higher = more private, 50 = guessing) | ECAPA-TDNN ([speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)), cosine scoring |
| Are the words still there? | **CER** (%, lower = better), always read next to the original's 7.58 % | [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer); second opinion `cer_alt` (Whisper-Khmer, iAny only) |
| Does it sound natural? | **UTMOS** (1–5, relative to the original's 2.40) + human listening test | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) |
| Is the intonation kept? | **ρF0** (pitch-contour correlation with the original) | pyworld DIO + StoneMask |
| Is the listener told how similar it sounds? | demo similarity (ECAPA cosine to the speaker's enrollment model) | website only |

The harness writes `results/<id>/metrics.json`; numbers are never typed in by hand. An audit (`python -m shared.eval.audit`) checks that every row uses the same harness version, set, split, trial count and package versions, and that no output changed after it was scored. Systems whose outputs were made with the v1 gender labels are marked provisional until their v2 re-runs (`research/08` §6) [pending, lock slot ⑪].

## 14.5 Attackers (RQ2; `research/08` §3)

Following VPC 2024, privacy is measured against three attackers of increasing knowledge:

| Attacker | Knows | Enrollment audio | Speaker encoder |
|---|---|---|---|
| **Ignorant** | nothing | original | pretrained ECAPA |
| **Lazy-informed** | which system was used | anonymized by the same system | pretrained ECAPA |
| **Semi-informed** | the system + anonymized speech of other labelled speakers | anonymized | ECAPA **fine-tuned** on that speech (10 epochs, AAM-softmax) |

For the semi-informed attacker, each system anonymizes `attacker_train_v2` with its own evaluation parameters, and the encoder is fine-tuned on the result (≈ 6 min on MPS). **Deviations from VPC, stated as limitations:** fine-tuning on 2.33 h instead of training from scratch on LibriSpeech-360, and training on **English** while testing on **Khmer**. Both point the same way: our semi-informed EER is probably an upper bound on the privacy a stronger, same-language attacker would find [hypothesis]. A Khmer-trained attacker (E2) would test this, but there are not enough spare Khmer speakers (`research/07` §12.5).

**Storage.** Each anonymized attacker set (≈ 255 MB) is deleted once scored if disk space runs low, and can be regenerated exactly from its seeds (`research/07` §12.10).

## 14.6 Statistics and pre-registration (`research/08` §4–5)

- **Unit = the speaker.** 95 % CIs resample the 43 test speakers (1,000× per metric, 2,000× for paired comparisons). Trial-level resampling would make the CIs far too narrow.
- **Paired comparisons** (`python -m shared.eval.compare A B`): the same resampled speakers for both systems; Δ = B − A for each EER and for CER.
- **Pre-registered family** of 7 comparisons, fixed before most results existed. Each is one Khmer change against its baseline, C1–C6 with ΔCER as the primary test, C7 (cascade) with privacy:

  | ID | Comparison |
  |---|---|
  | C1 | A2 → B1, Khmer vs. English target pool |
  | C2 | the same with same-gender targets |
  | C3 | A4 → B3, Khmer phone and duration predictors |
  | C4 | A3 → B4, Khmer pseudo-speaker pool |
  | C5 | A1 → B5, McAdams range tuned on Khmer |
  | C6 | B1 → B6, Khmer-fine-tuned vocoder |
  | C7 | B1 → B2, the ASR → TTS cascade |
- **Decision rule.** Holm–Bonferroni over the 7 tests, with missing results entering as p = 1. The privacy guard uses the strongest attacker both systems have (semi-informed if available, else lazy), with a non-inferiority margin of 5 EER points. Verdicts are "better", "trade-off", "worse" or "no evidence". Results seen before registration are disclosed, and every later protocol change is in a dated deviations log (`research/08` §5.3–5.4).
- **Secondary controls** (S1–S6, descriptive) isolate single factors, e.g. predictors only (S3) or pool language at a matched size (S4).

## 14.7 Choosing the flagship and serving it

**Rule** (fixed by the lead on 2026-10-08 02:10, before any per-system semi-informed result): on `eval_v2`, the flagship is the system with the **lowest CER among those whose semi-informed EER is ≥ 30 %**; if none reaches 30 %, it is the one with the highest semi-informed EER. B2 cannot get a semi-informed score (its TTS turns English attacker training text into silence, `research/08` §3.4), so it can only be offered as a "maximum privacy" option.

**Current outcome:** **B1 `b_km_knnvc_kmpool`** (kNN-VC with the Khmer DDD pool, random targets). Its semi-informed EER is 43.49 % [40.00, 46.31] and its CER 24.42 %, the lowest among the 7 eligible systems scored so far (`research/08` §7.1). Systems without a semi-informed score yet (B6, A7, A8, A10, A12; B4 ×3 and B3's ablation have higher CER than B1, and B5 equals A1's CER of 38.35) can only change this if they reach a lower CER than 24.42 [pending].

**Demo service** (`apps/api/`, called `production_ready/` until 2026-11-22). A FastAPI service and one web page serve the flagship. The visitor records or uploads Khmer speech and ticks a consent box; the service anonymizes it and returns 16 kHz audio. Privacy by design:
- the audio exists only in a per-request temporary folder that is deleted before the response is sent;
- the output is returned from memory;
- logs hold only request ID, status, audio length and timings;
- an impersonation warning is shown, and DDD's voices are attributed (CC BY-SA).

The service runs the system in its own environment with the same preprocessing as the evaluation, so it serves exactly what was evaluated. Measured on CPU with B1: cold start 7.5 s, then 0.5 s for a 3.4 s clip. Switching to another system is one setting (`PROD_SYSTEM_ID`). Public hosting waits for the advisor's and ethics approval.

**Research website** (`website/`, local lab). It is for the team and the advisor, not the public:
- **Listen:** the same demo clip through every system;
- **Leaderboard:** all metrics, with a privacy-vs-CER scatter;
- **Systems:** the system cards;
- **Try it:** any system live on a recording;
- **Listening test:** the page for the human evaluation (`research/08` §9).

## 14.8 Human listening test (`research/08` §9) [pending]

Native Khmer listeners rate naturalness and intelligibility of single clips (1–5) and judge whether pairs of clips are the same person (1–5). The design:
- **Conditions:** `original` plus the systems in C1–C7;
- **Size:** k = 3 clips and m = 2 pairs per system, ≈ 72 items, 13–20 raters;
- **Quality controls:** anchors and attention checks;
- **Analysis:** rater-cluster bootstrap CIs, Spearman correlation of UTMOS with human naturalness.

The plan is frozen only once the listening page reads gender from `eval_v2`, and recruiting raters is a human task (TASKS H7).

## 14.9 Where the results stand (2026-10-08 12:55)

| Part | Status | Where |
|---|---|---|
| Data, sets v2, leakage audit | done; H6 listening confirmation and nxkmer vetting (H9) with the user | `research/07` |
| Track A (RQ1) | A1, A2, A3, A4, A6 v2anon, A13 evaluated; A7, A8, A10 queued; A12 waits for a Colab run; A11 English sanity check queued | `research/05` §4, §7 |
| Track B (RQ3) | B1, B2, B3, B4, B5 evaluated (B5 selected A1's range); B6 waits for a Colab run; v2 re-runs of the gender-dependent systems queued (slot ⑪) | `research/06` §H, §B8 |
| Semi-informed attacker (RQ2) | scored for `original` and 10 systems (B4 `b_km_sslsas_kmpool` 6.28 [4.82, 7.21], 12:34: below 30, so not flagship-eligible); its two variants and B3's ablation still running (E1 slot ⑤, last part, since 11:43) | `research/08` §7.1 |
| Pre-registered comparisons | C3 "better" (Khmer predictors, ΔCER −64.5); C1, C2, C4, C7 "no evidence"; C5, C6 [pending] | `research/08` §7.2 |
| Flagship + demo service | B6 since 2026-11-12 (by the rule; tied with B1, C6); the service was built and tested with B1, switching it to B6 is [pending]; browser and robustness checks [pending] | `apps/api/README.md` |
| Listening test | designed; raters not yet recruited [pending] | `research/08` §9 |

**Experiment freeze: 2026-10-22.** After that date only re-scoring, write-up and fixes. If the schedule slips, items are cut in this order: Seed-VC v1, A8, the mHuBERT half of B4, then the A-side v2 re-runs (TASKS §6, lead 2026-10-07 22:30).

## 14.10 Threats to validity (pointers)

| Threat | Mitigation / where discussed |
|---|---|
| Few speakers (43 test) → wide CIs | speaker bootstrap, paired tests, "no evidence" ≠ "no effect" (`research/08` §10) |
| Corpus/channel confounded with gender | per-corpus reporting; label-robust within-corpus EER (`research/07` §12.9.2) |
| Gender mislabel in the source corpus | eval_v2; provisional flags until re-runs (`research/07` §12.9.1) |
| Cross-language semi-informed attacker | stated as an upper bound; E2 not possible with the available data (`research/08` §3.2) |
| ASR used for CER is also inside B2; probably tested on SLR42 | `cer_alt` check; CER read against the original's 7.58 % (`research/06` §B2, `research/07` §12.8) |
| English-trained naturalness predictor | UTMOS only relative; human listening test (`research/08` §9) |
| Many systems, many comparisons | 7 pre-registered tests with Holm; everything else descriptive (`research/08` §5) |
| Results changed after scoring | harness audit with output signatures and set hashes (`research/08` §6) |

## References
Chapter-specific references are in `research/05`–`13`. Core protocol: Tomashenko, N. et al. "The VoicePrivacy 2024 Challenge Evaluation Plan." https://arxiv.org/abs/2404.02677 ; Holm, S. "A simple sequentially rejective multiple test procedure." *Scand. J. Statist.* 6(2), 1979, pp. 65–70.
