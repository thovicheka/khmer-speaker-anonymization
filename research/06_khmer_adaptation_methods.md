# 06 — Khmer adaptation methods (Track B, RQ3)

*Owner: AGENT-B. Started 2026-10-02; restructured as a thesis chapter on 2026-10-08. Every number comes from the harness files (`results/<id>/metrics.json` = **eval_v2**, the headline protocol; `metrics_eval_v1.json` = eval_v1, Appendix A) or from `shared.eval.compare` outputs; nothing is estimated. **†** = provisional: a gender-dependent system whose outputs were made with the eval_v1 labels (the 11 SLR42 test speakers, women, got male targets or pseudo-voices); its eval_v2 re-run `<id>_v2` (slot ⑪) replaces the row. **[pending]** = not run or not scored yet.*

## 1. Question and rule of the track
**RQ3.** Does a Khmer-specific change to an existing speaker anonymizer improve it on Khmer speech, and at what cost in privacy?

**Rule of the track.** Track B = an **existing** system plus **one Khmer-specific change**, compared with the Track A system that has no such change (advisor guidance, `PROGRESS.md` 2026-10-02). Each section says which Khmer problem from `research/03` §3 the change targets, what was changed, the fair baseline, and what happened.

| ID | Khmer change | Targets problem | Baseline | Status (eval_v2) |
|---|---|---|---|---|
| B1 | Khmer target-voice pool for kNN-VC (+ same-gender selection) | P2 English-centric components, P7 small pool | A2 `a_en_knnvc` | ✅ CER −3.1 (not significant after Holm); semi-informed EER +5.5 [+1.3, +9.1] (unadjusted guard-rail Δ, not a registered test; the attacker is fine-tuned on anonymized English and scored on Khmer, §5); pretrained-attacker EER n.s. Flagship 2026-10-08 → 2026-11-12, then B6 (§4.6) |
| B2 | ASR→TTS cascade with Khmer ASR + Khmer TTS (max-privacy baseline) | P3 prosody leaks identity (removes it completely) | `original`, B1 | ✅ EER ign/lazy 45.3 / 50.0 (48.4 within-corpus); CER 31.3; no privacy gain over B1 on eval_v2; `eer_semi` n/a |
| B3 | Private kNN-VC with **Khmer** phone + duration predictors from kfa alignments | P3 prosody/rhythm leakage, P2 English phone set | A4 `a_en_private_knnvc` | ✅ C3 **better**: CER 113.6 → 49.1 at equal privacy (all three attackers)†; ablation: predictors −50.6, targets −13.9 CER |
| B4 | SSL-SAS with a Khmer pseudo-speaker pool (the mHuBERT-147 content half was cut) | P2, P7 | A3 `a_en_sslsas` | ✅ negative: no CER evidence, **not** privacy non-inferior (lazy 12.8 → 7.4†, semi-informed 9.8 → 6.3†); pseudo-voices averaged from only 2–3 Khmer voices are re-linked; language cannot be separated from pool size here |
| B5 | McAdams α range chosen on Khmer dev speakers | P2 | A1 `a_en_mcadams` | ✅ negative: the pre-registered rule returned A1's own range (no grid point kept A1's dev privacy); B5 = A1, all Δ = 0 |
| B6 | kNN-VC vocoder fine-tuned on Khmer prematched features | P2 | B1 | evaluated 2026-11-12: no evidence of a change vs. B1 (C6, §4.6). **Flagship** by the rule (lowest CER 23.51 at semi-informed EER 43.67; LEAD 2026-11-12) |
| B7 | (evaluation) semi-informed attacker | RQ2 | – | moved to AGENT-E (E1, `research/08`); results used here |

## 2. How the systems are evaluated (summary of `research/08`)
- **Data.** Frozen `khm_eval_v2`: 64 eval speakers (iAny crowdsourced device recordings, device type not recorded + SLR42 studio recordings), split dev 21 / **test 43**. Headline = test split: 559 utterances, **10,090 same-gender trials**, 430 CER utterances. eval_v2 = eval_v1 with the 16 SLR42 speakers relabelled female (`shared/sets/SLR42_GENDER.md`; Sodimana et al., SLTU 2018, Table 1). Same utterances and pairs, so label-free metrics (CER, UTMOS, ρF0) are identical under both.
- **Privacy** = EER (%) of an ECAPA speaker verifier, higher = more private (50 = chance). **Ignorant**: original enrollment vs. anonymized trials, pretrained encoder. **Lazy-informed**: anonymized enrollment and trials, pretrained encoder. **Semi-informed** (E1, VPC 2024 style): the encoder is fine-tuned on `attacker_train_v2` (231 English LibriSpeech speakers) anonymized by the same system, then scores like the lazy attacker. 95 % CIs: speaker bootstrap.
- **Utility.** CER (%) by Qwen3-ASR-0.6B-Khmer (never measured on DDD, its training data); UTMOSv2 (an English-trained naturalness proxy that rates even clean Khmer low); ρF0 (pitch-contour correlation with the original).
- **Statistics.** Paired speaker bootstrap (2,000 resamples, the same speakers for both systems; Δ = B − A). Seven pre-registered primary comparisons C1–C7 (`research/08` §5): primary ΔCER for C1–C6 (privacy for C7), Holm over 7, privacy non-inferiority margin 5 EER points, privacy = semi-informed when both systems have it, else lazy. S1–S6 are descriptive.
- **Flagship rule** (LEAD 2026-10-08 02:10, fixed before any per-system `eer_semi`): on eval_v2, the lowest CER among systems with semi-informed EER ≥ 30 %, else the highest semi-informed EER.

## 3. Headline results (eval_v2)
*Tables generated with `python3 systems/b_common/r11_tables.py systems|pairs` (Appendix B), not hand-copied. "–" in the semi column = not applicable (B2: its English attacker clips come out as silence, because MMS-TTS-khm has no Latin script).*

| System | EER ignorant [95 % CI] | EER lazy [95 % CI] | EER semi-informed [95 % CI] | CER | UTMOS | ρF0 |
|---|---|---|---|---|---|---|
| `original` | 2.40 [1.4–3.5] | 2.40 [1.4–3.5] | 3.02 [1.7–3.8] | 7.58 | 2.40 | 1.00 |
| A1 `a_en_mcadams` | 29.63 [26.5–33.0] | 25.27 [21.6–28.1] | 14.19 [10.2–16.6] | 38.35 | 1.64 | 0.73 |
| A2 `a_en_knnvc` | 40.62 [37.9–44.0] | 43.65 [41.0–46.5] | 37.96 [35.7–40.8] | 27.55 | 2.52 | 0.67 |
| A3 `a_en_sslsas`† | 50.70 [45.0–55.4] | 12.82 [11.1–14.9] | 9.77 [7.8–12.0] | 29.62 | 2.93 | 0.70 |
| A4 `a_en_private_knnvc`† | 48.13 [44.2–51.6] | 36.82 [33.9–39.8] | 36.51 [33.7–39.5] | 113.60 | 1.23 | 0.18 |
| B1 `b_km_knnvc_kmpool` | 43.98 [40.7–47.7] | 46.74 [44.1–49.4] | 43.49 [40.0–46.3] | 24.42 | 2.39 | 0.61 |
| B1-sg `b_km_knnvc_kmpool_samegender`† | 40.70 [37.7–44.9] | 33.95 [31.1–36.7] | 31.40 [28.5–34.0] | 24.56 | 2.34 | 0.63 |
| `b_en_knnvc_samegender` (control)† | 37.06 [34.0–40.7] | 33.02 [30.9–36.3] | 30.36 [27.9–32.8] | 29.11 | 2.57 | 0.67 |
| B1-sg `_v2` (eval_v2 labels, 2026-11-12) | 39.30 [35.2–43.1] | 41.16 [38.8–44.0] | 37.44 [34.9–40.2] | 24.81 | 2.34 | 0.64 |
| B2 `b_km_asr_tts` | 45.31 [41.1–49.7] | 49.99 [47.4–52.4] | – | 31.25 | 2.49 | 0.32 |
| B3 `b_km_private_knnvc`† | 48.14 [44.1–52.1] | 36.74 [34.0–39.5] | 37.44 [35.1–39.8] | 49.06 | 1.91 | 0.32 |
| `b_km_private_knnvc_enpred` (ablation)† | 46.85 [43.0–50.7] | 35.58 [33.0–38.5] | 36.28 [34.1–39.2] | 99.67 | 1.53 | 0.21 |
| B4 `b_km_sslsas_kmpool`† | 43.49 [38.5–48.9] | 7.44 [5.7–9.1] | 6.28 [4.8–7.2] | 27.04 | 2.49 | 0.73 |
| `b_km_sslsas_multilan_kmpool`† | 42.62 [38.6–46.3] | 7.22 [5.7–8.4] | 5.61 [4.4–6.6] | 27.19 | 2.23 | 0.73 |
| `b_en_sslsas` (control)† | 45.28 [38.8–50.2] | 4.73 [3.7–6.0] | 3.95 [2.9–5.1] | 28.50 | 2.73 | 0.71 |
| B5 `b_km_mcadams_tuned` | 29.63 [26.5–33.0] | 25.27 [21.6–28.1] | – | 38.35 | 1.64 | 0.73 |

| Effect | A → B (ID, source) | ΔEER ignorant | ΔEER lazy | ΔEER semi | ΔCER | Verdict |
|---|---|---|---|---|---|---|
| Khmer pool (kNN-VC, random targets) | `a_en_knnvc` → `b_km_knnvc_kmpool` (C1, E) | +3.35 [−0.47, +6.96] | +3.09 [−0.83, +6.99] | +5.53 [+1.32, +9.05] | −3.14 [−6.25, −0.05] | no evidence |
| Khmer pool, same-gender targets† | `b_en_knnvc_samegender` → `b_km_knnvc_kmpool_samegender` (C2, E) | +3.64 [−0.31, +8.46] | +0.93 [−2.34, +2.84] | +1.03 [−1.86, +3.41] | −4.55 [−9.34, +0.96] | no evidence |
| same-gender selection, EN pool† | `a_en_knnvc` → `b_en_knnvc_samegender` (S1, E) | −3.56 [−6.25, −0.98] | −10.63 [−13.86, −6.57] | −7.60 [−11.18, −4.79] | +1.56 [−1.17, +4.64] | descriptive |
| same-gender selection, KM pool† | `b_km_knnvc_kmpool` → `b_km_knnvc_kmpool_samegender` (S2, E) | −3.28 [−6.39, +0.86] | −12.79 [−16.04, −9.70] | −12.09 [−15.58, −8.35] | +0.14 [−4.42, +4.92] | descriptive |
| ASR→TTS cascade vs. best kNN-VC | `b_km_knnvc_kmpool` → `b_km_asr_tts` (C7, E) | +1.34 [−2.76, +5.18] | +3.25 [−1.16, +7.24] | – | +6.83 [+0.17, +12.22] | no evidence |
| Khmer predictors + Khmer targets (Private kNN-VC)† | `a_en_private_knnvc` → `b_km_private_knnvc` (C3, E) | +0.01 [−5.02, +5.12] | −0.08 [−2.56, +2.52] | +0.93 [−1.63, +3.26] | −64.54 [−75.11, −54.26] | better |
| predictors only† | `b_km_private_knnvc_enpred` → `b_km_private_knnvc` (S3, E) | +1.29 [−1.27, +3.04] | +1.16 [−0.73, +3.18] | +1.16 [−1.35, +3.00] | −50.61 [−60.17, −41.05] | descriptive |
| targets only† | `a_en_private_knnvc` → `b_km_private_knnvc_enpred` (B) | −1.27 [−5.25, +3.72] | −1.24 [−3.71, +1.25] | −0.23 [−2.46, +2.42] | −13.93 [−25.89, −3.15] | not registered |
| Private kNN-VC steps on the Khmer pool† | `b_km_knnvc_kmpool` → `b_km_private_knnvc` (B) | +4.16 [−0.10, +7.86] | −10.00 [−13.13, −6.98] | −6.05 [−9.42, −2.62] | +24.64 [+19.25, +30.75] | not registered |
| same, English predictors† | `b_km_knnvc_kmpool` → `b_km_private_knnvc_enpred` (B) | +2.88 [−0.72, +6.51] | −11.16 [−14.82, −7.75] | −7.21 [−10.67, −3.26] | +75.25 [+65.39, +83.91] | not registered |
| Khmer pseudo-speaker pool vs. released SSL-SAS† | `a_en_sslsas` → `b_km_sslsas_kmpool` (C4, E) | −7.21 [−12.33, −2.09] | −5.37 [−7.50, −3.14] | −3.49 [−5.76, −1.86] | −2.58 [−6.17, +0.78] | no evidence |
| smaller English pool (1,160 → 40 voices; LibriTTS-500 → LibriSpeech; 100 → 5 averaged)† | `a_en_sslsas` → `b_en_sslsas` (B) | −5.42 [−10.57, −1.28] | −8.08 [−9.62, −6.45] | −5.81 [−7.68, −4.17] | −1.12 [−4.84, +2.89] | not registered |
| Khmer vs. English small pool (40 EN, 5 averaged → 17 KM, 2–3 averaged)† | `b_en_sslsas` → `b_km_sslsas_kmpool` (S4, E) | −1.79 [−7.21, +4.45] | +2.71 [+0.87, +4.37] | +2.33 [+0.70, +3.59] | −1.46 [−5.11, +2.34] | descriptive |
| multilingual vocoder† | `b_km_sslsas_kmpool` → `b_km_sslsas_multilan_kmpool` (S5, E) | −0.87 [−4.72, +2.41] | −0.23 [−1.84, +1.33] | −0.67 [−1.54, +0.41] | +0.15 [−1.97, +2.98] | descriptive |
| Khmer-tuned McAdams range | `a_en_mcadams` → `b_km_mcadams_tuned` (C5, E) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | – | +0.00 [+0.00, +0.00] | no evidence |

**What changes from eval_v1 (Appendix A)**
1. **Content numbers do not change** (CER, UTMOS, ρF0 are label-free): every content finding carries over.
2. **C1:** the Khmer pool's pretrained-attacker privacy gain is no longer significant (ignorant +3.35 [−0.47, +6.96]; eval_v1 +4.10 [+0.33, +7.62]); its semi-informed gain is (+5.53 [+1.32, +9.05]; eval_v1 +6.05; unadjusted guard-rail Δ, not a registered test; the attacker is fine-tuned on anonymized English and scored on Khmer, §5).
3. **C7:** B2's ignorant-EER advantage over B1 disappears (+1.34 [−2.76, +5.18]; eval_v1 +6.05 [+2.09, +10.00]). B2's ignorant EER is 45.31 [41.1, 49.7], but 48.37 with cross-corpus non-targets removed (AGENT-D, `shared/sets/CORPUS_CONFOUND.md`).
4. **† rows:** the gender-dependent kNN-VC systems lose 8–12 lazy-EER points (A4 48.37 → 36.82, B3 47.91 → 36.74, `_enpred` 46.78 → 35.58, B1-sg 42.79 → 33.95, `b_en_…sg` 40.86 → 33.02) and 7–11 semi-informed points (A4 47.25 → 36.51, B3 46.28 → 37.44, B1-sg 38.08 → 31.40, `b_en_…sg` 35.12 → 30.36). Their SLR42 outputs carry male target voices, which the attackers separate from the real women (cross-corpus pairs only; AGENT-D). Comparisons between two † systems with the same artefact (C3, S3) are interpretable; comparisons of a † system with a gender-independent one (S1, S2, B1 → B3) are not, until the `_v2` re-runs. The SSL-SAS systems barely move (A3 12.95 → 12.82, B4 7.44 → 7.44): their pseudo-voices are averages of several voices.

## 4. Results by adaptation

### 4.1 B1 — kNN-VC with a Khmer target pool (RQ3a)
**Why it should help.** kNN-VC replaces each 20 ms WavLM frame with the mean of its 4 nearest frames from the target voice. With an English pool, Khmer-only sounds (implosives /ɓ ɗ/, aspirated clusters, many vowel/diphthong qualities) have no close English neighbours. The nearest frames are then the wrong phones, which costs intelligibility (CER). A Khmer pool contains those sounds. Privacy could move either way: Khmer targets may sound more "plausible", but the pool is smaller (17 vs. 40 voices).

**Design.** 2×2: pool language (EN 40 / KM 17) × selection (random / same-gender). Everything else is identical to A2. Details and run commands: `systems/b_km_knnvc_kmpool/README.md`.

**Data finding.** DDD: **1,074 h measured** (450,396 clips, 20 speakers in the audio; the dataset card states ~728 h, likely an earlier release). Measured as the sum of the `duration` column over all 4,447 parquet shards (`shared/data_prep/ddd_inventory.py` → `data/raw/ddd/shard_index.csv`, 2026-10-02). The mean clip, 8.6 s, matches the card's "avg 8 s". The thesis wording follows the LEAD's decision of 2026-10-08 14:15. 17 speakers have ≥ 5 min and form the pool (7 F / 10 M).

**Results (eval_v2; RTF from the runs' `run_log.json`, CPU)**

| System | Pool | Selection | EER ignorant | EER lazy | EER semi-informed | CER | UTMOS | ρF0 | RTF |
|---|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.40 [1.4–3.5] | 2.40 [1.4–3.5] | 3.02 [1.7–3.8] | 7.58 | 2.40 | 1.00 | – |
| A2 `a_en_knnvc` (baseline) | EN 40 | random | 40.62 [37.9–44.0] | 43.65 [41.0–46.5] | 37.96 [35.7–40.8] | 27.55 | 2.52 | 0.67 | 0.146 |
| `b_en_knnvc_samegender` (control)† | EN 40 | same-gender | 37.06 [34.0–40.7] | 33.02 [30.9–36.3] | 30.36 [27.9–32.8] | 29.11 | 2.57 | 0.67 | 0.140 |
| **B1 `b_km_knnvc_kmpool`** | **KM 17** | random | **43.98 [40.7–47.7]** | **46.74 [44.1–49.4]** | **43.49 [40.0–46.3]** | **24.42** | 2.39 | 0.61 | 0.159 |
| B1-sg `b_km_knnvc_kmpool_samegender`† | KM 17 | same-gender | 40.70 [37.7–44.9] | 33.95 [31.1–36.7] | 31.40 [28.5–34.0] | 24.56 | 2.34 | 0.63 | 0.159 |

| Effect (ID) | Comparison | ΔEER ignorant | ΔEER lazy | ΔEER semi | ΔCER |
|---|---|---|---|---|---|
| **Khmer pool**, random targets (C1) | A2 → B1 | +3.35 [−0.47, +6.96] | +3.09 [−0.83, +6.99] | **+5.53 [+1.32, +9.05]** | **−3.14 [−6.25, −0.05]** |
| Khmer pool, same-gender targets (C2)† | `b_en_…sg` → B1-sg | +3.64 [−0.31, +8.46] | +0.93 [−2.34, +2.84] | +1.03 [−1.86, +3.41] | −4.55 [−9.34, +0.96] |
| Same-gender selection, EN pool (S1)† | A2 → `b_en_…sg` | **−3.56 [−6.25, −0.98]** | −10.63 [−13.86, −6.57]‡ | −7.60 [−11.18, −4.79]‡ | +1.56 [−1.17, +4.64] |
| Same-gender selection, KM pool (S2)† | B1 → B1-sg | −3.28 [−6.39, +0.86] | −12.79 [−16.04, −9.70]‡ | −12.09 [−15.58, −8.35]‡ | +0.14 [−4.42, +4.92] |

‡ includes the label artefact (§3 item 4). On eval_v1 (2,000 resamples, `shared/eval/reports/eval_v1/comparisons.json`): S1 ignorant **−3.46 [−6.84, −0.84]**, lazy −2.40 [−5.58, +1.85], semi −2.09 [−5.51, +1.01]; S2 ignorant −5.18 [−10.27, +1.12], lazy **−3.95 [−6.80, −0.37]**, semi **−5.18 [−8.34, −1.34]** (Appendix A.1).

**Findings (RQ3a)**
1. **The Khmer pool tends to keep more content, and against our semi-informed attacker it is more private (unadjusted).** C1's primary test, ΔCER −3.14 [−6.25, −0.05] (27.6 → 24.4), has p = 0.045, above its Holm threshold (0.05/6 ≈ 0.008 at its rank), so it is **not significant after correction** (`research/08` §7.2): 43 test speakers cannot establish it. Against the pretrained attackers the EER difference is small and not significant (+3.35 / +3.09). Against the **semi-informed attacker, B1 is more private than A2: +5.53 [+1.32, +9.05]** (eval_v1 +6.05 [+1.77, +9.62]). Two qualifiers apply: it is an unadjusted guard-rail Δ, not a registered test (privacy is C1's guard-rail, ΔCER its primary test), and the attacker is fine-tuned on anonymized *English* speech and scored on Khmer (§5), so this is a statement about this attacker. **The cause is open.** Two untested hypotheses: (a) [hypothesis] with 17 instead of 40 target voices, two different source speakers more often share a target voice (1/17 vs. 1/40 per utterance pair), so non-target pairs look more alike to any voice-based attacker; a 17-voice English pool would test this. (b) [hypothesis] the attacker is trained on anonymized English speech, and Khmer target voices move the test outputs further from that training material for B1 than English target voices do for A2 (the cross-language caveat of §5; AGENT-E words it as one open hypothesis in `research/08` §7.2).
2. **No evidence that same-gender target selection helps privacy; several differences point the other way.** On eval_v1, three of the six same-gender Δs have CIs that exclude 0, all negative: S1 ignorant −3.46 [−6.84, −0.84], S2 lazy −3.95 [−6.80, −0.37] and S2 semi-informed −5.18 [−8.34, −1.34] (2,000 resamples, Appendix A.1). The other three include 0. There is no CER benefit either (+1.56, +0.14, n.s.). Neither label set gives a clean answer: the eval_v1 runs already gave the real SLR42 women male targets, and on eval_v2 the drops grow to 7.6–12.8 points (‡). The `_v2` re-runs (slot ⑪) settle it for the Khmer pool: **B1-sg `_v2`** (outputs made on 2026-10-19 with the eval_v2 labels; scored and attacked on the Mac 2026-11-12) has EER lazy 41.16 [38.80, 44.01] and semi-informed **37.44** [34.88, 40.23], CER 24.81. That is 6 points more private than the v1-label run (31.40), so the wrong SLR42 labels explained part of the drop, but still **below random selection** (B1: lazy 46.74, semi 43.49) at no CER gain. Same-gender selection does not help privacy with this pool. These B1 vs. B1-sg `_v2` differences are unpaired point estimates: S2 needs both systems' caches on one machine [pending]. `b_en_knnvc_samegender_v2` (C2, S1) waits for the rebuilt English pool. The Private kNN-VC paper's same-gender vs. random comparison (arXiv 2505.17584) is made within Private kNN-VC, with duration anonymization, not with plain kNN-VC, so our result does not directly contradict it. **C2:** with same-gender targets, the Khmer pool is not less private than the English one (semi-informed +1.03, n.s.).
3. **CER stays far above the original** (24.4 vs. 7.6), and the loss is uneven. CER by group (test; label-free, from the eval caches):

   | System | iAny female | iAny male | SLR42 (female; labelled male in v1) |
   |---|---|---|---|
   | original | 7.4 | 6.3 | 9.1 |
   | `a_en_knnvc` (EN pool) | 38.3 | 25.5 | 17.4 |
   | `b_en_knnvc_samegender` | 36.3 | 31.3 | 18.7 |
   | **`b_km_knnvc_kmpool`** | **31.2** | 24.1 | 17.0 |
   | `b_km_knnvc_kmpool_samegender` | 30.1 | 28.4 | 14.5 |

   The Khmer pool's CER gain comes mostly from **female iAny speech (−7.1 points)**, the group the English pool damages most. kNN-VC degrades crowdsourced device recordings (iAny; device type not recorded) much more than studio speech (SLR42) in every configuration. Corpus, channel and gender are confounded here (all SLR42 speakers are women recorded in a studio, labelled male in v1; all men are iAny crowdsourced device recordings; `research/07` §12.2), so this is descriptive, not causal.
4. Caveats: the Khmer pool has 17 voices vs. 40 English ones. UTMOS barely moves (2.3–2.6; English-trained proxy). ρF0 is slightly lower with the Khmer pool (0.61 vs. 0.67).

### 4.2 B2 — ASR→TTS cascade (privacy-ceiling reference)
**Idea.** The Khmer version of VPC 2024 baseline B3 (ASR + TTS): [Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) transcribes, [MMS-TTS-khm](https://huggingface.co/facebook/mms-tts-khm) (VITS, one voice, CC-BY-NC-4.0) reads the text aloud. Only the words survive; voice, pitch, rhythm and accent are all replaced, and every speaker gets the **same** synthetic voice. This is the privacy ceiling of the study and the reference point for "how much utility does a privacy-maximal system cost on Khmer?". Code: `systems/b_km_asr_tts/`.

**Evaluation caveat (circular CER).** The harness ASR is the same Qwen3-ASR-Khmer, which re-reads its own transcripts spoken by a clean TTS voice. We therefore also report `cer_alt`: an independent ASR, [seanghay/whisper-small-khmer-v2](https://huggingface.co/seanghay/whisper-small-khmer-v2) @ `1072fe2c`, on iAny clips only (it was trained on OpenSLR = SLR42). `cer_alt` must be compared with `cer_alt_original` (the same weaker ASR on the original audio), never with `cer`.

**Results (eval_v2; 430 CER utterances; RTF 0.86 on CPU)**

| System | EER ignorant | EER lazy | EER semi-informed | CER (circular) | cer_alt (iAny, n = 320) | UTMOS | ρF0 |
|---|---|---|---|---|---|---|---|
| `original` | 2.40 [1.4–3.5] | 2.40 | 3.02 | 7.58 | 22.25 | 2.40 | 1.00 |
| B1 `b_km_knnvc_kmpool` | 43.98 [40.7–47.7] | 46.74 | 43.49 | 24.42 | not run | 2.39 | 0.61 |
| **B2 `b_km_asr_tts`** | **45.31 [41.1–49.7]** | **49.99 [47.4–52.4]** | n/a | **31.25** | **41.46** | 2.49 | 0.32 |

Paired vs. B1 (C7, primary = privacy, lazy): ΔEER ignorant +1.34 [−2.76, +5.18], ΔEER lazy +3.25 [−1.16, +7.24], ΔCER **+6.83 [+0.17, +12.22]**; verdict "no evidence" (`research/08` §7.2).

CER by group (Qwen3 harness ASR; `cer_alt` = Whisper-Khmer, iAny only):

| Group | n | CER original | CER B2 | cer_alt original | cer_alt B2 |
|---|---|---|---|---|---|
| iAny female | 170 | 7.4 | 30.7 | 23.9 | 41.1 |
| iAny male | 150 | 6.3 | 29.2 | 20.4 | 41.9 |
| SLR42 (female; v1: male) | 110 | 9.1 | 33.9 | – | – |

**Where the content is lost (stage analysis).** `run_log.json` stores the system's own ASR transcript for the 419 eval clips made in the resumed run, 230 of which are CER utterances (120 iAny, 110 SLR42). On those 230:

| Stage | CER |
|---|---|
| 1. ASR inside the system (Qwen3-ASR-Khmer) vs. reference | 7.70 |
| (check: harness Qwen3 on the original audio) | 7.88 |
| 2. Harness Qwen3 on the TTS audio vs. the **system's own transcript** (TTS + re-recognition only) | 28.43 |
| 2'. Whisper-Khmer on the TTS audio vs. the system's own transcript (iAny, n = 120) | 39.17 |
| End to end: harness Qwen3 on TTS audio vs. reference | 31.65 |

**Findings**
1. **Privacy is near chance against the pretrained attackers, as designed.** Lazy EER 49.99 [47.4, 52.4]. The ignorant EER is 45.31 [41.1, 49.7] (its CI excludes 50), but with the cross-corpus non-targets removed it is 48.37 (AGENT-D, `shared/sets/CORPUS_CONFOUND.md`). So the gap comes from SLR42-vs-iAny pairs, not from the voice: every output has the same MMS-TTS voice. A plausible mechanism [hypothesis]: sentence content and enrollment channel differ by corpus. The higher demo similarities for two iAny speakers (0.44–0.51 for `iany_ea2f2c04`, ~0.31 for `iany_ad89c739`; stranger level 0.27) mean these real voices happen to sound like the MMS voice, not leakage. ρF0 0.32: the prosody is gone. **`eer_semi` is not applicable:** the English attacker clips come out as 0.3 s of silence, because MMS-TTS-khm's tokenizer has no Latin script (AGENT-B smoke test 2026-10-07, TASKS §6).
2. **The utility cost is large, and it comes from the Khmer TTS, not the ASR.** The ASR step loses no more than ASR always does (7.7 vs. 7.9 on the original). Reading the TTS audio back adds ~24 CER points with the harness ASR, and ~39 points relative to the system's own text with the independent Whisper-Khmer. Spot checks show sentences the system transcribed exactly but synthesized unintelligibly: ref `ក្មេងៗហ្វឹកហាត់ច្រៀងចម្រៀងជាតិ` → system text identical → harness on TTS `ក្មេងវិក់ខាតជេលជូរជាតិ`.
3. **The circular-CER worry turned out small.** The harness ASR does hear "its own" words, but through a TTS voice it was not trained on, and its CER is still 31 %. The independent ASR shows the same pattern: B2 adds ~19 points over its own original baseline (22.3 → 41.5), while Qwen3 adds ~24 (7.6 → 31.3).
4. **Trade-off vs. the best kNN-VC.** On eval_v2, B2 is not significantly more private than B1 (lazy +3.25, ignorant +1.34) and costs 6.8 CER points (CI excludes 0). So on Khmer, today's "maximum privacy" cascade is less intelligible than voice conversion with a Khmer pool, and it buys no measurable privacy over it against the pretrained attackers (the semi-informed attacker cannot be applied to it).
5. **Khmer lever for later (not done):** a better Khmer TTS would directly cut stage 2. That is the clearest single improvement for this family. Candidate open Khmer TTS models have not been surveyed yet [verify].

### 4.3 B3 — Private kNN-VC with Khmer phone and duration predictors (RQ3b)
**Why it should help.** Private kNN-VC anonymizes rhythm (phone durations) and phonetic detail (phone-wise clustering), which plain kNN-VC leaks. Both rely on a phone predictor and a duration predictor that were trained on English. On Khmer, the "phones" whose durations get anonymized are English guesses, and the predicted durations are LJSpeech's English rhythm.

**Khmer predictors.** Frame-level labels come from [kfa](https://github.com/seanghay/kfa) (wav2vec2-CTC over Khmer phoneme symbols, Phonetisaurus G2P). kfa's API only returns word timings, so we use its internal CTC trellis path, which labels every 20 ms frame (same rate as WavLM). Label set: SIL + syllable break + 30 phoneme symbols = 32 classes (English model: 41). The authors' architecture and losses are kept. Code: `systems/b_km_private_knnvc/`.

**Training data and report** (`data/b_agent/private_knnvc_km/train_report.json`, run 2026-10-03 on MPS, ~30 min including data prep). DDD, 17 pool speakers, 1,811 clips, **4.89 h** (the planned ≥ 5 h; the authors used LibriSpeech-100 for the phone predictor and LJSpeech for durations). Split: train 1,607 clips / 4.3 h, val 178 / 0.48 h, and **2 held-out speakers** (`f-adt3-0001`, `m-adt4-0002`) for test: 26 clips, 6.4 min. Speaker time is uneven (shards are grouped by speaker): `m-adt2-0002` 72 min, `f-adt2-0002` 63 min, 4 speakers < 2 min.

| Predictor | Metric | val (seen speakers) | test (unseen speakers) |
|---|---|---|---|
| Phone (15 epochs, CE + CTC) | frame accuracy | 0.846 | 0.798 |
| | phone error rate (collapsed, no SIL) | 12.8 % | 19.8 % |
| Duration (100 epochs, MSE) | MAE, frames (20 ms) | – | **1.30** (per-phone mean lookup: 1.79; mean true duration 3.65) |

Losses fall steadily without overfitting: phone val loss 2.64 → 1.10, duration val MSE 4.30 → 1.71, best epoch = last or near it.

**English vs. Khmer predictors on the held-out Khmer speakers** (`compare_predictors.py` → `predictor_comparison.json`). The phone sets differ, so these are language-neutral measures of what the converter does with each predictor. Boundaries are compared with the kfa alignment at ±1 frame:

| Measure | English (authors) | **Khmer (ours)** | kfa reference |
|---|---|---|---|
| Phone-boundary F1 (P / R) | 0.40 (0.57 / 0.31) | **0.91 (0.89 / 0.93)** | – |
| Segments per second | 7.1 | 13.4 | 12.8 |
| kfa **speech** frames labelled SIL (class 0) | **72.7 %** | 5.1 % | – |
| kfa **silence** frames labelled SIL | 74.1 % | 86.4 % | – |
| Duration MAE on its own segments (frames) | 5.32 (mean segment 7.1) | 1.55 (mean segment 3.7) | – |
| Timing change applied (dur_w = 0.7), mean \|new − old\| / old | 77 % | 26 % | – |
| Length ratio after conversion: speech / silence | 1.35 / 0.56 | 0.86 / 0.68 | – |

**What this shows.**
1. **The English phone predictor does not segment Khmer.** It labels 73 % of Khmer *speech* frames as silence (class 0 = `SIL` in the authors' `phone_lexicon.txt`), about as often as it does for real silence. It finds only 31 % of the phone boundaries. Private kNN-VC replaces each frame with frames of the **same predicted phone** from the target speaker, so with English predictors most Khmer speech is matched within the "SIL" bucket of the target. That is a concrete mechanism for A4's CER of 113.6 %, to be confirmed by the B3 runs.
2. **The Khmer predictors do segment Khmer** on unseen speakers: boundary F1 0.91, a segment rate close to the alignment's, and only 5 % of speech frames mislabelled as silence.
3. **Both shorten pauses.** The duration predictor is trained without SIL segments (as in the authors' code), so it predicts short silences. Converted pauses shrink to 56–68 % of their length. That is part of the rhythm anonymization, not a bug, but it changes the speaking rate.

Caveats: the held-out test set is small (2 speakers, 6.4 min). Both held-out speakers are DDD read speech like the training data. The real generalization test is the eval set (SLR42 + iAny, never seen by the predictors).

**Results (eval_v2; RTF from `run_log.json`, CPU, other jobs running; length = median output/input duration over the 559 test utterances).** Ablation `b_km_private_knnvc_enpred` = Khmer targets + the authors' English predictors.

| System | Predictors | Targets | EER ignorant | EER lazy | EER semi-informed | CER | UTMOS | ρF0 | RTF | length |
|---|---|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.40 | 2.40 | 3.02 | 7.58 | 2.40 | 1.00 | – | 1 |
| A4 `a_en_private_knnvc` (baseline)† | EN | 4 EN LibriTTS | 48.13 [44.2–51.6] | 36.82 [33.9–39.8] | 36.51 [33.7–39.5] | 113.60 | 1.23 | 0.18 | 0.175 | 0.729 |
| `_enpred` (ablation)† | EN | 17 KM DDD | 46.85 [43.0–50.7] | 35.58 [33.0–38.5] | 36.28 [34.1–39.2] | 99.67 | 1.53 | 0.21 | 0.375 | 0.729 |
| B1 `b_km_knnvc_kmpool` (plain kNN-VC) | – | 17 KM DDD | 43.98 [40.7–47.7] | 46.74 [44.1–49.4] | 43.49 [40.0–46.3] | 24.42 | 2.39 | 0.61 | 0.159 | 0.997 |
| **B3 `b_km_private_knnvc`**† | **KM** | 17 KM DDD | **48.14 [44.1–52.1]** | **36.74 [34.0–39.5]** | **37.44 [35.1–39.8]** | **49.06** | 1.91 | 0.32 | 0.236 | 0.884 |

| Comparison | ΔEER ignorant | ΔEER lazy | ΔEER semi | ΔCER |
|---|---|---|---|---|
| A4 → B3 (C3; predictors **and** targets)† | +0.01 [−5.02, +5.12] | −0.08 [−2.56, +2.52] | +0.93 [−1.63, +3.26] | **−64.54 [−75.11, −54.26]** |
| A4 → `_enpred` (**targets only**)† | −1.27 [−5.25, +3.72] | −1.24 [−3.71, +1.25] | −0.23 [−2.46, +2.42] | **−13.93 [−25.89, −3.15]** |
| `_enpred` → B3 (S3; **predictors only**)† | +1.29 [−1.27, +3.04] | +1.16 [−0.73, +3.18] | +1.16 [−1.35, +3.00] | **−50.61 [−60.17, −41.05]** |
| B1 → B3 (Private kNN-VC's steps, Khmer predictors)† | +4.16 [−0.10, +7.86] | −10.00 [−13.13, −6.98]‡ | −6.05 [−9.42, −2.62]‡ | **+24.64 [+19.25, +30.75]** |
| B1 → `_enpred` (same, English predictors)† | +2.88 [−0.72, +6.51] | −11.16 [−14.82, −7.75]‡ | −7.21 [−10.67, −3.26]‡ | +75.25 [+65.39, +83.91] |

‡ label artefact: B1 is gender-independent, B3 and `_enpred` gave the SLR42 women male targets. On eval_v1, B1 → B3 is lazy +1.16 [−1.82, +4.44] and semi +3.02 [−0.29, +7.08], and B1 → `_enpred` semi is +4.30 [+0.47, +8.22] (Appendix A.3; `data/b_agent/compare/*_semi.json`).

CER by group (label-free; iAny female / iAny male / SLR42): original 7.4 / 6.3 / 9.1, A4 127.2 / 115.0 / 96.8, `_enpred` 99.3 / 103.5 / 96.3, **B3 56.4 / 56.2 / 33.5**.

**Findings**
1. **Khmer predictors make Private kNN-VC usable on Khmer: the only "better" verdict so far (C3, Holm-corrected).** CER drops from 113.6 to 49.1 (−64.5 points, CI far from 0). Privacy is unchanged against all three attackers (lazy −0.08, semi-informed +0.93, both n.s.), so the non-inferiority guard-rail holds. Neither ablation step changes semi-informed privacy either (predictors only +1.16, targets only −0.23, both n.s.). Outputs are no longer heavily truncated: median length 0.88 of the input vs. 0.73 for A4. **The ablation attributes most of the gain to the predictors:** with Khmer targets fixed, English → Khmer predictors lower CER by 50.6 points [41.1, 60.2]; with English predictors fixed, English → Khmer targets lower it by 13.9 [3.2, 25.9] (the two steps add up to the total by construction). The output length shows the same split: `_enpred` is truncated exactly like A4 (0.729), and only the Khmer predictors restore it (0.884). This fits the predictor analysis above: the English phone predictor labels 73 % of Khmer speech as silence. The run does not separate the phone predictor from the duration predictor.
2. **Against plain kNN-VC with the same Khmer pool, B3 costs content, and its privacy advantage is not established.** CER +24.6 [19.3, 30.8] vs. B1. Against the semi-informed attacker (B3's design target, arXiv 2505.17584) the difference is +3.0 (n.s.) on eval_v1 and −6.1 on eval_v2, where it is a label artefact (‡). The clean answer comes from `b_km_private_knnvc_v2` (slot ⑪). Which of Private kNN-VC's two steps (duration anonymization, 16-cluster phone-wise matching) costs the content was not separated [open]. Under the flagship rule B3 cannot overtake B1, whatever its re-run shows. The re-run re-converts the 208 + 6 SLR42 clips with female targets, so its CER will change. But the iAny CER utterances, which the re-run does not touch, run at 56.32 % on 10,237 of the 15,023 scored characters, so B3's corpus CER stays ≥ 38.4 % even if every SLR42 utterance became perfect. That is above B1's 24.4.
3. UTMOS 1.91 (A4 1.23, B1 2.39) and ρF0 0.32 (A4 0.18, B1 0.61): rhythm and phone clustering also lower naturalness and pitch-contour correlation, as expected for a system that changes timing.
4. **Gender labels.** B3 picks a same-gender target, like A4, so the SLR42 women got male Khmer targets. Both systems carry the same artefact and drop alike on eval_v2 (lazy: B3 47.91 → 36.74, A4 48.37 → 36.82; semi-informed: B3 46.28 → 37.44, A4 47.25 → 36.51), so C3's direction does not depend on the label error.
5. **A4's targets [verify].** A4 uses 4 English LibriTTS targets, and one of them (`7585`, "female" in the upstream README) is `M` in LibriSpeech `SPEAKERS.TXT`. AGENT-A measured a median output F0 of 185 Hz with it vs. 246 Hz with `6967` (`research/05` §4.3; listening request to the user). If 7585 is male, some of A4's female sources got a male target, and the "targets only" contrast (A4 → `_enpred`, ΔCER −13.9) also includes that gender mismatch. B3 and `_enpred` use the 17 DDD voices with their DDD gender labels.

### 4.4 B4 — SSL-SAS with a Khmer pseudo-speaker pool
**Idea.** [NII SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS) (Miao et al., Odyssey 2022, [arXiv 2202.13097](https://arxiv.org/abs/2202.13097)) disentangles HuBERT soft units (content), YAAPT F0 (kept) and an ECAPA x-vector (speaker), and replaces the x-vector by a **pseudo-speaker**: the average of a random half of the same-gender pool voices *farthest* from the source speaker. The released pool is English (LibriTTS-500). The Khmer change is the **pool**: the 17 Khmer DDD voices (as in B1), plus a second variant with NII's **multilingual** (MLS, 8 European languages) HiFi-GAN instead of the English LibriTTS one.

**Port.** The release pins torch 1.8 + CUDA 11.1 + fairseq + Python 3.8, which does not install on Apple Silicon, so `systems/b_km_sslsas/` is a fairseq-free inference port (HuBERT-base in torchaudio with a strict key load; released `Generator`, `_upsample`, YAAPT imported unchanged; `gen_vpc` reproduced line by line).

**Pools.** Zenodo 6529898 does not contain the LibriTTS-500 pool, but the repo publishes NII's x-vectors for it as a [GitHub release asset](https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/libritts_train_other_500_xvector.tar.gz) (found by AGENT-A on 2026-10-03; this corrects an earlier note here). They come from the same NII ECAPA we use for the source speakers, so the **released configuration** can be run: 1,160 speakers (560 F / 600 M), 200 farthest same-gender, 100 averaged. AGENT-A runs it as **A3 `a_en_sslsas`** through this port (TASKS §6), so B4 uses A3 as its baseline and does not duplicate the run. The small pools (40 English, 17 Khmer) use one scaled rule (WORLD = ⌈n_same_gender/2⌉ farthest, REGION = ⌈WORLD/2⌉ averaged), so `b_en_sslsas` vs. `b_km_sslsas_kmpool` isolates pool **language** at a similar pool size. A3 vs. `b_km_sslsas_kmpool` is the practical question ("released system vs. Khmer-pool system"), but it changes language and pool size (1,160 vs. 17 voices, 100 vs. 2–3 averaged) at once.

| System | Pool | Vocoder | Isolates |
|---|---|---|---|
| A3 `a_en_sslsas` (AGENT-A, baseline) | **released** LibriTTS-500, 1,160 voices, 200 → 100 | LibriTTS-100 | as released |
| `b_en_sslsas` (control) | 40 English LibriSpeech test-clean (A2's pool) | LibriTTS-100 | small-pool English control |
| `b_km_sslsas_kmpool` | 17 Khmer DDD | LibriTTS-100 | Khmer pool |
| `b_km_sslsas_multilan_kmpool` | 17 Khmer DDD | multilingual (MLS) | + multilingual vocoder |

**Cut (LEAD 2026-10-07 22:30):** the mHuBERT-147 content encoder. [multilingual-SSL-SAS](https://github.com/nii-yamagishilab/multilingual-SSL-SAS) releases training code only (soft-mHuBERT fine-tune + HiFi-GAN on ≥ 100 h, GPU-days), which does not fit before the 2026-10-22 experiment freeze. So B4 tests only the Khmer pseudo-speaker **pool** (and the multilingual vocoder). Whether Khmer-aware *content* features help SSL-SAS stays open (future work).

**Results (eval_v2; run 2026-10-07 on the Mac CPU; v1 pseudo-voice tables, like A3)**

| System | Pool (WORLD → REGION) | Vocoder | EER ignorant | EER lazy | EER semi-informed | CER | UTMOS | ρF0 | RTF |
|---|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.40 | 2.40 | 3.02 | 7.58 | 2.40 | 1.00 | – |
| A3 `a_en_sslsas` (baseline)† | LibriTTS-500, 1,160 (200 → 100) | LibriTTS | 50.70 [45.0–55.4] | 12.82 [11.1–14.9] | 9.77 [7.8–12.0] | 29.62 | 2.93 | 0.70 | 0.128 |
| `b_en_sslsas` (control)† | 40 EN (10 → 5 per gender) | LibriTTS | 45.28 [38.8–50.2] | 4.73 [3.7–6.0] | 3.95 [2.9–5.1] | 28.50 | 2.73 | 0.71 | 0.116 |
| **B4 `b_km_sslsas_kmpool`**† | **17 KM (F 4 → 2, M 5 → 3)** | LibriTTS | **43.49 [38.5–48.9]** | **7.44 [5.7–9.1]** | **6.28 [4.8–7.2]** | **27.04** | 2.49 | 0.73 | 0.119 |
| `b_km_sslsas_multilan_kmpool`† | 17 KM (F 4 → 2, M 5 → 3) | multilingual | 42.62 [38.6–46.3] | 7.22 [5.7–8.4] | 5.61 [4.4–6.6] | 27.19 | 2.23 | 0.73 | 0.123 |

| Comparison | Isolates | ΔEER ignorant | ΔEER lazy | ΔCER |
|---|---|---|---|---|
| A3 → B4 (C4)† | released system vs. Khmer-pool system | **−7.21 [−12.33, −2.09]** | **−5.37 [−7.50, −3.14]** | −2.58 [−6.17, +0.78] |
| A3 → `b_en_sslsas`† | smaller English pool: size 1,160 → 40, corpus LibriTTS-500 → LibriSpeech, 100 → 5 averaged | **−5.42 [−10.57, −1.28]** | **−8.08 [−9.62, −6.45]** | −1.12 [−4.84, +2.89] |
| `b_en_sslsas` → B4 (S4)† | Khmer vs. English small pool (40 EN, 5 averaged → 17 KM, 2–3 averaged; sizes not matched) | −1.79 [−7.21, +4.45] | **+2.71 [+0.87, +4.37]** | −1.46 [−5.11, +2.34] |
| B4 → multilingual (S5)† | vocoder (LibriTTS → MLS) | −0.87 [−4.72, +2.41] | −0.23 [−1.84, +1.33] | +0.15 [−1.97, +2.98] |

Semi-informed Δs (2,000 resamples): C4 A3 → B4 −3.49 [−5.76, −1.86] (eval_v1 −3.77 [−5.91, −1.87]); S5 B4 → multilingual −0.67 [−1.54, +0.41]; S4 `b_en_sslsas` → B4 **+2.33 [+0.70, +3.59]** (eval_v1 +2.14 [+0.70, +3.83]); A3 → `b_en_sslsas` **−5.81 [−7.68, −4.17]** (eval_v1 −5.91) (AGENT-B runs, `data/b_agent/compare/*_semi.json`).

CER by group (label-free; iAny female / iAny male / SLR42): original 7.4 / 6.3 / 9.1, A3 36.9 / 33.9 / 17.0, `b_en_sslsas` 34.6 / 32.1 / 18.0, **B4 39.8 / 24.1 / 15.5**, multilingual 41.4 / 23.9 / 14.4.

**Pseudo-voice diagnostic** (CPU, from the pseudo tables in `data/b_agent/sslsas/` and the source x-vectors; cosine in the NII ECAPA space that SSL-SAS conditions on, **not** the harness ECAPA; 43 test speakers):

| Pool | mean cos(pseudo-voice, own source speaker) | mean cos between pseudo-voices of different same-gender speakers | distinct pseudo-voices | EER lazy |
|---|---|---|---|---|
| LibriTTS-500 (A3) | −0.05 | **0.85** | 43 | 12.95 |
| 17 KM | 0.33 | 0.76 | 32 | 7.44 |
| 40 EN | −0.01 | 0.62 | 43 | 4.88 |

**Findings (a negative result)**
1. **The Khmer pseudo-speaker pool does not improve SSL-SAS, and against the released system it costs privacy.** C4's verdict: no evidence on content (ΔCER −2.58, p = 0.138), and **not privacy non-inferior** (lazy −5.37 [−7.50, −3.14]: the lower bound lies below the −5 margin; ignorant −7.21 [−12.33, −2.09]). Against the semi-informed attacker too, B4 is less private than A3: 6.28 [4.8, 7.2] vs. 9.77, Δ −3.49 [−5.76, −1.86] (AGENT-E's registered C4 value). Now that both systems have it, C4's privacy test uses the semi-informed attacker, and its lower bound is still below the −5 margin.
2. **What the design supports: pseudo-voices averaged from few voices are distinct and get re-linked, and with 17 open Khmer voices only 2–3 can be averaged.** The English control also loses privacy against A3 (lazy −8.08, semi-informed −5.81), but that contrast changes three things at once: pool size (1,160 → 40), corpus (LibriTTS-500 → LibriSpeech test-clean) and the averaging rule (100 of 200 → 5 of 10). S4 compares 40 English voices (5 averaged) with 17 Khmer voices (2–3 averaged), so the sizes are not matched either; there the Khmer pool is more private (lazy +2.71, semi-informed +2.33; both CIs exclude 0). **So the language cannot be separated from pool size and averaging in this design.** The diagnostic above points to the number of voices averaged (pseudo-voice distinctness) as the driver [hypothesis, 3 pools]: the eval_v2 lazy order is 12.82 > 7.44 > 4.73, the same order as the pseudo-voice similarity.
3. **Mechanism [hypothesis, descriptive with 3 points]:** the lazy attacker compares anonymized enrollment with anonymized trials. Each speaker always gets the same pseudo-voice, so the attacker succeeds when pseudo-voices **differ between speakers**. Averaging 100 of 200 farthest LibriTTS voices yields nearly the same "average voice" for everyone (pairwise cos 0.85). Averaging 2–3 of 4–5 (Khmer) or 5 of 10 (English) yields distinct voices (0.76, 0.62). Lazy EER follows the same order (12.95 > 7.44 > 4.88). The Khmer pseudo-voices are much closer to their own source (cos 0.33 vs. ≈ 0), because even the "farthest" Khmer voices share language and channel with the source. That does **not** make them less private than the English small pool, so the similarity is not what drives lazy EER here.
4. **The multilingual vocoder changes nothing measurable** (S5: all CIs include 0). UTMOS is lower (2.49 → 2.23; English-trained proxy).
5. **The content effect depends on the group.** With the Khmer pool, iAny male CER drops 33.9 → 24.1, while iAny female CER rises 36.9 → 39.8. The female side of the pool has 7 voices (WORLD 4 → REGION 2), and the SLR42 gender-label issue applies (those speakers were treated as male). Descriptive only.
6. **SSL-SAS keeps the source F0 contour** (ρF0 0.70–0.73), and its lazy EER (5–13 %) and A3's semi-informed EER (9.77) are far below kNN-VC's (≈ 40–47 %). That is the known weakness of speaker-level pseudo-voices with the original F0 (VPC 2026 BM1; `research/05` §4.6).

### 4.5 B5 — McAdams coefficient range tuned for Khmer (dev → test)
**Idea.** A1 `a_en_mcadams` runs VPC 2024 B2 as released. Its coefficient α ~ U(0.5, 0.9) per utterance was chosen for English ([config](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/configs/anon_mcadams.yaml); paper: Patino et al., Interspeech 2021, [arXiv 2011.01130](https://arxiv.org/abs/2011.01130)). The only Khmer change in B5 is the range α is drawn from, selected on Khmer **dev** speakers. A1's code runs unchanged: `systems/b_km_mcadams_tuned/anonymize.py` loads A1's file read-only and calls its `anonymize(..., mcadams=α)`.

**Why it might help (targets P2).** McAdams maps every LPC pole angle φ to φ^α. For α < 1 every angle is pulled toward 1 rad (≈ 2.55 kHz at 16 kHz). Computed from the formula: a 500 Hz pole moves to 692 Hz at α 0.8 and to 1,128 Hz at α 0.5, so the F1–F2 vowel space shrinks. On Khmer, A1's CER depends almost entirely on the drawn α (AGENT-A, `research/05` §4.1): 61.6 / 51.0 / 23.4 / 14.2 % for α in 0.5–0.6 / 0.6–0.7 / 0.7–0.8 / 0.8–0.9 (original 6–9 %). [hypothesis] Khmer's large vowel and diphthong inventory (`research/03` P2) makes the compression costly. McAdams keeps F0, so B5 bears on RQ4 only indirectly.

**Pre-registered design** (fixed 2026-10-03, before any B5 output existed; details and commands in `systems/b_km_mcadams_tuned/README.md`):
- **Grid, 16 points.** α ~ U(c − h, c + h) per utterance, with c ∈ {0.70, 0.75, 0.80, 0.85, 0.90} and h ∈ {0, 0.05, 0.10} (h = 0 means one fixed α), plus the **A1 reference U(0.50, 0.90)**.
- **Seeding.** α is drawn with A1's per-utterance seed, so the reference point reproduces A1 exactly, and all points share one uniform variate per utterance.
- **Selection data.** eval_v1 **dev only**: 21 speakers, 2,330 same-gender trials, 210 CER utterances, harness `--splits dev --metrics asv,cer`.
- **Rule.** Privacy P = min(EER ignorant, EER lazy) on dev. A point is feasible if P ≥ P(A1 reference in the same sweep). Choose the feasible point with the **lowest dev CER**. Ties: higher P, then smaller h, then larger c. The rule always returns a point. "A1 itself" is a valid outcome, meaning no better range on this grid.
- **Test.** Only the selected point is run on test, once, as `b_km_mcadams_tuned`, with paired speaker-bootstrap CIs vs. A1 (`shared.eval.compare`).
- **Disclosure.** The grid region was chosen knowing A1's α→CER table, which was computed on the test split. Selection is dev-only, but the grid itself is not blind to test-level information. With 21 dev speakers, a winner's curse on P is expected, and the paired test CI vs. A1 is the check.
- **Deviation (2026-10-07 22:45, before any B5 output existed): selection set eval_v1 dev → eval_v2 dev.** The LEAD made eval_v2 the headline protocol (SLR42 relabelled female; 65 of the 273 dev utterances are SLR42). McAdams ignores gender, so the audio is identical under both label sets. Only which dev trials count as same-gender changes, i.e. the privacy term P of the rule. Grid, rule, ties and the single test run are unchanged. The same rule applied to the eval_v1 dev labels is reported as a sensitivity check (`sweep/selection_eval_v1.json`) and is never used for the test run. Test numbers: eval_v2 (headline) and eval_v1 (appendix, re-scored from the same audio).

**Results (lock slot ⑥, 2026-10-08 10:02–11:43; a first attempt at 05:27 was stopped by the disk-full incident and deleted).** The pre-registered rule selected **the A1 reference itself**, U(0.50, 0.90). On eval_v2 dev, no grid point reached A1's privacy P = 27.55 (the best other point reaches 18.40). The eval_v1 sensitivity selection chose the same point (A1's dev P 22.64, best other 14.10). Dev sweep, eval_v2 (21 speakers, 210 CER utterances, original dev CER 7.7; `results/b_km_mcadams_tuned/sweep/selection.json`):

| Point | α range | EER ignorant | EER lazy | P = min | CER |
|---|---|---|---|---|---|
| c070_h00 | 0.70–0.70 | 28.68 | 13.81 | 13.81 | 32.22 |
| c070_h05 | 0.65–0.75 | 28.57 | 15.71 | 15.71 | 34.15 |
| c070_h10 | 0.60–0.80 | 27.31 | 18.40 | 18.40 | 30.51 |
| **c070_h20 (A1, chosen)** | 0.50–0.90 | 29.52 | 27.55 | 27.55 | 34.54 |
| c075_h00 | 0.75–0.75 | 23.81 | 12.38 | 12.38 | 23.90 |
| c075_h05 | 0.70–0.80 | 24.29 | 14.29 | 14.29 | 23.29 |
| c075_h10 | 0.65–0.85 | 22.38 | 17.83 | 17.83 | 26.96 |
| c080_h00 | 0.80–0.80 | 17.78 | 9.72 | 9.72 | 20.48 |
| c080_h05 | 0.75–0.85 | 19.52 | 12.86 | 12.86 | 18.97 |
| c080_h10 | 0.70–0.90 | 20.48 | 15.09 | 15.09 | 18.03 |
| c085_h00 | 0.85–0.85 | 12.38 | 7.62 | 7.62 | 13.40 |
| c085_h05 | 0.80–0.90 | 12.38 | 8.10 | 8.10 | 16.42 |
| c085_h10 | 0.75–0.95 | 15.66 | 10.95 | 10.95 | 14.07 |
| c090_h00 | 0.90–0.90 | 6.19 | 5.71 | 5.71 | 10.23 |
| c090_h05 | 0.85–0.95 | 8.10 | 5.24 | 5.24 | 10.47 |
| c090_h10 | 0.80–1.00 | 11.90 | 8.96 | 8.96 | 11.62 |

The single test run is therefore A1's system: all 832 eval outputs are byte-identical to A1's, and every paired Δ vs. A1 is 0.00 (`results/b_km_mcadams_tuned/compare_vs_a1.json`). Test numbers = A1's (eval_v2: EER ignorant / lazy 29.63 / 25.27, CER 38.35; A1's semi-informed EER 14.19).

**Findings**
1. **No Khmer-tuned range on the pre-registered grid beats VPC's English-tuned range.** "A1 itself" is a valid outcome of the rule, so B5's answer is "no better range on this grid" (C5: no change).
2. **Why: both the centre and the width of the α range matter.** At a fixed width, privacy falls as the centre rises (h = 0: lazy 13.81 → 5.71 and ignorant 28.68 → 6.19 from c 0.70 to 0.90). At a fixed centre, lazy EER rises with the width (c 0.70: 13.81 → 15.71 → 18.40 for h = 0 / 0.05 / 0.10, and 27.55 for A1's h = 0.20). CER falls as the centre rises (c 0.70: 30–35 %; c 0.90: 10–12 %; original 7.7). The ranges that save CER are higher or narrower, and none reaches A1's dev privacy floor. These are dev values from 21 speakers, without CIs; differences of 1–3 points between neighbouring points are within noise.
3. **Limitation of the pre-registered grid:** half-widths ≤ 0.10 only. Wide ranges at higher centres (e.g. U(0.60, 1.00)) were not tested, so "no better range" holds for this grid, not for every range. Against the semi-informed attacker, McAdams is weak in any case (A1 14.19, far below the 30 % flagship threshold).

### 4.6 B6 — kNN-VC with a Khmer fine-tuned vocoder (RQ3c)
**Idea.** B1 rebuilds Khmer speech from Khmer target frames but still vocodes them with kNN-VC's prematched HiFi-GAN. That vocoder was trained only on English (LibriSpeech train-clean-100, 2.5 M updates; [kNN-VC README](https://github.com/bshall/knn-vc/blob/c616845c4e309e24d5927f15adbdf277a3d65358/README.md)), and B1's CER is still 24.4 % (original 7.6 %). B6 fine-tunes that vocoder on Khmer prematched features of the **same 17 DDD pool voices** it renders at inference. Everything else is B1's: pool, k = 4, targets per utterance, and output level. **Baseline = B1 `b_km_knnvc_kmpool`**, and the paired compare isolates the vocoder. [hypothesis] Part of B1's content loss comes from the English-trained vocoder (targets P2).

**Upstream check** (kNN-VC @ `c616845`, read on 2026-10-03):
- **Prematching:** `prematch_dataset.py` pads to the 320-sample hop, takes WavLM-Large layer 6, and replaces each frame with the mean of its 4 nearest (cosine) frames from the same speaker's other utterances.
- **Training:** `hifigan/train.py` runs HiFi-GAN V1 on these features: AdamW 2e-4 (0.8, 0.99), lr × 0.999 per epoch, 45 × mel-L1 + MPD/MSD.
- **What B6 imports unchanged:** the model, loss and dataset modules and the config. Thin drivers (`prematch.py`, `finetune.py`) reproduce the computation.
- **Why not the scripts themselves:** the prematch script hard-codes the LibriSpeech folder layout. The train script has no step limit, resumes only from ~1 GB `do_` files, and parses `--fp16` with `type=bool`, so the README's `--fp16 False` enables fp16.
- **Status:** the released full training checkpoint (discriminators + optimizers) is `prematch_do_02500000.pt` (981 MB; release v0.1 asset list checked via the GitHub API on 2026-10-08, which resolves the earlier [verify]). Fine-tuning starts from it, at the released optimizer's learning rate. Details in `systems/b_km_knnvc_vocft/README.md`.

**Pre-registered design** (2026-10-03, before any B6 output existed):
- **Data:** ≈ 5 h from the 17 DDD target-pool speakers (B1 pool clips + more clips of the same speakers). Never an eval or attacker speaker; `pack_bundle.py` checks `roles.csv`. 5 % of each speaker's clips are held out for validation.
- **Training:** init = released prematched generator; 20,000 updates at batch 16 on a Colab/Kaggle GPU (resumable).
- **Checkpoint choice:** the lowest validation mel-L1 (upstream's validation metric) among step 0 (the released vocoder) and every 1,000 steps. If step 0 is best, B6 is not run, and the finding is "no gain".
- **Report:** test split once with the full harness, plus the paired compare vs. B1 (primary ΔCER; also ΔEER ignorant/lazy, UTMOS, ρF0).

**Training (Colab T4, 2026-10-08; `checkpoints/b_km_knnvc_vocft/ck/finetune_report.json` on R2):** 1,792 train / 95 validation clips (4.77 h + 0.26 h) of the 17 pool voices. Stopped after **8,000 of the 20,000 planned updates** (allowed by the protocol; recorded as `steps_done`). Validation mel-L1 0.591 at step 0 (released vocoder) → **0.509 at step 5,000 (best, used)** → 0.513 at step 8,000. Step 0 is not best, so by the rule above B6 was evaluated.

**Results (eval_v2, test split, 43 speakers; run 2026-11-12 on a Kali Linux CPU, i5-13420H, `systems/b_km_knnvc_vocft/kali_b6_eval.sh`; RTF 0.58).** Outputs made on CPU like B1's; same target voice per clip as B1 (seeded by the clip id), so the paired compare isolates the vocoder.

| System | EER ignorant | EER lazy | EER semi | CER | UTMOS (orig 2.40) | ρF0 |
|---|---|---|---|---|---|---|
| B1 `b_km_knnvc_kmpool` | 43.98 [git] | 46.74 | 43.49 (Mac, 2026-10) | 24.42 | 2.39 | 0.614 |
| B6 `b_km_knnvc_vocft` | 44.65 [41.63, 48.61] | 48.05 [44.88, 50.79] | 43.67 [41.29, 46.21] | 23.51 | 2.27 | 0.569 |

**Paired compare B1 → B6 (C6, Δ = B6 − B1, 2,000 speaker resamples):** ΔCER −0.91 [−3.84, +1.85] (p = 0.54), ΔEER ignorant +0.69 [−0.84, +2.29], ΔEER lazy +1.31 [−0.65, +3.02]. **Verdict: no evidence** (`research/08` §5.2). ΔEER semi is not paired: B1's semi-informed embeddings were lost with the Mac (2026-11-05), so the two `eer_semi` values (43.49 vs 43.67) come from separate attacker runs; they differ by 0.2 points, well inside B6's CI.

**Reproducibility check.** On the same machine, B1's Mac outputs (R2 `runs/b_km_knnvc_kmpool/eval_audio`) were re-scored: EER ignorant 43.98 → 43.96, lazy, CER, ρF0 and UTMOS identical. A first Colab CPU run of Parts A–B (2026-11-11, lost before upload) gave the same B6 numbers to two decimals.

**Reading.** Fine-tuning the vocoder on 4.8 h of the pool voices lowered its own validation loss by 14 % but did not measurably change content, privacy or quality on the test speakers. Every Δ points slightly in B6's favour except pitch (ρF0 −0.05) and UTMOS (−0.12), which point the other way. The part of B1's CER loss that P2 attributed to the English-trained vocoder is therefore small or not reachable with this much data [hypothesis]. **Flagship:** by the pre-registered rule (lowest CER among systems with semi-informed EER ≥ 30 %, LEAD 2026-10-08 02:10), **B6 replaces B1** (CER 23.51 vs 24.42; both ≥ 30 % semi-informed EER). The rule has no significance clause and the LEAD applied it as written (2026-11-12). The thesis states both facts: B6 is the flagship by the rule, and its advantage over B1 is not statistically established (C6). B1 remains the simpler fallback (no trained component).

## 5. Semi-informed attacker (E1, RQ2)
**Why.** The ignorant and lazy-informed attackers use a speaker encoder that never heard anonymized speech. VPC 2024 evaluates privacy with a **semi-informed** attacker that knows the system and retrains its encoder on anonymized speech of other speakers (LibriSpeech-360, [eval plan](https://arxiv.org/pdf/2404.02677)). Systems that look private against the pretrained attacker can lose much of that against this one, and B1's same-gender finding (§B1, finding 2) can only be judged against it.

**Protocol** (`shared/eval/attacker.py`, identical for every system):
- **Training data:** `shared/sets/attacker_train_v2.csv`, LibriSpeech train-clean-100 minus the 20 speakers of SALT's target pool (231 speakers, 1,405 clips; LEAD 2026-10-07 22:30; the original design used `attacker_train_v1`, 251 speakers). Each system anonymizes it with its eval-time settings (`shared.eval.e1_anon_sets`). All `eer_semi` values in this chapter use v2.
- **Model:** the harness ECAPA (VoxCeleb), fine-tuned for 10 epochs with an AAM-softmax head. Random 3 s crops, seed 0.
- **Scoring:** the same as the lazy attacker (anonymized enrollment vs. anonymized trials, same-gender, test split).
- `original` = the attacker fine-tuned on unmodified LibriSpeech-100: a check that fine-tuning does not hurt the encoder.

**Deviations from VPC (stated in the thesis):**
1. VPC 2024 trains the semi-informed attacker from scratch on anonymized LibriSpeech-360. VPC 2026 pretrains it on large-scale voice-converted speech, fine-tunes it on anonymized LibriSpeech-360 / MLS, and scores mixed-gender trials (VPC 2026 evaluation plan v1.2, §2.2, §4; summarized in `research/05` R.2/R.7). We fine-tune a VoxCeleb ECAPA on 1,405 clips and score same-gender trials: cheaper, and probably a weaker attacker, so our semi-informed EERs are likely upper bounds on privacy.
2. **Cross-language:** the attacker learns on anonymized **English** and is tested on anonymized **Khmer**. There is no Khmer speaker-labelled set left over for this: the 64 open Khmer speakers are eval speakers, and DDD is the target pool (`research/04` §F). If eer_semi stays high, part of the reason may be this language gap and not the system's strength. Reported as a limitation, not hidden.

**Results:** moved to AGENT-E (E1) on 2026-10-07. The protocol above is AGENT-B's 2026-10-03 design. The numbers and the protocol changes since then live in `research/08` §3. In short:
- The attacker set is now `attacker_train_v2` for every system (v1 minus the 20 speakers of SALT's target pool; 231 speakers, 1,405 clips; LEAD 2026-10-07 22:30).
- The fine-tunes run on MPS.
- **B2 has no `eer_semi`.** Its English attacker clips come out as 0.3 s of silence, because MMS-TTS-khm cannot read the English transcripts (AGENT-B smoke test, TASKS §6 22:45).
§B8 cites `eer_semi` once it exists.

## 6. Conclusion for RQ3 (status 2026-10-08)

| Change | Comparison (ID) | ΔCER | ΔEER lazy | ΔEER semi | Verdict (`research/08` §5) |
|---|---|---|---|---|---|
| Khmer target pool (kNN-VC) | A2 → B1 (C1) | −3.14 [−6.25, −0.05] | +3.09 [−0.83, +6.99] | +5.53 [+1.32, +9.05] (unadjusted; English-trained attacker) | no evidence on CER after Holm (p = 0.045); privacy non-inferior |
| Khmer pool, same-gender targets† | `b_en_…sg` → B1-sg (C2) | −4.55 [−9.34, +0.96] | +0.93 [−2.34, +2.84] | +1.03 [−1.86, +3.41] | no evidence |
| Khmer phone + duration predictors† | A4 → B3 (C3) | **−64.54 [−75.11, −54.26]** | −0.08 [−2.56, +2.52] | +0.93 [−1.63, +3.26] | **better** |
| ↳ predictors only† | `_enpred` → B3 (S3) | −50.61 [−60.17, −41.05] | +1.16 [−0.73, +3.18] | +1.16 [−1.35, +3.00] | descriptive |
| ↳ targets only† | A4 → `_enpred` | −13.93 [−25.89, −3.15] | −1.24 [−3.71, +1.25] | −0.23 [−2.46, +2.42] | not registered |
| Khmer pseudo-speaker pool (SSL-SAS)† | A3 → B4 (C4) | −2.58 [−6.17, +0.78] | **−5.37 [−7.50, −3.14]** | **−3.49 [−5.76, −1.86]** | no evidence; **not privacy non-inferior** (semi-informed lower bound −5.76) |
| ↳ Khmer vs. English small pool (sizes not matched)† | `b_en_sslsas` → B4 (S4) | −1.46 [−5.11, +2.34] | **+2.71 [+0.87, +4.37]** | **+2.33 [+0.70, +3.59]** | descriptive |
| ↳ multilingual vocoder† | B4 → multilingual (S5) | +0.15 [−1.97, +2.98] | −0.23 [−1.84, +1.33] | −0.67 [−1.54, +0.41] | descriptive |
| Khmer-tuned McAdams range | A1 → B5 (C5) | 0.00 | 0.00 | – | no change: the rule selected A1's range (B5 = A1) |
| Khmer fine-tuned vocoder | B1 → B6 (C6) | −0.91 [−3.84, +1.85] | +1.31 [−0.65, +3.02] | not paired (43.49 → 43.67, separate runs) | no evidence |
| (privacy ceiling) ASR→TTS cascade | B1 → B2 (C7) | +6.83 [+0.17, +12.22] | +3.25 [−1.16, +7.24] | n/a | no evidence (privacy primary, lazy) |

**Answer to RQ3 so far.**
1. **Yes, where the change fixes a component that does not fit Khmer.** Replacing Private kNN-VC's English phone and duration predictors with Khmer ones (B3) removes most of its content loss on Khmer (CER 113.6 → 49.1) at unchanged privacy against all three attackers. That is the only pre-registered "better" verdict. The ablation puts −50.6 of the −64.5 points on the predictors and −13.9 on the Khmer targets. The English predictors also cause A4's truncated output.
2. **A Khmer target pool helps plain kNN-VC a little, and our semi-informed attacker finds it more private.** B1 keeps more content than A2 (−3.1 CER, not significant after correction) and is more private against our semi-informed attacker (+5.5 [+1.3, +9.1]; unadjusted guard-rail Δ, not a registered test; the attacker is fine-tuned on anonymized English and scored on Khmer, §5). The cause is open (§4.1). B1 was the flagship under the LEAD's rule from 2026-10-08 (semi-informed EER 43.49 ≥ 30, CER 24.4) until B6 was evaluated (point 7).
3. **No, where the Khmer resource is too small.** A Khmer pseudo-speaker pool makes SSL-SAS less private than the released system (lazy −5.4, semi-informed −3.5; B4). With 17 open Khmer voices, each pseudo-voice averages only 2–3 voices, and such distinct pseudo-voices are re-linked [hypothesis from the diagnostic]. Language cannot be separated from pool size and averaging in this design.
4. **No evidence that same-gender target selection helps privacy on this data:** three of six eval_v1 Δs point the other way with CIs excluding 0, and none points towards a gain. The clean answer awaits the `_v2` re-runs.
5. **Tuning McAdams's α range on Khmer dev speakers finds no better range on the pre-registered grid (B5):** privacy depends on both the centre and the width of the range, and the ranges that save CER (higher or narrower) fall below A1's dev privacy.
6. **The cascade (B2) is no privacy ceiling in practice on Khmer**: near chance against the pretrained attackers, like B1, but 6.8 CER points worse, and its loss comes from the Khmer TTS.
7. **Fine-tuning kNN-VC's vocoder on the Khmer pool voices (B6) changes nothing measurable** (C6: all Δs inside ±4 points with CIs over 0). Its CER is still the lowest among the private systems (23.51 vs B1 24.42), so **B6 is the flagship by the rule** (LEAD 2026-11-12), with B1 statistically tied.
8. **Open before the final version:** the `_v2` re-runs of all † systems (slot ⑪). Every Track B system that can be attacked now has its semi-informed EER (E1 complete, 2026-10-08 17:36). The experiment freeze is 2026-10-22.

## 7. Limitations
- kfa alignments are CTC-based: word-final consonants often get 1–2 frames. Durations are therefore approximate, especially for codas.
- The DDD pool and the B3 training data are read speech from 17 speakers. Eval speakers (SLR42 studio, iAny crowdsourced device recordings) differ in channel.
- UTMOSv2 is an English-trained proxy and rates even clean Khmer low (`shared/README.md`).
- `shared/eval/scoring.eer` processes exactly tied scores one trial at a time, in input order. **Resolved:** AGENT-E's audit (`research/08` §6) counted **0** tied target scores in every evaluated row (2026-10-07), so no current number depends on tie order. Re-checked by the audit after each new evaluation.
- B5's α grid was chosen with knowledge of A1's test-split α→CER table (§B5 disclosure).
- **SLR42 gender-label error (AGENT-P 2026-10-03; measured by AGENT-D, `shared/sets/SLR42_GENDER.md`; documented by the corpus paper itself: Sodimana et al., SLTU 2018, Table 1 lists Khmer as "F, 17 speakers, 2,906 files", [PDF](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf); H6 listening is now a confirmation).** The 16 SLR42 speakers labelled male (from `km_kh_male.zip`) measure as female: median F0 206–282 Hz, ECAPA classifier p(female) 0.64–0.97, all nearest known-gender neighbours female. Gender-dependent B systems (B1 `*_samegender`, B3 + `_enpred`, B4 pseudo tables) ran on the v1 labels, paired with A baselines (A4, A3) that used the same labels, so the paired Δs compare like with like; the absolute EERs of these systems are inflated on the female side (`research/08` §8). Every eval_v1 same-gender trial list, the per-gender EER/CER splits ("SLR42 male" in the eval_v1 tables) and the same-gender target selection (B1-sg, B3, B4) used the wrong label for those speakers. eval_v1 stays frozen as the appendix. **eval_v2** relabels them (frozen 2026-10-07 22:21, headline since 22:30, §3). The gender-dependent systems are re-run as `<id>_v2` in slot ⑪ (TASKS B9).

## Appendix A. eval_v1 results (reference protocol)
*Same systems, same audio, scored with the original eval_v1 labels (SLR42 = male; 9,650 same-gender test trials). All paired values use 2,000 speaker resamples and are stored: registered pairs in `shared/eval/reports/eval_v1/comparisons.json`, the others in `data/b_agent/compare/<a>__<b>.json`; per-system CIs come from `metrics_eval_v1.json`. These are the numbers reported in this file before 2026-10-07 23:00; `metrics_eval_v1.json`. eval_v1 semi-informed EER: original 2.56, A1 12.00, A2 37.21, A3 10.09, A4 47.25, B1 43.26, B1-sg 38.08, `b_en_…sg` 35.12, B3 46.28, SALT 32.33.*

### A.1 B1
**Results, eval_v1** (test split: 43 speakers, 9,650 same-gender trials. EER in % with 95% speaker-bootstrap CI. CER = Qwen3-ASR-Khmer corpus CER in %; original 7.58)

| System | Pool | Selection | EER ignorant | EER lazy | CER | UTMOS | ρF0 | RTF (CPU) |
|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.09 [1.32–3.16] | 2.09 | 7.58 | 2.40 | 1.00 | – |
| `a_en_knnvc` (A2, baseline) | EN 40 | random | 41.02 [38.1–44.8] | 43.26 [40.2–45.8] | 27.55 | 2.52 | 0.67 | 0.146 |
| `b_en_knnvc_samegender` (control) | EN 40 | same-gender | 37.56 [33.3–41.9] | 40.86 [38.8–43.7] | 29.11 | 2.57 | 0.67 | 0.140 |
| **`b_km_knnvc_kmpool`** | **KM 17** | random | **45.12 [42.1–48.8]** | **46.74 [44.2–48.9]** | **24.42** | 2.39 | 0.61 | 0.159 |
| `b_km_knnvc_kmpool_samegender` | KM 17 | same-gender | 39.93 [34.9–46.5] | 42.79 [40.0–46.2] | 24.56 | 2.34 | 0.63 | 0.159 |

**Paired effects, eval_v1** (`shared.eval.compare`, 2,000 speaker resamples, Δ = B − A, 95 % CI; identical to `shared/eval/reports/eval_v1/comparisons.json` and `data/b_agent/compare/*__eval_v1_semi.json`. Versions of this file before 2026-10-08 quoted a 1,000-resample run whose outputs were not stored):

| Effect | Comparison | ΔEER ignorant | ΔEER lazy | ΔEER semi | ΔCER |
|---|---|---|---|---|---|
| **Khmer pool** (random selection; C1) | A2 → `b_km_knnvc_kmpool` | **+4.10 [+0.33, +7.62]** | +3.49 [−0.25, +7.42] | **+6.05 [+1.77, +9.62]** | **−3.14 [−6.25, −0.05]** |
| Khmer pool (same-gender; C2) | `b_en_…samegender` → `b_km_…samegender` | +2.38 [−1.96, +7.91] | +1.93 [−1.70, +5.44] | +2.96 [−0.48, +5.84] | −4.55 [−9.34, +0.96] |
| Same-gender (EN pool; S1) | A2 → `b_en_knnvc_samegender` | **−3.46 [−6.84, −0.84]** | −2.40 [−5.58, +1.85] | −2.09 [−5.51, +1.01] | +1.56 [−1.17, +4.64] |
| Same-gender (KM pool; S2) | `b_km_knnvc_kmpool` → `…_samegender` | −5.18 [−10.27, +1.12] | **−3.95 [−6.80, −0.37]** | **−5.18 [−8.34, −1.34]** | +0.14 [−4.42, +4.92] |

### A.2 B2
**Results, eval_v1** (test split, 43 speakers, 9,650 same-gender trials, 430 CER utterances. `results/b_km_asr_tts/metrics.json`, run 2026-10-03, RTF 0.86 on CPU)

| System | EER ignorant | EER lazy | CER (circular) | cer_alt (iAny, n = 320) | UTMOS | ρF0 |
|---|---|---|---|---|---|---|
| `original` | 2.09 [1.32–3.16] | 2.09 | 7.58 | 22.25 | 2.40 | 1.00 |
| `b_km_knnvc_kmpool` (best B1) | 45.12 [42.1–48.8] | 46.74 | 24.42 | not run | 2.39 | 0.61 |
| **`b_km_asr_tts`** | **51.16 [46.5–55.8]** | **49.77 [47.2–52.4]** | **31.25** | **41.46** | 2.49 | 0.32 |

Paired vs. `b_km_knnvc_kmpool`, eval_v1 (`shared.eval.compare`, 2,000 speaker resamples; on eval_v2 the ignorant Δ is +1.34 [−2.76, +5.18], §4.2): ΔEER ignorant **+6.05 [+2.09, +10.0]**, ΔEER lazy +3.02 [−0.78, +6.8], ΔCER **+6.83 [+0.17, +12.22]**.

### A.3 B3
**Results (conversion), eval_v1** (test split, 43 speakers, 9,650 same-gender trials; run 2026-10-07 on the v1 gender labels, like A4; `results/b_km_private_knnvc/metrics.json`). Ablation `b_km_private_knnvc_enpred` = Khmer targets + the authors' English predictors (run 2026-10-07 01:49–04:14, eval finished 21:08 after the 10:52 restart interrupted it; `results/b_km_private_knnvc_enpred/metrics.json`).

| System | Predictors | Targets | EER ignorant | EER lazy | CER | UTMOS | ρF0 | RTF (CPU) | length out/in (median) |
|---|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.09 | 2.09 | 7.58 | 2.40 | 1.00 | – | 1 |
| A4 `a_en_private_knnvc` (baseline) | EN | 4 EN LibriTTS | 47.91 [42.8–52.1] | 48.37 [45.8–51.2] | 113.60 | 1.23 | 0.18 | 0.175 | 0.729 |
| `b_km_private_knnvc_enpred` (ablation) | EN | 17 KM DDD | 48.55 | 46.78 | 99.67 | 1.53 | 0.21 | 0.375 | 0.729 |
| B1 `b_km_knnvc_kmpool` (plain kNN-VC) | – | 17 KM DDD | 45.12 [42.1–48.8] | 46.74 [44.2–48.9] | 24.42 | 2.39 | 0.61 | 0.159 | 0.997 |
| **B3 `b_km_private_knnvc`** | **KM** | 17 KM DDD | **47.94 [41.8–53.5]** | **47.91 [45.1–50.5]** | **49.06** | 1.91 | 0.32 | 0.236 | 0.884 |

Paired, eval_v1 (`shared.eval.compare`, 2,000 speaker resamples, Δ = B − A, 95 % CI):

| Comparison | ΔEER ignorant | ΔEER lazy | ΔCER |
|---|---|---|---|
| A4 → B3 (predictors **and** targets change) | +0.03 [−5.35, +5.31] | −0.47 [−4.35, +2.90] | **−64.54 [−75.11, −54.26]** |
| A4 → `_enpred` (**targets only**: 4 EN LibriTTS → 17 KM DDD) | +0.64 [−3.30, +4.88] | −1.59 [−4.97, +1.71] | **−13.93 [−25.89, −3.15]** |
| `_enpred` → B3 (**predictors only**: EN → KM) | −0.61 [−3.29, +1.48] | +1.13 [−1.81, +3.77] | **−50.61 [−60.17, −41.05]** |
| B1 → `_enpred` (same Khmer pool; adds Private kNN-VC with EN predictors) | +3.43 [−1.85, +8.40] | +0.03 [−3.02, +3.12] | +75.25 [+65.39, +83.91] |
| B1 → B3 (adds Private kNN-VC's duration + phone-cluster steps, Khmer predictors) | +2.82 [−3.27, +8.18] | +1.16 [−1.82, +4.44] | **+24.64 [+19.25, +30.75]** |

### A.4 B4
**Results, eval_v1** (test split, 43 speakers, 9,650 same-gender trials; run 2026-10-07 21:08–22:12 on the Mac CPU in one lock with the B3 ablation; v1 gender labels, like A3; `results/<id>/metrics.json`)

| System | Pool (WORLD → REGION) | Vocoder | EER ignorant | EER lazy | CER | UTMOS | ρF0 | RTF (CPU) |
|---|---|---|---|---|---|---|---|---|
| `original` | – | – | 2.09 | 2.09 | 7.58 | 2.40 | 1.00 | – |
| A3 `a_en_sslsas` (baseline) | LibriTTS-500, 1,160 (200 → 100) | LibriTTS | 45.12 [39.7–49.8] | 12.95 [10.7–15.1] | 29.62 | 2.93 | 0.70 | 0.128 |
| `b_en_sslsas` (control) | 40 EN (10 → 5 per gender) | LibriTTS | 41.86 [36.3–47.7] | 4.88 [3.7–6.3] | 28.50 | 2.73 | 0.71 | 0.116 |
| **`b_km_sslsas_kmpool`** | **17 KM (F 4 → 2, M 5 → 3)** | LibriTTS | **38.84 [33.4–43.2]** | **7.44 [5.6–9.6]** | **27.04** | 2.49 | 0.73 | 0.119 |
| `b_km_sslsas_multilan_kmpool` | 17 KM (F 4 → 2, M 5 → 3) | multilingual | 36.98 [32.8–41.2] | 7.44 [5.6–9.1] | 27.19 | 2.23 | 0.73 | 0.123 |

Paired, eval_v1 (`shared.eval.compare`, 2,000 speaker resamples, Δ = B − A, 95 % CI; files in `data/b_agent/compare/`):

| Comparison | Isolates | ΔEER ignorant | ΔEER lazy | ΔCER |
|---|---|---|---|---|
| A3 → `b_km_sslsas_kmpool` (C4) | released system vs. Khmer-pool system (language **and** size change) | **−6.28 [−11.55, −1.87]** | **−5.51 [−7.40, −3.13]** | −2.58 [−6.17, +0.78] |
| A3 → `b_en_sslsas` | smaller English pool (size, corpus and averaging change) | −3.26 [−7.40, +1.43] | **−8.07 [−9.77, −6.19]** | −1.12 [−4.84, +2.89] |
| `b_en_sslsas` → `b_km_sslsas_kmpool` (S4) | Khmer vs. English small pool (sizes not matched) | −3.02 [−9.64, +2.19] | **+2.56 [+0.90, +4.51]** | −1.46 [−5.11, +2.34] |
| `b_km_sslsas_kmpool` → `…_multilan_kmpool` (S5) | vocoder (LibriTTS → multilingual) | −1.86 [−5.15, +1.76] | +0.00 [−1.86, +1.40] | +0.15 [−1.97, +2.98] |

## Appendix B. Reproducibility
- Headline tables (§3): `python3 systems/b_common/r11_tables.py systems` and `… pairs [--refresh]` (`--eval-set eval_v1` for Appendix A). Read-only, plain python3; `--refresh` re-runs `shared.eval.compare` for the non-registered pairs.
- CER by group: `.venvs/eval/bin/python systems/b_common/group_cer.py <ids> [--eval-set eval_v1]`.
- Paired comparisons: `.venvs/eval/bin/python -m shared.eval.compare A B --n-boot 2000 --eval-set eval_v2|eval_v1`. AGENT-B's outputs are in `data/b_agent/compare/` (`<a>__<b>.json` = eval_v1, `__eval_v2.json`, `__eval_v2_semi.json` / `__eval_v1_semi.json` after E1). Registered pairs: `shared/eval/reports/comparisons.json` (AGENT-E).
- Systems, venvs, run commands: `systems/<id>/README.md`; the harness and the frozen sets: `shared/README.md`, `shared/sets/README.md`.
