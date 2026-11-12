# 08 — Evaluation (RQ2 + the shared results table)

*Owner: AGENT-E. Started 2026-10-07. Every number in this file comes from `results/*/metrics.json` or from a report that one command regenerates (`shared/eval/reports/`). Nothing is typed in by hand without its source. Items tagged **[verify]** are unconfirmed.*

**Protocol (since 2026-10-07 22:30, LEAD decision): harness 1.1, headline set `khm_eval_v2`** (eval_v1 with the 16 SLR42 speakers labelled female, §8), written to `results/<id>/metrics.json`. The original labels (`khm_eval_v1`) stay as a reference appendix in `results/<id>/metrics_eval_v1.json`, byte-identical to the harness-1.0 files. Both sets have the same utterances and pairs; only the same-gender flags differ, so every number moves between them by re-scoring, not re-running (`shared/eval/evalsets.py`).

**Regenerate everything** (no model runs; a few minutes of CPU, no lock needed):
```bash
.venvs/eval/bin/python -m shared.eval.audit               # §6  harness audit        → reports/audit.md        (+ --eval-set eval_v1 → reports/eval_v1/)
.venvs/eval/bin/python -m shared.eval.leaderboard         # §7  table + comparisons  → reports/leaderboard.md, comparisons.md (+ --eval-set eval_v1)
.venvs/eval/bin/python -m shared.eval.sensitivity_gender  # §8  v1 vs v2 labels     → reports/gender_sensitivity.md
```

*Process notes (agent names, lock slots, TASKS §6 dates) are provenance for the team; the thesis chapter keeps the methods, numbers and caveats and drops them.*

---

## 0. Answer to RQ2 (summary, 2026-10-08)

**RQ2: does a system's privacy hold up against a stronger, informed attacker?** (`research/01` §RQ2 asked for an ASV fine-tuned on anonymized *Khmer* speech; no spare Khmer speakers exist, so our semi-informed attacker is fine-tuned on anonymized *English* speech and tested on Khmer, §3.3, a deviation that bounds every conclusion below.)
1. **Mostly no for signal processing and for speaker-level pseudo-voices; mostly yes for per-utterance voice conversion.** Against the semi-informed attacker (eval_v2, §7.1), McAdams (A1) falls from 29.63 % EER (ignorant) to **14.19 %**, the released SSL-SAS (A3) to **9.77 %**, its Khmer-pool version (B4) to **6.28 %** and the English-pool control to 3.95 %, while the kNN-VC family keeps most of its privacy: B1 (Khmer pool) **43.49 %**, A2 (English pool) 37.96 %.
2. **The ignorant attacker alone is misleading.** Speaker-level pseudo-voice systems look private to it (A3 50.70 %, B4 43.49 %) and are re-linked by any informed attacker (lazy 12.82 % / 7.44 %; semi 9.77 % / 6.28 %). Reporting only the ignorant EER would have ranked them first.
3. **The flagship is B6** `b_km_knnvc_vocft` since 2026-11-12 (EER-semi 43.67 % [41.29, 46.21], CER 23.51 %; LEAD, by the rule in item 3 of the flagship list below): B1 with a Khmer fine-tuned vocoder, not significantly different from B1 (C6). **B1** (flagship 2026-10-08 → 2026-11-12; 43.49 % [40.00, 46.31], CER 24.42 %) is more private than its English-pool baseline A2 by +5.53 [+1.32, +9.05] EER points (C1, descriptive; reason open).
4. **The order changes little from lazy to semi**: every system loses 0.3–11 points except B3 and its ablation `_enpred` (+0.70 each, inside their CIs); the largest drops are McAdams −11.1 and SALT −7.8, and only the middle of the table reorders (SALT falls behind B3 and A4).
5. **Caveat that limits all of this:** the English-trained attacker probably understates what a Khmer-trained semi-informed attacker could do (§7.1, "cross-language caveat"; untested, E2 blocked). The numbers rank systems under one fixed attacker; they are not absolute guarantees.

---

## 1. What we measure, in plain words

An anonymization system should make a recording **sound like someone else** (privacy) while keeping **what was said** (content) and still sounding **like speech** (naturalness). One number for each:

| Question | Metric | Better | Tool |
|---|---|---|---|
| Can an attacker still tell who is speaking? | **EER** (equal error rate) of a speaker-verification attacker, in % | **higher** (50 % = coin toss) | ECAPA-TDNN, [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), cosine scoring |
| Are the words still there? | **CER** (character error rate) of a Khmer ASR, in % | **lower** | [seanghay/Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) |
| Does it sound natural? | **UTMOS** (predicted 1–5 opinion score) + human listening test (§9) | higher | [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) |
| Is the intonation kept? | **ρF0** (correlation of the pitch contours, original vs. anonymized) | higher | pyworld DIO + StoneMask |

**Why CER and not WER.** Khmer is written without spaces between words, so a word error rate first needs a word segmenter, which adds its own errors. CER is computed without spaces and punctuation (`shared/eval/scoring.py:normalize_khmer`), as on the ASR's model card. **Why always next to `cer_original`.** The ASR is not perfect even on clean audio: 7.58 % on the test utterances. A system's CER only means something relative to that floor.

**EER in one sentence.** The attacker compares two recordings and answers "same person?" with a score. The EER is the error rate at the threshold where it wrongly accepts strangers exactly as often as it wrongly rejects the true speaker. On unmodified Khmer speech our attacker has an EER of **2.40 %** on eval_v2 (2.09 % with the v1 labels; `results/original`), so it almost never confuses people. An anonymization system that pushes it to ~50 % leaves the attacker guessing.

## 2. Data and splits (frozen: `khm_eval_v2` headline, `khm_eval_v1` reference)

Built by AGENT-B (B0b, 2026-10-02), owned by AGENT-D since 2026-10-07; eval_v2 frozen by AGENT-D on 2026-10-07 22:21 (LEAD go). Details: `shared/sets/README.md`, `shared/sets/eval_v2/MANIFEST.json`.

| | dev | **test** (headline) |
|---|---|---|
| Speakers | 21 | **43**: eval_v2 15 M / 28 F (eval_v1 labels: 26 M / 17 F, §8) |
| Enrollment utts (3 per speaker) | 63 | 129 |
| Trial utts (10 per speaker) | 210 | 430 |
| Trials, all pairs | | 18,490 |
| **Trials, same-gender** (headline) | eval_v2 2,330 | **eval_v2 10,090** (430 target / 9,660 non-target); eval_v1 9,650 |
| CER utterances (= trial utts) | 210 | 430 |

Sources: SLR42 (16 speakers, studio TTS recordings; all female, §8) and 48 adult iAny speakers (crowdsourced device recordings: contributors used the web page on their own devices, device type not recorded, `research/07` §12.2). The 17 DDD speakers are only the Khmer target pool, never evaluated. Speaker roles are disjoint (`shared/sets/roles.csv`). Dev is for tuning (B5), test for reporting, once per system.

**Attacker training set** (`attacker_train_v2`, for E1; LEAD 2026-10-07 22:30): LibriSpeech train-clean-100 minus the 20 speakers that SALT (A13) uses as its target pool (AGENT-D's D2 audit), so that no system's target voices are in the attacker's training data: 231 speakers (118 M / 113 F), 1,405 clips, 2.33 h. `attacker_train_v1` (all 251 speakers, 1,530 clips, 2.53 h) was used only for the first `original` run (slot ③). It is English, because no Khmer speaker-labelled audio is left over (§3.3).

## 3. Attackers (RQ2)

Following the VoicePrivacy Challenge 2024 evaluation plan ([arXiv 2404.02677](https://arxiv.org/abs/2404.02677)) and its predecessors ([VPC 2022, arXiv 2203.12468](https://arxiv.org/abs/2203.12468)):

| Attacker | Knows | Enrollment audio | Trial audio | Speaker encoder | Key |
|---|---|---|---|---|---|
| **Ignorant** | nothing | original | anonymized | pretrained ECAPA | `eer_ignorant` |
| **Lazy-informed** | which system was used | anonymized by the same system | anonymized | pretrained ECAPA | `eer_lazy` |
| **Semi-informed** | the system + has anonymized speech of *other* labelled speakers | anonymized | anonymized | ECAPA **fine-tuned** on that speech | `eer_semi` |

The semi-informed attacker is the VPC 2024 standard and the strongest of the three. Systems that look private to the first two can lose much of that against it, because it learns what the anonymized voices still have in common.

### 3.1 Semi-informed attacker protocol (`shared/eval/attacker.py`, E1)
- **Training data:** `attacker_train_v2` anonymized by the system in its own venv, with the entrypoint and `run_params` of its eval run (`python -m shared.eval.e1_anon_sets` → `shared.batch --sets attacker_train_v2` → `data/attacker/anon/<id>/`; owners confirmed the parameters, TASKS §6 2026-10-07 22:40 / 22:45). A3 gets its attacker-speaker pseudo-voice table as an extra parameter; any utterance that would get a pseudo-voice computed on the fly fails the system. For `original` the attacker is fine-tuned on unmodified LibriSpeech. That run checks that fine-tuning does not damage the encoder.
- **Model:** the harness ECAPA (VoxCeleb), every encoder parameter trainable (`freeze_params=False`; 20,767,552 parameters), plus a new AAM-softmax head (margin 0.2, scale 30) over the 231 training speakers of `attacker_train_v2`.
- **Training:** 10 epochs, random 3 s crops, batch 32, Adam (encoder 1e-4, head 1e-3), seed 0.
- **Scoring:** as the lazy attacker, with the fine-tuned encoder: enrollment model = mean of the 3 anonymized enrollment utterances, cosine, same-gender test trials.
- **Paired statistics:** the per-utterance embeddings are cached (`eval_cache/semi_emb_test.json`, tied to the checkpoint), so ΔEER-semi gets the same paired bootstrap as the other EERs (`shared.eval.compare`).
- **Smoke check:** `--smoke` = 20 training speakers, 1 epoch, dev split, writes nothing to `metrics.json`.

### 3.2 Deviations from VPC 2024 (stated in the thesis)
1. VPC trains its semi-informed ASV **from scratch on LibriSpeech-360**. We **fine-tune** the pretrained ECAPA on **2.33 h**. That is cheaper and probably weaker [hypothesis], so `eer_semi` is **likely** an upper bound on the privacy a stronger attacker would see [hypothesis, untested].
2. **Cross-language gap.** The attacker learns on anonymized **English** and is tested on anonymized **Khmer** (§3.3). A high `eer_semi` may partly reflect the language gap rather than the system (full caveat under §7.1). The Khmer-informed attacker E2 would check it and is blocked.
3. Same-gender trials, pooled over genders, as in VPC. Per-gender values are in `details.test.asv.*`.

### 3.3 Why the attacker trains on English
All 64 open Khmer speakers with speaker labels are eval speakers, and the 17 DDD speakers are the Khmer target pool (`research/04` §F). Training the attacker on either would leak: eval speakers would be known to the attacker, and target-pool voices are exactly what VC systems output. E2 uses a separate Khmer set (D5) for this.

### 3.4 How the attacker was run (2026-10-07/08)

**Reference run (`original`).** Fine-tuning on the M3 Pro's MPS takes ≈ 5–6 min per system (loss 12.0 → 0.1 on clean speech over the 10 epochs) plus ≈ 1 min to embed the 559 test utterances. A smoke check (20 speakers, 1 epoch) passed first. Retrained on `attacker_train_v2`:

| `original`, semi-informed | eval_v1 labels | eval_v2 labels (headline) |
|---|---|---|
| EER semi [95 % CI] | 2.56 [1.52, 3.49] | 3.02 [1.73, 3.77] |
| EER ignorant = lazy (pretrained ECAPA) | 2.09 [1.32, 3.16] | 2.40 [1.40, 3.49] |

Reading: on clean speech, fine-tuning the encoder on 2.33 h of English hardly changes how well it separates Khmer speakers (+0.5–0.6 EER points, overlapping CIs). That is the intended check: fine-tuning does not break the encoder, so an `eer_semi` drop on a system is the attacker learning that system, not damage from training.

**Per-system runs.** For each system: anonymize `attacker_train_v2` with the system (≈ 2.33 h × RTF; 2–45 min), fine-tune, score both eval sets from one set of embeddings. All fine-tunes ran on MPS; the prepared Colab path (`shared/eval/e1_bundle.py`, `colab_e1_attacker.ipynb`, `attacker.py --train-only`) was not needed and is untested on a GPU. Scope: every evaluated system except B2 (n/a, below), Seed-VC v2anon (not run, §10) and B5, whose outputs are byte-identical to A1's (§7.2, C5), so its attacker would be A1's.

**Attacker-set storage (LEAD 2026-10-08 06:50).** Each anonymized attacker set is ≈ 257 MB in `data/attacker/anon/<id>/` (gitignored). They are kept until the experiment freeze (2026-10-22) for the v2 re-runs and re-checks; a guard (`shared/eval/e1_disk_guard.py`) deletes already-scored sets in the LEAD's order (SALT, `b_en_…sg`, A1, then the rest; never B1 or `original`) if free space drops below 5 GB, posting each deletion. After the freeze all except B1 and `original` are deleted. **Regenerate any set** (deterministic: every choice is seeded by `utt_id`): `.venvs/eval/bin/python -m shared.eval.e1_anon_sets --systems <id>`, then `python -m shared.eval.attacker --system <id> --train-set attacker_train_v2 --retrain` to re-train.

**B2 `b_km_asr_tts`: `eer_semi` = not applicable.** Its TTS (MMS-TTS-khm) maps English text to zero token ids, so every anonymized attacker-training clip is 0.3 s of silence (AGENT-B, TASKS §6 2026-10-07 22:45, 6/6 smoke clips). A semi-informed attacker cannot be trained on that. B2 also gives every input the same single TTS voice, so a semi-informed attacker could learn nothing speaker-specific from it in any language [hypothesis]. Consequence for the decision rule (§5.2, unchanged): C7 (B1 → B2) uses the lazy attacker. Logged in §5.4.

## 4. Statistics

- **Unit of resampling = the speaker.** All trials of one speaker are correlated, so CIs come from resampling the 43 test speakers with replacement: 1,000× for the CIs in `metrics.json`, 2,000× for paired comparisons. Trial-level resampling would give CIs that are far too narrow.
- **Paired comparisons** (`shared.eval.compare A B`): each resample draws the same speakers for both systems, then records Δ = B − A for EER (ignorant, lazy, semi when both have it) and corpus CER. Output: the observed Δ, the 95 % percentile CI and the share of resamples with Δ ≤ 0.
- **Two-sided p** = 2 · min(P(Δ ≤ 0), P(Δ ≥ 0)) over the resamples.
- **Multiple comparisons:** Holm–Bonferroni over the registered primary family (§5). Reference: S. Holm, "A simple sequentially rejective multiple test procedure", *Scand. J. Statist.* 6(2), 1979, pp. 65–70 ([JSTOR 4615733](https://www.jstor.org/stable/4615733)) [verify link].
- **Two-sided p with exact zeros (fixed 2026-10-08):** resamples with Δ exactly 0 are split half/half between the two tails (mid-p). Before the fix, two identical systems (C5, Δ ≡ 0) got p = 0. The fix changed two other p-values in the 4th digit (C4 0.1380 → 0.1385, C7 0.1310 → 0.1290); no verdict changed. The smallest resolvable non-zero p is 2 / 2,000 = 0.001, reported as "p < 0.001".
- **Ties:** `scoring.eer` depends on the order of exactly tied scores. The audit (§6) counts ties in every system's trial scores: **0** for all 17 evaluated rows, so this cannot affect any current number.

## 5. Pre-registration of the comparisons (E3)

**Registered 2026-10-07, before any test number of B3, B4, B5 or B6 and before any `eer_semi` existed.** The list is code: `shared/eval/leaderboard.py` (`PRIMARY`, `SECONDARY`, `NI_MARGIN`). Any later change goes to §5.4 with a date and a reason.

### 5.1 Primary family (7 comparisons, Δ = B − A)
| ID | A (baseline) | B (Khmer change) | Question | Primary test |
|---|---|---|---|---|
| C1 | A2 `a_en_knnvc` | B1 `b_km_knnvc_kmpool` | Khmer vs. English target pool (random targets) | ΔCER |
| C2 | `b_en_knnvc_samegender` | `b_km_knnvc_kmpool_samegender` | the same with same-gender targets | ΔCER |
| C3 | A4 `a_en_private_knnvc` | B3 `b_km_private_knnvc` | Khmer phone + duration predictors | ΔCER |
| C4 | A3 `a_en_sslsas` | B4 `b_km_sslsas_kmpool` | Khmer pseudo-speaker pool (released system vs. Khmer-pool system) | ΔCER |
| C5 | A1 `a_en_mcadams` | B5 `b_km_mcadams_tuned` | McAdams α range tuned on Khmer dev | ΔCER |
| C6 | B1 `b_km_knnvc_kmpool` | B6 `b_km_knnvc_vocft` | Khmer fine-tuned vocoder | ΔCER |
| C7 | B1 `b_km_knnvc_kmpool` | B2 `b_km_asr_tts` | max-privacy cascade vs. best B1 | **Δprivacy** |

Why ΔCER is primary for C1–C6: each Track B change targets a Khmer **content** problem (`research/03` §3: English pools, predictors and vocoders that do not fit Khmer phonetics), so the claim to test is "the Khmer change keeps more of the words". Privacy is the guard-rail (§5.2). C7 asks the opposite question (does the cascade buy privacy, and at what CER cost), so its primary test is privacy.

**Secondary controls** (descriptive CIs, no correction, no verdict): S1 A2 → `b_en_knnvc_samegender`, S2 `b_km_knnvc_kmpool` → `…_samegender` (same-gender targets), S3 `b_km_private_knnvc_enpred` → `b_km_private_knnvc` (predictors only), S4 `b_en_sslsas` → `b_km_sslsas_kmpool` (pool language at similar size), S5 `b_km_sslsas_kmpool` → `…_multilan_kmpool` (vocoder), S6 A2 → B3.

### 5.2 Decision rule
- **Privacy metric** = the strongest attacker both systems have: semi-informed if both have `eer_semi`, otherwise lazy.
- **Holm** at α = 0.05 over the 7 primary tests. A comparison without a result yet enters with p = 1. This keeps the correction valid while systems are missing and is conservative.
- **Non-inferiority margin** for privacy: **5 EER points**. B is "privacy non-inferior" when the lower 95 % CI bound of Δprivacy > −5. The margin is a judgment call: about the half-width of the paired CIs seen so far (§7.2), and small next to the 2 → 40+ point EER range between `original` and the VC systems. It was fixed before the B3–B6 results.
- **Verdicts (C1–C6):**
  - **better** = ΔCER < 0, significant after Holm, and privacy non-inferior;
  - **trade-off** = ΔCER < 0 significant, but not non-inferior;
  - **worse** = ΔCER > 0 significant, or (ΔCER not significantly < 0 and the whole Δprivacy CI < −5);
  - **no evidence** = otherwise.
- **C7:** "more private" or "less private" when Δprivacy is significant after Holm, with the ΔCER cost reported next to it.

### 5.3 Disclosure: what was seen before registration
C1, C2 and C7 were computed and reported in `research/06` (§B1, §B2) on 2026-10-02/03, so they are **not blind**. Their primary metric was chosen by the same rule as the blind ones (content for a Khmer content fix, privacy for the cascade). Note that the rule makes C1 *harder* to pass than the unadjusted CI in research/06 did (§7.2). S1 and S2 were also seen. C3–C6 and every `eer_semi` were not.

### 5.4 Deviations log
1. **2026-10-07 22:30, headline eval set eval_v1 → eval_v2** (LEAD decision after AGENT-D's D1 evidence and the corpus paper, §8). The comparison list, metrics, decision rule and margin are unchanged; only the same-gender flag of the trials changes. Disclosure: C3 had been computed on eval_v1 (21:00, verdict "better") and C4 by AGENT-B on eval_v1 (22:15) before the switch, so both were seen before the protocol change. The switch was decided on label evidence, not on these numbers. eval_v1 results stay reported (`reports/eval_v1/`), and §7 gives both.
2. **2026-10-07 22:50, re-runs of gender-dependent systems under new ids.** Systems that chose targets by gender (C2, C3, C4 and S1–S6 involve them) were run with the v1 labels. On eval_v2 they are marked `provisional` until the owner re-runs them with the v2 labels (LEAD slot ⑪) under the id `<id>_v2` (AGENT-D's rule: never overwrite the v1 system). `leaderboard.py` then uses `<id>_v2` in place of `<id>` for eval_v2 comparisons; eval_v1 comparisons keep the original ids. Only the 16 relabelled speakers' utterances change (208 eval + 6 demo files); the others are copied with `shared/eval/fork_v2.py` because every system seeds its choices from utt_id + gender. The semi-informed attacker is reused, not retrained: its training set (LibriSpeech anonymized with LibriSpeech's own gender labels) does not depend on the eval labels, so `<id>_v2` is scored with `<id>`'s checkpoint on its new outputs.
3. **2026-10-07 22:30, attacker_train_v1 → v2** for every system (SALT's 20 target-pool speakers removed, D2). No system had an `eer_semi` yet except `original` (slot ③, v1), which is retrained on v2 in slot ⑤.
4. **2026-10-07 22:50, B2 `eer_semi` = n/a** (§3.4): the semi-informed attacker cannot be trained on B2's silent English output, so C7's privacy test stays on the lazy attacker, as the rule in §5.2 already prescribes when one system lacks `eer_semi`.
5. **2026-10-07 22:45, B5 (C5) selects its McAdams α range on eval_v2 dev** (AGENT-B, `research/06` §B5; decided before any B5 output; McAdams audio does not depend on gender labels; the eval_v1 selection is reported as a sensitivity check).
6. **2026-10-08 10:30, E5 listening-test conditions** reduced to `original` + B1, A2, B2, B3, A1 (LEAD), from "original + every C1–C7 system"; k/m raised to 6/4 to keep ≈ 20 minutes with 3 Latin-square groups (§9). No rating existed. The registered analysis is unchanged except that the C3 pair (A4 is not in the test) and C2/C4–C6 cannot be compared by listeners.
7. **2026-10-08 13:00, two-sided bootstrap p with exact zeros** (bug fix, §4): resamples with Δ = 0 are split between the tails. It turned C5 (two identical systems) from p = 0 into p = 1 and moved C4/C7 in the 4th digit; Holm decisions and verdicts are unchanged. The display floor is now 2 / n_boot ("< 0.001"), as AGENT-D pointed out.
8. **2026-10-08, B5 has no separate semi-informed attacker:** its outputs are byte-identical to A1's (832/832 files), so its attacker set and attacker would be A1's.

## 6. Harness audit (E4; harness 1.1, last re-run 2026-10-08 13:00)

`shared/eval/audit.py` checks every `results/*/` row against the frozen sets and the reference row: harness version, eval set, headline split, coverage, trial count, package versions, **freshness** (each scored output still matches the size + mtime signature it was scored with; for `eer_semi`, the checkpoint and eval outputs the semi embeddings were computed from), and tied scores. One report per eval set: `reports/audit.md` (eval_v2) and `reports/eval_v1/audit.md`.

| Result (eval_v2, re-run 2026-10-08 13:00) | Rows |
|---|---|
| **OK**: harness 1.1, `khm_eval_v2`, test split, 559/559 utts, 43 speakers, 10,090 same-gender trials, identical package versions (torch 2.8.0, speechbrain 1.1.1, qwen-asr 0.0.6, transformers 4.57.6, utmosv2 1.3.1.dev0, pyworld 0.3.5), no output changed after scoring, 0 tied target scores; every `eer_semi` from `attacker_train_v2` and fresh (checkpoint + eval-audio fingerprint) | `original`, `a_en_mcadams`, `a_en_knnvc`, `a_zh_salt`, `a_zh_seedvc_v2anon`, `b_km_knnvc_kmpool`, `b_km_asr_tts`, `b_km_mcadams_tuned` (8) |
| **PROVISIONAL**: as OK, but gender-dependent and its 143 test outputs of the 11 relabelled SLR42 speakers were made with the v1 labels (re-run = LEAD slot ⑪, §5.4 item 2) | `a_en_private_knnvc`, `a_en_sslsas`, `b_en_knnvc_samegender`, `b_km_knnvc_kmpool_samegender`, `b_km_private_knnvc`, `b_km_private_knnvc_enpred`, `b_km_sslsas_kmpool`, `b_km_sslsas_multilan_kmpool`, `b_en_sslsas` (9) |

**Harness 1.0 → 1.1 (2026-10-07 22:30–22:55).** (1) `--eval-set` (`shared/eval/evalsets.py`) in `run.py`, `attacker.py`, `compare.py`, `leaderboard.py`, `audit.py`; (2) one-time move of every 1.0 `metrics.json` (eval_v1) to `metrics_eval_v1.json`, checked **byte-identical** to a backup for all 15 systems, then eval_v2 re-scored from the caches with every model call disabled (`shared/eval/migrate_v2.py`), so no audio was re-processed; (3) cross-check: all 15 eval_v2 headline EERs and CIs equal the independent re-derivation in `sensitivity_gender.py` and AGENT-D's `CORPUS_CONFOUND.md`; all set-independent headlines (CER, UTMOS, ρF0, cer_alt) are identical between the two files of each system; (4) the semi-informed embeddings are cached per utterance, so one fine-tune scores both sets (`attacker.py --rescore` reproduced `original`'s v1 2.56 exactly); (5) **bug fixed:** a partial rerun (`--metrics asv`) re-rounded 4-digit details into the 3-digit headline (ρF0 0.6275 → 0.627 instead of 0.628). It affected only files I re-ran that way during the migration, and they were re-scored in full; the 1.0 files are unaffected (point 3). Tests: 83 in `shared/tests/` (5 new in `test_evalsets.py`); full-suite result in PROGRESS.

## 7. Results (test split, headline `khm_eval_v2`, as of 2026-10-08 13:00)

### 7.1 Leaderboard
From `reports/leaderboard.md`. EER on same-gender trials [95 % speaker-bootstrap CI]. Original: CER 7.58, UTMOS 2.40. **P** = provisional (gender-dependent system run with the v1 labels; §5.4 item 2). The eval_v1 version of this table is `reports/eval_v1/leaderboard.md`; CER, UTMOS and ρF0 are the same in both.

| System | Track | EER ignorant | EER lazy | EER semi | CER | UTMOS | ρF0 |
|---|---|---|---|---|---|---|---|
| `original` (no anonymization) | ref | 2.40 [1.40, 3.49] | 2.40 [1.40, 3.49] | 3.02 [1.73, 3.77] ¹ | 7.58 | 2.40 | 1.000 |
| `a_en_mcadams` (A1) | A | 29.63 [26.51, 32.99] | 25.27 [21.63, 28.06] | **14.19 [10.23, 16.62]** | 38.35 | 1.64 | 0.732 |
| `a_en_knnvc` (A2) | A | 40.62 [37.91, 44.04] | 43.65 [41.00, 46.51] | 37.96 [35.73, 40.79] | 27.55 | 2.52 | 0.673 |
| `a_en_sslsas` (A3) P | A | 50.70 [44.96, 55.35] | 12.82 [11.05, 14.87] | **9.77 [7.80, 12.04]** | 29.62 | 2.93 | 0.699 |
| `a_en_private_knnvc` (A4) P | A | 48.13 [44.19, 51.63] | 36.82 [33.91, 39.77] | 36.51 [33.72, 39.53] | 113.60 | 1.23 | 0.180 |
| `a_zh_salt` (A13) | A | 36.37 [33.02, 40.47] | 40.14 [37.67, 43.26] | 32.32 [29.91, 34.88] | 30.79 | 2.64 | 0.700 |
| `a_zh_seedvc_v2anon` (A6) | A | 45.81 [42.56, 49.83] | 45.35 [43.06, 47.44] | not run ³ | 69.43 | 2.61 | 0.135 |
| `b_km_knnvc_kmpool` (B1) | B | 43.98 [40.70, 47.67] | 46.74 [44.14, 49.35] | **43.49 [40.00, 46.31]** | 24.42 | 2.39 | 0.614 |
| `b_km_knnvc_kmpool_samegender` (B1) P | B | 40.70 [37.67, 44.88] | 33.95 [31.06, 36.74] | 31.40 [28.54, 33.99] | 24.56 | 2.34 | 0.628 |
| `b_en_knnvc_samegender` (B1 control) P | B | 37.06 [33.95, 40.70] | 33.02 [30.85, 36.28] | 30.36 [27.91, 32.79] | 29.11 | 2.57 | 0.671 |
| `b_km_asr_tts` (B2) | B | 45.31 [41.14, 49.72] | 49.99 [47.36, 52.35] | n/a ² | 31.25 | 2.49 | 0.317 |
| `b_km_private_knnvc` (B3) P | B | 48.14 [44.09, 52.10] | 36.74 [33.95, 39.48] | 37.44 [35.10, 39.77] | 49.06 | 1.91 | 0.320 |
| `b_km_private_knnvc_enpred` (B3 ablation) P | B | 46.85 [43.04, 50.70] | 35.58 [33.02, 38.52] | 36.28 [34.06, 39.20] | 99.67 | 1.53 | 0.206 |
| `b_km_sslsas_kmpool` (B4) P | B | 43.49 [38.55, 48.88] | 7.44 [5.74, 9.07] | **6.28 [4.82, 7.21]** | 27.04 | 2.49 | 0.734 |
| `b_km_sslsas_multilan_kmpool` (B4) P | B | 42.62 [38.60, 46.28] | 7.22 [5.69, 8.37] | 5.61 [4.42, 6.60] | 27.19 | 2.23 | 0.734 |
| `b_km_mcadams_tuned` (B5) | B | 29.63 [26.51, 32.99] | 25.27 [21.63, 28.06] | = A1 ⁴ | 38.35 | 1.64 | 0.732 |
| `b_en_sslsas` (B4 control) P | B | 45.28 [38.84, 50.23] | 4.73 [3.66, 6.05] | **3.95 [2.85, 5.07]** | 28.50 | 2.73 | 0.713 |

¹ retrained on `attacker_train_v2` in slot ⑤ (03:01–03:08); the slot-③ attacker (v1 set) gave the same point estimate with CI [1.63, 4.19]. ² §3.4. ⁴ B5's tuning rule selected A1's own α range; its outputs are byte-identical to A1's (§7.2, C5). ³ Seed-VC v2anon (AGENT-A, slot ④, harness 1.1, 559/559) is not in the slot-⑤ list: at RTF 10.3, anonymizing the 2.33 h attacker set would take ≈ 24 h of lock [estimate]; its CER (69.43) already rules it out as a flagship. EER semi = ECAPA fine-tuned on `attacker_train_v2` (231 English speakers) anonymized by the same system, **tested on Khmer: see the cross-language caveat below the table**. eval_v1 values: `reports/eval_v1/leaderboard.md`. E1 complete 2026-10-08 17:40 (14 attacker runs). Pending systems: B6, A7, A8, A10, A12. B1-sg's value comes from the redo on its complete attacker set (§10).

**Cross-language caveat for every EER-semi number (read before citing them).** The semi-informed attacker learns each system from **English** speech (LibriSpeech) that the system anonymized, and is then tested on **Khmer** speech anonymized by the same system. The VoicePrivacy protocol trains and tests in one language. Two things follow. (1) What the attacker learns about a system's leftovers (for example, McAdams keeping the formant structure, or kNN-VC keeping the speaking rhythm) may transfer imperfectly across languages, so our EER-semi is probably an **upper bound** on the privacy a same-language semi-informed attacker would find [hypothesis, untested]. (2) The check exists in our own data only for clean speech: fine-tuning on English moved `original` from 2.40 to 3.02 (CIs overlap), so English fine-tuning does not destroy Khmer speaker discrimination, but that does not show how much of a *system-specific* attack transfers. The Khmer-informed attacker E2 would measure it and is blocked (D5: ≈ 15 spare Khmer speakers). Also: ours is fine-tuned on 2.33 h, VPC's is trained from scratch on LibriSpeech-360 (§3.2), which points the same way. So EER-semi ranks systems under one fixed attacker; it is not an absolute privacy guarantee for Khmer speakers.

Readings (14 systems with an EER-semi + `original`, final for E1, 2026-10-08 17:40):
1. **The semi-informed attacker lowers almost every system's EER, but reorders only the middle of the table.** From lazy to semi, every system loses 0.3–11 points except B3 and `_enpred` (+0.70 each, within their CIs). The largest drops are McAdams (A1) −11.1 (25.27 → **14.19**) and SALT −7.8 (40.14 → 32.32). SALT is the one rank change: 3rd → 5th, behind B3 (37.44) and A4 (36.51). McAdams keeps its rank, but at 14 % EER an informed attacker re-identifies most of its speakers, in line with the VPC finding that signal-processing anonymization is weak against informed attackers [verify the exact VPC 2024 B2 figure before citing a number].
2. **Speaker-level pseudo-voice systems are the least private**, and the ignorant attacker hides it: A3 50.70 (ignorant) → 12.82 (lazy) → **9.77** (semi); B4 43.49 → 7.44 → **6.28**; B4 multilingual 42.62 → 7.22 → 5.61; the English-pool control `b_en_sslsas` 45.28 → 4.73 → **3.95**, the lowest of all. Each speaker gets one fixed pseudo-voice and keeps their F0, so an attacker who anonymizes the enrollment too re-links them (`research/05` §4.6). Per-utterance target systems (A2, B1, B2) have lazy ≥ ignorant.
3. **Flagship by the LEAD's rule** (eval_v2: lowest CER among systems with EER-semi ≥ 30 %): eligible B1 (43.49, CER 24.42), B1-sg (31.40, 24.56), A2 (37.96, 27.55), `b_en_…sg` (30.36, 29.11), SALT (32.32, 30.79), B3 (37.44, 49.06), A4 (36.51, 113.60) → **B1 `b_km_knnvc_kmpool`** (LEAD, TASKS §6 2026-10-08). **Update 2026-11-12:** B6 `b_km_knnvc_vocft` evaluated (43.67, CER 23.51) → lowest CER among the eligible systems → **flagship = B6** (LEAD 2026-11-12: the rule applied as written; C6 shows no significant difference from B1, stated with the result). Reported the same day: A12 StreamVoiceAnon (EER-semi 43.29, CER 45.15) and B1-sg `_v2` (37.44, CER 24.81): both eligible, neither has a lower CER, so **B6 stays the flagship**. No other system can still win: every remaining provisional system has CER ≥ 27 or EER-semi < 30.
4. **A4's CER of 113.6 %** means the ASR output is mostly not the reference text (CER can exceed 100 % through insertions); its high EER comes with almost no content kept. The B3 ablation `_enpred` (Khmer targets, English predictors) is almost as bad (99.67), so the content loss sits in the English phone/duration predictors.

### 7.2 Pre-registered comparisons (eval_v2)
From `reports/comparisons.md` (2,000 speaker resamples). Δ = B − A [95 % CI]. Privacy guard = semi-informed EER when both systems have it (C1, C2, C3 since 2026-10-08), else lazy (§5.2). EER-semi carries the cross-language caveat of §7.1. ΔCER is the same on both eval sets (CER does not use gender labels), so the primary tests C1–C6 give the same p on eval_v1; only the privacy guard and C7 can differ (eval_v1 values in `reports/eval_v1/comparisons.md`).

| ID | A → B | ΔCER | ΔEER ignorant | ΔEER lazy | ΔEER semi | primary p (Holm, m = 7) | Verdict |
|---|---|---|---|---|---|---|---|
| C1 (seen) | A2 → B1 | −3.14 [−6.25, −0.05] | +3.35 [−0.47, +6.96] | +3.09 [−0.83, +6.99] | **+5.53 [+1.32, +9.05]** | 0.045 | no evidence |
| C2 (seen) P | `b_en_…sg` → `b_km_…sg` | −4.55 [−9.34, +0.96] | +3.64 [−0.31, +8.46] | +0.93 [−2.34, +2.84] | +1.03 [−1.86, +3.41] | 0.086 | no evidence |
| C3 P | A4 → B3 | **−64.54 [−75.11, −54.26]** | +0.01 [−5.02, +5.12] | −0.08 [−2.56, +2.52] | +0.93 [−1.63, +3.26] | < 0.001 | **better** |
| C4 P | A3 → B4 Khmer pool | −2.58 [−6.17, +0.78] | −7.21 [−12.33, −2.09] | −5.37 [−7.50, −3.14] | **−3.49 [−5.76, −1.86]** | 0.139 | no evidence |
| C5 | A1 → B5 | 0.00 [0.00, 0.00] | 0.00 | 0.00 | (= A1) | 1.000 | no evidence (identical systems) |
| C6 | B1 → B6 | pending | | | | | |
| C7 (seen) | B1 → B2 | +6.83 [+0.17, +12.22] | +1.34 [−2.76, +5.18] | +3.25 [−1.16, +7.24] | n/a (B2) | 0.129 (lazy) | no evidence |

p < 0.001: none of the 2,000 resamples had ΔCER ≥ 0, and 2 / 2,000 is the smallest p the bootstrap can resolve (§4). Holm rejects C3 at the first step (0.05 / 7); C1 is next and faces 0.05 / 6 ≈ 0.008.

**C5: the Khmer McAdams tuning selected A1's own setting.** The pre-registered dev rule (AGENT-B, `research/06` §B5) found no α range that kept A1's privacy with a lower CER, so it chose A1's U(0.50, 0.90); B5's 832 outputs are byte-identical to A1's, every Δ is exactly 0 and p = 1. A negative result: tuning McAdams' single parameter does not fix it for Khmer.

**C1 privacy, new (2026-10-08), reported as found:** against the semi-informed attacker the Khmer pool is **more private** than the English pool: +5.53 [+1.32, +9.05] EER points (descriptive; C1's primary test is ΔCER; same direction on eval_v1: +6.05 [+1.77, +9.62]). Why is open; the cross-language effect below is one open hypothesis, not the established cause. It is not that the attacker never heard B1's target voices: each attacker's training set is anonymized by its own system, so the B1 attacker also trains on speech converted to the 17 Khmer DDD voices. A candidate [hypothesis]: English attacker speech matched onto a Khmer pool leaves different source-speaker traces than English speech matched onto an English pool, so the train-test language mismatch hurts the two attackers differently. A Khmer-informed attacker (E2) would test this; until then, treat the gain as specific to an English-trained attacker.

**C1: the Khmer pool's content gain does not survive the correction.** −3.1 CER points with a CI that just excludes 0 (p = 0.045), one test among seven. `research/06` §B1 reports the unadjusted CI from 1,000 resamples ([−6.19, −0.13]), which is correct as a single test. Thesis wording: the Khmer pool **tends to** keep more content without costing privacy, but 43 test speakers cannot establish it after correction.

**C3: Khmer phone + duration predictors fix private kNN-VC's content collapse.** ΔCER −64.5, and the lazy-EER CI lower bound (−2.56) is well inside the 5-point margin, so the verdict is **better**. Cautions: (1) the baseline is broken on Khmer (A4 CER 113.6), so C3 shows that B3 repairs a failure, not that B3 is good: against plain kNN-VC (S6) B3 is **worse** on content (ΔCER +21.5 [+16.4, +27.2]); (2) both systems are provisional (same-gender targets with v1 labels; the pair is consistent); (3) re-checked with the semi-informed attacker (2026-10-08): ΔEER-semi +0.93 [−1.63, +3.26], still privacy non-inferior, verdict unchanged. The ablation S3 (`_enpred` → B3, targets fixed, predictors changed) gives ΔCER −50.6 [−60.2, −41.1]: most of the gain is the predictors.

**C4: the Khmer pseudo-speaker pool does not keep more content, and it is easier to re-link.** ΔCER −2.6 (not significant); with the semi guard the EER drops by 3.5 points [−5.8, −1.9] (lazy −5.4 [−7.5, −3.1]). That is not "worse" by the registered rule (the whole CI must lie below −5) but it is not privacy non-inferior either. AGENT-B attributes the drop to how the pseudo-voices are built (only 2–3 pool voices averaged per pseudo-voice), **not to the language** (`research/06` §B4, TASKS §6 2026-10-07 22:15): the English control `b_en_sslsas` (A2's 40 LibriSpeech voices, same construction) is even easier to re-link (lazy 4.73), and the Khmer pool is +2.71 [+0.87, +4.37] lazy points *more* private than it (S4).

**C7** (seen): the ASR → TTS cascade does not buy significant privacy over B1 on the lazy attacker (+3.25, p = 0.129), and costs +6.8 CER points. It cannot get an `eer_semi` (§3.4).

Secondary (descriptive, eval_v2, semi-informed unless stated): S3 (`_enpred` → B3, predictors only) ΔEER-semi +1.16 [−1.35, +3.00], ΔCER −50.6: the Khmer predictors recover content without a privacy cost. S4 (`b_en_sslsas` → B4, pool language) +2.33 [+0.70, +3.59]: the Khmer pool is slightly *more* private than the English one. S5 (B4 → multilingual vocoder) −0.67 [−1.54, +0.41]: no difference. S6 (A2 → B3) −0.52 [−4.40, +2.58] semi, ΔCER +21.5: B3 is as private as plain kNN-VC but keeps less content. Same-gender targets lower the lazy EER by 10.6 [6.6, 13.9] points with the English pool (S1) and 12.8 [9.7, 16.0] with the Khmer pool (S2); semi −7.60 [−11.18, −4.79] and −12.09 [−15.58, −8.35]. Both same-gender systems are **provisional**: they gave the SLR42 women male targets, which eval_v2 now compares against real women (§8), so S1/S2 must wait for the slot-⑪ re-runs. On eval_v1 the same contrasts were −2.40 [−5.58, +1.85] and −3.95 [−6.80, −0.37].

## 8. SLR42 gender labels: why eval_v2 (2026-10-07, corrected 21:10; eval_v2 adopted 22:30)

AGENT-D (D1, `shared/sets/SLR42_GENDER.md`) found that the 16 SLR42 speakers, labelled `male` from OpenSLR's file name `km_kh_male.zip`, measure as **female** (F0 206–282 Hz, ECAPA classifier p(female) 0.64–0.97, all 5 nearest neighbours female). The corpus paper agrees: Sodimana et al. (SLTU 2018) Table 1 lists Khmer as "F, 17 speakers, 2,906 files" ([PDF](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf), found by AGENT-D). The human listening check H6 is now a confirmation. **11** of the 16 are test speakers.

**Effect on evaluation.** The eval_v1 trial list contains every enrollment-speaker × trial-utterance pair, so the corrected labels only change which pairs count as **same-gender** (9,650 → 10,090). This can be re-scored from the caches without running any model (`shared/eval/sensitivity_gender.py`). The script reproduces every v1 headline exactly before re-scoring.

**Correction (21:10).** The first version of this section (01:35) also applied the evidence file's verdicts for the iAny/DDD *validation* rows, three of which read "conflict", so it dropped 3 iAny test women (it reported 14 SLR42 test speakers and 8,590 trials). AGENT-D found the bug (TASKS §6, 20:45). The script now uses only the 16 SLR42 rows; the numbers below are the corrected ones and agree with AGENT-D's independent re-scoring in `shared/sets/CORPUS_CONFOUND.md`.

| System | Target choice by gender? | EER lazy v1 | EER lazy corrected [95 % CI] | M / F (corrected) |
|---|---|---|---|---|
| `original` | – | 2.09 | 2.40 [1.40, 3.49] | 2.00 / 2.50 |
| `a_en_mcadams` | no | 20.93 | 25.27 [21.63, 28.06] | 23.33 / 25.71 |
| `a_en_knnvc` | no | 43.26 | 43.65 [41.00, 46.51] | 44.24 / 42.42 |
| `a_en_sslsas` | yes (pseudo-voice) | 12.95 | 12.82 [11.05, 14.87] | 8.48 / 13.54 |
| `a_en_private_knnvc` | yes | 48.37 | **36.82** [33.91, 39.77] | 46.24 / 33.21 |
| `a_zh_salt` | no | 39.35 | 40.14 [37.67, 43.26] | 40.00 / 40.05 |
| `b_en_knnvc_samegender` | yes | 40.86 | **33.02** [30.85, 36.28] | 44.00 / 29.60 |
| `b_km_knnvc_kmpool` | no | 46.74 | 46.74 [44.14, 49.35] | 44.52 / 47.86 |
| `b_km_knnvc_kmpool_samegender` | yes | 42.79 | **33.95** [31.06, 36.74] | 40.67 / 30.67 |
| `b_km_private_knnvc` | yes | 47.91 | **36.74** [33.95, 39.48] | 45.14 / 33.02 |
| `b_km_asr_tts` | no | 49.77 | 49.99 [47.36, 52.35] | 50.33 / 51.43 |

Ignorant EERs move less, except A3 (45.12 → 50.70), McAdams (25.84 → 29.63) and B2 (51.16 → 45.31). Full table: `reports/gender_sensitivity.md`.

**Reading.**
- The four systems whose lazy EER drops by 8–12 points are exactly the ones that **choose a target voice by gender** among several voices: the two same-gender kNN-VC variants, A4 Private kNN-VC and B3 (which inherits A4's target rule). In each, the drop is on the **female** side. A plausible mechanism [hypothesis]: SLR42 women were all converted to *male* targets, so once they are compared with the real women, their converted voices form a distinct group that a lazy attacker separates more easily. A3 is gender-dependent too but barely moves on the lazy side (12.95 → 12.82).
- Among gender-independent systems, A2, SALT, B1 random and B2 move by less than 1 lazy point. **McAdams moves +4.3**, and `original` +0.3. A plausible mechanism for systems that keep the source's gender [hypothesis]: under v1 labels the "male" group mixed real men and SLR42 women, so many "same-gender" non-target pairs were really cross-gender and easy to reject, which lowered the EER.
- AGENT-D's corpus-channel analysis (`shared/sets/CORPUS_CONFOUND.md`) shows that the **within-corpus** same-gender EER is identical under both label sets, and that for the gender-dependent systems the lazy drop comes only from cross-corpus pairs. That within-corpus EER is a label-robust secondary number, reported descriptively in `reports/gender_sensitivity.md` (my values match AGENT-D's exactly; not a new primary metric, so §5 is unchanged).

Consequences:
- The B1 "same-gender targets reduce privacy" finding (S2, `research/06` §B1 finding 2) is **partly produced by wrong labels in the system's own target choice**. It can only be settled by the re-runs of the same-gender systems with the eval_v2 labels (LEAD slot ⑪).
- C3 (A4 → B3) is unaffected in direction: both systems used the same v1 labels and both drop by about the same amount (lazy 36.82 vs. 36.74).
- **Adopted (LEAD 2026-10-07 22:30): eval_v2 is the headline**, eval_v1 the appendix. The "corrected" column above is now exactly the harness eval_v2 headline (asserted by `sensitivity_gender.py` for all 15 systems). Gender-dependent systems are provisional until re-run (§5.4 item 2).

## 9. Human listening test (E5): design (registered 2026-10-07, conditions changed 2026-10-08 before any rating)

**Tool:** the W7 page (AGENT-W; `website/listening.py`, protocol of the VPC 2022 evaluation plan §5.3, [arXiv 2203.12468](https://arxiv.org/abs/2203.12468)). Part 1 rates single clips for naturalness and intelligibility (1–5). Part 2 asks whether two clips are the same person (1–5), with A = an original enrollment clip and B = a system output of the same speaker. It also includes original anchors (same speaker / different speaker of the same gender) and attention checks. Raters see no transcript.

**Conditions (LEAD 2026-10-08 10:30, replacing the 2026-10-07 rule "original + every C1–C7 system"; no rating existed, §5.4 item 6):** `original`, **B1** `b_km_knnvc_kmpool` (flagship), **A2** `a_en_knnvc` (its English-pool baseline, C1), **B2** `b_km_asr_tts` (cascade, C7), **B3** `b_km_private_knnvc` (C3), **A1** `a_en_mcadams` (signal-processing baseline). C = 6. The smaller set covers the flagship decision and the main contrasts in about 20 minutes, which matters more for recruiting 10–20 volunteers than covering every variant. B3 is provisional on eval_v2 (§5.4 item 2): if `b_km_private_knnvc_v2` is evaluated before the plan is frozen, it replaces B3 (`e5_clips.py --b3`).

**Size and balance** (`shared/eval/e5_clips.py` → `shared/eval/listening/e5_clips.csv`, seed 20261008, all checks asserted in the script):
- Latin-square groups of 6 raters, **3 groups → up to 18 raters; target 12 or 18** (full groups), acceptable 10–20 (H7).
- Per rater **65 items**: Part 1 = 36 clips, 6 per condition, each a different test trial utterance with a different text (≤ 2 per speaker, because iAny speakers share prompts; 25 speakers per group); Part 2 = 20 system pairs (4 per system) + 3 same-speaker anchors + 3 different-speaker same-gender anchors + 2 identical-file checks + 1 different-gender check. About 6 minutes of audio, about 20 minutes in total [estimate; to be timed in the pilot].
- Within a group every rater hears the same utterances, each in a different condition (rotation (i + j) mod C), so condition and utterance are not confounded. Groups use disjoint utterances.
- Clips: eval_v2 test trial utterances of 2–7 s (all 430 qualify); **gender from eval_v2**, so the "same gender" anchor and the "different gender" check are correct for the SLR42 speakers (the blocker of the 2026-10-07 design).
- Rater materials: `shared/eval/listening/RATER_INSTRUCTIONS.md` (English, matching the page wording; Khmer translation to be done by a native speaker), recruiting message in TASKS H7.

**Analysis (registered 2026-10-07, unchanged):**
- **Exclusions:** raters who fail an attention check (identical-file pair ≤ 3, different-gender pair ≥ 3) or do not finish. The number excluded is reported.
- **Per condition:** mean naturalness, intelligibility and similarity, each with a 95 % CI from a rater-cluster bootstrap (W7 `summary`).
- **Paired, descriptive:** Δ mean naturalness for B1 − A2 (C1), B2 − B1 (C7) and every system − `original`, with a rater-cluster bootstrap CI. C3 cannot be compared by listeners because A4 is not in the test. No multiplicity correction and no verdict: the listening test is secondary to the objective metrics.
- **UTMOS vs. humans:** Spearman correlation between per-system UTMOS (`metrics.json`) and the human naturalness MOS over the 6 conditions. With 6 points this is only a direction check of whether the English-trained UTMOS orders Khmer systems as Khmer listeners do.
- **Similarity vs. EER:** the share of system pairs rated 4–5 ("same person") per system, next to its ignorant / lazy / semi EER.

**Before the first rater:** (1) AGENT-W: planner reads gender from eval_v2 and plays `e5_clips.csv` (TASKS §6); (2) one pilot session by the student (timing; not analysed); (3) freeze the plan (no change after the first real rater).

## 10. Limitations (running list)
- **43 test speakers.** Paired 95 % CIs so far are about ±3–5 EER points and ±3–5 CER points wide (§7.2), so differences smaller than that are hard to establish. They are reported as "no evidence", not as "no effect".
- **Gender labels** (§8): eval_v1 same-gender trials use wrong labels for 11 test speakers (corrected count; the 01:35 draft said 14, see §8). Fixed by the eval_v2 headline, but under eval_v2 the 9 gender-dependent systems stay **provisional** until their re-runs (§5.4 item 2). Gender and source remain partly confounded: all 16 SLR42 speakers are female studio recordings and all men are iAny crowdsourced device recordings (device type not recorded), so male-vs-female differences can also be channel differences. The within-corpus EER (`reports/gender_sensitivity.md`) is the label- and channel-robust check.
- **Cross-language semi-informed attacker** (§3.2). Fine-tuned on 2.33 h of English (`attacker_train_v2`), not trained from scratch on 360 h, and tested on Khmer. E2 (Khmer-informed attacker) waits for a Khmer attacker set (D5 blocked: ≈ 15 spare Khmer speakers).
- **No `eer_semi` for B2** (§3.4): its privacy rests on the ignorant and lazy attackers only.
- **No `eer_semi` for Seed-VC v2anon (A6)** (LEAD decision 2026-10-08 06:50): at its measured RTF of 10.3 (MPS), anonymizing the 2.33 h attacker set would take ≈ 24 h of the shared lock [estimate], which the timeline cannot afford. Its eval_v2 ignorant/lazy EERs (45.81 / 45.35) and CER (69.43) are reported; its privacy against an informed attacker is unknown.
- **Attacker-set integrity incident (2026-10-08 05:19–05:26):** the disk filled while B1-sg's attacker set was being written; 2 of 1,405 clips were silently truncated (found by AGENT-B; 2.30 s and 4.61 s of 6.00 s). Both were deleted and regenerated, and B1-sg's attacker was trained only on the complete set (a fine-tune that had loaded them was stopped before it wrote anything). A full length scan of the other sets found nothing; `e1_anon_sets.py` now refuses truncated clips for length-preserving systems. The disk filled a second time (≈ 06:55–10:00): slot 5b stopped itself before B4 at 1.6 GB free, the guard deleted 8 already-scored attacker sets (B1-sg, A3 among them; regenerable), and one report write failed (`reports/audit.json`, regenerated). Every metrics, cache and checkpoint file was checked to parse afterwards; no number was affected.
- **UTMOSv2 is English-trained.** It rates clean Khmer at 2.40, so read it only relative to `utmos_original`. CPU and MPS scores differ by ~0.2 per clip, so every system is scored on MPS (`shared/README.md`).
- **The CER ASR has errors on clean audio** (7.58 %). B2 reuses the same ASR internally, so its CER is partly circular; `cer_alt` (Whisper-Khmer, iAny only) is the check (`research/06` §B2).
- **No voice-distinctiveness metric (GVD)** yet, and no emotion metric (no Khmer SER exists, `research/01` §3).
