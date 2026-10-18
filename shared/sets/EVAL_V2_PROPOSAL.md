# eval_v2 proposal (TASKS D3, AGENT-D, 2026-10-07) — **decided: v2-labels FROZEN 2026-10-07 22:21**

> **Decision (LEAD, TASKS §6 2026-10-07 22:30):** v2-labels adopted as the headline protocol (`eval_v2/`, `demo_v2.csv`), and `attacker_train_v2` for every system; v1 = reference appendix. No new speakers now (H3, H9 open). Gender-dependent re-runs on v2 in lock slot ⑪. The rest of this file is the proposal as written.

eval_v1 is frozen (TASKS §0.10) and stays the set of record for every number so far. This note says what a v2 would change, what it would cost, and which options are possible now.

## 1. Why a v2 at all
1. **SLR42 gender** (D1, `SLR42_GENDER.md`): the 16 SLR42 speakers labelled `male` measure as female, and the corpus paper lists them as female ([Sodimana et al. 2018, Table 1](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf)), so v2-labels no longer rests on our measurements alone. In v1, "same-gender" trials and same-gender target choice treat them as men. Test is really 15 M / 28 F, not 26 M / 17 F.
2. **Width of the confidence intervals.** With 43 test speakers, the speaker-level 95 % CI of the ignorant EER is 5.8–11.6 points wide for the anonymized systems (median ≈ 9.1; e.g. `b_km_knnvc_kmpool` 45.1 [42.1, 48.8], `a_zh_salt` 36.5 [32.3, 41.4], from `results/*/metrics.json`). Several pairwise differences between systems are within that.

## 2. Where more speakers could come from (D4, `research/04` §G)
| Source | Extra speakers | Status / blocker |
|---|---|---|
| iAny adults not yet used | **0** | all 48 labelled adults with ≥ 13 clips are in v1; iAny unchanged since 2026-07-19 |
| iAny 16–18 | 18 with ≥ 13 clips (12 F / 6 M) | **H3**: advisor must allow minors |
| iAny unknown age/gender | 5 with ≥ 13 clips | age unknown → same consent question as minors; gender would have to be measured. Not recommended |
| **NTQAI/nxkmer-tts-450** | up to **38** (456 h, CC-BY-4.0 per card) | **provenance/consent unknown** [verify]; gated: the user must request access (needs H2 HF login). Then: ECAPA same-person check vs. SLR42/iAny/DDD, text check vs. DDD, gender labels (none in the card → measure + listen) |
| Common Voice 26 `km` | ≤ 6 (≥ 10 clips) | mostly unvalidated clips, no gender labels, CV terms [verify] |
| Own recordings (D6/H4) | 15–40 (target in research/02) | consent forms, recruiting; earliest week 4 |

Rule-of-thumb effect on CI width (speaker-level bootstrap ∝ 1/√n_test; an approximation, not a measurement):

| Option | test speakers (≈ ⅔ of new speakers go to test, as in v1) | CI width vs. v1 | ≈ width for a 9.1-point v1 CI |
|---|---|---|---|
| v1 | 43 | 1.00 | 9.1 |
| + iAny 16–18 | 55 | 0.88 | 8.0 |
| + nxkmer (38) | 68 | 0.80 | 7.2 |
| + both | 80 | 0.73 | 6.7 |

## 3. Options
| | What changes | Re-run cost | Can start |
|---|---|---|---|
| **v2-labels** (recommended first) | Same 64 speakers, 832 utterances, splits and trial pairs. Only `gender` of the 16 SLR42 speakers → female, so `same_gender`/`gender` columns of the trial lists change and the same-gender subsets are recomputed. demo_v1 unchanged (its gender column is display-only; a `demo_v2` would only relabel) | **Scoring only** for gender-independent systems (McAdams, kNN-VC random, SALT, B2, A3/B4 if the pseudo-voice is kept): ASR/UTMOS/ECAPA features are per utterance and already cached. **Re-anonymize the 208 SLR42 eval utterances** (+ 6 demo) for gender-dependent systems (A4, B1 `*_samegender` ×2, B3, A3/B4 pseudo-voices) if the LEAD wants clean same-gender numbers | right after **H6** confirms |
| **v2-labels + speakers** | v2-labels plus new speakers appended (v1 speakers keep their split; new ones split with the same seeded rule, ≈ ⅓ dev / ⅔ test, gender-balanced) | every system must anonymize the new utterances (13 per speaker), then a full harness run (~15 min each, lock) | after H3 and/or the nxkmer checks |

Common to both: the harness and `shared.batch` read `shared/sets/eval_v1/` directly (`shared/eval/run.py` l. 137–140, `shared/batch.py`), so **AGENT-E** would add an `--eval-set` option first, and `metrics.json` would carry `eval_set: khm_eval_v2`. v1 metrics are never overwritten (e.g. `metrics_v2.json` or a `v2` key; AGENT-E decides). Build: `shared/data_prep/build_v2.py` (staged, §3b) **derives v2 from the frozen v1 files** (no re-sampling of v1 speakers or utterances), so v1 and v2 numbers are directly comparable on the shared part.

Separate from eval_v2: `attacker_train_v2` = v1 minus the 20 SALT pool speakers (D2, `LEAKAGE_AUDIT.md` §B), if AGENT-E/LEAD prefer one attacker set for all systems.

## 3b. Staged builds (2026-10-07, ready to freeze on a LEAD go)
`shared/data_prep/build_v2.py` builds both v2 sets into `data/d_agent/staging/` (gitignored, **not** a set). On a LEAD go, the same command with `--freeze` writes them into `shared/sets/` (it refuses to overwrite). Each build asserts that nothing but the intended change differs from v1 and writes a `MANIFEST.json` with sha256 of inputs and outputs.

| Set | Command | Checked result (staging) |
|---|---|---|
| `eval_v2/` + `demo_v2.csv` (v2-labels) | `.venvs/eval/bin/python -m shared.data_prep.build_v2 eval-labels [--freeze]` | 208 utts / 16 speakers relabelled female (only the 16 `slr42` rows of `slr42_gender_evidence.csv`); test 15 M / 28 F, dev 8 M / 13 F; same-gender trials test 9,650 → **10,090**, dev 2,330 → 2,330 (the dev groups swap sizes); all 430 / 210 target trials kept; demo 6 clips relabelled → 2 M / 8 F speakers. All other columns, rows and pairs byte-identical to v1 |
| `attacker_train_v2.csv` | `.venvs/eval/bin/python -m shared.data_prep.build_v2 attacker [--freeze]` | 251 → **231** speakers (126 M / 125 F → 118 M / 113 F; dropped 12 F / 8 M), 1,530 → 1,405 clips; kept rows identical to v1; the SALT list is re-derived from AGENT-A's packs and must match the audit |

Note on `attacker_train_v1`: 9 speakers have 7–10 clips instead of 6 (242 have exactly 6; no duplicate clips). The v1 builder restarts its per-speaker count in each parquet row group, so a speaker that spans two row groups got extra clips. Harmless for training; v2 keeps it unchanged so that v1 → v2 differs only by the SALT speakers.

Before freezing eval_v2: the evidence for v2-labels now includes the corpus paper itself (Sodimana et al. 2018, Table 1: Khmer = "F, 17 speakers"; `SLR42_GENDER.md` §1), so H6 is a confirmation rather than a precondition; the LEAD decides whether to wait for it.

## 4. Decisions needed (TASKS §6 → LEAD)
1. After H6: build **v2-labels**? (AGENT-D ~1 h; then AGENT-E harness option; re-runs per the table.)
2. Should gender-dependent systems be re-run on SLR42 with female targets, or should the thesis report v1 same-gender systems as they are, with the caveat?
3. Ask the user to request access to `NTQAI/nxkmer-tts-450` (H2 + one click) so AGENT-D can vet provenance, speakers and overlap.
4. H3 (minors) answer, which decides the iAny 16–18 option.

## 5. Khmer attacker training (D5) competes for the same speakers
Outside every current role there are only ≈ 15 Khmer speakers: iAny 2 adults × 6 clips, DDD 3 × 16 clips, Common Voice `km` 10 contributors (0.94 h, mostly unvalidated). That is too small to train or even fine-tune an attacker next to the 251 English speakers, so no `attacker_train_km_v1` is frozen. If nxkmer-tts-450 is vetted (H9), its 38 speakers can go **either** to eval_v2 (narrower CIs, RQ2 numbers) **or** to a Khmer-augmented attacker set (a stronger, in-language semi-informed attacker), not both. AGENT-D's suggestion: eval first, because the CI width limits every comparison in the thesis, and the cross-language attacker can be stated as a limitation.
