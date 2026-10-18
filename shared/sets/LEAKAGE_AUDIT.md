# Leakage audit (TASKS D2, AGENT-D, 2026-10-07)

**Question:** can any number in `results/*/metrics.json` be inflated because the same speaker, the same audio, or the same sentence appears in two roles that must be separate (evaluation vs. target pool vs. attacker training vs. the training data of the measuring models)?

**Short answer:** the Khmer evaluation sets are clean (no shared speakers, no duplicate audio, no same-speaker text reuse). Three items need action or a sentence in the thesis: **(1)** SALT's target pool is inside the E1 attacker training set; **(2)** SLR42 genders (D1, `SLR42_GENDER.md`); and **(3)** a likely SLR42 = Qwen3-ASR-Khmer OOD-test overlap (§F). The CER model never saw our eval sentences (§E). One minor label conflict on an A4 target.

Reproduce (CPU ~2 min, no lock; §E needs the DDD transcripts first, network ~40 min):
```bash
nohup caffeinate -i .venvs/eval/bin/python -m shared.data_prep.ddd_transcripts > data/d_agent/logs/ddd_transcripts.log 2>&1 &   # once
.venvs/eval/bin/python -m shared.data_prep.leakage_audit     # prints PASS / NOTE / FLAG, full detail → data/d_agent/leakage_audit.json
```

## A. Khmer speaker roles — PASS
| Check | Result |
|---|---|
| eval_v1 speakers = `roles.csv` eval_dev / eval_test | ✔ 21 / 43 |
| eval dev ∩ test | ✔ ∅ |
| demo_v1 speakers ⊂ eval test | ✔ 10/10 (by design: demo similarity is measured against their eval enrollment) |
| held / unused iAny speakers (27 minors or unknown age/gender + 4 with too few clips) in any eval/demo set | ✔ none |
| DDD pool audio (B1, B3 training, B6 training), B1 kNN-VC features, B4 Khmer pseudo pool, B3 held-out predictor speakers | ✔ all 17 (2) are role `target_pool_km`, none in eval |

`roles.csv` lists 21 DDD speakers from `speaker_metadata.xlsx`; 17 are in the pool audio. B3's predictors and B6's vocoder are trained on the **same 17 voices that are the conversion targets**. That is by design and is not evaluation leakage (no eval speaker or eval sentence involved), but it means "unseen speaker" claims for B3/B6 apply only to the source side.

## B. English speaker sets — 1 FLAG
LibriSpeech and LibriTTS share speaker IDs, and LibriSpeech subsets are speaker-disjoint, so each set is mapped to its subset with `SPEAKERS.TXT`:

| Set | Speakers | LibriSpeech subset | ∩ attacker_train_v1 |
|---|---|---|---|
| **attacker_train_v1** (E1 semi-informed attacker) | 251 | train-clean-100 (all 251 speakers of the subset) | — |
| A2 kNN-VC pool, A7/A8 refs (`systems/a_common/targets.py`) | 40 | test-clean | 0 |
| A6 Seed-VC refs | 2 | test-clean | 0 |
| A4 private kNN-VC targets | 4 | train-other-500 | 0 |
| **A13 SALT pool** (`librispeech-pack.zip`, release 1.0.0) | **20** | **train-clean-100** | **20 (all)** |
| A3 SSL-SAS pseudo-voice sources (LibriTTS-500, chosen) | 1,016 | train-other-500 | 0 |
| B4 `b_en_sslsas` pool | 40 | test-clean | 0 |
| A11 sanity set (eval speakers) | 40 | dev-clean | 0 |
| A12 StreamVoiceAnon refs | VCTK IDs | (VCTK, not LibriSpeech) | n/a |

**FLAG 1: SALT pool ⊂ attacker training.** SALT builds every pseudo-voice from 4 of its 20 pool speakers (103 118 125 150 1034 1040 1069 1081 1088 1098 1116 1183 1235 1246 1263 1334 1355 1363 1447 1455), and all 20 are in `attacker_train_v1`. When E1 trains the semi-informed attacker on SALT-anonymized attacker data, 20 of its 251 training speakers have their *own* voice as SALT's target material. The VPC keeps the anonymization pool and the attacker training data disjoint (VPC 2024: LibriTTS-500 pool vs. LibriSpeech-360 training [verify against the VPC 2024 eval plan]). **Proposal for AGENT-E (E1):** for `a_zh_salt`, train the attacker without these 20 speakers (231 speakers; a filter, no new audio), or build `attacker_train_v2` without them for every system so all E1 numbers use one set. Nothing has been run on SALT for E1 yet, so no number changes.

**Minor: A4 target 7585.** The upstream private kNN-VC README (and our `TARGETS`) say 7585 is female; LibriSpeech `SPEAKERS.TXT` says `M` ("MaxSitting", train-other-500). A4 outputs converted to 7585 (all from female sources, same-gender rule) have median F0 181 Hz vs. 250 Hz for the other "female" target 6967, which fits neither label cleanly **[verify by listening, AGENT-A]**. If 7585 is male, about half of A4's female-source utterances (168) were cross-gender conversions.

## C. Same person under two IDs — PASS
ECAPA speaker means on original audio (eval: harness cache; DDD: 12 pool clips each). Split-half same-speaker cosine: min 0.787, median 0.930. Highest **cross-corpus** pair (DDD vs. SLR42 vs. iAny): 0.684 (`ddd-f-adt1-0004` / `slr42-8029`), below every same-speaker value. No evidence that a DDD pool voice is also an eval speaker, or that an SLR42 reader is also an iAny contributor. (Within iAny: no duplicates either, `README.md`.) This is a similarity screen, not proof of identity.

## D. Duplicate audio — PASS
No exact duplicate (int16 PCM hash) among 1,689 clips: 832 eval + 20 demo + 837 DDD pool.

## E. Text
| Check | Result |
|---|---|
| Enrollment ∩ trial sentences of the same speaker | ✔ 0 speakers |
| demo_v1 clip read by the same speaker in eval_v1 | ✔ 0/20 |
| iAny eval sentences | 44 distinct, 30 read by > 1 speaker (text-controlled by design) |
| SLR42 eval sentences | 206 distinct, 2 read by > 1 speaker |
| Same-gender **nontarget** trials whose sentence the claimed speaker read for enrollment | test 41/9,220 (0.4 %), dev 67/2,120 (3.2 %); target trials 0 by construction. `original` EER with or without them: 2.09 % / 2.09 % → negligible |
| dev ∩ test sentences | 29 of 179 test sentences also occur in dev (speakers disjoint). Tuning on dev (B5) is fine for acoustic settings; nothing should be tuned on *text* |
| **Eval sentences in DDD** (Qwen3-ASR-Khmer's training data) | ✔ **0/640** CER utterances occur as a DDD sentence, checked against **all 450,396 DDD transcripts** (the full corpus; text columns only, `data/d_agent/ddd_transcripts.parquet`). 1/640 is a substring of a longer DDD sentence: `slr42_6753_0681872982` "ពិធី ភ្ជាប់ ពាក្យ តាម ប្រពៃណី ខ្មែរ" (30 characters, "traditional Khmer engagement ceremony") inside a DDD culture sentence. Negligible. So CER on SLR42/iAny is not inflated by memorized sentences |

## F. What the measuring models were trained on
| Model (role) | Training data | Overlap with our eval data |
|---|---|---|
| [seanghay/Qwen3-ASR-0.6B-Khmer](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer) (CER; also B2's ASR) | ~700 h DDD only (card). Card's "out-of-domain" test: 2,906 clips, CER 7.91 % | Speakers: none (DDD is never eval). **SLR42 = very likely its OOD test set** (same clip count; our SLR42 CER 9.09 %): if the author picked checkpoints on it, SLR42 CER is slightly optimistic **[verify with the author]**. Sentences: §E |
| [seanghay/whisper-small-khmer-v2](https://huggingface.co/seanghay/whisper-small-khmer-v2) (`cer_alt`) | FLEURS, OpenSLR (SLR42), km-speech-corpus (card) | **Trained on SLR42**, so the harness uses it **only on iAny clips** (`shared/eval/run.py` l. 183–184) ✔ |
| [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (ASV attacker, ignorant/lazy) | VoxCeleb 1 + 2 (card) | Celebrities from YouTube; our speakers are private volunteers. No overlap expected [verify not possible] |
| UTMOSv2 (naturalness) | English/Japanese MOS corpora | No Khmer; scores are relative only (`README.md`) |
| `whisper-base-khmer` (iAny's own linked model) | **iAny** (dataset card) | **Not used** anywhere in this project ✔. Any future model trained on iAny must not be used to measure iAny |

Systems' own training data never includes eval speakers: WavLM (English), kNN-VC/SALT vocoders (LibriSpeech), SSL-SAS (LibriTTS) and its MLS vocoder (8 European languages), Seed-VC / OpenVoice / CosyVoice (their own large corpora, no Khmer claimed [verify per card]), MMS-TTS-khm (B2; MMS religious-text recordings [verify]), B3 predictors and B6 vocoder (17 DDD pool voices, §A).

## Actions
| # | For | Action |
|---|---|---|
| 1 | AGENT-E (E1) + LEAD | Exclude the 20 SALT pool speakers from attacker training for `a_zh_salt` (or for all systems via `attacker_train_v2`) before E1 runs on SALT |
| 2 | AGENT-A | Check A4 target 7585's gender by listening; note it in `research/05` |
| 3 | LEAD | SLR42 gender → `SLR42_GENDER.md` (H6, eval_v2 decision) |
| 4 | thesis (D7) | Report §E/§F as the data-leakage paragraph |
