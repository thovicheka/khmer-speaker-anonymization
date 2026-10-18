# 07 — Data

*Thesis chapter, draft 4 (AGENT-D, 2026-10-08). Headline protocol: **`eval_v2` + `attacker_train_v2`** (frozen 2026-10-07, adopted by the lead the same evening); the v1 sets are kept as a reference appendix. Every number comes from a file or script named in the text. ✔ = checked by us against the source; **[verify]** = not confirmed; **[pending]** = depends on a run that has not finished. Earlier drafts: git history.*

---

## 12.1 What the data has to do

Speaker anonymization is judged on the same audio from two sides: *can an attacker still tell who is speaking?* (privacy, measured by the equal error rate, EER, of a speaker-verification attacker) and *is the message still there?* (utility, measured by the character error rate, CER, of a Khmer speech recognizer). Khmer is written without spaces between words, so CER replaces the word error rate used for English. These two measurements need four kinds of data, and **no speaker may appear in more than one of them** (`research/02` §5, requirement DR-1):

| Role | Used for | Requirement |
|---|---|---|
| **Evaluation speakers** | enrollment and trial utterances for EER; trial utterances for CER | speaker IDs; ≥ 13 utterances of ≥ 2 s; transcripts; never seen by the CER model |
| **Target pool** | the voices a system converts *to* | several minutes per speaker (kNN-VC's matching quality saturates around 5 min) |
| **Attacker training** | the semi-informed attacker, fine-tuned on anonymized speech (VoicePrivacy 2024 protocol) | many labelled speakers (VPC uses hundreds) |
| **Listening set** | short clips for the demo website and the listening test | adults, both genders, licence that allows publication |

The constraint that shapes the whole chapter is the **number of speakers**. Open Khmer speech with speaker labels is rare: in October 2026 we found **64 usable adult evaluation speakers** in total (§12.3, `research/04` §G). Every design choice below (which corpus plays which role, why the attacker trains on English, why confidence intervals are wide) follows from that number.

## 12.2 Source corpora

| Corpus | Used | Speakers | Recording | Licence | Consent basis (✔ = read on the source) | Role |
|---|---|---|---|---|---|---|
| **OpenSLR 42**, "High quality TTS data for Khmer" (Google; [openslr.org/42](https://www.openslr.org/42/); paper: [Sodimana et al., SLTU 2018](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf)). Audio from the HF mirror [djsamseng/openslr-khmer-tts-asr](https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr), ✔ sample-identical to the official zip | 208 of 2,906 utterances (12.4 min) | 16 IDs in the file names (the paper says 17 [verify]); **female** (paper, Table 1; §12.9.1) | read sentences; "a sound studio or a quiet room with a soundproof booth"; quality-controlled; 48 kHz | CC BY-SA 4.0 (OpenSLR page; the paper says CC BY 4.0, we follow the stricter page) | ✔ "collected from a group of volunteers" aged 20–35 (paper §3.1.1); no consent wording published | evaluation (dev 5 / test 11) |
| **iAny Khmer Voice** (E-KHMER Technology; [sengtha/iany-khmer-voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice)) | 624 of 5,629 utterances (37.6 min) | 79 per-device IDs, 48 used | the same 86 short sentences read by everyone, through the web page [iany.app/voice](https://iany.app/voice) on contributors' own devices; ✔ device type not recorded; 16 kHz | CC BY-SA 4.0 | ✔ "Contributors opted in to release their recordings as an open dataset"; IDs are random per device; names only in `CREDITS.md` and only if chosen | evaluation (dev 16 / test 32) |
| **DDD Khmer speech** ([Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset)) | 17 speakers: target pool 2.29 h; training data for Khmer components ≈ 5 h (§12.6) | ✔ 20 IDs in the audio, 21 in `speaker_metadata.xlsx`; the card says "5 females, 7 males" | read topic texts; 16 kHz; ✔ **1,074 h measured** (450,396 clips; `data/raw/ddd/shard_index.csv`, `seconds` column summed over all 4,447 shards; `shared/data_prep/ddd_inventory.py`); the card states ~728 h, likely an earlier release | CC BY-SA 4.0 | ✔ no consent, recruitment or payment statement on the card | **Khmer target pool and Khmer training data only.** Never evaluation: the CER model was trained on DDD |
| **LibriSpeech** train-clean-100 ([OpenSLR 12](https://www.openslr.org/12/)) | `attacker_train_v2`: 1,405 clips, 2.33 h | 231 (113 F / 118 M) | read audiobooks (LibriVox volunteers) | CC BY 4.0 | public-domain audiobooks | **attacker training** (§12.5) |
| LibriSpeech test-clean | ≈ 8 min per speaker | 40 (20 F / 20 M) | as above | CC BY 4.0 | as above | English target pool (A2, A7, A8, `b_en_sslsas`); Seed-VC references (2) |
| LibriSpeech dev-clean | sanity set | 40 | as above | CC BY 4.0 | as above | English pipeline check (A11) |
| LibriTTS train-other-500 ([OpenSLR 60](https://www.openslr.org/60/)) | released x-vectors / 4 released target voices | 1,160 / 4 | as above | CC BY 4.0 | as above | SSL-SAS pseudo-voice pool (A3); Private kNN-VC targets (A4) |
| SALT `librispeech-pack` ([release 1.0.0](https://github.com/BakerBunker/SALT/releases/tag/1.0.0)) | 20 packs, 8–11 min each | 20 (12 F / 8 M), from train-clean-100 | as above | CC BY 4.0 | as above | SALT target pool (A13) |

**Corpora checked and not used** (reasons in `research/04` §D, §G): sets without speaker IDs (FLEURS, km-speech-corpus, mpwt/grkpp); mirrors of the corpora above; sets built from YouTube or broadcast audio, which our rule excludes (**no scraped voices in a voice-privacy thesis**); Common Voice 26 `km` (10 contributors, 0.94 h, mostly unvalidated, no gender labels); and NTQAI/nxkmer-tts-450 (38 speakers, 456 h, CC BY 4.0 per its card, but the card names neither its source nor a consent basis [verify]; gated, not yet inspected, TASKS H9).

## 12.3 Speaker roles

Every Khmer speaker we know of has exactly one role in `shared/sets/roles.csv` (116 rows); disjointness is checked in §12.8.

| Role | Speakers | Notes |
|---|---|---|
| `eval_dev` | 21 (SLR42 5, iAny 16) | tuning only |
| `eval_test` | 43 (SLR42 11, iAny 32) | every reported number |
| `target_pool_km` | 17 DDD with enough audio (7 F / 10 M); 21 in the metadata | also the only source of Khmer training data (§12.6) |
| `held_pending_advisor` | 27 iAny: 19 labelled 16–18, 8 with unknown age or gender | minors are held until the advisor decides (TASKS H3) |
| `unused` | 4 iAny adults with < 13 usable clips | too few for 3 enrollment + 10 trials |

An iAny speaker is eligible for evaluation if `age_band = adult`, the gender is known and there are ≥ 13 clips of ≥ 2 s. All 48 iAny speakers that meet this are in the evaluation set, and the corpus has not changed since 2026-07-19 ✔. Outside every role there remain about 15 Khmer speakers with little audio (iAny 2, DDD 3, Common Voice 10), too few for any further role (§12.5).

## 12.4 Evaluation set `eval_v2` and listening set `demo_v2`

The utterances were drawn once by `shared/data_prep/build_sets.py` (seed 2026) as `eval_v1` / `demo_v1` and frozen. **`eval_v2` / `demo_v2`** are the same speakers, utterances, splits, texts and trial pairs with the 16 SLR42 speakers relabelled **female** (§12.9.1). They are derived from the frozen v1 files by `shared/data_prep/build_v2.py`, which asserts that nothing but the gender columns differs and records a sha256 of every input and output (`shared/sets/eval_v2/MANIFEST.json`). Per speaker: **3 enrollment + 10 trial utterances**.

| Split | Corpus | Gender (v2) | v1 label | Speakers | Utterances | Minutes |
|---|---|---|---|---|---|---|
| dev | iAny | female | female | 8 | 104 | 6.0 |
| dev | iAny | male | male | 8 | 104 | 5.9 |
| dev | SLR42 | **female** | male ⚠ | 5 | 65 | 3.6 |
| test | iAny | female | female | 17 | 221 | 13.6 |
| test | iAny | male | male | 15 | 195 | 12.2 |
| test | SLR42 | **female** | male ⚠ | 11 | 143 | 8.8 |
| **total** | | dev 8 M / 13 F; test **15 M / 28 F** | v1: 13/8; 26/17 | **64** | **832** | **50.0** |

Utterances last 2.0–7.7 s (median 3.5 s iAny, 3.4 s SLR42).

- **Trials.** Every trial utterance is scored against every enrollment speaker of the same split: 4,410 (dev) and 18,490 (test) pairs. Headline EERs use the **same-gender** subset, as the VoicePrivacy Challenge does: **2,330 (dev) and 10,090 (test)** trials in v2 (v1: 2,330 and 9,650), of which 210 / 430 are target trials. A speaker is enrolled with the mean ECAPA embedding of their 3 enrollment utterances.
- **CER sets:** the 210 / 430 trial utterances.
- **Text control.** All iAny contributors read the same 86 sentences, and enrollment and trial sentences come from one seeded order, so most iAny speakers share sentences with each other: 44 distinct iAny sentences in the evaluation set, 30 read by more than one speaker. No speaker reads the same sentence in enrollment and in trials ✔. Dev and test share 29 sentences (never speakers), so nothing may be tuned on *text* on dev.
- **Use of the splits.** Settings are chosen on dev; each system is reported on test once.
- **demo_v2** (20 clips, 3.1–6.3 s; the same files as demo_v1): 10 adult test speakers, 2 clips each that are not in the evaluation set and whose sentences the speaker does not read there ✔. 2 M / 8 F (demo_v1 said 5 / 5).

**Reference without anonymization** (test, eval_v2, harness 1.1, `results/original/metrics.json`): ignorant = lazy EER **2.40 % [1.40, 3.49]** (95 % speaker-bootstrap CI), semi-informed EER **3.02 % [1.73, 3.77]** (attacker fine-tuned on unmodified `attacker_train_v2`), CER **7.58 %** (iAny 6.88, SLR42 9.09). The attacker almost never confuses these speakers and the recognizer reads them well, so the set has room to show both privacy gains and content loss. v1 appendix: EER 2.09 % [1.32, 3.16] (`metrics_eval_v1.json`).

**Statistical power.** With 43 test speakers, the 95 % CI of an anonymized system's EER is about 9 points wide (median over systems), and paired differences between two systems have CIs of roughly ±3–5 points (`research/08` §10). Adding speakers would narrow them roughly with 1/√n: ×0.88 with 55 test speakers, ×0.73 with 80 (approximation, `shared/sets/EVAL_V2_PROPOSAL.md`). No further adult Khmer speakers are available without H3 or H9.

## 12.5 Attacker training set `attacker_train_v2`

The semi-informed attacker of VPC 2024 is trained on anonymized speech of *other* labelled speakers. All 64 open Khmer adults with speaker labels are evaluation speakers and the 17 DDD speakers are the target pool, so training on either would leak: the attacker would know the evaluation speakers, or would learn exactly the voices that voice-conversion systems output. The roughly 15 Khmer speakers outside every role (§12.3) are far too few next to hundreds. **The attacker therefore trains on English**: LibriSpeech train-clean-100, 6 clips per speaker of ≥ 4 s, cropped to 6 s (`shared/data_prep/build_attacker_set.py`).

- **v2 = v1 minus SALT's target pool.** All 20 speakers of SALT's target pool are train-clean-100 speakers, so in v1 the attacker would have trained on SALT's output voices (found by the leakage audit, §12.8). `attacker_train_v2` drops them for every system, so all systems face the same attacker: **231 speakers (113 F / 118 M), 1,405 clips, 2.33 h** (v1: 251 speakers, 1,530 clips, 2.53 h). The kept rows are byte-identical to v1.
- **Per system**, the set is anonymized by that system with the parameters of its evaluation run, and the attacker (the pretrained ECAPA) is fine-tuned on the result (`research/08` §3.1). Each anonymized copy is ≈ 255 MB (§12.10).
- **Quirk (no effect on validity):** 9 of the 251 v1 speakers have 7–10 clips instead of 6, because the v1 builder restarts its per-speaker count in each parquet row group. v2 keeps this, so that v1 → v2 differs only by the SALT speakers.
- **Consequence:** the semi-informed attacker learns on English and is tested on Khmer. That is a deviation from the VPC protocol and is discussed as a limitation (`research/08` §3.2, §7.1).

## 12.6 Target pools and Khmer training data

All Khmer target voices and all Khmer training data come from the **same 17 DDD speakers**, the only Khmer speakers with enough audio that are not evaluation speakers:

| Use | Data | Source |
|---|---|---|
| Khmer kNN-VC target pool (B1, flagship) | 17 speakers × ≈ 8 min = 2.29 h | `systems/b_km_knnvc_kmpool/`, `research/06` §B1 |
| Khmer phone + duration predictors (B3) | 1,811 clips, 4.89 h (train 4.3 h, val 0.48 h, 2 held-out pool speakers) | `research/06` §B3 |
| Khmer pseudo-speaker pool (B4) | ECAPA vectors of the 17 speakers | `research/06` §B4 |
| Khmer vocoder fine-tune (B6) | 1,887 clips, 5.03 h (4.77 h train / 0.26 h val) | `research/06` §B6 [pending: user's GPU run] |

A target pool of 17 voices (7 F / 10 M) is small next to the English pools (40 to 1,160 voices). It limits how distinct the pseudo-voices of averaging systems can be (`research/06` §B4) and is one reason the Khmer and English pools are compared at matched sizes where possible (`research/08` §5.1, S4). DDD's voices are CC BY-SA 4.0, so every anonymized output built from them must carry that licence and DDD attribution (§12.11).

## 12.7 Preprocessing

Every clip that enters a system or a metric goes through one function, `shared/io.py`: decode, mix to mono, resample to **16 kHz**, trim leading and trailing silence, normalize to **−25 dBFS active RMS**, write 16-bit PCM WAV. SLR42 is converted from 48 kHz. The demo service uses the same function for uploads (`production_ready/service/audio.py`), so the service sees audio exactly as the evaluation does. SLR42 transcripts are word-segmented with spaces; CER is computed on text with spaces and punctuation removed (`shared/eval/scoring.py`), so this does not matter. Audio lives in the git-ignored `data/` folder; only manifests (CSV + MANIFEST.json) are versioned.

## 12.8 Leakage controls

`shared/sets/LEAKAGE_AUDIT.md` (script `shared/data_prep/leakage_audit.py`) checks every set in use:

| Check | Result |
|---|---|
| Speaker overlap between evaluation dev/test, demo, Khmer target pool, Khmer training data (B3, B4, B6) | ✔ none |
| Same person under two IDs across corpora (ECAPA speaker means of the original audio) | ✔ highest cross-corpus similarity 0.684, below the lowest same-speaker split-half similarity 0.787 |
| Exact duplicate audio among 1,689 evaluation, demo and pool clips | ✔ none |
| Same sentence in a speaker's enrollment and trials | ✔ none |
| **Evaluation sentences in the CER model's training data** (Qwen3-ASR-0.6B-Khmer, fine-tuned on DDD) | ✔ **0 of 640** CER sentences occur in the **450,396** DDD transcripts (whole corpus, text columns); 1 short phrase occurs inside a longer DDD sentence |
| Second recognizer (`cer_alt`, whisper-small-khmer-v2, trained on SLR42) | used **only on iAny** clips ✔ |
| English attacker training vs. English target pools | ✔ disjoint in v2; in v1 SALT's 20 pool speakers were inside it, hence `attacker_train_v2` (§12.5) |

Two softer points. The Qwen3-ASR-Khmer card reports an "out-of-domain" test set of 2,906 clips, exactly the size of SLR42, so SLR42 was very likely its test set; if checkpoints were chosen on it, our SLR42 CER is slightly optimistic [verify with the model author]. And the per-system attacker sets are anonymized LibriSpeech, so they share no speaker or text with the Khmer evaluation by construction.

## 12.9 Known label and data problems

### 12.9.1 The SLR42 speakers are labelled male but are female
OpenSLR 42 ships one file, `km_kh_male.zip`, described as "Khmer data from male speakers", so every SLR42 speaker was first labelled `male`. Three independent measurements say all 16 are female (`shared/sets/SLR42_GENDER.md`):
- median F0 206–282 Hz, against a threshold of 177 Hz midway between the male and female reference medians;
- a gender classifier on ECAPA embeddings, trained on iAny adults, gives p(female) 0.64–0.97; it is 48/48 correct on iAny out-of-fold and 17/17 on DDD, a corpus it never saw;
- all 80 nearest known-gender neighbours (5 per speaker) are female.

**The corpus paper agrees.** Table 1 of Sodimana et al. (2018) lists the Khmer data as "F, 17 speakers, 2,906 files, 3:58:00", the exact file count of `km_kh_male.zip`, and its MOS table calls the voice "Khmer (F)". So `male` is a naming error in the download, which our measurements found independently. A human listening check (TASKS H6) remains as a confirmation.

**Consequences and handling.**
- The real test balance is 15 M / 28 F, not 26 M / 17 F.
- Under the v1 labels, "same-gender" trials paired SLR42 women with iAny men and left out SLR42-woman vs. iAny-woman pairs. `eval_v2` fixes the trial lists; the headline moved from v1 to v2 on 2026-10-07. Every gender-independent system was re-scored from cached features, with no audio re-processed (`research/08` §6).
- Every system that chooses a target of the source's gender (A3, A4, B1 same-gender and its English control, B3, B4) converted the SLR42 women to **male** voices. On eval_v2 these 9 systems are **provisional** until they are re-run with the v2 labels under new IDs `<id>_v2` (lock slot ⑪) [pending].
- The v1 numbers stay internally consistent (every system saw the same labels) and are kept as an appendix.

### 12.9.2 Gender and corpus are confounded, and the corpus is a channel cue
All SLR42 speakers are female studio recordings; all men are iAny device recordings. Per-gender breakdowns therefore cannot separate gender from recording condition and are reported per corpus. A speaker-verification attacker can also use the channel: a non-target trial that pairs an SLR42 enrollment with an iAny utterance is easier than one inside a corpus. `shared/sets/CORPUS_CONFOUND.md` (script `shared/data_prep/corpus_confound.py`, cached embeddings) measures this on the test split:

- **On original audio the channel effect is small.** Among women, the mean ECAPA cosine of non-target pairs is 0.30–0.31 across corpora and 0.34 within either corpus; mixed-gender pairs sit at 0.14–0.15.
- **After anonymization it matters more.** Removing the cross-corpus non-targets from the same-gender trials (target trials unchanged) raises the EER by 0–8 points (e.g. ignorant: McAdams 29.6 → 31.2, SSL-SAS 50.7 → 52.8; reference 2.40 → 3.02). The headline EER keeps these easy pairs, so it **understates** privacy for those systems.
- **The within-corpus EER does not depend on the SLR42 labels**: every SLR42 speaker has the same label under either version, so the same pairs remain. The harness reports it as a descriptive, label-robust secondary number (`shared/eval/reports/gender_sensitivity.md`).
- **The v2 drop of the same-gender-target systems is a cross-corpus artefact.** On eval_v2, A4, B1 same-gender and B3 lose 7–11 lazy-EER points against v1, but within-corpus their lazy EER is unchanged (A4 48.1, B3 48.1, B1 same-gender 43.6). The drop comes from SLR42 women converted to male voices being compared with real women; the v1-label run, not the method, makes those pairs easy. The `_v2` re-runs settle it [pending].

### 12.9.3 Other issues
| Issue | Effect | Handling |
|---|---|---|
| iAny IDs are per device, not per person | one person could appear under two IDs, or two under one | ECAPA split-half check: no evidence of either (`shared/sets/README.md`) |
| iAny speaker `s-12198e9d`: `age_band` 16to18 on 85 clips, empty on 1 | metadata inconsistency | held either way |
| DDD: 21 speakers in the metadata, 20 in the audio, the card says 12 | inconsistent documentation | pool uses the 17 with enough audio, IDs from the audio |
| 32 of 640 CER clips have > 30 % CER on the *original* audio | misreadings or hard voices raise every system's CER equally | kept (frozen); paired comparisons cancel most of it |
| UTMOS rates clean Khmer at 2.40 | absolute naturalness scores are not meaningful for Khmer | UTMOS only compares systems; the listening test is the naturalness measure |
| A4 target voice 7585: "female" in the upstream README, "M" in LibriSpeech `SPEAKERS.TXT`; A4 outputs with it have median F0 185 Hz | A4's "same-gender" female targets may include a male voice | part of A4 as released; listening check open [verify] (`research/05` §4.3) |
| Attacker training is English | the semi-informed attacker is trained cross-language | limitation (§12.13) |

## 12.10 Storage, integrity and retention

- **What is versioned.** Only manifests: the set CSVs, `MANIFEST.json` files with sha256 hashes, and the audit reports. Audio, caches and anonymized copies stay in the git-ignored `data/` and `results/*/` folders and can be rebuilt (§12.14).
- **Frozen sets.** A set that any system has been evaluated on is never edited. Changes become a new version, and switching the headline to it is a lead decision (TASKS §0 rule 10). `build_v2.py --freeze` refuses to overwrite an existing set. The harness audit checks every result against the sha256 of the set files and against the size and modification time of each scored output (`research/08` §6).
- **Anonymized attacker sets are deleted after scoring.** Each system's anonymized copy of `attacker_train_v2` is ≈ 255 MB. Space ran out twice on 2026-10-08, so a guard (`shared/eval/e1_disk_guard.py`, running until the 2026-10-22 freeze) deletes one **already-scored** set whenever free space falls below 5 GB. It deletes in a fixed order and never touches B1 (the flagship) or the unmodified source. By 10:15 it had deleted 8 sets (`a_zh_salt`, `b_en_knnvc_samegender`, `a_en_mcadams`, `a_en_knnvc`, `a_en_private_knnvc`, `b_km_private_knnvc`, `b_km_knnvc_kmpool_samegender`, `a_en_sslsas`), each logged in TASKS §6. **Deletion loses no result:** every system's choices are seeded by `utt_id`, so `python -m shared.eval.e1_anon_sets --systems <id>` regenerates the identical set, and the attacker's per-utterance embeddings and scores are cached. After the freeze all sets except B1's are deleted.
- **Integrity incident.** When the disk first filled (2026-10-08 05:19–05:26), 2 of the 1,405 clips of one attacker set (B1 same-gender) were silently truncated. They were found, deleted and regenerated before the attacker trained on them. A length scan of every other set found nothing, and the anonymization step now rejects truncated clips for length-preserving systems (`research/08` §10). No evaluation audio or metric was affected.

## 12.11 Ethics and licensing

- **Licences.** SLR42, iAny and DDD are CC BY-SA 4.0: anything derived from their audio, including anonymized audio, must be released under CC BY-SA 4.0 with attribution. LibriSpeech and LibriTTS are CC BY 4.0. The SSL-SAS weights are CC BY-NC 4.0 (research use only) (`research/02` EL-4).
- **Consent.** Only openly licensed corpora whose contributors agreed to release are used. iAny states an explicit opt-in. SLR42 was read by volunteers aged 20–35 and released by Google under an open licence. DDD and LibriSpeech are released under open licences by their collectors. Neither the SLR42 paper nor the DDD card publishes consent wording or recruitment terms (✔ checked 2026-10-07), so for those two the collector's open release is the only consent evidence: a stated limitation. No audio is scraped from YouTube, Facebook, TikTok or broadcasts, even where a third party has already done so.
- **Minors.** iAny contains 20 contributors aged 16–18. They are held out of every role until the advisor decides (TASKS H3).
- **Voice is biometric data.** Speaker embeddings are computed only for evaluation and are not published. Re-identification in this thesis means linking anonymized and original recordings *within* a dataset under its own pseudonymous IDs, never finding real identities. Common Voice's terms say "You agree to not attempt to determine the identity of speakers in the Common Voice dataset" (✔ e.g. the [Common Voice 8.0 card](https://huggingface.co/datasets/mozilla-foundation/common_voice_8_0); terms of the current Mozilla Data Collective release not checked [verify]); this is one reason Common Voice `km` is not used.
- **Own recordings** (planned, TASKS H4; draft protocol and consent form `shared/data_prep/RECORDING_PROTOCOL.md`): adults 18+ only, pseudonymous codes, consent forms stored apart from the audio, separate yes/no options (anonymized vs. original voice on the demo site, listening test, open release), and a withdrawal date. Needs a Khmer translation and the advisor's and ethics approval before anyone is recorded.
- **The demo service stores no audio** (`production_ready/`, the anonymization service for the flagship system). Each upload exists only in a per-request temporary folder that is deleted before the response is sent, and the output is returned from memory. Logs keep only a request ID, status, audio length and timings, never audio, file names, transcripts or the system's own output (✔ `production_ready/README.md` "Privacy design" and `service/app.py`, checked 2026-10-08). Users must tick a consent box and see an impersonation warning. Public hosting waits for the advisor's and ethics approval.
- **Dual use.** Voice conversion can be misused for impersonation (`research/02` EL-6). The service converts only to the fixed pool voices, not to a voice the user uploads.

## 12.12 Set versions

| Set | Status |
|---|---|
| **`eval_v2`, `demo_v2`** | **headline**, frozen 2026-10-07 22:21: v1 with SLR42 → female; same speakers, utterances and pairs (`eval_v2/MANIFEST.json`) |
| **`attacker_train_v2`** | **headline**, frozen 2026-10-07 22:21: v1 minus SALT's 20 pool speakers; 231 speakers, 1,405 clips |
| `eval_v1`, `demo_v1`, `roles.csv` | frozen 2026-10-02; v1 numbers are the reference appendix. `roles.csv` keeps the v1 gender labels; gender comes from `eval_v2/speakers.csv` |
| `attacker_train_v1` | frozen 2026-10-03; used only by the first `original` attacker run (appendix) |
| more speakers (iAny 16–18 if allowed, H3; nxkmer-tts-450 if its provenance holds, H9) | not planned before the 2026-10-22 experiment freeze; would be a new version |
| Khmer attacker set (`attacker_train_km_v1`) | not built: about 15 spare Khmer speakers. nxkmer-tts-450 could feed either more evaluation speakers or a Khmer attacker, not both |

## 12.13 Limitations of the data

1. **43 test speakers** (64 in all) is the ceiling of open, consented, adult Khmer speech with speaker labels. CIs are wide, and small differences are reported as "no evidence", not "no effect".
2. **Two corpora, two channels, confounded with gender** (§12.9.2). Results are reported per corpus; the within-corpus EER is the label- and channel-robust check.
3. **English attacker training** (§12.5): the semi-informed EER measures a language-mismatched attacker and is probably an upper bound on the privacy a Khmer-trained attacker would find [hypothesis].
4. **One small Khmer voice pool** (17 DDD speakers) serves as targets and as all Khmer training data (§12.6).
5. **Consent evidence** for SLR42 and DDD is the collectors' open release only (§12.11).
6. **The CER model** was trained on DDD (never evaluated on) and probably tested on SLR42 (§12.8). Its own error on clean audio is 7.58 %, so every CER is read against that floor.
7. **No Khmer emotion or naturalness model exists**: UTMOS is English-trained, and emotion preservation cannot be measured (`research/01` §3).

## 12.14 Reproducibility

```bash
.venvs/eval/bin/python -m shared.data_prep.build_sets               # eval_v1 + demo_v1 + roles (seed 2026)
.venvs/eval/bin/python -m shared.data_prep.build_attacker_set       # attacker_train_v1 (network, ~40 min)
.venvs/eval/bin/python -m shared.data_prep.build_v2 eval-labels      # eval_v2 + demo_v2 (staging; --freeze wrote shared/sets/)
.venvs/eval/bin/python -m shared.data_prep.build_v2 attacker         # attacker_train_v2 (same)
.venvs/eval/bin/python -m shared.data_prep.slr42_gender_evidence    # §12.9.1
.venvs/eval/bin/python -m shared.data_prep.ddd_transcripts          # DDD text columns (network, ~35 min)
.venvs/eval/bin/python -m shared.data_prep.leakage_audit            # §12.8
.venvs/eval/bin/python -m shared.data_prep.corpus_confound          # §12.9.2 (seconds, cached embeddings)
.venvs/eval/bin/python -m shared.eval.e1_anon_sets --systems <id>   # regenerate a deleted attacker set (§12.10)
```
Raw downloads and their sources: `shared/sets/README.md` ("Rebuild from scratch").

## References
- Sodimana, K., De Silva, P., Sarin, S., Pipatsrisawat, K., Kjartansson, O., Jansche, M., Ha, L. "A Step-by-Step Process for Building TTS Voices Using Open Source Data and Frameworks for Bangla, Javanese, Khmer, Nepali, Sinhala, and Sundanese." SLTU 2018, pp. 66–70. doi:10.21437/SLTU.2018-14. https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf. Data: https://www.openslr.org/42/
- E-KHMER Technology. iAny Khmer Voice. https://huggingface.co/datasets/sengtha/iany-khmer-voice
- Digital Divide Data. Khmer speech dataset. https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. "LibriSpeech: an ASR corpus based on public domain audio books." ICASSP 2015. https://www.openslr.org/12/
- Zen, H. et al. "LibriTTS: A Corpus Derived from LibriSpeech for Text-to-Speech." Interspeech 2019. https://www.openslr.org/60/
- Tomashenko, N. et al. "The VoicePrivacy 2024 Challenge Evaluation Plan." https://arxiv.org/abs/2404.02677
- seanghay. Qwen3-ASR-0.6B-Khmer. https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer ; whisper-small-khmer-v2. https://huggingface.co/seanghay/whisper-small-khmer-v2
- SpeechBrain ECAPA-TDNN (VoxCeleb). https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb
- Mozilla Common Voice. https://commonvoice.mozilla.org/ (access terms as on the HF Common Voice cards)
