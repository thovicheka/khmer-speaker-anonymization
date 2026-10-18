# 04 — Dataset Inventory and Usage Plan (Plan A: existing data only)

*Date: 2026-10-01. ✔ = verified via the HF API / dataset pages this session. [verify] = not yet confirmed.*

> **Update 2026-10-07 (AGENT-D):** several facts below are superseded; see **§G** at the end. In short: SLR42 speakers are **female** (measured, and the corpus paper itself says "Khmer F, 17 speakers": [Sodimana et al. 2018, Table 1](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf)); DDD has **20** speakers in the audio (not 12); **Common Voice 26 now has Khmer** (tiny); new candidate **NTQAI/nxkmer-tts-450** (38 speakers); the role map in §F is replaced by `shared/sets/roles.csv` + `shared/sets/README.md`.

## A. Core Khmer datasets (use these)

| Dataset | Size | Speakers | License | How we use it |
|---|---|---|---|---|
| **[OpenSLR 42](https://www.openslr.org/42/)** (HF mirror: [djsamseng/openslr-khmer-tts-asr](https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr)) | 2,906 utts, ~4 h, 48 kHz ✔ | **16**, ID in filename ✔. ⚠ Labelled male (`km_kh_male.zip`) but all 16 measure **female** (§G) | CC-BY-SA-4.0 | **Main evaluation speakers.** Per speaker: 3 utts for enrollment, the rest for trials → EER. Also **CER** (not ASR training data). Transcripts are word-segmented with spaces ✔, so **WER is also possible** here. Resample to 16 kHz |
| **[Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset)** | **1,074 h measured** (450,396 clips, 20 speakers in the audio; `data/raw/ddd/shard_index.csv`, `seconds` column summed over all 4,447 shards; `shared/data_prep/ddd_inventory.py`, re-checked 2026-10-08); the card states ~728 h, likely an earlier release [hypothesis]; avg 8.6 s, 16 kHz ✔ | **12** (5F/7M) + gender/age/region ✔ ⚠ **superseded:** 21 in `speaker_metadata.xlsx`, **20 in the audio** (450,396 clips; §G) | CC-BY-SA-4.0 | *(Plan changed 2026-10-02: all DDD = Khmer target pool, none in eval.)* Split speakers: **6 → evaluation** (added to SLR42), **6 → kNN-VC target-voice pool** (5–10 min each). Also anonymized for the Khmer part of attacker training. ⚠️ **No CER here** (Qwen3-ASR-Khmer was trained on it). **Stream it; never download all ~496 GB** |
| **[Digital-Divide-Data/khm-asr-cultural](https://huggingface.co/datasets/Digital-Divide-Data/khm-asr-cultural)** | 134.6 h | 8 (**same people as above** ✔) | CC-BY-SA-4.0 | Smaller download of the same speakers. A convenient alternative source of DDD audio, **not** extra speakers |
| **[Google FLEURS km_kh](https://huggingface.co/datasets/google/fleurs)** | 1,675 / 326 / 771 utts ✔ | unknown (no IDs ✔) | CC-BY-4.0 | **Content check:** CER before vs. after anonymization on the 771-utt test split. Out-of-domain read speech (Wikipedia sentences) |

## A2. NEW speaker-labelled / transformable Khmer datasets (found 2026-10-02 via the HF API)

| Dataset | Size | Speakers | License | How we use it |
|---|---|---|---|---|
| **[sengtha/iany-khmer-voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice)** (iAny, E-KHMER Technology) | 5,629 clips, 5.3 h, 16 kHz mono, median 3.2 s ✔ | **79** (anonymous per-device IDs). **72 have ≥ 10 clips** (37F/30M/5 unknown), 48 of them adults ✔ | CC-BY-SA-4.0, contributors opted in to open release ✔ | **Biggest find: almost triples the open speaker count.** Columns `speaker, gender, age_band, region, sentence, sentence_id, duration_ms` ✔. All speakers read the same **86 sentences**, giving text-matched trials. ⚠️ ~1,477 clips are from ages 16–18: **ask the advisor** whether to exclude minors. ⚠️ A per-device ID may merge or split real people [verify]. Crowdsourced audio, so quality varies. Check whether Qwen3-ASR-Khmer saw it before measuring CER on it [verify] |
| **[byumatrixlab/cohp-asr](https://huggingface.co/datasets/byumatrixlab/cohp-asr)** (Cambodian Oral History Project, IEEE SLT 2026) | 640 interviews, 289k segments, 341 h ✔ | `interview_id` only. Each interview mixes interviewer + interviewee | CC-BY-NC-SA-4.0 ✔ | **Transformable:** run diarization per interview and keep the dominant speaker as a pseudo-speaker (≈ 640 pseudo-speakers). Good for attacker training / target pool, **not** clean evaluation. Natural conversational speech. ⚠️ Sensitive content (Khmer Rouge testimony), which is itself a strong **use case for anonymization** |
| [disco-eth/WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech) config `kh_km` | ~300k segments (RFA Khmer radio) ✔ | no IDs. Has `source_url` (episode) + timestamps ✔ | CC-BY-NC-4.0 ✔ | Transformable only with diarization + clustering (noisy, broadcast). CER/robustness at most. Low priority |
| [sarulab-speech/yodas2_sidon](https://huggingface.co/datasets/sarulab-speech/yodas2_sidon) config `km000` | YouTube (YODAS2), restored audio | no IDs (webdataset `metadata.json`) [verify fields] | CC-BY-3.0 | Low priority: pseudo-speakers per video at best |
| phonsobon/khmer-speech-dataset, rinabuoy/khmer-speech-dataset, KrorngAI/… | — | — | — | **Mirrors of DDD / SLR42 / FLEURS**, not new speakers |

## B. Supporting Khmer datasets (optional, extra test conditions)

| Dataset | Size | Speakers | How we use it |
|---|---|---|---|
| [seanghay/km-speech-corpus](https://huggingface.co/datasets/seanghay/km-speech-corpus) | 14,943 utts, 10.4 h, CC-BY-4.0 | no IDs ✔ | Harder **natural / code-switched** speech: CER robustness + listening-test clips |
| [seanghay/khmer_mpwt_speech](https://huggingface.co/datasets/seanghay/khmer_mpwt_speech) | 2,058 utts | no IDs ✔ | Extra CER domain (public-service style speech), license [verify] |
| [seanghay/khmer_grkpp_speech](https://huggingface.co/datasets/seanghay/khmer_grkpp_speech) | 533 utts | no IDs ✔ | Extra CER domain, license [verify] |

## C. English / international datasets (needed for the method)

| Dataset | Size | License | How we use it |
|---|---|---|---|
| **[LibriSpeech](https://www.openslr.org/12/) train-clean-360** | 363 h, 921 speakers | CC-BY-4.0 | **Attacker training** (VPC standard): anonymize a 50–100 h subset with each system, then fine-tune ECAPA on it → semi-informed attacker |
| **LibriSpeech dev-clean / test-clean** | 40 speakers each | CC-BY-4.0 | **Sanity check:** run our pipeline on English and compare with published VPC 2024 numbers. If they match, the Khmer results are trustworthy |
| **[LibriTTS](https://www.openslr.org/60/) train-other-500** | ~500 h, 1,000+ speakers [verify exact] | CC-BY-4.0 | **English pseudo-speaker pool** (SSL-SAS default) + English target pool for kNN-VC (Khmer pool vs. English pool experiment) |
| [MUSAN](https://www.openslr.org/17/) noise + [RIRs](https://www.openslr.org/28/) | — | CC-BY-4.0 / Apache-2.0 | Optional: augmentation when fine-tuning the attacker |
| VoxCeleb 1/2 | 7,000+ speakers | research | **No download needed**: the ECAPA attacker is already pretrained on it |

## D. Not usable (and why)

| Dataset | Reason |
|---|---|
| Common Voice Khmer | ~~does not exist~~ ⚠ **superseded 2026-10-07:** Common Voice 26.0 has `km` (10 contributors, 704 clips, 0.94 h; §G) |
| VoxBlink2 | 18 languages, no Khmer ✔ |
| seanghay/khmer_kheng_info_speech | isolated single words (`word`, `duration_ms`) ✔, not sentences |
| rinabuoy/khm-asr-open | no speaker IDs ✔; an aggregate that likely overlaps the sets above, so there's a leakage risk |
| djsamseng/khmer-speech-large-… | no speaker IDs ✔ |

## E. Would increase speakers (if available)

| Source | Speakers | Access |
|---|---|---|
| **Advisor / CADT-IDRI internal data** | ? | **ask the advisor** |
| [DataoceanAI Khmer mobile corpus](https://dataoceanai.com/datasets/asr/cambodia-khmer-speech-recognition-corpus-mobile/) | 400 | paid |
| [DataoceanAI Khmer telephone corpus](https://dataoceanai.com/datasets/asr/cambodia-khmer-conversational-speech-recognition-corpus-telephone/) | 94 | paid |
| ECCC courtroom corpus ([IEEE](https://ieeexplore.ieee.org/document/9660421/)) | many | restricted [verify] |
| Own recordings (**now core**: advisor confirmed hybrid data on 2026-10-02) | 15–40 [target, to be agreed] | consent forms |

## F. Role map (speakers must not overlap between roles)

```
Evaluation speakers  : SLR42 (16) + DDD 6  = ~22   → EER trials (enrollment/trial), CER on SLR42
  UPDATE 2026-10-02    : + iAny (up to 72 speakers ≥10 clips) → ~60–90 evaluation speakers possible;
                         could also move some iAny speakers to the target pool / Khmer attacker training
Target-voice pool    : DDD other 6                 → kNN-VC replacement voices (Khmer pool)
                       LibriTTS                    → English pool (comparison)
Attacker training    : LibriSpeech-360 subset (anonymized) [+ DDD pool speakers, anonymized]
Content (CER) only   : FLEURS km test (771) + SLR42 [+ km-speech-corpus for natural speech]
Pipeline sanity check: LibriSpeech dev/test-clean → compare with VPC 2024 numbers
```

## G. Update 2026-10-07 (AGENT-D: TASKS D1, D2, D4)

### G1. Corrections to the sets in use
| Item | Finding | Evidence |
|---|---|---|
| SLR42 gender | All 16 speakers measure **female** (F0 206–282 Hz, ECAPA classifier, nearest known-gender neighbours). The `male` label comes only from OpenSLR's file name `km_kh_male.zip`; the HF mirror is sample-identical to the official zip. **The corpus paper lists the Khmer data as female** ("F, 17 speakers, 2,906 files", [Sodimana et al. 2018, Table 1](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf); 16 IDs in the file names [verify]). Listening check H6 = confirmation; eval_v1 keeps `male` (frozen) | `shared/sets/SLR42_GENDER.md` |
| SLR42 citation | First author is **Sodimana** et al., SLTU 2018 ([doi](http://dx.doi.org/10.21437/SLTU.2018-14)); OpenSLR's BibTeX key says `kjartansson` | [openslr.org/42](https://www.openslr.org/42/) |
| DDD speakers and size | `speaker_metadata.xlsx` lists 21; the audio has **20** speaker IDs over **450,396 clips, 1,074 h measured** (card: ~728 h, likely an earlier release) (all 4,447 shards, text columns read). 17 have ≥ 1,800 clips (= the B1 pool); `f-adt1-0001`, `m-adt1-0001`, `f-adt2-0001` have 16 clips each | `shared/data_prep/ddd_transcripts.py` → `data/d_agent/ddd_transcripts.parquet` |
| DDD text vs. eval | No eval CER sentence occurs in DDD (0/640; 1 short phrase inside a longer DDD sentence), so the CER model (trained on DDD) has not memorized our eval sentences | `shared/sets/LEAKAGE_AUDIT.md` §E |
| iAny | Unchanged since 2026-07-19 (same 5,629 clips, 79 speakers). All 48 labelled adults with ≥ 13 clips are already in eval_v1. One speaker (`s-12198e9d`) has `age_band` 16to18 on 85 clips and empty on 1 (held either way) | HF API, `metadata.csv` |
| iAny-trained models | iAny's card links `whisper-base-khmer`, trained on iAny. We do not use it; no model trained on iAny may measure iAny | [dataset card](https://huggingface.co/datasets/sengtha/iany-khmer-voice) |

### G2. New candidates (HF search for `khmer`, `cambodia(n)`, `khm` + `language:km`, audio only, 2026-10-07)
Nothing Khmer with audio was **created** on HF after 2026-10-02. Newly vetted (older uploads not in §A–E):

| Dataset | Size / speakers | Licence / access | Overlap | Usable role |
|---|---|---|---|---|
| **[NTQAI/nxkmer-tts-450](https://huggingface.co/datasets/NTQAI/nxkmer-tts-450)** (created 2026-08-28, updated 2026-10-05) | 101,716 recordings, **456 h, 38 speakers** with a `speaker` column; 48 kHz lossless; train 38 spk / val 10 / test 10 | CC-BY-4.0 per card; **gated** (automatic approval, needs the user's HF login). Card says "published train, validation, and test assignments and transcript text are preserved", i.e. a **re-upload of an earlier corpus whose source, consent and paper are not named** (citation section empty) [verify] | unknown until downloaded: check ECAPA vs. SLR42/iAny/DDD speakers and text vs. DDD | **Potentially the biggest gain:** + up to 38 speakers for eval_v2 (EER + CER: not in Qwen3-ASR's training) or a Khmer attacker/target pool. **Blocked on** (a) provenance + consent [verify], (b) the user requesting access. TTS-style read speech, likely studio |
| **Common Voice 26.0 `km`** ([Mozilla Data Collective](https://datacollective.mozillafoundation.org/); seen via the mirror [Peacockery/common-voice-scripted-speech-26](https://huggingface.co/datasets/Peacockery/common-voice-scripted-speech-26)) | 704 clips, 0.94 h, **10 contributors** (`client_id`); validated 150 clips / 8 contributors; 4 contributors with ≥ 45 clips, 6 with ≥ 10; **no gender labels**, some age | CC0-1.0. CV's terms ask users not to try to identify speakers [verify current MDC terms]; use the official MDC download, not the mirror | none expected | Small: ≤ 6 extra eval speakers (gender would have to be measured, as in D1), mostly unvalidated clips. Low priority |
| [hr16/LibriSEA](https://huggingface.co/datasets/hr16/LibriSEA) | Bible audiobooks, diarized per chapter; **Khmer = "TODO"** (only Vietnamese/Slovak files) | CC-BY-SA-4.0 | — | none yet (re-check later) |
| [Blaze-2/khmer-podcasts-asr](https://huggingface.co/datasets/Blaze-2/khmer-podcasts-asr) | 157,590 segments, 343 h, VTV5 / Cần Thơ Khmer-language TV (Vietnam), pseudo-labels, no speaker IDs | licence `other`, gated (manual); broadcast/YouTube-derived | — | **none** (no IDs, scraped broadcast: excluded by our no-scraping rule) |
| [phonsobon/khmer-asr-compare-eval](https://huggingface.co/datasets/phonsobon/khmer-asr-compare-eval) | 287 clips (voice-over, gov, code-switch), no IDs | no licence, gated | — | none |
| [Darayut/khmer-asr-bench](https://huggingface.co/datasets/Darayut/khmer-asr-bench), [shunyalabs/khmer-speech-dataset](https://huggingface.co/datasets/shunyalabs/khmer-speech-dataset) | 771-clip test split = FLEURS km test size; no IDs | — | likely FLEURS-derived [verify] | none |
| [Sophy15-St/khmer-speech-dataset](https://huggingface.co/datasets/Sophy15-St/khmer-speech-dataset), sobonphon/…, phonsobon/khmer-speech-dataset | 450,396 rows, DDD columns | CC-BY-SA-4.0 | **DDD mirrors** | none (never eval: CER model trained on DDD) |
| phonsobon/openslr42-khmer-male, sethartykun/khmer-tts-slr42-subset, deepdml/openslr42-khmer-tts | SLR42 | CC-BY-SA-4.0 | **SLR42 mirrors** | none |
| manhp/khmer-yt-voice-dataset, sarulab yodas2 `km000`, WorldSpeech `kh_km` | YouTube / radio | various | — | none (scraped; our rule) |

`byumatrixlab/cohp-asr` (§A2) is unchanged: interview-level IDs only, CC-BY-NC-SA, sensitive testimony; still "pseudo-speakers via diarization" at best, not clean eval. **Paid / restricted** sources (§E) unchanged.

### G3. Consequence for more evaluation speakers (D3)
Open, consented, speaker-labelled Khmer adults are exhausted at **64** (eval_v1). Growth paths, in order of size: (1) **nxkmer-tts-450** (+ up to 38) if provenance/consent check out and the user requests access; (2) **iAny 16–18** (+ 18 with ≥ 13 clips: 12 F / 6 M) if the advisor allows minors (H3); (3) own recordings (H4/D6); (4) Common Voice km (+ ≤ 6, unvalidated, no gender). Details and CI effect: `shared/sets/EVAL_V2_PROPOSAL.md`.
