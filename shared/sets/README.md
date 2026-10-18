# Shared Khmer sets (v1 built 2026-10-02 by AGENT-B; v2 frozen 2026-10-07 by AGENT-D)

> **Headline protocol since 2026-10-07 22:30 (LEAD, TASKS §6): `eval_v2` + `demo_v2` + `attacker_train_v2`.** v1 stays frozen as the reference appendix. v2 = v1 with the 16 SLR42 speakers relabelled **female** (`SLR42_GENDER.md`: the corpus paper's Table 1 + F0 + ECAPA) and the 20 SALT pool speakers removed from attacker training (`LEAKAGE_AUDIT.md` §B). Same speakers, utterances, `utt_id`s, audio paths, texts, splits and trial pairs as v1; no new speakers (H3 minors and nxkmer H9 stay open). Built by `shared/data_prep/build_v2.py --freeze`, which asserts that nothing but the intended change differs from v1; sha256 of every file in `eval_v2/MANIFEST.json` and `attacker_train_v2.MANIFEST.json`. **The gender source of truth is `eval_v2/speakers.csv` (and the `gender` column of every v2 file).**

Built by `shared/data_prep/build_sets.py` (deterministic, seed 2026). Audio lives in `data/khm/clips/` (gitignored). Rebuild it with the commands at the bottom. **These CSVs are versioned. Never edit them by hand.** A new protocol becomes `*_v2`.

All audio is **16 kHz mono 16-bit WAV**, leading/trailing silence trimmed, loudness-normalized to −25 dBFS active RMS (`shared/io.py`).

## Files

| File | Rows | What it is |
|---|---|---|
| `demo_v1.csv` | 20 clips | Listening set for the website: 10 **adult** speakers (5 M / 5 F), 2 clips each, 3–8 s. The iAny speakers mostly read the **same two sentences** (`news-01`, `news-07`), so listeners can compare voices directly. Demo clips are **not** in the eval set, but all 10 demo speakers are eval **test** speakers |
| `eval_v1/utts.csv` | 832 utts (50 min) | **Everything a system must anonymize for evaluation.** Columns `utt_id, speaker, gender, dataset, text, path, split, role, sentence_id, duration`. `role` = `enroll` (3 per speaker) or `trial` (10 per speaker) |
| `eval_v1/speakers.csv` | 64 speakers | Evaluation speakers and their split |
| `eval_v1/trials_{dev,test}.csv` | 4,410 / 18,490 | Every trial utterance × every enrollment speaker of the same split. `label` = target/nontarget, `same_gender`, `gender` (= `mixed` for cross-gender pairs) |
| `eval_v1/cer_{dev,test}.csv` | 210 / 430 | Utterances scored for CER (= the trial utterances) |
| `roles.csv` | 116 speakers | Every known Khmer speaker and its role. **Roles are disjoint**. Frozen with the v1 gender labels (SLR42 `male`); use `eval_v2/speakers.csv` for gender |
| **`eval_v2/`** (`utts`, `speakers`, `trials_{dev,test}`, `cer_{dev,test}`, `MANIFEST.json`) | 832 utts, 64 speakers | **Headline eval set (v2-labels).** Identical to `eval_v1/` except `gender` of the 16 SLR42 speakers (208 utts) → `female`, and the trial lists' `same_gender` / `gender` recomputed. Speakers dev 8 M / 13 F, test **15 M / 28 F**. Same-gender trials: dev 2,330 (210 targets), test **10,090** (430 targets) |
| **`demo_v2.csv`** | 20 clips | `demo_v1.csv` with the 6 SLR42 clips relabelled female → 2 M / 8 F speakers. Same files |
| **`attacker_train_v2.csv`** (+ `attacker_train_v2.MANIFEST.json`) | 1,405 clips | **Headline attacker set (E1):** `attacker_train_v1` minus the 20 LibriSpeech speakers of SALT's target pool → 231 speakers (118 M / 113 F), same audio in `data/attacker/libri100/`. Kept rows identical to v1 |
| `attacker_train_v1.csv` | 1,530 clips | B7 attacker training (English, not Khmer): LibriSpeech train-clean-100, 251 speakers (125 F / 126 M), 6 clips each, ≤ 6 s, 2.53 h. Built by `shared/data_prep/build_attacker_set.py`; audio in `data/attacker/libri100/` |
| `slr42_gender_evidence.csv` | 81 speakers | **D1 evidence** (AGENT-D, 2026-10-07): per-speaker median F0, ECAPA p(female) and 5 nearest known-gender speakers for the 16 SLR42 speakers and the 65 references (iAny adults + DDD pool). Written by `shared/data_prep/slr42_gender_evidence.py`. **All 16 SLR42 speakers measure as female**, and the corpus paper says female too ([Sodimana et al. 2018, Table 1](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf)); write-up and impact on trials/targets: `SLR42_GENDER.md`. **As a label map, use only the 16 `dataset == "slr42"` rows:** the iAny/DDD rows are validation references, 6 of them with verdict `conflict` |
| `CORPUS_CONFOUND.md` / `.json` | report | **D7** (AGENT-D, 2026-10-07): SLR42 ↔ iAny channel effect on the trials; EER with and without cross-corpus non-targets for every evaluated system, under v1 and corrected labels (indicative). Written by `shared/data_prep/corpus_confound.py` |
| `slr42_gender_check.csv` | 16 speakers | **Listening check** of the SLR42 `male` labels (AGENT-P measured female-range F0, TASKS §6): one clip per SLR42 eval speaker (its first enrollment utt), the current label, AGENT-P's committed F0 where one exists, and the listener's answer. Filled on the Mac with `python3 shared/data_prep/gender_check.py`; `--summary` prints the agreement. **eval_v1 stays frozen: if labels change, build `eval_v2`** (research/06 Limitations) |

`slr42_gender_check.csv` is the only file here that changes after the build: `gender_check.py` writes the listener's answers into it (H6, now a confirmation). `eval_v1/`, `eval_v2/`, both demo and both attacker sets, and `roles.csv` are frozen.

**Running a system on v2:** `python -m shared.batch --sets demo_v2,eval_v2` (names resolve via `shared.io.read_manifest`). v2 keeps v1's `utt_id`s, so the outputs go to the same `results/<id>/audio|eval_audio/` files: gender-**independent** systems need no new audio (the harness re-scores them from caches); gender-**dependent** systems are re-run under a **new system id**, never with `--overwrite` on a v1 system.

## Evaluation speakers

| Split | SLR42 (male) | iAny male | iAny female | Total | Same-gender trials (target / non-target) |
|---|---|---|---|---|---|
| dev | 5 | 8 | 8 | **21** | 2,330 (210 / 2,120) |
| test | 11 | 15 | 17 | **43** | 9,650 (430 / 9,220) |

Use **dev** to choose settings (e.g. McAdams α, the k of kNN-VC). Report **test**. Never tune on test.

## Sources and decisions (with evidence)

| Source | Use | Evidence / reason |
|---|---|---|
| [OpenSLR 42](https://www.openslr.org/42/) via the HF mirror [djsamseng/openslr-khmer-tts-asr](https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr) (sample-identical to the official zip, checked 2026-10-07), CC-BY-SA-4.0 | 16 speakers, eval | Labelled **male** because OpenSLR distributes only `km_kh_male.zip` (checked 2026-10-02). **⚠ 2026-10-07 (D1): F0 + ECAPA say all 16 are female, and so does the corpus paper** ([Sodimana et al. 2018, Table 1](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf); `SLR42_GENDER.md`); listening check H6 pending; v1 keeps the `male` label (frozen). 48 kHz FLAC → 16 kHz. Text is word-segmented with spaces, which CER ignores |
| [sengtha/iany-khmer-voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice), CC-BY-SA-4.0 | 48 adult speakers, eval | Only speakers labelled `age_band=adult` **and** with a known gender. Every speaker reads the same 86 sentences. Enrollment and trial sentences come from one global seeded order, so most speakers share the same enrollment sentences and the same trial sentences (text-controlled trials). Clips < 2 s are skipped, so a few speakers use later sentences |
| iAny `16to18` (21 IDs) and unknown age or gender (6 IDs) | **held, unused** | Minors question for the advisor (TASKS H3). Not used for anything until answered |
| iAny adults with < 13 usable clips (4 IDs) | unused | too little data for enrollment + 10 trials |
| [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) | **Khmer target pool only** (B1) | Qwen3-ASR-Khmer was trained on DDD ([model card](https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer)), so DDD can never be used for CER. DDD is therefore kept out of evaluation entirely, which keeps every eval utterance CER-capable. `speaker_metadata.xlsx` lists **21** adult speakers (11 F / 10 M, aged 18–66), not the 12 noted earlier; how many actually appear in the audio shards is [verify] in B1. *This changes research/04 §F (which put 6 DDD speakers in eval)* |
| English (LibriSpeech / LibriTTS) | attacker training (B7), English target pool (A2) | not in `roles.csv`; standard VPC data |

**CER on SLR42 / iAny is not inflated by ASR training data.** The Qwen3-ASR-Khmer card lists only DDD as training data. Its "out-of-domain" test set has 2,906 clips, the exact size of SLR42, so SLR42 was most likely its OOD test set (CER 7.91%) [verify with the author]. iAny is not mentioned.

**Duplicate-person check** (iAny IDs are per device, so one person could appear twice). On original audio, compare split-half ECAPA speaker models (odd vs. even utterances). Same speaker: min 0.787, mean 0.918. Different IDs of the same gender: mean 0.326, max 0.748 (`s-94b9b65e` / `s-f11e92b1`). No cross-ID pair reaches the lowest same-speaker value, so there is no evidence of duplicates.

## Roles (`roles.csv`)

| Role | Speakers |
|---|---|
| `eval_dev` / `eval_test` | 21 / 43 (SLR42 + iAny adults) |
| `target_pool_km` | 21 DDD speakers (B1 Khmer target pool) |
| `held_pending_advisor` | 27 iAny (minors / unknown age or gender) |
| `unused` | 4 iAny (too few clips) |
| attacker training | English LibriSpeech **train-clean-100** subset, 251 speakers (`attacker_train_v1.csv`, B7; VPC uses train-clean-360); **231 in `attacker_train_v2.csv`** (headline, SALT pool removed). Khmer additions (e.g. COHP pseudo-speakers) would be a v2. Must stay disjoint from all rows above |

## Rebuild from scratch
```bash
python3 -m venv .venvs/eval && .venvs/eval/bin/pip install -r shared/eval/requirements.txt
# raw data (~1.7 GB) → data/raw/
.venvs/eval/bin/python -c "from huggingface_hub import snapshot_download as s; s('djsamseng/openslr-khmer-tts-asr', repo_type='dataset', local_dir='data/raw/slr42_hf'); s('sengtha/iany-khmer-voice', repo_type='dataset', local_dir='data/raw/iany')"
mkdir -p data/raw/ddd && curl -L -o data/raw/ddd/speaker_metadata.xlsx https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset/resolve/main/speaker_metadata.xlsx
.venvs/eval/bin/python -m shared.data_prep.build_sets
# B7 attacker set (~40 min, network): needs data/a_agent/LibriSpeech/SPEAKERS.TXT (AGENT-A's LibriSpeech copy) for genders
.venvs/eval/bin/python -m shared.data_prep.build_attacker_set
# v2 sets (seconds; derived from the frozen v1 files; without --freeze they go to data/d_agent/staging/)
.venvs/eval/bin/python -m shared.data_prep.build_v2 eval-labels --freeze
.venvs/eval/bin/python -m shared.data_prep.build_v2 attacker --freeze
```

## License and attribution
SLR42: © Google, CC-BY-SA-4.0 (cite Sodimana et al., SLTU 2018, [doi:10.21437/SLTU.2018-14](http://dx.doi.org/10.21437/SLTU.2018-14); OpenSLR's BibTeX key is `kjartansson-etal-tts-sltu2018`, but Sodimana is the first author). iAny Khmer Voice: E-KHMER Technology Co., Ltd, CC-BY-SA-4.0 (contributors listed in its `CREDITS.md`). Derived audio (including anonymized versions) must stay **CC-BY-SA-4.0 with attribution**.
