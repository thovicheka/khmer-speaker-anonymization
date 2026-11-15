# How our data is stored

This page explains **where** each kind of data lives and **in what form**: the folders, the file formats and why we chose them. It covers the whole path: raw video audio → scraped clips → quality-checked datasets → evaluation results.
Related pages: `cloud/README.md` (the cloud lab and the R2 layout), `cloud/DATA_MANIFEST.md` (the public corpora and model files under `data/`), `scraping/README.md` (how the scraping pipeline works).

Numbers on this page were measured on Kali on 2026-11-14.

## 1. The big picture

| Rule | Why |
|---|---|
| **Big or private audio goes to R2**, the lab's cloud storage (bucket `cloud-ai-lab`, prefix `khmer-speaker-anonymization/`) | Audio is too big for git, and the scraped voices are real people: they must stay private |
| **Kali's disk (`/srv/storage/ksa-data/`) is the working copy** | The pipeline and the evaluations read and write here; R2 is the backup |
| **Small numbers and code go to git** (GitHub `thovicheka/khmer-speaker-anonymization`) | `results/<system>/metrics.json` is the only official source of a number |
| **W&B keeps a copy of each system's numbers and demo clips** | So the team and the advisor can look at results without the server |
| **`rclone copy` only**, never `rclone sync` or `delete` on real data | `copy` only adds files, so a mistake can never erase the backup |

## 2. Raw data: the downloaded videos

```
raw/youtube/
  youtube_KLlcdNp1m5A.wav     ← the whole video's audio
  youtube_KLlcdNp1m5A.json    ← where it came from
```

- **`.wav`**: 16 kHz, mono, 16-bit PCM, one file per video. It's converted right after download because every model we use expects 16 kHz mono.
- **`.json`**: the video's details from yt-dlp: URL, title, channel, upload date, licence, length. This is how every clip can be traced back to its source.
- **Why we keep it:** so the clips can be cut again (other lengths, other rules) without downloading again.

## 3. Working data: what the pipeline uses while it runs

| What | Stored as | Why |
|---|---|---|
| The pipeline's memory | **One SQLite database** (`scraped.sqlite`) | One file, no server to run, and safe to copy as a snapshot |
| Voice prints | **NumPy `.npy`** in `emb/`, one file per video (one row of 192 numbers per speech piece, `float32`) | Fast to load and compare with numpy |
| Transcription jobs | **`.tar` packs** of `.flac` clips in `asr/<run>/packs/` (about 2,000 pieces each); results in `asr/<run>/out/` as `.csv` + `.json` | One pack is uploaded to a GPU (Modal) in one go instead of 2,000 small files; FLAC is lossless and smaller than WAV |

**Tables in the database:**

| Table | One row per | Holds |
|---|---|---|
| `sources` | channel or video we chose | URL, speaker, optional enrolment clip |
| `videos` | video | URL, title, channel, date, licence |
| `segments` | 2–15 s speech piece | start and end second in the video, loudness, voice similarity `sim`, kept or dropped, transcript |
| `speakers` | speaker | voice print, gender, review status, who checked it |
| `events` | thing that happened | time, step, message (the pipeline's log) |

**A segment is only a pair of times in the database until export.** The audio isn't cut into files until then, which saves a lot of disk space.

## 4. Exported datasets (`scraped_v1`, `chosen_v1`)

```
chosen_v1/
  clips/C001/youtube_hJXirFNq5yw_00001.wav   ← one 2–15 s clip (16 kHz mono WAV)
  clips.csv        ← one row per clip
  speakers.csv     ← one row per speaker
  videos.csv       ← one row per video
  raw/  emb/  asr/  scraped.sqlite           ← the data from §2 and §3
```

- **`clips/<speaker>/<video>_<number>.wav`**: one folder per speaker. The file name says which video the clip came from and which piece it is.
- **`clips.csv`**: clip ID, speaker, gender, path, length, machine transcript (`transcript_asr` and the model used), human transcript (if a teammate wrote one), voice similarity, a link to the exact second in the video (`…watch?v=…&t=191s`), channel, date, licence.
- **`speakers.csv`**: ID, gender, hours, numbers of clips, videos and channels, who checked them, age group, accent, speaking style.
- **`videos.csv`**: URL, title, channel, upload date, licence, download time.
- Plain CSV, so it opens in Excel, Python (pandas) or any other tool.

| Dataset | What it is | Speakers | Hours | Clips |
|---|---|---|---|---|
| `scraped_v1` | found automatically on YouTube | 100 (50 F, 50 M) | 207.4 | 108,066 |
| `chosen_v1` | 30 channels chosen by the team | 29 (15 F, 14 M) | 100.1 | 57,260 |

## 5. Quality-checked datasets (`scraped_auto_v1`, `chosen_auto_v1`)

Built from an export by `scraping/auto_qc.py` + `scraping/build_auto_dataset.py`. **No person has listened to these clips.**

```
chosen_auto_v1/
  clips/C001/*.wav     ← hard links to the same audio as source/ (no extra disk space)
  manifest.csv         ← one row per kept clip: split (train/dev/test), tier (A/B), quality scores
  speakers.csv         ← each speaker kept or dropped, and why
  rejects.csv          ← each clip thrown out, and why
  summary.json         ← totals and the thresholds used
  DATASET_CARD.md      ← plain-language description
  SHA256SUMS           ← a fingerprint of every clip
  qc/  qc_fast/        ← raw quality scores per speaker (.csv + .npy)
  source/              ← frozen copy of the export it was built from
```

- **`manifest.csv`** is the file to train from. Tier A = clean; Tier B = usable, a bit noisy. Splits are by speaker, so no speaker is in both train and test.
- **Hard links**: one audio file with two names, so building the dataset doesn't double the disk space.
- **`SHA256SUMS`**: proves later that no clip has changed.
- **`source/`**: the original export is never changed; the auto dataset works on its own copy.

| Dataset | Speakers kept | Clips | Tier A | Tier B |
|---|---|---|---|---|
| `scraped_auto_v1` | 67 of 100 (36 F, 31 M) | 68,288 | 102.89 h | 29.79 h |
| `chosen_auto_v1` | 23 of 29 (13 F, 10 M) | 44,267 | 61.82 h | 11.87 h |

The scraped datasets are for **building and training** systems (target voices, fine-tuning), never for scoring them.

## 6. Evaluation data

**The test set**: every system is scored on the same fixed set, `eval_v2` (SLR42 + iAny, 43 test speakers, 16 kHz WAV plus lists of utterances and speakers). It lives in `data/` in a working copy and on R2 under `datasets/khm/`.

**For each system tested:**

| What | Format | Where |
|---|---|---|
| Anonymized audio (832 files) | WAV | R2 `runs/<system>/eval_audio/` |
| Saved scores (cache): speaker embeddings, the trained attacker `asv_semi.pt`, features | `.json`, `.pt` (PyTorch) | Kali `eval_caches/<system>/eval_cache/`; R2 `runs/eval_caches_kali/` and the zip in `runs/<system>/` |
| **Final results** | `metrics.json` (EER under 3 attackers with 95% ranges, CER, UTMOS, ρF0, speakers, trials), `system.json` (system description), `run_log.json` (how it was run), `audio/` (20 demo clips) | **git**, `results/<system>/` |
| Trained models | `.pt` checkpoints (best + latest only) | R2 `checkpoints/<system>/` |

- The leaderboard (`shared/eval/reports/leaderboard.md`), the website and the thesis tables are all built from `metrics.json`.
- **The cache saves hours.** Rescoring B6 without it took about 3 hours on Kali, and paired comparisons need both systems' caches on one machine.

## 7. Where each layer lives

| Layer | Kali disk | R2 (backup) | git | W&B |
|---|---|---|---|---|
| Raw video audio + `.json` | yes | yes (inside the dataset folder) | no | no |
| Database, voice prints, ASR packs | yes | yes (folder + DB snapshot) | no | no |
| Exported clips + CSVs | yes | yes | no (private audio) | no |
| `_auto` datasets | yes | yes | no | no |
| Test set (`eval_v2`) | in `data/` | yes | lists only | no |
| System outputs (832 WAVs per system) | only while scoring | yes | no | no |
| Score caches | yes | yes | no | no |
| Trained models (`.pt`) | some | yes | no | no |
| `metrics.json`, 20 demo clips per system | yes | – | **yes** | yes (copy) |

**Sizes** (2026-11-14):

| Kali `/srv/storage/ksa-data/` | Size | R2 `datasets/…`, `runs/…`, `checkpoints/…` | Size |
|---|---|---|---|
| `scraped_v1` | 82 GB | `datasets/scraped_v1` | 54.3 GiB |
| `chosen_v1` | 41 GB | `datasets/chosen_v1` | 21.9 GiB |
| `scraped_auto_v1` | 23 GB | `datasets/scraped_auto_v1` | 14.3 GiB |
| `chosen_auto_v1` | 11 GB | `datasets/chosen_auto_v1` | 7.9 GiB |
| `eval_caches` | 186 MB | `runs/eval_caches_kali` | 0.18 GiB |
| | | `checkpoints/` | 1.0 GiB |

Kali's sizes are bigger. For the `_auto` datasets that's because the R2 copy leaves out `source/` and the logs. For `scraped_v1` and `chosen_v1` the reason hasn't been checked yet **[verify]**. Kali's `/srv/storage` disk was 67% full (85 GB free).

## 8. Privacy rules (agreed with the advisor, 2026-11-04)

- Scraped audio stays private: R2 and Kali only, never in git or on a public site.
- Speakers have IDs (`S0001`, `C001`), never real names.
- We may publish only `clips.csv` without the `path` column (URLs, timestamps, IDs), as VoxCeleb does.
- A person who asks is removed (`scraping/review.py --reject`, then export again).

## 9. Copying the data to another machine

*(To be written: the copy to the MacBook Air server.)*
