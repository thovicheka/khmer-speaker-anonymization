# `scraping/`: Khmer speech from public videos (`scraped_v1`)

The second source of our own dataset, next to the recording website (`collection/`). The goal is the same:
**50 women + 50 men for now (the leader's first goal, 2026-11-04; later up to 100 + 100), 1–2 h each**. The audio comes from people who already talk a lot in public
videos: podcast hosts, vloggers, teachers, news presenters. Each person's speech is collected from many videos
into one speaker. Every clip keeps the exact place it came from: the video URL, the second inside the video, the
channel, the upload date and the licence.

**Rules (agreed with the advisor, 2026-11-04):** the audio stays private (R2 only, never in git or on a public site);
we may publish only `clips.csv` without the `path` column (URLs, timestamps, pseudonymous speaker IDs), as VoxCeleb
does; prefer Creative Commons videos (`cc_only=1`) and public figures; remove a person on request
(`review.py --reject`, re-export); no real names in our files, just `S0001`-style IDs.

## Fully automatic mode (no team input needed)

```bash
P=.venvs/scraping/bin/python
$P -m scraping.auto                     # finds speakers on YouTube by itself and collects until 50 F + 50 M are done
.venvs/scraping/bin/uvicorn scraping.dashboard:app --host 127.0.0.1 --port 8766   # live progress website
touch data/scraped_v1/STOP              # stop the loop cleanly
```

`find_sources.py` searches YouTube with the topics in `queries.txt`, keeps channels with many long Khmer videos, then
listens to 3 short samples per channel: Khmer speech (VoxLingua107 language ID), one and the same main voice in every
sample (ECAPA), gender from the voice pitch (F0 < 165 Hz man, > 190 Hz woman, in between or > 300 Hz skipped) and not
a voice we already have. Good channels become new rows in `sources.csv`. `auto.py` then runs the steps below round
after round, drops speakers who cannot reach 1 h and finds replacements. First test (2026-11-04, 5 channels from 3
searches): 3 accepted (all men), 2 skipped as gender unclear (F0 189-190 Hz). About 45 s per channel checked.
Teammates' listening (step 6) is optional in this mode but recommended for a sample of speakers.

**Dashboard** (`dashboard.py`, port 8766). One page per question, with the same header (what the loop did last, loop
running or not, a light/dark switch remembered on each device) and menu on every page: **Overview** (`/`, women/men
done vs the goal, hours kept, the 8 steps, progress over time), **Speakers** (`/speakers`, filter by gender, state, ID or
channel; each speaker opens `/speaker/<id>`: every clip the pipeline judged, filtered by verdict and video, sorted by
time or similarity, "least similar first" finds mistakes quickly, 50 per page, transcript, link to the second in the
source video, play one after another), **Channels checked** (`/channels`, every channel listened to and the most common
rejection reasons), **Machine & backup** (`/system`, CPU, memory, disk, the R2 backup and the live log) and **Full logs**
(`/logs`, `auto.log` and `backup.log` with a search box). Four report pages share their facts (`static/history-data.js`): **Results** (`/results`, totals, when 1/10/25/40/50 women and men were complete, speakers and hours over time), **History** (`/history`, timeline of versions, goals and problems; dashboard versions), **Architecture** (`/architecture`, the 5 versions v0–v4 with a diagram each) and **Speed & timing** (`/timing`, speed bars and how long every operation took). **Evaluate** (`/evaluate`, team leader 2026-11-06) is the only page that changes data: (1) *Check speakers*: the list shows all speakers by default, each with the hours of speech the pipeline kept (team leader, 2026-11-07). A speaker not checked yet: listen to 6 clips (random ones from different videos + the 2 least similar), tick "one person / right gender, adult / real human voice", then Confirm, Reject (with a reason; removed from the next export, audio kept), switch the gender, or Undo. A confirmed speaker gets an "Evaluate this speaker's clips →" button. (2) *Evaluate clips* (team leader, 2026-11-07): only confirmed speakers, least checked first, each with hours kept and a progress bar (✓ usable, ✗ rejected). One speaker at a time: a progress line, then the clip player (audio, 0.75×/1× speed, ASR text, a box for what is said; ◀ Previous, **✓ Text is right: save & next** (saves the text into `transcript_human`, marks the clip usable), Skip, Play again; one-click reject reasons (another voice, two people, music or noise, mostly English, cut off, AI voice, or your own) that set `human_ok=0`: left out of the next export and of transcription, the next kept clip takes its place in the 2.5 h, audio kept; Next not checked; Undo; keys Ctrl+Enter / Ctrl+↑ / Ctrl+↓ / Esc), then Total audio, About this speaker (editable: gender, age group, accent/region, speaking style, audio quality, note; hours, channel and voice print are measured so not editable) and All clips (✓ / ✗ / ○ per clip, filter, 60 per page). It opens on the first clip not checked yet; `#clips/S0010` links straight to a speaker. (3) *Scores & log*: speakers checked, human transcripts, **CER of the ASR against the human text** (only on clips a person wrote; `shared/eval/scoring.py` normalisation), per speaker, and every edit with the editor's name. Editing is open to anyone with the dashboard token for now; setting `SCRAPE_EDIT_PASSWORD` in `.env` later makes edits ask for a second password. Shared look and header: `static/common.css`, `static/common.js`. **Who sees what (team leader, 2026-11-06):** from a Tailscale device, everything with no login (`SCRAPE_TAILNET_NO_LOGIN=0` turns that off). Through the public link (Tailscale Funnel, `https://vicheese.tailf7f350.ts.net:8443`) or from anywhere else: Overview, Results, History, Architecture and Speed & timing are open (numbers, charts, diagrams); Speakers, speaker pages, Channels checked, Machine & backup, Full logs and Evaluate (real voices, channel names, log text, edits) ask once for the token (🔒 in the menu). The audio is never served without a login or a tailnet address. Light theme by default; the switch is remembered per device. Token: `.env`
`SCRAPE_DASHBOARD_TOKEN`, or the generated `data/scraped_v1/dashboard_token`.

**On the Kali box** (no GPU): install CPU torch first so pip does not pull the CUDA libraries:
`.venvs/scraping/bin/pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu`,
then `-r scraping/requirements.txt`; `sudo apt install ffmpeg` and a JS runtime for YouTube (deno or node).

## How it works (7 steps, each one a command)

![Workflow and architecture](docs/workflow_architecture.png)
(editable source: `docs/workflow_architecture.svg`)

```
sources.csv ──1 discover──► list of videos ──2 download──► raw/*.wav + where it came from (*.json)
   ──3 segment──► 2–15 s speech pieces + a voice print for each ──4 link──► "is this our speaker?" per piece
   ──5 transcribe──► Qwen3-ASR text (+ teammates correct a sample) ──6 review──► teammates listen and confirm
   ──7 export_manifest──► clips/<speaker>/*.wav, clips.csv, speakers.csv, videos.csv
```

| Step | What it does | Where to run |
|---|---|---|
| 1 `discover` | Lists the videos of each channel, playlist or video in `sources.csv`. Skips Shorts, videos under 2 min and over 3 h | anywhere (lab server OK) |
| 2 `download` | Downloads the audio with yt-dlp, converts it to 16 kHz mono WAV, saves the video's details (URL, channel, date, licence). Stops for each speaker at **3 h of raw audio at most** (`SCRAPE_RAW_MAX_HOURS`, team leader 2026-11-05; a video that would go over is skipped); a speaker with < 1 h kept from it is dropped and replaced | anywhere (lab server OK) |
| 3 `segment` | Silero VAD finds the speech and cuts it into 2–15 s pieces. ECAPA (the same model as our attacker) makes a voice print of each piece | Mac or Modal (models) |
| 4 `link` | Finds the speaker's voice and keeps only the pieces that match it (see below). Warns if two speaker IDs sound like the same person | Mac (fast, numpy only) |
| 5 `transcribe` | Qwen3-ASR-0.6B-Khmer writes the text of each kept piece. `--sheet-out` / `--sheet-in` let a teammate correct a sample | Mac or Modal (models) |
| 6 `review` | Builds web pages where a teammate listens to each speaker's clips and confirms: one person, right gender | Mac (open the HTML file) |
| 7 `export_manifest` | Cuts the final clips (at most **2.5 h per speaker**, `SCRAPE_KEPT_MAX_HOURS`, taken in turn from every video) and writes the tables | Mac |

**Finding the speaker's voice (step 4).** In one video, the pieces are grouped by voice; the biggest group is the
video's main voice (it must hold at least 40 % of the speech). Across videos, the main voice that agrees best with
the others becomes the speaker's voice print. Then every piece whose voice print is close enough (cosine ≥ 0.70,
`SCRAPE_SIM_THRESHOLD`; team leader 2026-11-06, was 0.55) is kept. Measured at the switch: 0.70 instead of 0.55
removes 21.2 of 223.9 h kept (9.5 %), and 5 women and 1 man fall below 1 h (they get more videos or are replaced). The voice print is recomputed from the kept pieces once and the pieces are checked again. For channels with two
or more hosts, write an **enrolment clip** in `sources.csv`: one video plus start and end seconds (at least 10 s)
where only that person talks. The pipeline then uses that clip instead of guessing.

## Run it

```bash
brew install ffmpeg deno                       # deno: YouTube needs a JavaScript runtime for yt-dlp
python3 -m venv .venvs/scraping && .venvs/scraping/bin/pip install -r scraping/requirements.txt
.venvs/scraping/bin/python -m pytest scraping/tests -q      # no network, no models

# fill data/scraped_v1/sources.csv (see scraping/sources.example.csv), or let find_sources.py do it, then:
P=.venvs/scraping/bin/python
$P -m scraping.discover
$P -m scraping.download --dry-run              # what would be downloaded
$P -m scraping.download                        # all speakers; or --speaker S0001 --max-videos 3
$P -m scraping.segment
$P -m scraping.link
$P -m scraping.download                        # again: speakers still short of 2 h get more videos
$P -m scraping.segment && $P -m scraping.link
$P -m scraping.transcribe                      # slow on CPU: see "Costs"
$P -m scraping.review                          # open data/scraped_v1/review/index.html
$P -m scraping.review --verify S0001 --by <your name>
$P -m scraping.export_manifest
rclone copy data/scraped_v1 r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/scraped_v1   # copy, never sync
```

All steps can be run again safely: each one only does what is not done yet. Settings are in `.env`
(`SCRAPE_*`, see `scraping/config.py`).

## `sources.csv`: one row = one channel, playlist or video for one person

| column | meaning |
|---|---|
| `source_id` | unique name of this row, e.g. `S0001-a` |
| `speaker_id` | the person: `S0001`, `S0002`, … The same person on YouTube and TikTok = two rows, one `speaker_id` |
| `gender` | `f` or `m` (checked again by ear in step 6) |
| `url` | a channel's videos tab (`https://www.youtube.com/@name/videos`), a playlist, one video, or a TikTok or Facebook page |
| `cc_only` | `1` = download only videos marked Creative Commons |
| `max_videos` | look at only the first N videos of this source (empty = all) |
| `enroll_url`, `enroll_start_s`, `enroll_end_s` | optional enrolment clip (see above) |
| `notes` | anything useful for teammates. **No real names** |

**Choosing people.** One person who talks alone, in many long videos, is ideal: a one-host podcast, a teacher's
lessons, a vlogger. Avoid channels where the voice changes every video (news channels with many presenters), dubbed
or TTS voices, music, and anyone who may be under 18. Women will be harder to find than men: track the count.

## What one test gave (2026-11-04)

One real 25-min Khmer podcast episode (one host, from a YouTube search; used only to test the code, then deleted):
download 14 s; segment 31 s (164 pieces, 24.6 min of speech = 96 % of the video); link: all 164 pieces kept as the
host (cosine 0.75–0.97); Qwen3-ASR wrote readable Khmer for 16 pieces in 2 min 22 s on CPU, model loading included;
review page and export worked. One video and one speaker are not a measurement of how well the pipeline separates
speakers in harder videos: the first batch of real sources is that test.

## Costs and sizes [estimate]

- Raw audio ~115 MB per hour, so 3 h × 200 speakers ≈ 70 GB if nothing is deleted. Keep `raw/` only until
  `export_manifest` has cut the clips, then delete it locally (R2 keeps a copy). The lab server (55 GB free) can
  download a batch at a time.
- Segmenting is fast (~30 s per 25 min of audio on the M3 Pro). **Transcribing is the slow step**: on the Mac's CPU,
  plan for hundreds of hours of computing for 400 h of speech. Run the full set on Modal (CUDA) or overnight in
  batches with `--speaker`.

**No AI voices (`synthetic.py`, team leader 2026-11-05).** Many Khmer channels (movie recaps, Chinese-drama
retellings, stories) are read by a free text-to-speech voice, not a person. We make our own samples of the Khmer TTS
voices anyone can use for free (Microsoft Sreymom and Piseth at 3 speeds × 3 pitches, Google Translate, Meta MMS) and
compare voice prints. A channel is rejected when its voice is within cosine 0.80 of one of them
(`SCRAPE_AI_VOICE_SIM`), or when its name says AI / TTS. Measured on the first 92 channels listened to: 17 voice
prints scored 0.81–0.96 (all drama/recap channels), every other one ≤ 0.73. One AI voice had become speaker S0015
(now rejected). `python -m scraping.synthetic check` lists matches; `--apply` rejects them; the loop runs it after
every `link`.

## Transcribing on a GPU (`asr_pack.py`, `modal_asr.py`, `asr_import.py`, team leader 2026-11-06)

Kali's CPU writes about 170 transcripts an hour while the other lanes run (measured 2026-11-05: 21–66 min per 200
pieces), which is weeks for the backlog. So the backlog goes to rented GPUs on Modal, from Kali, in three commands:

```bash
P=.venvs/scraping/bin/python; M=~/.venvs/modal/bin/modal       # Modal's tool lives in its own small venv
$P -m scraping.asr_pack build --run 2026-11-06                 # cut + pack the pieces (FLAC, ~2,000 per pack), copy to R2
$M run scraping/modal_asr.py --run 2026-11-06                  # smoke test: pack 0 (500 pieces, 100 already done by Kali)
$P -m scraping.asr_import --run 2026-11-06 --compare-only      # GPU text vs Kali text on those 100: must be (nearly) equal
$M run scraping/modal_asr.py --run 2026-11-06 --packs all      # prints the measured cost estimate, starts nothing
$M run --detach scraping/modal_asr.py --run 2026-11-06 --packs all --confirm   # the full run (paid: the leader starts it)
$P -m scraping.asr_import --run 2026-11-06                     # fill transcript_asr (empty ones only)
```

Same model and settings as on Kali (Qwen3-ASR-0.6B-Khmer, float32, max 256 new tokens). The audio only goes Kali → our
R2 → our own Modal containers. The text is stored with the model name tagged `@modal-<gpu>`. Kali's own `transcribe`
skips packed pieces until the run is imported. The Kali-vs-GPU comparison only checks that the GPU runs the model the
same way; it is **not** an accuracy number (that needs human transcripts).

**First real run (2026-11-06, measured):** 81,022 pieces in 42 packs (9.77 GB, packed and uploaded in 27 min);
Kali-vs-GPU on 100 pieces: 94 identical, 0.3 % of characters differ; 151.5 h of speech transcribed in 118.7 min on
4 L4 GPUs at once (Modal gave 4, not 8), about 15× real time per GPU; estimate printed before the run ≈ $9.77. The loop
keeps finding speakers, so pieces segmented after the packing need a new run (new `--run` name) or Kali's CPU.

## Backup to R2 (`backup_r2.py`)

The scraped audio must not live on one disk only (rule: "Kali + R2 copy"), and Modal jobs can only read data from R2.
`python -m scraping.backup_r2 run` copies, to `r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/scraped_v1/`:
the audio, provenance `.json` and voice prints of every finished video of a speaker who is not rejected, plus
`sources.csv`, `tts_refs/` and a safe snapshot of the database (`db/scraped.sqlite`). It never copies the dashboard
password, logs or half-downloaded files, and it **never deletes** anything in R2 (`rclone copy` only).

One-time setup on Kali:
1. Cloudflare → R2 → Manage API tokens → create a token with **Object Read & Write**, limited to the bucket
   `cloud-ai-lab` ("Apply to specific buckets only"). Put its endpoint, access key ID and secret into `.env` as
   `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` (`R2_BUCKET=cloud-ai-lab`). Never paste them anywhere else.
2. rclone: `sudo apt update && sudo apt install rclone`, or without sudo the official build in `~/.local/bin/rclone`
   (that is what Kali uses: Kali's package list had no rclone on 2026-11-05).
3. `python -m scraping.backup_r2 check` (read-only), then `python -m scraping.backup_r2 run --dry-run`, then `run`.
4. Nightly at 02:30: add `scraping/deploy/backup.cron` to your crontab (command inside the file). Log:
   `ksa-data/scraped_v1/backup.log`. Optional `SCRAPE_R2_BWLIMIT=4M` in `.env` limits the upload speed.

**Removing a person on request** now has two places: Kali (the local files and DB rows) and R2.
`python -m scraping.backup_r2 remove-speaker S0012` lists that speaker's R2 files; add `--yes` to delete them. The
database snapshot in R2 still contains their rows until the next nightly backup replaces it.

## Known limitations (write these in the data chapter)

1. **Speaker labels come from a voice model, not from consent forms.** The voice print and the "is this the same
   person" decision use ECAPA, the same family as our attacker. Clips ECAPA finds hard to match are dropped, so the
   kept clips are the *easy* ones for an attacker, and attack EER on this data may come out lower than on recorded
   data. Teammates' listening (step 6) is the check on mistakes; report its result.
2. **Transcripts are made by Qwen3-ASR, which is also our CER metric.** Never measure CER on clips without
   `transcript_human`. Qwen3-ASR was trained on DDD, not on these videos, so for the human-checked clips the CER is fair.
3. **Unknown recording conditions:** phone mics, music, rooms with echo. This differs from the read speech of
   `collection/`; keep the two sources apart in every table (`own_v1` vs `scraped_v1`).
4. **Gender is labelled by the team by ear.** We record it as the speaker's presented gender, not self-reported.
5. **Background music and laughter** are not removed (no source separation yet). Clips with a lot of music usually
   fail the voice match and are dropped. If too much is lost, add Demucs before step 3.
6. **The same person under two IDs** (two channels) would leak between train and test. `link` warns at cosine ≥ 0.75;
   listen to both before using either.
7. **AI voices we have no sample of** (paid voices, CapCut, ElevenLabs, a clone of a real person) are not caught by
   `synthetic.py`. Partly covered by the "same voice on two channels" rule and by the channel-name rule; the final
   check is a teammate listening (step 6). Ask reviewers: "does this sound like a real person?"
