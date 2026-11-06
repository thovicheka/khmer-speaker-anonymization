# `collection/`: the recording website (own Khmer dataset, `own_v1`)

Volunteers open the site on a phone or laptop, give consent, get a pseudonymous code + PIN, and read Khmer sentences one
at a time. Each take is checked instantly (level, clipping, silence, noise, length) and later transcribed by Qwen3-ASR
to flag misreads for a re-read. Audio lands in `data/own_v1/raw/<code>/`, metadata in SQLite, exactly the layout in
`shared/data_prep/RECORDING_PROTOCOL.md` §5. Nothing here is in git except the code.

**Plan (2026-11-04, decided by the team leader):** 200 speakers, 100 women / 100 men, 1.5–2 h of accepted reading each
(`TARGET_MINUTES=100` by default, change in `.env`).

## 1. Run it (server: the home Kali box; dev: any machine)

```bash
python3 -m venv .venvs/collection && .venvs/collection/bin/pip install -r collection/requirements.txt
cp .env.example .env   # add: COLLECTION_DATA_DIR, COLLECTION_PRIVATE_DIR, ADMIN_TOKEN, TARGET_MINUTES, QC_CER_MAX
.venvs/collection/bin/python -m collection.scripts.import_sentences --seed-iany          # the 86 shared sentences
.venvs/collection/bin/python -m collection.scripts.import_sentences pool.csv --source "…" --license CC-BY-SA-4.0
.venvs/collection/bin/uvicorn collection.app.main:app --host 127.0.0.1 --port 8765
.venvs/collection/bin/python -m pytest collection/tests -q                                # synthetic audio only
```

Open `http://127.0.0.1:8765/` (speakers) and `/admin.html` (team; paste the admin token, it is in
`$COLLECTION_PRIVATE_DIR/admin_token` if you did not set `ADMIN_TOKEN`).

**QC worker** (Qwen3-ASR-0.6B-Khmer, CPU ≈ 1.2 s per clip on an M3 Pro; CUDA much faster), in the eval venv:

```bash
.venvs/eval/bin/python -m collection.worker.qc_worker            # loop; --once for a single pass
```

## 2. Public access (HTTPS is required for the microphone API)
Do **not** open router ports. Use a Cloudflare Tunnel (free) or Tailscale Funnel in front of `127.0.0.1:8765`:
`cloudflared tunnel --url http://127.0.0.1:8765` for a quick test, a named tunnel + your domain for the real thing.
systemd units and a nightly rclone backup are in `deploy/` (installing them needs `sudo`: the human runs it).

## 3. What is stored where
| Data | Where | In backup? |
|---|---|---|
| audio, one WAV per take, native device rate (44.1/48 kHz, 16-bit mono), raw: no AGC / noise suppression | `data/own_v1/raw/<code>/<code>_<sentence>_t<take>.wav` | yes (R2) |
| speakers (code, gender, age band, region, device, 6 consent answers, consent version/time), sentences, clips + checks + QC | `data/own_v1/collection.sqlite` | yes |
| optional contact (phone/Telegram) for withdrawal, Fernet-encrypted; the only link to a person | `data/own_v1_private/private.sqlite` | **no**: keep on an encrypted folder |
| `speakers.csv`, `clips.csv` manifests | `python -m collection.scripts.export_manifest` | yes |

No name is ever asked.

**Admin page (`/admin.html`, token required).** Click a speaker code to: edit gender / age band / region / first language /
device / target minutes / a team note; **reset the PIN** (new PIN shown once; the speaker keeps their code); **withdraw**
(hidden from stats and exports, sessions killed; audio stays until deleted by hand and noted in `PROGRESS.md`) or
**restore**; and review takes by ear: **Accept** / **Reject** override the automatic verdict, **Auto** returns to it.
Rejected takes stop counting and the sentence is offered again; nothing is deleted. Every admin action is written to
`admin_log` (shown at the bottom of the page, `GET /admin/log`). Older databases get the new columns automatically.

**Review page (`/review.html`, one key per teammate).** Teammates check takes by ear and every verdict is saved
under their name. In `/admin.html` → *Reviewers*, type a teammate's first name → **Make review key**, and send them
the key privately (shown once; only a hash is stored; **New key** / **Disable** later; a disabled reviewer's verdicts
stay). On the review page the teammate pastes the key, **claims** a speaker (so two people don't review the same person),
and goes through the waiting takes one by one: the sentence, the audio (auto-plays), what the ASR heard, then **Accept**
(`A`) or **Reject** (`R` + a reason `1`–`7`: misread, noise, cut off, other speaker, unclear, technical, other) or
**Skip** (`S`). The page shows, for every speaker, *reviewed X of Y takes · accepted · rejected · waiting · minutes
accepted by a person*, and for every reviewer how many verdicts they gave (total, accepted, rejected, today). A later
verdict replaces an earlier one on the take (`clips.human_status / human_by / human_at / human_reason`); every verdict,
including changes, is kept in the `reviews` table. The admin page's own Accept/Reject is recorded as reviewer `admin`.
`clips.csv` gains `human_reason, human_by, human_at` (teammate names, not speakers: drop these columns before any
public release).

**Second opinion (agreement check, for the thesis).** How reliable is one teammate's verdict? On the review page,
*Start blind check* plays a random take that **someone else** has already judged, without showing their verdict; the
teammate judges it as usual. The second verdict goes to the `second_reviews` table only: the take keeps the first
verdict and still counts (or not) because of it. Each take gets at most one second opinion; a take you judged
yourself is never offered to you. The speaker with the fewest second opinions comes first, so the sample covers many
speakers. Goal: 10 % of the judged takes, at least 200. The page shows the share of takes where both agree (with a
95 % range, Wilson interval), **Cohen's kappa** (agreement corrected for chance: 0 = no better than luck, 1 =
always agree; above about 0.6 is usually called good), the 2 × 2 table, numbers per pair of reviewers, whether both
picked the same reason when both rejected, and the list of disagreements for the team to discuss. The first verdict
is copied into `second_reviews` when the second one is given, so changing a take after the discussion does not hide
the disagreement. `export_manifest` writes `agreement.csv` (teammate names: drop them before any public release).

**Light / dark switch.** Every page (recording, admin, review) has a ☾ / ☀ button in the header. The first visit
follows the device's own setting; a click flips it and is remembered on that device (`static/theme.js`, `localStorage`
key `ksa_theme`). The button has no text, so there is nothing to translate.

## 4. How a take is judged
1. **Instant** (`app/audio_checks.py`): < 0.8 s or > 30 s, much shorter/longer than the text, peak < -30 dBFS or active RMS
   < -42 dBFS, > 0.2 % clipped samples, < 15 % speech frames, SNR < 8 dB → `retry` with a plain-language reason. Up to
   `MAX_TAKES` (3) per sentence; the last take is kept whatever the result. Every take stays on disk.
2. **Later** (`worker/qc_worker.py`): CER of the Qwen transcript against the prompt; > `QC_CER_MAX` (30 %) → `flagged`,
   and the sentence comes back to the speaker for a re-read. The ASR's own floor is 7.6 % on studio audio and about 5 % of
   correctly read iAny clips exceed 30 %, so the threshold is loose on purpose. **Limitation to state in the thesis:** the
   gate model is also the CER metric, so accepted data is slightly biased toward this ASR.

## 5. Sentence order per speaker
Fixed block first (the 86 iAny sentences, shuffled with a per-code seed) so every speaker shares text-controlled trials
with the existing `eval_v2` set; then any QC-flagged sentence; then random unread sentences from the pool.
At ~4 s per sentence, 2 h ≈ 1,800 sentences per speaker. **Different text for all 200 people would need ~360,000
sentences, which nobody can write or check.** A pool of ~20,000 checked sentences (each read by ~18 people) is the
realistic design; load it with `import_sentences.py` (CSV `sentence_id,text`, ≤ 200 characters, must contain Khmer).

**Pool v2 (loaded 2026-11-04): 4,265 sentences, at most 80 letters (mean 45), about 5.3 h of reading per person**,
built by `scripts/build_pool.py` from OpenSLR 42 prompts (CC BY-SA 4.0) and FLORES-200 Khmer dev + devtest (CC BY-SA 4.0).
Sentences longer than 80 letters (letters = characters without spaces) are cut at their spaces into pieces of about
57 letters (the length the team leader asked for), IDs `<id>-p1`, `-p2`, …; one that cannot be cut is dropped. Also left
out: Latin letters, digits or symbols (no single way to read them; they break the CER check), < 15 letters, duplicates.
The long v1 sentences are switched off (`active=0`), not deleted. Source files and both CSVs are on Kali in
`/srv/storage/ksa-data/text_sources/` (not in git). Each sentence will be read by ~85 people, not ~18: a larger pool
(e.g. cleaned Khmer Wikipedia) is still to do. **A native speaker should read a sample**, especially the cut pieces
(`-p` IDs), which can end mid-phrase; bad ones can be switched off without losing takes. The admin page shows
*sentences_left* per speaker (red below 100). When a speaker runs out, the end screen now says "come back in a few
days" instead of "you reached the target".

## 6. Sizes
| | per speaker (2 h) | 200 speakers |
|---|---|---|
| WAV 48 kHz 16-bit mono | 690 MB | 138 GB |
| FLAC (later, `shared/io.py` → 16 kHz) | ≈ 170 MB | ≈ 35 GB |
| volunteer sitting time (re-reads, breaks) | ≈ 3 h | ≈ 600 h |

## 7. Before launch (checklist)
- [ ] A native speaker checks every Khmer string in `static/i18n.js` and the consent text in `static/index.html`.
- [ ] Put the team contact in `index.html` (`#contact-line`).
- [ ] Advisor's written OK on the consent form as shown on the site (the draft protocol is dated 2026-10-07).
- [ ] HTTPS tunnel up; test on an iPhone (Safari) and an Android phone; check a take in `/admin.html` and listen to it.
- [x] Sentence pool v2 loaded (4,265, ≤ 80 letters); [ ] native sample check of pool v1; [ ] larger pool; `.env` set; systemd units installed; `backup.sh` in crontab; `rclone` configured.
