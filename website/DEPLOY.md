# Running and deploying the website

**Agents never deploy.** The user starts the lab and approves anything public (`TASKS.md` §0.6).
Checked 2026-10-02 with Gradio 6.29 and `huggingface_hub` 1.33 (`hf` CLI).

## 0. Where it runs

**✅ Chosen (2026-10-02, user decision): full lab on the user's Mac (W8), with a temporary public share link.**
No Hugging Face publishing for now. Part A below is how to run it. Part B (a public Hugging Face Space) stays
documented for later, if the CADT server (TASKS H3) or a teammate's HF account older than 30 days (ZeroGPU) becomes available.

| | **Full lab** (chosen) | **Public Space** (later, part B) |
|---|---|---|
| Runs on | the user's Mac, while `run_lab.sh` runs | Hugging Face servers, always on |
| Try-it systems | **every** system with a venv in `.venvs/` (6 tested on 2026-10-03, more appear automatically), each in its own env | only `live_demo: true` systems that run from the build alone (now McAdams; kNN-VC and Private kNN-VC need lab data, so they show as "runs only in the full lab") |
| Address | `https://<random>.gradio.live`, **new at every start** | fixed `https://<user>-khmer-speaker-anonymization.hf.space` |
| Cost | free | paid plan, or free ZeroGPU with an account older than 30 days (see §B0) |

---

# Part A: Full lab on the Mac (W8)

## A1. Before a meeting (5 minutes)

1. Plug the Mac into power and connect to the internet. Close heavy apps (the models use several GB of RAM).
2. Check that no agent is running a long job: `cat .gpu.lock` (no file = free). If an agent holds it, either wait or start
   with `--ignore-lock` (jobs then compete with the agent's job for CPU/GPU: slower for both).
3. Start the lab from the repo root and leave the terminal open:
   ```bash
   website/run_lab.sh
   ```
4. Wait for `Running on public URL: https://….gradio.live` (usually 1–2 min) and send that link to the advisor / team.
   It is also saved in `website/build/lab.log`. The local address `http://127.0.0.1:7860` works at the same time.
5. Models load in the background (`[lab] warm: …` lines, then `[lab] warm-up done`). Measured 2026-10-03:
   **99 s** for 4 workers (kNN-VC 30 s, Private kNN-VC 18 s, Khmer-pool kNN-VC 8 s, McAdams 0.3 s).
   Open the link once yourself and try one clip on the **Try it** tab. After warm-up, **"Run all" on a 4 s clip took
   11 s for all 6 systems**. Without warm-up the first "Run all" takes about a minute longer.
6. After the meeting: **Ctrl+C** in the terminal. The public link stops working immediately.

Options: `--local` (no public link, only this Mac), `--ignore-lock`, `--no-warmup`, `--debug` (system logs to a temp folder).

## A2. How long the public link lives

- A share link is a tunnel from the running app through Gradio's relay server. Gradio 6.29 says it lasts
  *"up to 1 week (best effort)"* (printed at start-up; the code is `gradio/blocks.py`).
- In practice it lives **only while `run_lab.sh` runs and the Mac is awake and online**. Ctrl+C, closing the terminal, sleep
  or a network change ends it. `caffeinate` keeps the Mac awake while the lab runs (on AC power).
- **Every start creates a new random URL.** The old one stops working. Send the new link before each meeting.
- Measured 2026-10-02: link ready ~1–2 min after start; first page load through the link ~10 s. The tunnel process
  is closed when the app stops: tested with Ctrl+C (SIGINT), SIGTERM and SIGHUP (closing the terminal window), and
  `run_lab.sh` also kills any leftover tunnel for its port on exit.

## A3. What visitors can do, and what it costs the Mac

- Anyone **with the link** can use every tab, including Try-it, which runs real jobs on this Mac. The URL is random
  and not listed anywhere; share it only with the people you invite, and stop the lab after the meeting.
- One job at a time for all visitors (others wait in a queue). A job times out after 3 min (10 min for a model's first
  load). At most 4 systems stay loaded in memory; idle ones are stopped after 30 min.
- If an agent holds `.gpu.lock`, Try-it answers "the lab computer is busy, try again in a few minutes" (no internal details are shown).
- Recordings: temp files, deleted within ~15 min; not logged (system output is discarded unless `--debug`). Same privacy note as the public site.

## A4. Troubleshooting

| Symptom | Fix |
|---|---|
| No `public URL` line after ~3 min, or `Could not create share link` | Check the internet connection, or https://status.gradio.app. Some networks block the tunnel port (7000): use another network or a phone hotspot. The local address still works |
| A system shows "not available on this computer" | Its venv `.venvs/<id>` (or `.venvs/<code folder>`) is missing. The owning agent's README has the install command |
| A Try-it job fails with an error | Restart with `--debug` and look at `$TMPDIR/kvp_live/lab_<id>.log`; tell the agent that owns the system |
| Everything is slow | Another job holds the CPU/GPU (`cat .gpu.lock`, Activity Monitor). Run fewer systems ("Run all" runs them one after another) |

---

# Part B: Public Hugging Face Space (later)

## B0. Options

Hugging Face changed its Spaces rules on 2026-07-21 ([docs change, PR #2624](https://github.com/huggingface/hub-docs/pull/2624),
[Spaces overview](https://huggingface.co/docs/hub/spaces-overview#hardware-resources)): *"creating a Space that runs on
compute (Gradio or Docker) requires a paid plan, while Static Spaces are free for everyone."* Options:

| Option | Cost | Works with this build? | Catch |
|---|---|---|---|
| **ZeroGPU Space** on a free personal account ([ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu)) | free | Yes. ZeroGPU is Gradio-only and supports Gradio 4+, PyTorch 2.8.0 and Python 3.12, which is exactly this stack | The account must be **in good standing: verified email + older than 30 days**. Max 2 ZeroGPU Spaces per free account |
| **HF PRO** subscription, normal CPU Basic Space | paid, see [pricing](https://huggingface.co/pricing) | Yes, as built | Monthly cost (price not checked here) |
| **Static Space** | free | **No**: needs a static HTML export without Try-it. Not built | Loses the live demo |
| **CADT / university server** | free | Yes: `pip install -r requirements.txt && python app.py` in the build folder (or the full lab, Part A) | Someone must run and maintain it; needs HTTPS for the microphone |

## B1. Build and check locally (every time)

```bash
.venvs/website/bin/python -m pytest website/tests -q          # all tests must pass
.venvs/website/bin/python website/build_space.py --check       # → website/build/space/
```
`build_space.py` smoke-tests every `live_demo` system **inside the build folder**. Systems that need lab-only data
(target pools, cloned repos, caches) are dropped from the Space's Try-it and listed in `SPACE_BUILD.json` →
`live_excluded`; the Space shows them as "runs only in the full lab". It copies only: the app files, `system.json` + `metrics.json` of every system, audio for the
**20 demo_v1 clips only** (not the ~850 eval files), the demo CSV (local paths blanked) and the code of `live_demo`
systems. It stops if a clip comes from a dataset not cleared for publishing (allowed: SLR42, iAny, both CC BY-SA 4.0),
or if a mock/synthetic system is in `results/`. `--check` starts the built app and runs one live anonymization.

Look at it as visitors will:
```bash
cd website/build/space && KVP_ROOT=$PWD ../../../.venvs/website/bin/python app.py   # http://127.0.0.1:7860
```

## B2. Checklist before the first upload

- [ ] Hosting option chosen (§B0)
- [ ] About tab: the student's name / contact added in `website/about.md` (the `AUTHOR` comment), if you want to be named
- [ ] Advisor OK with being named on a public page (About says: Advisor Mr. HIM Soklong, CADT / IDRI)
- [ ] Khmer UI labels checked by a native speaker (`KM` in `website/app.py`)
- [ ] Leaderboard → "Data problems" shows nothing unexpected
- [ ] No own recordings in `shared/sets/demo_v1.csv` unless consent explicitly allows publication (`TASKS.md` H4)
- [ ] The build passed `--check` from a commit you are happy to publish (the commit is printed in the Space README)

## B3. One-time setup (the user)

1. Create / log into a Hugging Face account (task H2) and make a **write** token: https://huggingface.co/settings/tokens
2. Log in on this machine:
   ```bash
   .venvs/website/bin/hf auth login        # paste the write token
   ```
3. Create the Space (replace `USER`):
   ```bash
   .venvs/website/bin/hf repos create USER/khmer-speaker-anonymization --type space --sdk gradio --public
   ```
   ZeroGPU: then open the Space → **Settings → Hardware** and choose **ZeroGPU**.

## B4. Upload (first deploy and every update)

```bash
.venvs/website/bin/hf upload USER/khmer-speaker-anonymization website/build/space . --type space \
    --delete "*" --commit-message "Deploy $(git rev-parse --short HEAD)"
```
`--delete "*"` removes files on the Space that are no longer in the build (e.g. a dropped system).
The `.wav` files are uploaded as large files automatically.

The Space then builds itself (installs CPU-only PyTorch, a few minutes). The first visitor after a restart may wait
~1 min: the app warms up McAdams (numba compile) and downloads the ECAPA model (~80 MB) in the background.

## B5. After deploying, check on the live URL

- All five tabs load on a phone and a laptop; audio plays on the Listen tab
- Try it: record 3–5 s of speech → anonymized audio + similarity score. The microphone needs HTTPS (the `*.hf.space` URL has it)
- Space **Logs** tab: no errors. Look for `[live] warm-up done`

## B6. Update, roll back, take down

- **Update** after new results: steps B1 → B4 again.
- **Roll back**: the Space is a git repo. Its **Files → History** page lists every deploy commit; redeploy an older
  build by checking out that repo commit and running steps B1 + B4.
- **Take down** quickly: Space → Settings → **Pause** (or make it private). Deleting is permanent.

## B7. Notes / [verify] on the first real deploy

- `requirements.txt` gets PyTorch from the CPU wheel index (`--extra-index-url …/whl/cpu`) so the Space doesn't install
  the multi-GB CUDA build. Check in the build log that `torch-2.8.0+cpu` was installed. [verify]
- On ZeroGPU nothing in the app uses the GPU. The docs list only `@spaces.GPU` for GPU work, not as a
  requirement, so the app should run on CPU as is. [verify] If the Space refuses to start without a GPU function,
  tell AGENT-W (a one-line `@spaces.GPU` on the similarity function fixes it).
- Free hardware sleeps when unused ([docs](https://huggingface.co/docs/hub/spaces-overview)); the first visit
  after that takes a minute to wake it.

---

# Part C: Listening test (MOS, W7)

A human evaluation in the **Listening test** tab, which appears **only in lab mode** (answers are stored on the Mac).
Raters open the lab's public link, read a short consent text, and answer ~55 short questions (~15 min, rough
estimate printed by `plan`). Protocol and its deviations from VoicePrivacy are in the docstring of `website/listening.py`.

| Part | What raters hear | Question (1–5) |
|---|---|---|
| 1. Quality | one clip (original or a system's output), no transcript | naturalness + intelligibility |
| 2. Same person? | A = a real (original) enrollment clip, B = a system's output for the same speaker, or an original anchor (same / different speaker) | "Is B the same person as A?" |
| Attention checks (in Part 2) | 2× A and B identical, 1× A and B of different gender | must answer ≥ 4 and ≤ 2, else the rater is excluded |

Source: VoicePrivacy 2022 evaluation plan §5.3 ([arXiv 2203.12468](https://arxiv.org/abs/2203.12468)): one utterance at a
time for naturalness / intelligibility, pairs of an original enrollment utterance and an original or anonymized
trial utterance for speaker verifiability, plus the TV/radio role-play instruction. **Deviations:** 1–5 scales instead of
1–10 (user decision 2026-10-03), anonymized pairs are same-speaker only, attention checks added. State these in the thesis.

## C1. Once, when the systems to test are final

```bash
.venvs/website/bin/python website/listening.py plan --dry-run           # which systems, items per rater, minutes
.venvs/website/bin/python website/listening.py plan                     # freeze it → website/listening_data/plans/
```
- Default conditions = `original` + every system with `metrics.json` and an eval output for all 430 test trial clips
  (2–7 s). Choose explicitly with `--systems a_en_mcadams,b_km_knnvc_kmpool,…` (fewer systems = shorter test).
  `--k` (Part 1 clips per system, default 4) and `--m` (Part 2 pairs per system, default 3) set the length.
- **Freeze once, before the first real rater, and keep it.** The tab uses the newest plan (or `LISTENING_PLAN=<plan_id>`).
  A new plan starts a new, separate set of answers. Commit the plan file: it records exactly what was tested.
- Balance: Part 1 forms a complete Latin square every *C* raters (*C* = number of conditions incl. original), Part 2 every
  *S* raters (*S* = number of systems). With 10–20 raters, aim for a multiple of *C* where possible.

## C2. Running a session

1. `website/run_lab.sh` (Part A1). Restart the lab after making a plan.
2. Do one run yourself on `--local` first. Then send the public link to the raters with: "open the **Listening test**
   tab; on a phone it is behind the **⋯** tab menu; use headphones if you can".
3. Several raters can take the test at the same time. Each answer is saved as soon as it is given. Reloading the page
   starts a new session with a new code (the half-finished one stays in the data and is reported as incomplete).
4. Progress at any time: `.venvs/website/bin/python website/listening.py status`.
5. After the session: **Ctrl+C** (public link off).

## C3. Results

```bash
.venvs/website/bin/python website/listening.py summary --json results_mos.json   # table + full JSON
```
Per condition: mean naturalness / intelligibility / same-speaker rating with 95% CI (bootstrap over raters; the
t-interval over ratings is in the JSON), share of pairs rated 4–5 "same", and how many raters were used / excluded.
Only raters who answered **all** attention checks **and** passed them are used. Original same / different-speaker
anchors show what "same person" and "someone else" look like on this scale.

## C4. Data and privacy

- `website/listening_data/answers/sessions.csv` + `responses.csv`: **gitignored**, stay on the Mac. Columns: random rater
  code, consent (always yes), headphones yes/no, answers, play counts, seconds per item. No name, email, IP or audio.
- Stimuli: per-session, loudness-normalized copies under random names in `listening_data/stim/<code>/` (gitignored),
  deleted when the rater finishes (leftovers after 6 h). Random names + equal loudness so neither file names nor level
  reveal the system. Players have no download button.
- A rater who wants their answers deleted sends their code; delete their rows from both CSVs.
- Khmer labels in `website/listening_ui.py` (`KM`) need a native speaker's check before the first real session. [verify]
