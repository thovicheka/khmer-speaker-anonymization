# Website: Khmer Speaker Anonymization (AGENT-W)

A Gradio app to **listen to**, **compare**, **rank** and **try** every anonymization system on Khmer speech.
It reads **only** `results/*` (contract: `TASKS.md` §1) and `shared/sets/demo_v1.csv`. The only system code it imports
is the `entrypoint` of systems marked `"live_demo": true`, for the Try-it tab.

Tabs: **Listen** (W1) · **Leaderboard** (W2) · **Systems** (W3) · **Try it** (W4) · **Listening test** (W7, lab mode only) · **About** (W5, text in `about.md`).
**Chosen hosting: full lab on the user's Mac (W8)** → `website/run_lab.sh` (every local system live + a temporary
public link). A public Hugging Face Space (`build_space.py`, W6) stays ready for later. See `DEPLOY.md`.

## Full lab (W8): every system live + public link
```bash
website/run_lab.sh            # see DEPLOY.md Part A ("before a meeting")
website/run_lab.sh --local    # no public link
```

## Run locally (plain)
```bash
python3 -m venv .venvs/website && .venvs/website/bin/pip install -r website/requirements.txt
.venvs/website/bin/python website/app.py                 # → http://127.0.0.1:7860
```
Data source, in order: `$RESULTS_DIR` → `results/` (as soon as any system exists) → `website/mock_results/`.
A banner appears whenever mock or synthetic data is shown.

| Mode | Command |
|---|---|
| Real results | `.venvs/website/bin/python website/app.py` |
| Mock (4 demo clips, real similarities, no EER/CER) | `RESULTS_DIR=website/mock_results .venvs/website/bin/python website/app.py` |
| Synthetic (random numbers, tests the leaderboard + plot) | `.venvs/website/bin/python website/make_mock.py --synthetic` then `RESULTS_DIR=website/build/synthetic_results …/app.py` |

`website/mock_results/` is rebuilt by `make_mock.py` from `notebooks/examples/first_week_demo/outputs/`. Its `*.wav` files are gitignored, so run
`make_mock.py` after a fresh clone. Synthetic data lives in `website/build/` (gitignored) and must never be published.

## Tests
```bash
.venvs/website/bin/pip install -r website/requirements-dev.txt
.venvs/website/bin/python -m pytest website/tests -q
```

## Files
| File | What |
|---|---|
| `app.py` | Gradio UI: all five tabs |
| `live.py` | Try-it basics: input checks (1–20 s, trim + loudness as `shared/io.py`), ECAPA similarity, temp files; in-process `live_demo` systems (public Space mode) |
| `lab.py` | Full-lab backend (W8): one worker process per system venv, one job at a time, timeouts, `.gpu.lock` check, idle stop |
| `lab_worker.py` | Runs inside a system's venv: imports its `entrypoint`, keeps models loaded, JSON over a private pipe |
| `listening.py` | W7 listening test (MOS): `plan` (frozen, Latin-square balanced), session storage (append-only CSVs, file lock), `summary` with rater-bootstrap CIs. DEPLOY.md Part C |
| `listening_ui.py` | The Listening test tab (consent → Part 1 quality → Part 2 same-person pairs → thank you) |
| `run_lab.sh` | Starts the full lab (+ `caffeinate`, share link, log in `build/lab.log`) |
| `about.md` | About text (edit freely). Dataset / model / license tables are generated from the data |
| `build_space.py` | Builds `build/space/` for Hugging Face (demo audio only, license + mock guards), `--check` smoke-tests it |
| `DEPLOY.md` | Hosting options + exact upload steps for the user |
| `loader.py` | Reads `results/*/system.json`, `metrics.json`, `audio/`. Tolerates missing/broken files and lists them under "Data problems" |
| `make_mock.py` | Builds `mock_results/` (+ optional synthetic test data) |
| `tests/` | 29 tests (5 in `test_listening.py`: plan balance, session flow + summary, concurrent appends, no-data CLI, lab-only tab); loader (incl. A11 sanity folder, unfinished runs, stray files, partial `eer_semi`), ranking, plot (labels, line notes), verdicts, cards, source links, live input checks, build guards, lab (fake venv systems: worker reuse, gender, run_params, lock, timeout, crash). The mock test skips only its audio count when `mock_results/*/audio/*.wav` was never built (`make_mock.py` needs `notebooks/examples/first_week_demo/outputs/`, local to the Mac) |

## What the website assumes (open points, see `TASKS.md` §6)
- **EER and CER are in percent** (0–100), as in the VoicePrivacy Challenge.
- `demo_similarity` is ECAPA cosine per demo clip. If `results/original/metrics.json` has
  `"demo_similarity_against": "enrollment"` and `"demo_stranger_similarity": <float>`, the Listen tab also shows a
  plain-language verdict ("sounds like a stranger / partly recognizable / still recognized"), the same leakage rule
  as `notebooks/examples/first_week_demo/outputs/index.html`. Without those fields, only the number is shown.
- Original audio comes from `results/original/audio/`, else from the `path` column of `demo_v1.csv`.
- A `results/` folder is a system if it has `system.json`, `metrics.json`, `audio/`, `eval_audio/` or `run_log.json`.
  Outputs without `system.json` = **run not finished** (the runners write the card at the end): listed as such, not under
  "Data problems", and left out of the Space build. Card without `metrics.json` = "evaluation pending".
- Folders with a `sanity` name token (A11: `results/a_sanity_libri/`, English LibriSpeech) are **not systems**. Their
  `summary.json` (+ `<id>/sanity_metrics.json` for CIs) is shown in a separate "Pipeline sanity check (English
  LibriSpeech, not Khmer)" accordion under the leaderboard, only once it exists.
- Khmer UI strings are in `KM` in `app.py`. **[verify]** wording with a native speaker.

## Privacy (Try-it)
Recordings are temp files: ours are deleted after 10 min (`live.MAX_AGE_S`), Gradio's upload cache by
`delete_cache=(300, 600)`. Gradio's run history is **off** (it would keep recordings in the visitor's browser).

## Known limits
- On phones the leaderboard table scrolls sideways; the System column stays pinned on the left (CSS on Gradio 6.29's own
  cell classes, `.lb-table` in `app.py`: recheck after a Gradio upgrade). Column widths: `app.LB_WIDTHS`. On screens
  < 600 px the scatter hides its point labels and line notes (the note under the plot explains the lines); tap a point
  to see the system. Desktop labels are placed by `app.label_positions` to avoid overlaps and the dotted lines.
- On phones only the first tabs fit; Systems / Try it / About are behind Gradio's "⋯" tab menu.
- Lab mode: a system is offered when `results/<id>/system.json` has an `entrypoint` and `.venvs/<id>` or
  `.venvs/<code folder>` exists. Call arguments: `system.json` → `params.run_params`. Gender from the visitor is passed
  as `utt={"gender": …}` / `item={"gender": …}` if the function accepts it; no `utt_id`, so systems seed from the audio.
- The first McAdams call on a fresh machine compiles numba code (~1 min). `live.warmup()` does it at startup.
- Not deployed. The user picks the host and approves the upload (`DEPLOY.md`).
