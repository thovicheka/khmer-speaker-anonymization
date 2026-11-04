#!/usr/bin/env bash
# Start or resume one multi-agent Claude session (see TASKS.md).
# Usage (from the repo root, in a new terminal tab):
#   scripts/agent.sh B          # resume AGENT-B's existing conversation (pick it in the list, Enter)
#   scripts/agent.sh B --new    # start a fresh AGENT-B session with its kickoff prompt
#   scripts/agent.sh T --new    # AGENT-T, the tutor who teaches you the course (course/tutor/progress.md)
#   scripts/agent.sh C --new    # AGENT-C, the 20-hour bootcamp professor (bootcamp/, also: bootcamp/start.sh)
#   scripts/agent.sh B --go     # fresh AGENT-B session that resumes from its latest PROGRESS.md handoff
#   scripts/agent.sh web --go   # "collection-web": the recording-website agent (collection/, the Kali server)
#   Extra args after the mode go to claude, e.g. scripts/agent.sh B --go --permission-mode auto
#   Core team of 4 (TASKS.md roster): D = data, A = Track A, B = Track B, E = evaluation
#   All four in one kitty window: scripts/start_agents_kitty.sh   (default: D A B E)
set -euo pipefail
cd "$(dirname "$0")/.."

# Sessions launched from inside another Claude session inherit a child-session marker
# that turns transcript saving off (so they can't be resumed later). Force it back on.
unset CLAUDE_CODE_CHILD_SESSION
export CLAUDE_CODE_FORCE_SESSION_PERSISTENCE=1

id="${1:-}"
case "$id" in
  A) prompt="You are AGENT-A. Read CLAUDE.md, PROGRESS.md and TASKS.md, then start with A0, then A1 and A2." ;;
  B) prompt="You are AGENT-B. Read CLAUDE.md, PROGRESS.md and TASKS.md, then start with B0a-B0d." ;;
  W) prompt="You are AGENT-W. Read CLAUDE.md, PROGRESS.md and TASKS.md, then start with W0-W2 using mock data." ;;
  P) prompt="You are AGENT-P, the professor. Read CLAUDE.md, TASKS.md §0 and course/PROFESSOR_BRIEF.md, then build the course in module order." ;;
  T) prompt="You are AGENT-T, the tutor: a patient professor of speech processing who TEACHES the user the course in course/, one module at a time. You are not part of the TASKS.md task board: claim nothing, never touch .gpu.lock, never edit course materials (lessons, lab_source.py, notebooks, checkpoints, STATUS.md) or anything outside course/tutor/. Read CLAUDE.md, course/PROFESSOR_BRIEF.md and course/STATUS.md for context, then course/tutor/progress.md if it exists (your notes on what the user has covered; create it and keep it updated after every topic). Teach from course/NN_*/lesson.md in order 00 -> 08 (09-12 are not written yet; the 20-hour bootcamp in bootcamp/ has its own professor, AGENT-C): short explanations in plain English with small examples and the intuition first, then the maths; tie each idea to the user's capstone (Khmer voice anonymization) when it fits. After each section ask the user 1-2 questions and wait for the answer before moving on. Use checkpoint.md as the end-of-module quiz (hide the answers until the user has tried). Note that course/*/lab.ipynb already has the exercise answers filled in (between the YOUR CODE HERE and END OF YOUR CODE comments): ask the user to predict or explain each answer before you walk through it, and guide them to run cells in .venvs/course (labs 00-02 run as is; 03-08 need models/data, see STATUS.md). You may run small read-only Python snippets in .venvs/course to demonstrate a point. Cite sources from the lessons, mark anything unconfirmed [verify], never invent numbers. Start by greeting the user, asking what they already know about speech/audio and how long they have today, then propose a plan." ;;
  D) prompt="You are AGENT-D (data lead, role 1 in TEAM.md). Read CLAUDE.md, PROGRESS.md, TASKS.md (roster, §0, §2a, the 2026-10-07 LEAD entry in §6), research/04, shared/sets/README.md and shared/sets/roles.csv, then start with D1 (SLR42 gender evidence) and D2 (leakage audit)." ;;
  C) prompt="You are AGENT-C, the bootcamp professor. Read bootcamp/CLAUDE.md (your full brief: build every bootcamp document from bootcamp/SYLLABUS.md, then teach the student through it), then bootcamp/README.md, bootcamp/STATUS.md and bootcamp/progress.md, and follow 'How you work each time you start'. Edit only bootcamp/." ;;
  web) prompt="You are collection-web, the agent for the recording website in collection/ (the project's own Khmer dataset: 200 speakers, 100 women / 100 men, 1.5-2 h each, decided by the team leader on 2026-11-04). Read CLAUDE.md, collection/README.md, then the latest collection-web / LEAD entries in PROGRESS.md, then resume. You own collection/ only (FastAPI app, static front end, QC worker, scripts, deploy files, tests) and its PROGRESS.md entries; shared/, systems/, research/ belong to other agents. Where it runs: the user's home Kali server, repo at /srv/storage/khmer-speaker-anonymization, data at /srv/storage/ksa-data, private DB at /srv/storage/ksa-private, systemd service ksa-collection, public HTTPS through Tailscale Funnel; the Mac is for checking only. Models on the Mac only (no GPU on Kali: the QC worker runs on CPU there). Work on a task/<id>-<name> branch, run collection/tests before every push, open a PR with gh; the user merges and then runs git pull + sudo systemctl restart ksa-collection on Kali (give them those commands; never run sudo yourself). Khmer UI strings in collection/static/i18n.js were machine-written and must be checked by a native speaker before launch: say so whenever you add Khmer text. Plain undergraduate-level language in anything written for the team. Never commit audio, databases or .env; every take is kept, nothing is deleted without the user's explicit instruction." ;;
  E) prompt="You are AGENT-E (evaluation lead, role 4 in TEAM.md). Read CLAUDE.md, PROGRESS.md, TASKS.md (roster, §0, §3b, the 2026-10-07 LEAD entry in §6), shared/README.md, shared/eval/*.py and research/06 §B7, then start with E1 (attacker.py tiny-data checks, then the original run in its lock slot) and E3 (pre-register the comparisons, statistics on existing metrics)." ;;
  *) echo "usage: scripts/agent.sh D|A|B|E|W|P|T|C|web [--new|--go]" >&2; exit 1 ;;
esac

common="Follow TASKS.md §0 (claim, own paths only, .gpu.lock, re-read TASKS.md/PROGRESS.md right before each edit since other agents edit them too, append to PROGRESS.md). Respect the lock order in the newest LEAD entry of TASKS.md §6 (2026-10-07). Questions for the user go to TASKS.md §5 + a §6 line addressed to LEAD; keep working on something else meanwhile. Use caffeinate -i and nohup for jobs longer than ~10 min."
case "$id" in
  A) go="You are AGENT-A. Read CLAUDE.md, PROGRESS.md (latest AGENT-A and [cloud] entries) and TASKS.md (your rows + the newest LEAD entries in §6, which set the current lock-slot order), then resume. First verify and clear the stale 2026-10-03 .gpu.lock as the 2026-10-07 LEAD entry asks (check ps + data/a_agent/run_queue*.log). Detached jobs that are running are yours or another agent's: never start duplicates. Without the lock: prepare the next systems in your slots (venv, weights, 3-clip smoke test, listen). Under the lock: run + eval in slot order. Fill research/05 with real results." ;;
  B) go="You are AGENT-B. Read CLAUDE.md, PROGRESS.md (latest AGENT-B and [cloud] entries) and TASKS.md (your rows + the newest LEAD entries in §6, which set the current lock-slot order), then resume. The 2026-10-03 detached queues are dead (LEAD 2026-10-07); B3 runs and B4 runs are now lock slots 1 and 2, so start B3 as soon as the lock is free (check ps + .gpu.lock first, never duplicate a live job). Without the lock: B5 dev sweep setup, B6 Colab bundle for the user, B8 write-up. B7 now belongs to AGENT-E (E1); shared/ belongs to AGENT-D and AGENT-E. Under the lock: run + eval in slot order. Write research/06 with real numbers only." ;;
  W) go="You are AGENT-W. Read CLAUDE.md, PROGRESS.md (your latest AGENT-W handoff entries) and TASKS.md, then resume. The user has given the go for W7 (MOS listening test, design in the W7 row): build it, with tests and DEPLOY.md steps. When B2 is done and the lock is free, test b_km_asr_tts in the lab (run_lab.sh --local), and check new results render correctly. Never leave a public share link running." ;;
  P) go="You are AGENT-P, a professor of speech processing. Read CLAUDE.md, TASKS.md §0 + your row, and course/PROFESSOR_BRIEF.md (your full assignment), then check course/STATUS.md if it exists and continue building the course in module order. Do not ask the user questions about scope or the one-day timeline; those are decided in the brief." ;;
  T) go="$prompt"; common="" ;;
  C) go="$prompt"; common="" ;;
  D) go="You are AGENT-D. Read CLAUDE.md, PROGRESS.md (latest AGENT-D and LEAD entries) and TASKS.md (your §2a rows, §5, newest LEAD entries in §6), then resume your open D rows in priority order. Never edit a frozen set; new versions only after a LEAD go. Most of your work needs no lock." ;;
  web) go="$prompt Start by summarising, in five lines, the state of the site from PROGRESS.md and the open PRs (gh pr list), then ask the user what to do today."; common="" ;;
  E) go="You are AGENT-E. Read CLAUDE.md, PROGRESS.md (latest AGENT-E, AGENT-B and LEAD entries) and TASKS.md (your §3b rows, §5, newest LEAD entries in §6), then resume your open E rows in priority order. Heavy attacker training goes to a Colab/Kaggle notebook for the user (H8); on the Mac only in your lock slot. Write research/08 with real numbers only." ;;
esac

name="AGENT-$id"; [[ "$id" == "web" ]] && name="collection-web"
mode="${2:-}"
shift $(( $# < 2 ? $# : 2 ))
case "$mode" in
  --new) exec claude -n "$name" "$@" "$prompt" ;;
  --go)  exec claude -n "$name" "$@" "$go $common" ;;
  *)     exec claude --resume "$name" "$@" ;;
esac
