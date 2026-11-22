# Websites and links of this project

Every website, dashboard and online page made for the Khmer Speaker Anonymization project, in one place.
Last checked: 2026-11-22. "Tailnet only" = opens only on devices logged in to our Tailscale network.

## 1. Websites running on the Kali box (always on)

| Website | Address | Who can open it | What it is | Code | Runs in |
|---|---|---|---|---|---|
| **Voice recording site** | https://vicheese.tailf7f350.ts.net | Public (Tailscale Funnel) | Volunteers give consent and record Khmer speech for our own dataset | `collection/` | system service, port 8765 |
| **Scraping dashboard** | https://vicheese.tailf7f350.ts.net:8443 (public: number pages only, the rest needs the token) · http://100.115.39.121:8766 (tailnet) | Public + tailnet | Progress of the YouTube scraping, speaker checks ("1 · Check speakers", "2 · Evaluate clips"), logs, R2 backup | `scraping/dashboard.py` | tmux `ksa-scrape` |
| **Khmer Speech Notes (7-day crash course)** | https://vicheese.tailf7f350.ts.net:10000 | Public (Tailscale Funnel) | The team's 7-day speech-processing course: one page per day (audio features, classifier, ASR + CER, speaker verification, SSL encoders, vocoders + voice conversion, anonymization benchmark) | `/srv/storage/khmer-notes-site/` (exported from `/srv/storage/khmer-speech-projects/`) | user service `khmer-notes` (port 8000) |
| **Team Jupyter (demo notebooks)** | https://vicheese.tailf7f350.ts.net/jupyter/ (public) · http://100.115.39.121:8769/jupyter/ (tailnet) | Public (Tailscale Funnel, path `/jupyter`), login with the Jupyter token | Run and edit notebooks in the browser. `01_top_systems_demo.ipynb`: top 3 Track A + top 3 Track B with listening, live ignorant/lazy attacks on the full test set, live CER, charts and dataset info. Everyone shares one token, so teammates must only edit their own notebook. | `/srv/storage/ksa-jupyter/` (Dockerfile, notebook generator `make_demo_nb.py`) | Docker container `ksa-jupyter` (image `ksa-jupyter:3`; 8 GB RAM / 8 CPUs; models and demo audio read-only; **no R2 key** in the public container) |
| **KSA data browser (File Browser)** | https://vicheese.tailf7f350.ts.net/data/ (public) · http://100.115.39.121:8768 (tailnet) | Public login page (Tailscale Funnel, path `/data`); accounts are download-only | Browse and download everything in `/srv/storage/ksa-data`. ⚠️ This includes the scraped audio, which the privacy rules (`cloud/DATA_STORAGE.md` §8) keep off public sites: check with the advisor whether `/data` should stay public | File Browser v2.63.23 (`~/.local/bin/filebrowser`, settings `~/.config/filebrowser/`) | tmux `ksa-files` |
| **Systems website** | https://vicheese.tailf7f350.ts.net/systems/ (public) · http://100.115.39.121:8767 (tailnet) | Public (Tailscale Funnel, path `/systems`) + tailnet | Every anonymization system: results, how it works, diagrams; flagship marked | `website/systems_site/` | tmux `ksa-site` (worktree `/srv/storage/ksa-wt-w9`) |
| **KSA datasets** (not running since the 2026-11-21 reboot) | was http://100.115.39.121:8769 | Tailnet only (plays real voices) | Browse the automatically quality-checked datasets: totals, every speaker kept/dropped + reason, sample clips per tier, dataset card. Tabs: `scraped_auto_v1` (ready), `chosen_auto_v1` (after its build) | `scraping/dataset_site.py` | tmux `ksa-datasets`. ⚠️ Port 8769 is now used by Jupyter: restart it on a free port (e.g. 8770) |
| **Chosen-Channels** (not running since the 2026-11-21 reboot) | was http://100.115.39.121:8768 | Tailnet only | Pipeline progress for the 30 channels picked by the team (`chosen_v1`) | `scraping/dashboard.py` with `SCRAPE_SITE_MODE=chosen` | tmux `ksa-chosen`, window `dashboard`. ⚠️ Port 8768 is now used by File Browser: restart it on a free port (e.g. 8771) |

The public sites share one address. They differ by port: 443 = recording site, 8443 = dashboard, 10000 = course notes (Tailscale Funnel allows only these three ports). On port 443 they also differ by path: `/` = recording site, `/jupyter` = Team Jupyter, `/data` = File Browser, `/systems` = systems website. Check with `tailscale funnel status`. The notes site lost its link when the recording site took port 443; it was moved to port 10000 on 2026-11-12. Tailscale removes the path before passing a request on, so a site under a path either serves from its root (systems site) or needs the path added back in the Funnel target and its own base URL (Jupyter: target `http://100.115.39.121:8769/jupyter`, `--ServerApp.base_url=/jupyter/`).

**After a reboot**, these do not come back by themselves yet: the Jupyter container, File Browser (tmux `ksa-files`) and the systems website (tmux `ksa-site`). The Funnel settings survive the reboot, so the public links show an error until the programs are started again.

Restart commands: course notes `systemctl --user restart khmer-notes`, `scraping/README.md` (dashboard: `tmux respawn-window -k -t ksa-scrape:dashboard`), `collection/README.md`, and for the systems site `python3 website/systems_site/build.py` in its worktree after a merge. Jupyter: `docker start ksa-jupyter` (the container keeps its settings); to recreate it from scratch: `/srv/storage/ksa-jupyter/run_public.sh`. File Browser: `tmux new-session -d -s ksa-files "$HOME/.local/bin/filebrowser -d $HOME/.config/filebrowser/filebrowser.db"`.

## 2. Websites you start yourself when needed (not running now)

| Website | Address when running | What it is | Code |
|---|---|---|---|
| Research website / live lab | http://127.0.0.1:7860 on the machine that runs it (Hetzner: http://lab:7860, tailnet) | Try-it page: record or upload Khmer speech and hear each system | `website/` (`website/README.md`) |
| Demo service (flagship) | http://127.0.0.1:8000 | Privacy-first API + one web page serving the flagship system (still B1; switching to B6 is open) | `apps/api/` (was `production_ready/`) |

## 3. Online tools and dashboards

| What | Address | Used for |
|---|---|---|
| GitHub repository | https://github.com/thovicheka/khmer-speaker-anonymization | Code, results, pull requests |
| Weights & Biases | https://wandb.ai/vicheese-cloud-ai-lab/khmer-speaker-anonymization | Run results and demo clips for the team and the advisor |
| Modal (GPU jobs) | https://modal.com/apps/thovicheka38/main | A12 StreamVoiceAnon run, GPU transcription of the scraped data |
| Prefect (job queue on the Hetzner server) | http://lab:4200 | Approval gate for paid evaluation jobs (tailnet only) |
| Google Colab: B6 evaluation | https://colab.research.google.com/drive/1Gt0ObpEt-_xMu6Z4JXaiOV1Au_qvWzVd | The B6 evaluation notebook (replaced by the Kali run, 2026-11-12) |

## 4. Pages on claude.ai (published by Claude for this project)

| Page | Address |
|---|---|
| Khmer Voice Anonymization: Problem Statement and Research Plan | https://claude.ai/artifact/MrBepvqFfNHdktDsMGJDVU |
| Khmer Voice Anonymization | https://claude.ai/artifact/JddSGXEavUhDxPEU6qkwaN |
| Khmer Voice Privacy & Speaker Anonymization: Research Documents | https://claude.ai/artifact/RUf4bs8TRNavbwoSmaHUoB |
| Khmer Voice Privacy Website: Guide to Systems and Tabs | https://claude.ai/artifact/Keh2LvoJrd531f1Ao5CxKW |
| Capstone Proposal: Khmer Voice Privacy and Speaker Anonymization | https://claude.ai/artifact/72FAozymqJ3zt3JZetQVnJ |
| Khmer Speaker Anonymization: Capstone Proposal | https://claude.ai/artifact/3n1Fg38hCD1Qn9AMGJa94z |
| Day 3 notes: ASR, CTC and CER | https://claude.ai/artifact/3r8qXBx7PNtEqCoxE8LAwp |
| List of chosen channels (scraping) | https://claude.ai/artifact/GA3GXsUcwCCDCvu1trrV4m |
| Khmer Voice Anonymization — My 3-Week Learning Roadmap | https://claude.ai/artifact/Jh712URqVC7kMhhEngfTuS |
| **Khmer Thesis Desk** (reading list, notes, tasks, literature-review progress; saves what you change; source `literature/tracker/`) | https://claude.ai/artifact/2eoaoKEACKQWtmPJeHDA8M |

## 5. Course material on GitHub

| Repository | Status |
|---|---|
| `thovicheka/khmer-speech-crash-course` (private, 2026-10-19) | Exists. 11-lesson crash course (notebooks + `site/` web pages + `tools/serve_nosudo.sh`); its `site/` is **not served anywhere** at the moment |
| `thovicheka/khmer-speech-projects` | **Gone** ("repository not found", checked 2026-11-12). The 7-day course's only copy is the Kali folder `/srv/storage/khmer-speech-projects/` (2 commits + uncommitted changes) and the exported site above |

## 6. Notion

| Page | Address | Status |
|---|---|---|
| Speech Processing Crash Course (Notion keyword notes, not the 7-day site) | https://app.notion.com/p/3ff2a6f7c4d681698e53e1af6e8f3c5e | **Missing since ≤ 2026-11-12**: not reachable through the Notion connection (in Trash, deleted, or in another workspace) |
| ↳ General Keywords | https://app.notion.com/p/3ff2a6f7c4d68185ac8be22a3f90b379 | missing with its parent |
| ↳ Detail (Track B systems one by one) | https://app.notion.com/p/40e2a6f7c4d6819dafa0d723ded7554a | missing with its parent |
