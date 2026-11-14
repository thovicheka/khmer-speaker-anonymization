# cloud/ — this project inside the cloud-ai-lab

**Step-by-step (GitHub, server, data copy): `cloud/SETUP_GUIDE.md`. How every kind of data is stored (formats, folders, Kali / R2 / git / W&B): `cloud/DATA_STORAGE.md`.** Lab docs: `~/projects/lab-runtime/docs/` on the server (repo `thovicheka/cloud-ai-lab`).

The lab (built 2026-10-12 to 2026-10-17) is an always-on Hetzner server `lab` reached only through Tailscale, with Cloudflare R2 for big files, Modal for GPUs, Weights & Biases for tracking, a self-hosted Prefect server for the job queue and a Telegram bot for notifications. This project is the lab's second project (after `natalia`) and follows the same rules as `~/projects/lab-runtime/CLAUDE.md`.

## 1. Where each thing lives
| Layer | Holds | Where | Rule |
|---|---|---|---|
| Code + numbers | this repo: systems, harness, `results/*/metrics.json`, 20 demo clips per system, thesis chapters, agent files | GitHub `thovicheka/khmer-speaker-anonymization` (private); server working copy `~/projects/khmer-speaker-anonymization` | the only source of truth for a number is `results/<id>/metrics.json`; agents commit to `task/<id>-<name>` branches, the human merges |
| Big files | `data/`, `results/*/eval_audio/`, `eval_cache/`, fine-tune checkpoints, HF model cache | R2 bucket `cloud-ai-lab`, prefix `khmer-speaker-anonymization/` (layout in §2); the server's disk is only a staging area | never in git; `rclone copy` only, never `rclone sync` or `delete` on real data |
| Compute | system runs (`shared.batch`), evaluation (`shared.eval.run`, `attacker`), fine-tunes (B3, B6, E1) | **Modal** GPU jobs started by the human (`cloud/jobs/`, to be written per system); the Mac stays the fallback | the server has 2 vCPU / 4 GB: it never runs models. Paid jobs are started by the human only, after the Prefect approval gate |
| Queue + notifications | one Prefect flow per job kind, work pool `ksa` (own pool, like `natalia`), ▶️ ✅ ❌ messages on Telegram | Prefect server on `lab` (UI `http://lab:4200`), `lab.notify` from lab-runtime | flows wait on Modal; they are light |
| Runs + reports | one W&B run per system (card as config, metrics as summary, demo clips as audio), a `leaderboard` table | W&B project `khmer-speaker-anonymization` (`cloud/log_results_to_wandb.py`) | run it after every evaluation; W&B reports replace screenshots in meetings |

## 2. R2 layout (`r2:cloud-ai-lab/khmer-speaker-anonymization/`)
| Prefix | Content | From `cloud/DATA_MANIFEST.md` |
|---|---|---|
| `datasets/khm/` | 16 kHz eval + demo clips (eval_v1, eval_v2) — **mandatory for every run** | A/B, 97 MB |
| `datasets/attacker/libri100/` | semi-informed attacker training set | 284 MB |
| `datasets/raw/{slr42_hf,iany}/` | source corpora | 1.6 GB |
| `datasets/pools/<name>/` | target pools, features and weights, one folder per `data/<agent>/<name>/` (`ddd_pool`, `knnvc_pool_ddd`, `knnvc_pool_testclean`, `SSL-SAS`, `sslsas`, `private_knnvc`, `private_knnvc_km`; the exact map is in `cloud/jobs/eval_system.py`) | 10 GB, per system |
| `runs/<system_id>/eval_audio/` | the 832 anonymized evaluation outputs per system (the evidence behind `metrics.json`) | 1.6 GB total (the manifest's 3.9 GB includes caches) |
| `runs/<system_id>/eval_cache/` | ECAPA / ASR / UTMOS feature caches | regenerable |
| `checkpoints/<run>/` | fine-tune checkpoints (best + latest only, lab rule) | B6 vocoder, B3 predictors, E1 attacker |
| `hf-cache/` | optional mirror of the Hugging Face model cache for Modal volumes | several GB |

Upload path: Mac → `rsync` over Tailscale into `~/projects/khmer-speaker-anonymization/data/…` on the server → `rclone copy` to R2 (the server already holds the R2 token; the Mac never needs it). Commands in `SETUP_GUIDE.md` §2.

## 3. Workflow for a system run in the lab
1. Human: approve the Prefect flow run (`http://lab:4200` → Deployments → `ksa-eval/<system>` → Run). Telegram first sends a 📋 report (the model, the machine, time and cost, expected and worst case), then the ⏸️ link; after the run, a 📊 results report (real time and cost, scores next to the original) or a ❗ failure report (`cloud/flows/report.py`).
2. Modal job (T4 or A10G): pull `datasets/khm` + the system's pool from R2, run `shared.batch` then `shared.eval.run` and `attacker`, write `runs/<id>/eval_audio` back to R2, return `metrics.json`.
3. Flow commits `results/<id>/metrics.json` on a `task/…` branch and pushes; `cloud/log_results_to_wandb.py` logs the run.
4. Human reviews the PR, merges, pulls on the Mac.
Step 2 is `cloud/jobs/eval_system.py` (Modal function, one registry entry per Track B system and its R2 inputs) wrapped by `cloud/flows/eval_system.py` (Prefect flow `ksa-eval`, one deployment per system, R2 checks then `ask_approval`). Written 2026-10-18; first real run 2026-10-19 (`b_km_knnvc_kmpool_samegender_v2`, 1 h 31 min on Modal, about $1.37 with CPU and memory); steps 3-4 (commit, W&B) are still manual. Track A systems and `shared.eval.attacker` still run on the Mac.

## 4. Access
| Who | Gets |
|---|---|
| Advisor | W&B project (viewer): leaderboard table + demo audio; the website on `http://lab:7860` during meetings (Tailscale) or a temporary Tailscale Funnel link |
| Teammates | GitHub collaborator (push, branches + PRs), W&B member, Tailscale invite for `lab`, no R2 keys (use the server) |
| Agents on the server | `claude` in `tmux` inside `~/projects/khmer-speaker-anonymization`, rules in `CLAUDE.md` §"On the lab server" |

## 5. Decisions (closed 2026-10-18)
1. Storage: Cloudflare R2, bucket `cloud-ai-lab`, prefix above (lab standard; no new bucket).
2. Compute: Modal GPU jobs from the server; Colab notebooks stay as a fallback. No new VM.
3. W&B: project `khmer-speaker-anonymization`; entity = the lab's W&B account until a team entity exists.
4. Repo: `thovicheka/khmer-speaker-anonymization`, private until the advisor approves public release.
5. Demo clips (45 MB) stay in git so the website works from a clone.
