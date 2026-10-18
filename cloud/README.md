# cloud/ — running this project in the cloud AI/ML lab

Why cloud: the Mac can neither store (21 GB `data/` + 3.9 GB result audio + 19 GB venvs) nor compute (no CUDA; CosyVoice RTF 5.6, Seed-VC 10.3 on CPU) what the project needs, and teammates and the advisor must see real outputs without cloning anything.

**Step-by-step setup (GitHub account, server, data copy): `cloud/SETUP_GUIDE.md`.**

## 1. Three layers, one rule each
| Layer | Holds | Tool | Rule |
|---|---|---|---|
| **Code + numbers** | this repo: systems, harness, `results/*/metrics.json`, demo clips, thesis chapters, agent memory | GitHub (private repo, team + advisor as collaborators) | the only source of truth for a number is `results/<id>/metrics.json` committed by the run that made it |
| **Large files** | `data/`, `results/*/eval_audio/`, `eval_cache/`, model weights, HF cache: `DATA_MANIFEST.md` | object storage bucket mirroring the repo layout, synced with `rclone` (or a Hugging Face dataset repo for the public CC-BY-SA parts) | never in git; every VM mounts or syncs only the folders its job needs |
| **Runs + reports** | one W&B run per system (card as config, metrics as summary, demo clips as audio), a `leaderboard` table, training curves of fine-tunes (B6 vocoder, B3 predictors, E1 attacker) | [Weights & Biases](https://wandb.ai) team project `khmer-speaker-anonymization` | `python cloud/log_results_to_wandb.py` after every evaluation; W&B Reports replace screenshots in meetings |

## 2. Workflow on a cloud VM (GPU)
```bash
git clone <this repo> && cd khmer-speaker-anonymization
rclone sync <bucket>/khmer-speaker-anonymization/data data            # or only data/khm + the pool this system needs
export HF_HOME=<bucket mount>/hf-cache WANDB_PROJECT=khmer-speaker-anonymization WANDB_ENTITY=<team>
python3 -m venv .venvs/eval && .venvs/eval/bin/pip install -r shared/eval/requirements.txt
python3 -m venv .venvs/<id> && .venvs/<id>/bin/pip install -r systems/<id>/requirements.txt   # CUDA torch first
.venvs/<id>/bin/python -m shared.batch --system <id> --entrypoint systems/<id>/anonymize.py:anonymize
.venvs/eval/bin/python -m shared.eval.run --system <id>                                        # → results/<id>/metrics.json
.venvs/eval/bin/python -m shared.eval.attacker --system <id>                                   # semi-informed EER
python cloud/log_results_to_wandb.py --system <id> --audio
rclone sync results/<id>/eval_audio <bucket>/khmer-speaker-anonymization/results/<id>/eval_audio        # keep the evidence
git add results/<id> && git commit -m "results: <id> eval_v2" && git push
```
One job per VM replaces the Mac's `.gpu.lock` rule. Everything in `shared/eval` is device-agnostic (`cpu` / `mps` / `cuda`); the device is part of the cache key, so re-evaluating a system on CUDA recomputes its caches once.

Claude Code cloud sessions: `agents/scripts/cloud_manager_prompt.md` is the LEAD prompt; update its "where you are" block with the VM spec, the bucket mount and the W&B project before pasting.

## 3. What goes where (first upload)
See `DATA_MANIFEST.md`. Order: `data/khm/` (97 MB, mandatory) → `results/*/eval_audio/` (3.9 GB, evidence) → raw corpora (2.6 GB) → derived pools (10 GB) → third-party checkouts (optional, re-clone).

## 4. Access for teammates and the advisor
| Who | Needs | Give |
|---|---|---|
| Advisor | listen + compare + see the table, no setup | W&B project (viewer) with the `leaderboard` table and demo audio; the Gradio website deployed from `website/build_space.py` (Hugging Face Space) or a VM URL from `website/run_lab.sh` |
| Teammates (AGENT roles) | run + evaluate systems, write chapters | GitHub write access (branch per task, PR to `main`), W&B member, bucket read/write, one VM each or a shared queue |
| Public (after advisor OK) | the flagship only | `production_ready/` service in a container; demo clips already in git |

## 5. Decisions still open (answer these and the scaffold is complete)
1. **Storage provider**: Google Cloud Storage / AWS S3 / Hugging Face Hub (free for public CC-BY-SA data; private repos also work) / Google Drive? `rclone` handles all of them; HF Hub additionally gives the dataset a citable page.
2. **Compute provider**: Colab Pro (notebooks already exist: `systems/*/colab_*.ipynb`), a rented GPU VM (Lambda, RunPod, Vast), Modal, or the university's cluster? This decides whether `cloud/` gets a job-submission script or just the VM recipe above.
3. **W&B entity**: personal account or a team entity (free for academic teams) so the advisor can be a viewer?
4. **Repo name and visibility**: suggested `khmer-speaker-anonymization`, private until the advisor approves public release of anonymized audio derived from CC-BY-SA corpora.
5. Keep the 20 demo clips per system in git (45 MB, website works from a clone) or move them to the bucket too?
