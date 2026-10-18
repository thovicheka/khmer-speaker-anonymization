# cloud/SETUP_GUIDE.md — from this folder to GitHub and to the lab server, step by step

Written 2026-10-18 for the user (team lead). Every command below runs on the Mac unless the line says **on the server**.
Follow the parts in order. Each part ends with a check so you know it worked before moving on.

## 0. What was true on 2026-10-18 (checked, not assumed)
| Item | State |
|---|---|
| This folder | 20 MB of files to commit (45 MB more as 400 demo clips in `results/*/audio/`, kept on purpose). **Not yet a git repo.** It sits *inside* the old repo `Speech-Model-Base-Research`, which is why that repo shows it as untracked |
| New GitHub account | `thovicheka`. The SSH key `~/.ssh/id_ed25519_lab` (comment `thovicheka-new-github-account`) is already registered there; `ssh -T github-lab` answers "Hi thovicheka!" |
| Old GitHub account | `Vicheese369`, remote of the old repo over HTTPS. Leave it as is |
| `~/.ssh/config` | `Host github.com` points to a key file `~/.ssh/PrivateAccount` that **does not exist**. Harmless today (SSH fell back to another key), but fix it in step 1.2 so pushes are predictable |
| Lab server | Hetzner CPX22, Tailscale name `lab`, online, part of the cloud-ai-lab (Prefect, R2, Modal, W&B, Telegram all set up). `ssh lab` works after adding `UseKeychain yes` to the `Host lab` block (the key has a passphrase) |
| Tools missing on the Mac | `gh`, `rclone`, `wandb`, `hcloud` are not installed. Only `gh` is needed for Part 1; `rclone` only if you choose bucket storage |

## 1. GitHub: new private repo on the `thovicheka` account

### 1.1 Move the folder out of the old repo and give it a plain name
A repo inside another repo confuses git, and spaces plus `&` in a folder name break many shell commands.
```bash
mkdir -p ~/Projects
mv "/Users/thovicheka/Downloads/Speech-Model-Base-Research/Khmer Speaker Anonymization" ~/Projects/khmer-speaker-anonymization
cd ~/Projects/khmer-speaker-anonymization
```
Check: `ls` shows `CLAUDE.md README.md cloud/ systems/ shared/ results/ ...` and `git status` says "not a git repository".

### 1.2 Make SSH use the new account's key for github.com
Edit `~/.ssh/config`: in the block `Host github.com`, replace the line `IdentityFile ~/.ssh/PrivateAccount` with `IdentityFile ~/.ssh/id_ed25519_lab` and add `IdentitiesOnly yes`. The existing `Host github-lab` alias keeps working too.
Check: `ssh -T git@github.com` prints `Hi thovicheka!`.

### 1.3 Install the GitHub CLI and log in to the new account
```bash
brew install gh
gh auth login          # choose: GitHub.com → SSH → upload key? No (already there) → Login with a web browser
gh auth status         # must say: Logged in to github.com account thovicheka
```

### 1.4 Set the author identity for this repo only
```bash
cd ~/Projects/khmer-speaker-anonymization
git init -b main
git config user.name  "thovicheka"
git config user.email "vichekatho4@gmail.com"   # or the new account's email; use the one GitHub shows under Settings → Emails
```
If you want the commits to count on the new account's profile, the email must be one that is verified on that account.

### 1.5 Look before the first commit
```bash
git add -A
git status --short | wc -l            # expect roughly 1,000 files
git status --short | grep -E "\.(wav|pt|pth|safetensors)$" | grep -v "results/.*/audio/" # expect nothing
du -sh .git                           # expect well under 100 MB
grep -rIl -E "hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}" . --exclude-dir=.git   # expect nothing (no tokens)
```
If the second command lists files, they are large audio or weights that `.gitignore` missed: add the pattern to `.gitignore`, then `git rm --cached <file>` and re-check.

### 1.6 First commit and the repo on GitHub
```bash
git commit -m "Initial commit: Khmer voice privacy capstone (code, harness, results metadata, chapters, cloud lab plan)"
gh repo create khmer-speaker-anonymization --private --source=. --remote=origin --push
```
Check: `git remote -v` shows `git@github.com:thovicheka/khmer-speaker-anonymization.git` and https://github.com/thovicheka/khmer-speaker-anonymization opens with the README rendered.
Keep it **private** until the advisor approves releasing anonymized audio derived from CC-BY-SA corpora (`cloud/README.md` §5.4).

### 1.7 Access for the team
```bash
gh repo edit --enable-issues
for u in <teammate1> <teammate2> <teammate3> <teammate4> <teammate5>; do gh api -X PUT repos/thovicheka/khmer-speaker-anonymization/collaborators/$u -f permission=push; done
gh api -X PUT repos/thovicheka/khmer-speaker-anonymization/collaborators/<advisor-github-username> -f permission=pull
```
Rule from `cloud/README.md`: teammates work on a branch per task and open a pull request to `main`; only you merge.

### 1.8 Connect Claude Code on the web (optional)
At https://claude.ai/code connect GitHub, pick `thovicheka/khmer-speaker-anonymization`, set network access to Full, then paste `agents/scripts/cloud_manager_prompt.md` after updating its "where you are" block (server spec, data location). Docs: https://code.claude.com/docs/en/claude-code-on-the-web

### 1.9 Tidy the old repo
In `Speech-Model-Base-Research`, the folder you moved away no longer appears. Commit the remaining pending work there when you want (`git add -A && git commit -m "..." && git push`), or leave that repo frozen as the pre-split archive. Nothing in the new repo depends on it.

## 2. The lab server: this project inside the cloud-ai-lab

The server already exists and is fully set up (Stage 1 of `thovicheka/cloud-ai-lab`): Hetzner CPX22 in Singapore, Ubuntu 24.04, 2 vCPU / 4 GB, Tailscale-only access, user `thovicheka`, Prefect server, R2 remote, Modal CLI, W&B and Telegram. **It is a control plane, not a compute box**: it holds the code, the queue and the agents; models run on Modal GPUs or on the Mac.

### 2.0 Done on 2026-10-18 (by the lead session)
- `ssh lab` works again. Cause of the earlier refusal: the Hetzner key has a passphrase and the `Host lab` block lacked `UseKeychain yes`; added.
- Repo cloned to `~/projects/khmer-speaker-anonymization` on the server (107 MB with the demo clips).
- `data/khm` (97 MB) copied to the server and to `r2:cloud-ai-lab/khmer-speaker-anonymization/datasets/khm`.
- `.env.example`, `cloud/README.md` (lab layout), `CLAUDE.md` lab rules.

### 2.1 Secrets on the server  (**on the server**, you, once)
```bash
cd ~/projects/khmer-speaker-anonymization
cp ~/projects/lab-runtime/.env .env        # same R2 / W&B / Telegram keys as the lab
nano .env                                   # add: WANDB_PROJECT=khmer-speaker-anonymization, WANDB_ENTITY=<your W&B user or team>
```
Check: `grep -c = .env` prints at least 8; `git status` does not list `.env`.

### 2.2 Upload the rest of the data (Mac → server → R2), in this order
Run from the Mac inside the old repo. Each `rsync` is restartable; `rclone copy` only adds, never deletes.
```bash
cd /Users/thovicheka/Downloads/Speech-Model-Base-Research
P=lab:~/projects/khmer-speaker-anonymization
rsync -aP data/attacker/libri100/ $P/data/attacker/libri100/                                # 284 MB
for d in results/*/eval_audio; do rsync -aP "$d/" "$P/results/$(basename $(dirname $d))/eval_audio/"; done   # 1.6 GB, the evidence (macOS ships openrsync: no --include filters, no --info)
rsync -aP data/raw/slr42_hf/ $P/data/raw/slr42_hf/ && rsync -aP data/raw/iany/ $P/data/raw/iany/   # 1.6 GB
```
Then **on the server** (inside `tmux`), push each folder to R2 and free the disk when done:
```bash
cd ~/projects/khmer-speaker-anonymization
R=r2:cloud-ai-lab/khmer-speaker-anonymization
rclone copy -P data/attacker/libri100 $R/datasets/attacker/libri100
for d in results/*/eval_audio; do id=$(basename $(dirname $d)); rclone copy -P $d $R/runs/$id/eval_audio; done
rclone copy -P data/raw/slr42_hf $R/datasets/raw/slr42_hf && rclone copy -P data/raw/iany $R/datasets/raw/iany
rclone size $R          # expect ≈ 3.6 GB
```
Pools (`data/a_agent/*pool*`, `data/b_agent/*`, 10 GB) go up the same way under `datasets/pools/<name>/` only when a Modal job for that system exists. The server disk (58 GB free) is staging only: delete `results/*/eval_audio` there after the copy is verified.

### 2.3 Log the existing results to W&B  (**on the server**)
Light work (JSON + 45 MB of clips), fine on the 4 GB box:
```bash
cd ~/projects/khmer-speaker-anonymization
uv venv .venvs/wandb && uv pip install --python .venvs/wandb/bin/python -r cloud/requirements.txt
set -a; . ./.env; set +a
.venvs/wandb/bin/python cloud/log_results_to_wandb.py --dry-run     # 20 systems listed, nothing sent
.venvs/wandb/bin/python cloud/log_results_to_wandb.py --audio       # one run per system + leaderboard table
```
Check: https://wandb.ai → project `khmer-speaker-anonymization` shows the systems and the `leaderboard` table.

### 2.4 GPU evaluation on Modal (next agent task, not yet written)
Give an agent on the server this task: *"Read CLAUDE.md and cloud/README.md. On branch `task/c1-modal-eval`, write `cloud/jobs/eval_system.py`: a Modal function (T4, `shared/eval/requirements.txt` + the system's requirements) that downloads `datasets/khm` and the system's pool from R2 with `lab.storage`, runs `shared.batch` and `shared.eval.run` for one `--system`, uploads `runs/<id>/eval_audio` to R2 and returns `metrics.json`. Wrap it in a Prefect flow with `ask_approval` and `notify_job` like `flows/train.py` in lab-runtime, work pool `ksa`. Do not run it."* Then you create the pool (`prefect work-pool create ksa --type process`), deploy the flow, and run the first system from `http://lab:4200`; Telegram shows the cost before anything is charged.

### 2.5 Agents on the server
```bash
ssh lab
tmux new -s ksa
cd ~/projects/khmer-speaker-anonymization && claude
```
Paste a task in the cloud-ai-lab format (Context / Branch / Job / Decisions / Limits / Finish). The agent reads `CLAUDE.md` (lab rules at the bottom) and works on a `task/…` branch; you merge on GitHub and `git pull` on the Mac and on the server. The earlier `agents/scripts/cloud_manager_prompt.md` remains for Claude Code on the web (claude.ai/code), which is a separate, optional workspace with no access to the lab's data.

### 2.6 Website for teammates (optional, Tailscale only)
`website/app.py` in plain mode only reads `results/` (no models), so it fits on the server. In `tmux`: `uv venv .venvs/website && uv pip install --python .venvs/website/bin/python -r website/requirements.txt && .venvs/website/bin/python website/app.py --no-warmup` → teammates on the tailnet open `http://lab:7860`. Measure memory first (`free -h`); stop it after the meeting. No public link without the advisor's approval.

## 3. Still open
1. W&B entity: your personal account or a team entity for the six students and the advisor (viewer). Set `WANDB_ENTITY` in `.env` accordingly.
2. Teammates: GitHub collaborator invites (step 1.7) and Tailscale invites for `lab` (https://login.tailscale.com/admin/users).
3. Rename UTMOS to MOS in the docs and the `utmos` metrics key (your decision of 2026-10-18), as one separate commit.
