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
| Lab server | Hetzner VM, public IP `5.223.48.87`, Tailscale name `lab` (`100.90.141.94`), still online. Port 22 is closed from the public internet (good), reachable only through Tailscale. `ssh lab` as user `thovicheka` with `~/.ssh/id_ed25519_hetzner` is refused ("Permission denied (publickey)"), so either the user or the key on the server differs from the Mac's config. Step 2.0 sorts this out |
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

## 2. The lab server (Hetzner VM, reached through Tailscale)

### 2.0 Decide: reuse the existing VM or rebuild it
First find out who you are on it. Try, in order, until one logs in:
```bash
ssh root@lab
ssh -i ~/.ssh/id_ed25519_hetzner root@5.223.48.87
```
- **Logs in:** continue at 2.3 (skip creating the server). Note the user name and fix `~/.ssh/config` (`Host lab` → `User root`, or add your user as in 2.2).
- **Nothing logs in:** open https://console.hetzner.cloud, select the server, use **Rescue → Reset root password** or the web console, add the public key below to `/root/.ssh/authorized_keys`, then continue at 2.3. Or delete it and rebuild (2.1), which takes about 10 minutes.
```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOju6ysgpeguIX0zDd0fqNMl4Seb2Vxdb7bn8+QxTK8P mac-to-hetzner
```

### 2.1 Create the server (rebuild path)
In https://console.hetzner.cloud: New project `khmer-speaker-anonymization` → **Security → SSH keys → Add** and paste the `mac-to-hetzner` public key above → **Servers → Add server**:
| Setting | Choice | Why |
|---|---|---|
| Location | Singapore | closest to Cambodia; the old VM was there (IP range 5.223.x.x) |
| Image | Ubuntu 24.04 | Python 3.12, long support |
| Type | CPX41 (8 vCPU, 16 GB) or CCX33 (dedicated 8 vCPU, 32 GB) | evaluation harness and kNN-VC run on CPU; CosyVoice and Seed-VC stay in Colab (no GPU on Hetzner Cloud VMs; GPU dedicated servers GEX44 cost far more) |
| Volume | 100 GB, ext4, mounted at `/mnt/lab` | `data/` 21 GB + `results/*/eval_audio/` 3.9 GB + venvs 19 GB + caches |
| Firewall | inbound: nothing (or 22/tcp only from your home IP) | all access goes through Tailscale |
| Cloud-init | paste the block below | installs Tailscale and the basics on first boot |
```yaml
#cloud-config
package_update: true
packages: [git, python3-venv, python3-pip, build-essential, ffmpeg, libsndfile1, rsync, htop, tmux]
runcmd:
  - curl -fsSL https://tailscale.com/install.sh | sh
  - tailscale up --ssh --authkey=<tailscale-auth-key from https://login.tailscale.com/admin/settings/keys>
```
If you leave `--authkey` out, run `tailscale up --ssh` once over the public SSH port, then close that port in the firewall.
Check: `tailscale status` on the Mac lists the new machine as `lab` (rename it in https://login.tailscale.com/admin/machines if needed).

### 2.2 First login and a normal user  (**on the server**)
```bash
ssh root@lab
adduser --disabled-password --gecos "" thovicheka
usermod -aG sudo thovicheka && echo "thovicheka ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/thovicheka
mkdir -p /home/thovicheka/.ssh && cp /root/.ssh/authorized_keys /home/thovicheka/.ssh/ && chown -R thovicheka: /home/thovicheka/.ssh && chmod 700 /home/thovicheka/.ssh
mkdir -p /mnt/lab && chown thovicheka: /mnt/lab     # the 100 GB volume; Hetzner mounts it automatically if you chose "automount"
exit
```
Check: `ssh lab` from the Mac (the config already says `User thovicheka`) logs in without a password.

### 2.3 Let the server read the GitHub repo  (**on the server**)
```bash
ssh-keygen -t ed25519 -C "lab-server" -f ~/.ssh/id_ed25519 -N ""
cat ~/.ssh/id_ed25519.pub
```
Add that public key as a **Deploy key** (read and write) at https://github.com/thovicheka/khmer-speaker-anonymization/settings/keys. Then:
```bash
ssh -T git@github.com                      # Hi thovicheka/khmer-speaker-anonymization!
cd /mnt/lab && git clone git@github.com:thovicheka/khmer-speaker-anonymization.git && cd khmer-speaker-anonymization
git config user.name "lab-server" && git config user.email "vichekatho4@gmail.com"
```

### 2.4 Environments and tests  (**on the server**)
```bash
cd /mnt/lab/khmer-speaker-anonymization
python3 -m venv .venvs/eval && .venvs/eval/bin/pip install -U pip && .venvs/eval/bin/pip install -r shared/eval/requirements.txt
.venvs/eval/bin/python -m pytest shared/tests -q          # expect 84 passed (synthetic audio, no data needed)
.venvs/eval/bin/python -m shared.eval.leaderboard         # rebuilds shared/eval/reports/leaderboard.md from results/*/metrics.json
```
Then one venv per system you will run there, exactly as `README.md` "Run (any machine)" shows. Install CPU torch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) to avoid the 2 GB CUDA wheels.

### 2.5 Data: copy from the Mac over Tailscale (no bucket needed yet)
Order and sizes from `cloud/DATA_MANIFEST.md`. Run from the Mac, inside the old repo where `data/` lives:
```bash
cd /Users/thovicheka/Downloads/Speech-Model-Base-Research
rsync -avP data/khm/ lab:/mnt/lab/khmer-speaker-anonymization/data/khm/                 # 97 MB, needed by every run
rsync -avP data/attacker/libri100/ lab:/mnt/lab/khmer-speaker-anonymization/data/attacker/libri100/   # 284 MB, semi-informed attacker
rsync -avP --include='*/' --include='eval_audio/**' --exclude='*' results/ lab:/mnt/lab/khmer-speaker-anonymization/results/   # 3.9 GB evidence
rsync -avP data/raw/ lab:/mnt/lab/khmer-speaker-anonymization/data/raw/                 # 2.6 GB corpora (or re-download on the server)
```
Pools and third-party checkouts (`data/a_agent/`, `data/b_agent/`, 10 GB plus 7 GB) only when a system on the server needs them; each system's README names its pool. Use `tmux` for anything longer than a few minutes so a dropped connection does not kill it.
Check: **on the server** `du -sh data results` and `ls data/khm`.

### 2.6 Run one system end to end  (**on the server**, inside `tmux`)
```bash
cd /mnt/lab/khmer-speaker-anonymization
python3 -m venv .venvs/b_km_knnvc_kmpool && .venvs/b_km_knnvc_kmpool/bin/pip install -r systems/b_km_knnvc_kmpool/requirements.txt
.venvs/b_km_knnvc_kmpool/bin/python -m shared.batch --system b_km_knnvc_kmpool --entrypoint systems/b_km_knnvc_kmpool/anonymize.py:anonymize
.venvs/eval/bin/python -m shared.eval.run --system b_km_knnvc_kmpool
git add results/b_km_knnvc_kmpool && git commit -m "results: b_km_knnvc_kmpool re-run on lab server" && git push
```
Pull on the Mac afterwards. One job at a time per machine replaces the Mac's `.gpu.lock` rule.

### 2.7 Website for the team (optional)
**On the server:** `cd /mnt/lab/khmer-speaker-anonymization && website/run_lab.sh --local --ignore-lock`, then on any device in the tailnet open `http://lab:7860`. Tailscale **Funnel** (`tailscale funnel 7860`) gives a public HTTPS link for a meeting; stop it afterwards. This keeps the 2026-10-03 decision (no permanent public site) while letting the six teammates use every system.

## 3. Still open (your call, then the scaffold in `cloud/README.md` §5 is complete)
1. Storage: with the server's 100 GB volume plus rsync, a bucket is not needed now. Add Hetzner Object Storage or Hugging Face Hub later if the team needs the data without the Mac.
2. Weights & Biases: create the team entity, `pip install wandb && wandb login` on the server, then `python cloud/log_results_to_wandb.py`.
3. Rename the Tailscale machine and the `Host lab` block if you rebuilt the VM.
