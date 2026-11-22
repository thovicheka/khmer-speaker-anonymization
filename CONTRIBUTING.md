# How we work together

The team rulebook for the Khmer Speaker Anonymization capstone (Group 11). Read it once before your first change.
It takes about 10 minutes. If something here is unclear, ask the team leader: that is a bug in this file.

**In one sentence:** every change starts from an **agreed task**, is made on its own **branch**, arrives as a **pull request**,
passes the **automatic checks**, is **reviewed**, and only then goes into `main`.

---

## 1. One-time setup (about 20 minutes)

1. **Accept the invitation** to the repository (GitHub sends it by email).
2. **Tell git who you are**, with the same email as your GitHub account. This is how your commits are counted as *your*
   contribution, so the advisor can see it:
   ```bash
   git config --global user.name  "Your Name"
   git config --global user.email "the-email-of-your-github-account@example.com"
   ```
3. **Download the repository** (any folder you like):
   ```bash
   git clone https://github.com/thovicheka/khmer-speaker-anonymization.git
   cd khmer-speaker-anonymization
   ```
4. **Turn on the automatic checks** that run before every commit (Python 3.10+ needed):
   ```bash
   pip install pre-commit
   pre-commit install
   ```
   From now on, `git commit` first checks your files: no file over 5 MB, no keys or `.env`, notebook outputs removed.
5. **Your keys:** copy `.env.example` to `.env` and fill in the personal keys the team leader gives you.
   `.env` is ignored by git and must never be committed or sent in a chat.
6. **VS Code:** open the repository folder. Install the extensions VS Code suggests (Python, Jupyter).
   The shared settings in `.vscode/` make VS Code skip data folders and environments, so it stays fast.
   If you only work on one area (for example `apps/web`), you can open just that folder.
7. **Python environments** go in `.venvs/<name>/` inside the repository (ignored by git), one per area, for example:
   ```bash
   python3 -m venv .venvs/api && .venvs/api/bin/pip install -r apps/api/requirements.txt
   ```
   (Windows: `.venvs\api\Scripts\pip`.)

## 2. Everyday workflow

| Step | What you do | Command / where |
|---|---|---|
| 1. Pick a task | Work on a task agreed with the team leader (how tasks are tracked will be decided later) | team meeting / chat |
| 2. Get the latest code | Always start from an up-to-date `main` | `git switch main` then `git pull` |
| 3. Make a branch | Name: `task/<short-name>` (short, lowercase, words joined by `-`) | `git switch -c task/anonymize-endpoint` |
| 4. Work and commit | Small commits, each with a clear message (see below) | `git add <files>` then `git commit -m "..."` |
| 5. Upload | First push of a new branch | `git push -u origin task/anonymize-endpoint` |
| 6. Open a pull request | On GitHub, "Compare & pull request". Say which task it is in the description and fill in the checklist. | GitHub |
| 7. Checks | The automatic checks run. Red ✗ = open "Details", fix, commit, push again. | GitHub → the PR's "Checks" |
| 8. Review | The team leader reviews. Answer each comment with a fix (commit + push) or a reply. | GitHub → the PR's "Files changed" |
| 9. Merge | The team leader merges. | |
| 10. Clean up | Go back to `main` and delete your local branch | `git switch main`, `git pull`, `git branch -d task/anonymize-endpoint` |

**Never push to `main` directly.** Every change goes through a pull request, including small ones and documentation.

### Good commit messages
Short, in the imperative, saying *what* changed:
- ✅ `Add /anonymize endpoint to the API`
- ✅ `Fix CER on clips shorter than 1 second`
- ❌ `update`, `fix`, `asdf`, `final version 2`

### Keeping your branch up to date
If `main` changed while you were working (GitHub says "This branch is out-of-date"):
```bash
git switch main && git pull
git switch task/anonymize-endpoint
git merge main
```
If git reports a **conflict**, VS Code shows both versions of the lines. Keep the right one, save, then
`git add <file>` and `git commit`. If you are not sure, stop and ask: a wrong conflict fix can delete a teammate's work.

## 3. Where things go

| Folder | What goes in it |
|---|---|
| `systems/<id>/` | One anonymization system: `anonymize.py`, `README.md`, `requirements.txt` |
| `shared/eval/`, `shared/sets/` | The official evaluation and the frozen test lists. Changes here affect every result: discuss first. |
| `results/<id>/` | Official scores (`metrics.json`), written by `shared/eval`, not by hand |
| `experiments/<date>_<name>/` | One training or fine-tuning run: config, command, README with the result (`experiments/README.md`) |
| `notebooks/<your-name>/` | Your exploration notebooks (`notebooks/README.md`) |
| `packages/anonymizer/` | The one model the product uses. Changed only by a reviewed PR after evaluation. |
| `apps/api/`, `apps/web/`, `apps/mobile/` | The product. Uses `packages/anonymizer` only, never `systems/`. |
| `scraping/`, `collection/`, `cloud/` | Making datasets, the recording site, where data lives |
| `research/`, `literature/` | Thesis chapters and paper notes |

## 4. Never commit

| Never commit | Why | Instead |
|---|---|---|
| `.env`, keys, passwords, tokens | Anyone with the repo could use them, and git keeps them **forever**, even after you delete them | Keep them in `.env`; read them with `os.environ[...]` |
| Datasets, audio, recordings | The repo would become huge, and some audio is private | Cloudflare R2 (`cloud/DATA_MANIFEST.md`). Only exception: the 20 demo clips in `results/<id>/audio/` |
| Model checkpoints (`*.pt`, `*.safetensors`) | Hundreds of MB each | R2 `checkpoints/`; write the path in the experiment README |
| Notebook outputs | Make notebooks huge; every save stays in the history | Cleared automatically by the pre-commit check |
| Python environments (`.venv/`, `.venvs/`) | Thousands of files, different per computer | `requirements.txt` |
| Any file over 5 MB | Same as above | R2 |

**If you committed a secret by mistake: tell the team leader immediately.** Deleting the line is not enough; the key must be
replaced. Nobody gets blamed for reporting it, but waiting makes it worse.

## 5. Research rules (so our numbers can be trusted)

1. **Official numbers come only from `shared/eval`** (`results/<id>/metrics.json`), never from a notebook.
2. **Tune on `dev`, report on `test`.** Never pick settings by looking at test results.
3. **Never measure CER on DDD data**: the CER model (Qwen3-ASR-Khmer) was trained on it.
4. **Every experiment records** the git commit, the dataset version, the config and the W&B link (`experiments/README.md`).
5. **A failure is a result.** Write down what did not work and why, in the experiment README.
6. **Spending money** (Modal, rented GPUs, paid APIs) needs the team leader's OK first, with a cost estimate.
7. **Private data stays private:** scraped audio is never put on a public page or sent outside the team (`cloud/DATA_STORAGE.md` §8).

## 6. Reviews

**When you open a PR**, make it easy to review: one topic per PR, a clear description, and how you tested it.
Smaller PRs get reviewed faster.

**The reviewer checks:**
- Does it do what the task asked, and nothing unrelated?
- Is it in the right folder? Does it follow the rules above?
- Do the automatic checks pass?
- Would a teammate understand it in a month (names, comments where the code is not obvious, README updated)?

**When you get review comments:** they are about the code, not about you. Fix and push to the same branch: the PR updates by itself.

## 7. When something goes wrong

| Problem | What to do |
|---|---|
| A check fails before your commit | Read the message: it says which file and why. Fix it and commit again. Notebook outputs are removed for you: just `git add` the notebook again and commit. |
| You pushed to `main` by mistake | Tell the team leader; it is fixed with `git revert`. Do not try to rewrite history. |
| `git push` is rejected | Someone else pushed to the same branch: run `git pull`, then push again. Never use `git push --force` on a shared branch. |
| Merge conflict you do not understand | Stop and ask. Do not delete the other version to make it go away. |
| You committed a secret | Tell the team leader immediately (section 4). |

## 8. Help
- **Questions about a task:** ask the team leader or in the team chat; questions about a pull request go in its comments.
- **Stuck for more than 30 minutes:** ask in the team chat. Being stuck quietly costs more time than asking.
- **Links to every site** (Jupyter, data browser, systems website): `WEBSITES.md`.
