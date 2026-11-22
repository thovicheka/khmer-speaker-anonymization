# .github/: GitHub settings for this repository

**Purpose:** files GitHub reads to run the automatic checks and to set up pull requests.
(This file is called `ABOUT.md` and not `README.md` on purpose: GitHub would show a `README.md` in this folder
as the front page of the whole repository.)

| File | What |
|---|---|
| `workflows/checks.yml` | The automatic checks on every pull request and on `main`: the pre-commit rules on the changed files, then the tests |
| `ci-requirements.txt` | The Python libraries those tests need (CPU-only PyTorch is installed first) |
| `pull_request_template.md` | The text every new pull request starts with: what and why, which task, how it was tested, a checklist |
| `CODEOWNERS` | Who GitHub asks to review each part of the repository (the team leader, for now) |
