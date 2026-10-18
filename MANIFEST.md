# MANIFEST: provenance of this folder

Built 2026-10-15 from the parent repo `Speech-Model-Base-Research` (commit 17c8609 + uncommitted work) by `build_subrepo.py` (copy, never move). Research docs renumbered: 06→01, 07→02, 08→03, 09→04, 10→05, 11→06, 12→07, 13→08, 14→09. Parent docs 01–05 (landscape, feasibility, deepfake plan, language catalog, difficulty ranking) are pre-topic background and were not copied; references to them now read `Speech-Model-Base-Research/research/0X…`.

Cross-references rewritten in 68 text files.

| Source (parent repo) | Destination (this repo) | Note |
|---|---|---|
| `research/06_anonymization_project_plan.md` | `research/01_anonymization_project_plan.md` | renamed |
| `research/07_requirements_analysis.md` | `research/02_requirements_analysis.md` | renamed |
| `research/08_problems_data_architecture_demos.md` | `research/03_problems_data_architecture_demos.md` | renamed |
| `research/09_dataset_inventory.md` | `research/04_dataset_inventory.md` | renamed |
| `research/10_existing_systems_survey.md` | `research/05_existing_systems_survey.md` | renamed |
| `research/11_khmer_adaptation_methods.md` | `research/06_khmer_adaptation_methods.md` | renamed |
| `research/12_data_chapter.md` | `research/07_data_chapter.md` | renamed |
| `research/13_evaluation.md` | `research/08_evaluation.md` | renamed |
| `research/14_methods_overview.md` | `research/09_methods_overview.md` | renamed |
| `systems/` | `systems/` | 112 files. no __pycache__, no weights |
| `shared/` | `shared/` | 97 files. no __pycache__, no audio |
| `results/` | `results/` | 549 files: metrics*.json, system.json, run_log.json, compare*.json, sweep json, audio/ demo clips (20/system). Excluded: eval_audio/ (832 wav/system), eval_cache/, *.pt |
| `website/` | `website/` | 26 files. no build/, no __pycache__, mock wavs excluded |
| `production_ready/` | `production_ready/` | 13 files. no tmp/, no __pycache__ |
| `demo/khmer_anonymization_demo.py` | `demo/khmer_anonymization_demo.py` |  |
| `demo/requirements.txt` | `demo/requirements.txt` |  |
| `demo/outputs/` | `(not copied)` | 10 MB first-demo wavs + html, regenerate with the script |
| `scripts/` | `agents/scripts/` | 3 files. agent launcher + cloud manager prompt |
| `TASKS.md` | `TASKS.md` |  |
| `PROGRESS.md` | `PROGRESS.md` |  |
| `TEAM.md` | `TEAM.md` |  |
| `CLAUDE.md` | `agents/CLAUDE_parent_repo.md` | original handoff file of the parent repo (new root CLAUDE.md is written separately) |
| `~/.claude/projects/.../memory/*.md` | `agents/memory/` | Claude Code auto-memory of the lead tab |

## Not copied (not part of the anonymization project or too large for git)
| Path | Why |
|---|---|
| `course/`, `bootcamp/` | separate teaching material (1-day speech course, 20 h bootcamp) |
| `research/01–05` | pre-topic survey / deepfake recommendation (superseded) |
| `data/` (21 GB) | raw corpora, pools, attacker sets: see `cloud/DATA_MANIFEST.md` for cloud upload |
| `results/*/eval_audio/`, `eval_cache/`, `*.pt` | 3.9 GB eval outputs + feature caches: cloud storage |
| `.venv`, `.venvs/` (19 GB) | per-system virtualenvs: rebuild from each `requirements.txt` |
| `demo/outputs/` | first-week demo outputs, regenerable |

## Added or changed after the split
| Date | Path | Change |
|---|---|---|
| 2026-10-16 | `proposal/CAPSTONE_PROPOSAL.md` | New: capstone proposal text (draft; the team's SharePoint Word copy is the official one) |
| 2026-10-16 | `CLAUDE.md`, `README.md` | Project level corrected to year-3 bachelor's capstone of Group 11 (six students); window 9 Oct 2026 to 31 Mar 2027 replaces the old 31 Oct deadline |
| 2026-10-16 | `agents/memory/user-profile.md`, `agents/memory/MEMORY.md` | Synced with the lead tab's corrected memory (bachelor's student, team leader, plain-language docs) |
| 2026-10-18 | `cloud/SETUP_GUIDE.md` | New: step-by-step guide to the new GitHub repo and the Hetzner lab server |
