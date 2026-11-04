# agents/ — memory and launch kit for the Claude agents

The project is run by one lead Claude Code session plus up to four worker agents (`TASKS.md` roster, `TEAM.md` role guide). This folder keeps what those agents need to resume work in a fresh clone or a cloud VM.

| Path | What | Used by |
|---|---|---|
| `../CLAUDE.md` | Handoff: read first, then `PROGRESS.md` | every session (Claude Code loads it automatically) |
| `memory/*.md` | Claude Code auto-memory of the lead tab (user profile, confirmed topic, rigor preference, formatting rules, tutoring style). To restore it on another machine, copy these files into `~/.claude/projects/<project-slug>/memory/` and add the one-line pointers from `memory/MEMORY.md` | lead tab |
| `scripts/agent.sh`, `scripts/start_agents_kitty.sh` | Start the 4 worker tabs on a Mac (kitty terminal), each named AGENT-D/A/B/E so the agent knows its role | user |
| `scripts/agent.sh web --go` | **collection-web**: the agent for the recording website (`collection/`) and its Kali deployment. `scripts/agent.sh web` resumes its last conversation | user |
| `scripts/agent.sh scraper --go` | **collection-scraper**: the agent for the scraping pipeline (`scraping/`), its automatic loop and progress dashboard on the Kali server. `scripts/agent.sh scraper` resumes its last conversation | user |
| `scripts/cloud_manager_prompt.md` | Prompt for a Claude Code **cloud** session acting as LEAD/manager that spawns the workers as background subagents. Update its "where you are" section for the lab VM (GPU, storage mount, W&B) | user |
| `CLAUDE_parent_repo.md` | The parent repo's original handoff file, for reference | — |

Rules every agent follows (`TASKS.md` §0): edit only owned paths, claim tasks on the board before starting, append a dated entry to `PROGRESS.md` when done, never commit/push/deploy, never invent numbers, respect the compute lock when sharing a machine.
