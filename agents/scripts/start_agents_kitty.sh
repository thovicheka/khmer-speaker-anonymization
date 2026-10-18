#!/usr/bin/env bash
# Open ONE kitty window with the core team AGENT-D, AGENT-A, AGENT-B and AGENT-E in a 2x2 grid (one kitty tab, 4 panes).
# Usage (from anywhere):
#   scripts/start_agents_kitty.sh            # fresh sessions resuming from PROGRESS.md handoffs (--go)
#   scripts/start_agents_kitty.sh --resume   # reopen the previous conversations of the same agents (pick each in its list)
# Permission mode for the agents: AGENT_PERMISSION_MODE (default: auto; e.g. "manual" to approve every tool call).
# In kitty: ctrl+shift+l cycles layouts, ctrl+shift+] / [ moves between panes, ctrl+shift+r resizes.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
mode="--go"; [[ "${1:-}" == "--resume" ]] && mode="" && shift
agents="${*:-D A B E}"   # core team of 4; e.g. scripts/start_agents_kitty.sh W  → only AGENT-W
perm="${AGENT_PERMISSION_MODE:-auto}"
session="$(mktemp -t kvp_agents).kitty"
{
  echo "new_tab Khmer agents"
  echo "layout grid"
  echo "cd $repo"
  for id in $agents; do
    if [[ -n "$mode" ]]; then
      echo "launch --title AGENT-$id scripts/agent.sh $id $mode --permission-mode $perm"
    else
      echo "launch --title AGENT-$id scripts/agent.sh $id"
    fi
  done
} > "$session"
# A new kitty instance: works whether or not kitty is already open and needs no remote-control config.
# Remote control on a fixed socket, so the lead tab can add panes later:
#   kitty @ --to unix:/tmp/kitty-khmer-agents launch --type=window --cwd "$repo" --title AGENT-X scripts/agent.sh X --go
nohup kitty --single-instance=no -o allow_remote_control=socket-only --listen-on unix:/tmp/kitty-khmer-agents \
  --title "Khmer agents" --session "$session" >/dev/null 2>&1 &
echo "kitty started with $session"
