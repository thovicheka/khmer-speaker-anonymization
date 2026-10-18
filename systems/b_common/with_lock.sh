#!/bin/zsh
# Usage: systems/b_common/with_lock.sh "<description>" <command...>
# Waits until .gpu.lock is free (TASKS.md §0 rule 5), takes it, runs the command, always releases it.
cd "$(dirname "$0")/../.."
desc="$1"; shift
while true; do
  if ( set -o noclobber; echo "AGENT-B: $desc started $(date '+%F %T')" > .gpu.lock ) 2>/dev/null; then break; fi
  sleep 20
done
trap 'rm -f .gpu.lock' EXIT INT TERM
echo "[lock acquired $(date '+%T')] $desc"
"$@"
rc=$?
echo "[done $(date '+%T'), exit $rc] $desc"
exit $rc
