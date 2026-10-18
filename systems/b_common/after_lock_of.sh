#!/bin/zsh
# Keeps the lead's lock order without racing for a briefly free lock:
#   1. wait until every file in REQUIRE (colon-separated) exists (e.g. the trained predictors),
#   2. wait until the lock is held by $2 (the slot before ours, e.g. "AGENT-A"), or the lock has been free for
#      FALLBACK_MIN minutes in a row (that slot has nothing to run), and
#   3. hand over to with_lock.sh, which waits for that slot to release the lock.
# Usage: REQUIRE=a:b systems/b_common/after_lock_of.sh "<desc>" "<prev holder prefix>" <command...>
cd "$(dirname "$0")/../.."
desc="$1"; prev="$2"; shift 2
fallback=${FALLBACK_MIN:-15}
for f in ${(s.:.)REQUIRE}; do
  until [[ -e $f ]]; do sleep 60; done
done
echo "[requirements present $(date '+%T')] waiting for '$prev' to take the lock"
free=0
while true; do
  if [[ -e .gpu.lock ]]; then
    free=0
    grep -q "^$prev" .gpu.lock && { echo "[$prev holds the lock $(date '+%T')]"; break; }
  else
    free=$((free + 1))
    (( free >= fallback )) && { echo "[lock free ${fallback} min, $prev did not take it $(date '+%T')]"; break; }
  fi
  sleep 60
done
exec systems/b_common/with_lock.sh "$desc" "$@"
