#!/bin/bash
# Runs one drawing job at a time on the graphics chip, across every session and folder.
#   bash tools/with_chip.sh make preflight SLUG=my-film
# It waits for its turn, runs the job, and exits with the job's own result.
LOCK=${FILM_CHIP_LOCK:-/private/tmp/claude-501/film-chip.lock}

busy() {   # a real render, quick check or build that did not take a turn
  ps -axo pid=,command= | grep -vE "^ *[0-9]+ (/bin/)?(zsh|bash|sh) " \
    | grep -qE "tools/render_sharded\.py|tools[./]preflight|^ *[0-9]+ [^ ]*make (build|preflight)"
}

[ $# -gt 0 ] || { echo "use: bash tools/with_chip.sh <command>"; exit 2; }
mkdir -p "$(dirname "$LOCK")"
until mkdir "$LOCK" 2>/dev/null; do
  p=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null; continue; fi
  sleep "${FILM_CHIP_WAIT:-5}"
done
echo $$ > "$LOCK/pid"
trap 'rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null' EXIT
while [ -z "$FILM_CHIP_ONLY_LOCK" ] && busy; do sleep "${FILM_CHIP_WAIT:-5}"; done
"$@"
