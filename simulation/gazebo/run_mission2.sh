#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:---gui}
root=${2:-$(mktemp -d -t vayuputra-mission2.XXXXXX)}
mkdir -p -- "$root"
export VAYUPUTRA_MAZE=gzmaze
export VAYUPUTRA_RENDERER=${VAYUPUTRA_RENDERER:-ogre}
export VAYUPUTRA_MAZE_SEED=${VAYUPUTRA_MAZE_SEED:-$(python3 -c 'from secrets import randbits; print(randbits(32))')}
trial=1
child_pid=
stop() {
  if [[ -n "$child_pid" ]]; then
    kill -TERM "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  exit 0
}
trap stop INT TERM HUP
while true; do
  output="$root/run-$trial"
  status=0
  bash "$here/run_maze.sh" "$mode" "$output" &
  child_pid=$!
  wait "$child_pid" || status=$?
  child_pid=
  if ((status != 75)); then
    exit "$status"
  fi
  printf 'Restarting after a commanded-motion stall. Completed logs: %s\n' "$output"
  ((trial += 1))
done
