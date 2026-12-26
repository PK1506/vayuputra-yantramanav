#!/usr/bin/env bash
set -eo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
state=${VAYUPUTRA_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/vayuputra-mission2}
mkdir -p -- "$state"
state=$(cd -- "$state" && pwd)
exec 9>"$state/desktop.lock"
if ! flock -n 9; then
  echo 'Vayuputra Mission 2 is already running. Use the open Gazebo and RViz windows.'
  exit 0
fi

source /opt/ros/jazzy/setup.bash
overlay="$state/install"
build_stamp="$state/overlay-built"
if [[ ! -f "$overlay/local_setup.bash" || ! -f "$build_stamp" ]] ||
   [[ -n $(find "$repo/ros2_ws/src/vayuputra_detection" "$repo/ros2_ws/src/vayuputra_interfaces" \
       -type f -newer "$build_stamp" ! -path '*/__pycache__/*' -print -quit) ]]; then
  colcon --log-base "$state/build-log" build --base-paths "$repo/ros2_ws/src" \
    --build-base "$state/build" --install-base "$overlay" --packages-up-to vayuputra_detection
  touch "$build_stamp"
fi
source "$overlay/local_setup.bash"

export VAYUPUTRA_RVIZ=1
export VAYUPUTRA_RENDERER=${VAYUPUTRA_RENDERER:-ogre}
export VAYUPUTRA_MAZE_SEED=${VAYUPUTRA_MAZE_SEED:-2805360208}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-84}
export ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}
export GZ_IP=${GZ_IP:-127.0.0.1}
export GZ_PARTITION=${GZ_PARTITION:-vayuputra_desktop_$$}
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}
export OPENBLAS_NUM_THREADS=${VAYUPUTRA_BLAS_THREADS:-1}
export OMP_NUM_THREADS=${VAYUPUTRA_BLAS_THREADS:-1}
run=$(mktemp -d "$state/mission.XXXXXX")
printf 'Mission logs and map files are in %s\n' "$run"
exec bash "$here/run_mission2.sh" --gui "$run"
