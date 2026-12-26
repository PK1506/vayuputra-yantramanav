#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:---gui}
case "$mode" in
  --gui) gazebo_flags=(-s -r) ;;
  --server) gazebo_flags=(-s -r) ;;
  --headless) gazebo_flags=(-s -r --headless-rendering) ;;
  *) echo "Usage: $0 [--gui|--server|--headless] [output-directory]" >&2; exit 2 ;;
esac
output=${2:-$(mktemp -d -t vayuputra-maze.XXXXXX)}
mkdir -p -- "$output"
output=$(cd -- "$output" && pwd)
renderer=${VAYUPUTRA_RENDERER:-ogre2}
lidar_flags=()
if [[ "${VAYUPUTRA_LIDAR:-}" == cpu || "$renderer" == ogre ]]; then
  lidar_flags=(--cpu-lidar)
fi
maze_flags=()
mission_flags=()
if [[ "${VAYUPUTRA_MAZE:-}" == gzmaze ]]; then
  maze_flags=(--gzmaze --layout "${VAYUPUTRA_MAZE_LAYOUT:-standard}")
  mission_flags=(--mission2 --layout "${VAYUPUTRA_MAZE_LAYOUT:-standard}")
  if [[ -n "${VAYUPUTRA_MAZE_SEED:-}" ]]; then
    maze_flags+=(--seed "$VAYUPUTRA_MAZE_SEED")
  fi
fi

bridge="$(ros2 pkg prefix ros_gz_bridge)/lib/ros_gz_bridge/parameter_bridge"
fusion="$(ros2 pkg prefix vayuputra_detection)/lib/vayuputra_detection/person_scan_fusion"
export GZ_PARTITION=${GZ_PARTITION:-vayuputra_maze_$$}
export GZ_LOG_PATH=${GZ_LOG_PATH:-$output/gz-log}
export ROS_LOG_DIR=${ROS_LOG_DIR:-$output/ros-log}
export PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$GZ_LOG_PATH" "$ROS_LOG_DIR"
python3 "$here/maze_world.py" "$output/rescue_maze.sdf" --renderer "$renderer" "${lidar_flags[@]}" "${maze_flags[@]}"
printf 'Gazebo maze output is in %s\n' "$output"

pids=()
cleanup() {
  if (("${#pids[@]}")); then
    kill -INT "${pids[@]}" 2>/dev/null || true
    for _ in {1..12}; do
      if ! kill -0 "${pids[@]}" 2>/dev/null; then break; fi
      sleep 0.25
    done
    kill -TERM "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

gz sim "${gazebo_flags[@]}" --render-engine "$renderer" -v 3 "$output/rescue_maze.sdf" >"$output/gazebo.log" 2>&1 &
pids+=("$!")
if [[ "$mode" == --gui ]]; then
  gz sim -g --render-engine-gui "$renderer" >"$output/gazebo-desktop.log" 2>&1 &
  gui_pid=$!
  pids+=("$gui_pid")
fi
"$bridge" --ros-args -p "config_file:=$here/bridge.yaml" >"$output/bridge.log" 2>&1 &
pids+=("$!")
if (("${#lidar_flags[@]}")); then
  python3 "$here/cpu_lidar.py" "$output/rescue_maze.sdf" >"$output/lidar.log" 2>&1 &
  pids+=("$!")
fi
"$fusion" --ros-args -p use_sim_time:=true -r camera/camera_info:=/fusion/camera_info >"$output/fusion.log" 2>&1 &
pids+=("$!")
python3 "$here/rescue_demo.py" "$output" "${mission_flags[@]}" >"$output/mission.log" 2>&1 &
pids+=("$!")

if [[ "$mode" == --gui && "${VAYUPUTRA_RVIZ:-}" == 1 ]]; then
  LIBGL_ALWAYS_SOFTWARE=1 MESA_GL_VERSION_OVERRIDE=3.3COMPAT \
    rviz2 -d "$here/maze.rviz" --ros-args -p use_sim_time:=true >"$output/rviz.log" 2>&1 &
  rviz_pid=$!
  pids+=("$rviz_pid")
  if [[ -n "${DISPLAY:-}" ]] && command -v xprop >/dev/null; then
    python3 "$here/tile_windows.py" "$gui_pid" "$rviz_pid" >"$output/windows.log" 2>&1 &
  fi
fi

wait -n "${pids[@]}"
