# Gazebo rescue maze

The demo flies a four-rotor Vayuputra through an indoor maze, builds a
start-relative 2D occupancy map, and annotates RGB/LiDAR survivor matches.
Gazebo supplies motor dynamics, the IMU, and camera images. The mission uses
a planar LiDAR and a downward rangefinder. The world has no GPS sensor.

| Vehicle property | Simulated value |
| --- | --- |
| Total mass | 3.2 kg, including all four rotor links |
| Maximum static thrust | 16 kgf total (156.9 N), 4 kgf per rotor |
| Static thrust-to-weight | 5:1 |
| True-X footprint | 18 × 18 in across the outside of the simulated guards (assumed measurement endpoints) |
| Flight height | About 1 m above the floor |

The lower-level Gazebo multicopter velocity controller uses simulator attitude
and velocity. The mapping and exploration node estimates its own planar pose
from consecutive scan alignment, initialized IMU orientation, and range height.
It builds the map from observed rays and plans through observed free cells,
with no preloaded map or route. This prototype uses local scan odometry and has
no loop closure. The simulated RGB detector recognizes the mannequins' magenta
vests, then feeds the normal `person_scan_fusion` node. Bench and field setups
can use a trained person detector in its place.

## Run

On the configured desktop, open **Vayuputra Mission 2** from the desktop or
application menu. The [desktop launcher](start_desktop.sh) builds the ROS
overlay on first use, opens and tiles Gazebo and RViz, and starts the mission.
Close the Gazebo or RViz window to stop the launcher. Each run writes logs
under the user state directory printed in its terminal.

Use Ubuntu 24.04 with ROS 2 Jazzy, Gazebo Harmonic, `ros_gz_bridge`,
`vision_msgs`, OpenCV Python, NumPy, and SciPy. The CPU LiDAR
option also uses the Harmonic Gazebo Transport and messages Python bindings
provided by the Jazzy vendor packages. Matplotlib is needed for the saved
preview.

From the repository root in Bash:

```bash
source /opt/ros/jazzy/setup.bash
cd ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to vayuputra_detection
source install/setup.bash
cd ..
bash simulation/gazebo/run_maze.sh --gui /tmp/vayuputra-maze
```

The vehicle takes off and explores automatically. Use a second sourced terminal
to follow the live map, flight path, and survivor marker positions:

```bash
rviz2 -d simulation/gazebo/maze.rviz --ros-args -p use_sim_time:=true
```

For the Mission 2 branching maze and live RViz display, run:

```bash
VAYUPUTRA_RVIZ=1 bash simulation/gazebo/run_mission2.sh --gui /tmp/vayuputra-mission2
```

It writes a randomized layout in [gzmaze's .mz wall format](https://github.com/PeterMitrano/gzmaze)
and converts it to Gazebo Harmonic SDF. The 14.9 m square arena has one
perimeter doorway, two island roundabouts, at least six dead ends, and six
mannequins. The vehicle launches from a 2 ft square pad outside the doorway.
Set `VAYUPUTRA_MAZE_SEED` to replay a seed printed by the launcher.

To fly the benchmark layout with 64 rooms, ten dead ends, four roundabouts,
and six survivors in the same 15 m mission area:

```bash
VAYUPUTRA_MAZE_LAYOUT=challenge VAYUPUTRA_MAZE_SEED=2805360208 VAYUPUTRA_RVIZ=1 \
  bash simulation/gazebo/run_mission2.sh --gui /tmp/vayuputra-challenge
```

The challenge generator keeps a single doorway and preserves the planner's
clearance settings. Its nominal straight corridor width is 1.65 m. Each
trial writes `maze.json` with its seed, bounds, and topology counts.

The planner chooses reachable frontier positions and camera viewing angles
that reveal unobserved space. It traces candidate camera headings in one
batch with the same ray angles and visibility scoring as the original planner.
The quad follows a stable lookahead bearing,
slows toward the edge of a 30° usable half-angle, and brakes before turning
when the path is outside the camera view. The route follower skips safely
passed waypoints, and cell-dwell recovery favors less recently visited cells.
The flight controller checks the current scan
before translating in any direction. Planned clearances are 0.70 m from the
aircraft center to mapped geometry and 0.94 m to estimated survivor positions.
After searching, the vehicle routes through the original doorway and descends
onto the launch pad. RViz shows the occupancy map, path, numbered survivor
grid cells, and annotated FPV with mission phase. `flight-view.csv` logs the
camera yaw alongside planned, commanded, and measured travel bearings.
`/mission_grid` publishes a
1 m competition-grid summary alongside the finer `/map`.

After 7 s of active movement in one 1 m grid cell, the planner abandons the
current search view and chooses a route into a reachable neighboring cell.
The launcher starts another trial if commanded horizontal motion produces
less than 0.10 m of progress for more than 5 s. Deliberate holds and camera
turns do not trigger the restart. Each trial has its own output directory.
Any restarted trial is a simulator diagnostic run, not a valid timed NIDAR attempt.

`/mission_abort` requests autonomous return and `/emergency_stop` disables
the simulated motors. A `/battery_fraction` reading at or below 0.18, a
detected geofence departure, or loss of an established `/gcs/heartbeat`
stream also requests return. Battery depletion and the radio link are
external test inputs.

The launcher writes `map.npz`, the overhead Gazebo view, and the latest FPV
detection frame into the output directory as the data becomes available.
For an exported overview after the run:

```bash
python3 simulation/gazebo/render_run.py /tmp/vayuputra-maze /tmp/maze-preview.png
```

To compare two flights, preserve a copy of each `map.npz` at the same
simulation-time checkpoint. Store the copies under the same filename in
their trial directories. The comparison checks that both flights used the
same world and reports map coverage, path length, survivor matches, and
camera alignment. Survivor ground truth is used for offline comparison.

```bash
python3 simulation/gazebo/compare_runs.py /tmp/baseline/run-1 /tmp/revised/run-1 \
  --snapshot map-060.npz
```

Use `--headless` with working Ogre2 EGL, or `--server` to omit the Gazebo GUI
on a machine with a display. If Ogre2 fails on a software-rendered machine:

```bash
VAYUPUTRA_RENDERER=ogre bash simulation/gazebo/run_maze.sh --server /tmp/vayuputra-maze
```

The Ogre fallback renders RGB in Gazebo and generates the LiDAR ranges on the
CPU from ray intersections with the world's collision boxes. Only the
simulated sensor generator reads ground-truth pose. The mission still receives
scan and range messages through the same ROS topics.

| ROS topic | Use |
| --- | --- |
| `/scan`, `/down_scan`, `/imu` | Horizontal scan matching, height, and attitude |
| `/camera/image_raw`, `/person_boxes` | RGB image and simulation detector boxes |
| `/map`, `/flight_path` | Live local occupancy and pose history |
| `/survivor_detections`, `/survivor_markers` | Fused camera-frame positions and persistent map tags |

Gazebo, the bridge, and the mission log separately in the output directory.
The demo uses Gazebo's velocity controller in place of PX4 SITL. The assumed
frame geometry and idealized sensors are for simulation.
