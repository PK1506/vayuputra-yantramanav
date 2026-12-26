# Person detection with a planar LiDAR

`person_scan_fusion` adds a LiDAR position to person boxes from an external
RGB detector. The position is a measured point on the visible surface at
scan height, expressed in the camera optical frame at the image timestamp.

## Bench setup

1. Bring up the YDLIDAR X2 with the vendor's
   [ROS 2 driver](https://github.com/YDLIDAR/ydlidar_ros2_driver) and
   [X2 configuration](https://github.com/YDLIDAR/ydlidar_ros2_driver/blob/master/params/X2.yaml).
   The driver README points Jazzy users to the `humble` branch. Confirm the
   actual scan topic and frame with `ros2 topic echo /scan --once`.
2. For the stock SIYI IP camera, test the HM30 ground unit's Ethernet video
   with `ffplay -rtsp_transport tcp rtsp://192.168.144.25:8554/main.264`.
   Use the configured stream address if the camera or converter differs.
   See the [HM30 manual](https://www.siyi.biz/en/product/image-digital-link/hm30/download/).
   Bridge the decoded stream to ROS image messages, calibrate at the decoded
   resolution, and rectify the images before running the person detector.
3. Use the image acquisition timestamp and camera optical frame on the
   detector's array header. Use the same clock as the LiDAR. If the HM30
   bridge only knows ground-station arrival time, measure the video path's
   delay and correct the timestamp upstream. Jitter can still prevent a
   reliable match. Keep the rig stationary for the first tests.
4. Rigidly mount the sensors so the forward scan plane and the camera view
   overlap. Publish the calibrated transform between the scan frame and the
   camera optical frame on TF. Check the alignment using a board at several
   positions and ranges, then test with a person in front of a wall and with
   no target at scan height.

## ROS interface

| Default topic | Type | Contract |
| --- | --- | --- |
| `/scan` | `sensor_msgs/msg/LaserScan` | X2 scan and first-ray acquisition time |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Calibrated monocular projection for the rectified detector image, in the same optical frame |
| `/person_boxes` | `vision_msgs/msg/Detection2DArray` | Boxes mapped back to rectified image pixels, stamped with the source frame's time |
| `/survivor_detections` | `vayuputra_interfaces/msg/SurvivorDetectionArray` | Camera detections with optional 3D positions |

From `ros2_ws` in a sourced ROS 2 Jazzy environment:

```bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to vayuputra_detection
source install/setup.bash
ros2 run vayuputra_detection person_scan_fusion
```

Use ROS remapping to connect the existing publishers. The class ID defaults
to `person`. Set it to a quoted string if the detector emits a numeric ID,
for example `--ros-args -p 'person_class_id:="0"'` for a detector that labels
person as `0`.

The node selects a buffered scan and uses returns within `max_skew_s` (0.08)
of the source image timestamp. A candidate cluster needs at least
`min_hits` (3) consecutive nearby returns inside the box, including a
majority of that cluster's visible returns. `max_gap_m` (0.25) controls how
far apart adjacent returns can be in one cluster. A missing, ambiguous,
or shared cluster yields `has_position=false`. A monocular box can still
overlap an unrelated foreground object, so a matched position should be
treated as an estimate. Scan-motion compensation is needed if vehicle motion
during a scan causes significant projection errors.
