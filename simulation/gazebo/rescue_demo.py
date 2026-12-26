"""Run the ROS side of the Gazebo maze demo."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import csv
from pathlib import Path

import cv2
from geometry_msgs.msg import Point, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path as PathMessage
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from vayuputra_interfaces.msg import SurvivorDetectionArray
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PoseStamped

from gzmaze_layout import DOOR_Y, LAYOUTS, STANDARD
from maze_navigation import (
    ExplorationMap, PathHeading, ScanOdometry, SURVIVOR_STANDOFF, TRANSIT_CAMERA_CONE, WALL_STANDOFF,
    angle_difference, bounded_velocity, camera_speed_scale,
)
from maze_world import SENSOR_Z

CAMERA_FRAME = 'camera_optical'
OPTICAL_FROM_BODY = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
HEIGHT = 1.03
MAX_SPEED = 1.28
BRAKING = 1.65
HOME = np.zeros(2)


def wrap(angle):
    return angle_difference(angle, 0.)


def stamp_s(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def to_transform(stamp, parent, child, xyz, rotation):
    message = TransformStamped()
    message.header.stamp = stamp
    message.header.frame_id = parent
    message.child_frame_id = child
    message.transform.translation.x, message.transform.translation.y, message.transform.translation.z = map(float, xyz)
    q = message.transform.rotation
    q.x, q.y, q.z, q.w = map(float, rotation.as_quat())
    return message


class RescueDemo(Node):
    def __init__(self, output, mission2, layout=STANDARD):
        super().__init__('gazebo_rescue_demo', parameter_overrides=[
            rclpy.parameter.Parameter('use_sim_time', value=True),
        ])
        self.output = output
        self.mission2 = mission2
        self.bounds = layout.bounds
        self.entry_point = np.array(layout.center(*layout.entry))
        self.mapping = ExplorationMap(bounds=self.bounds if mission2 else None)
        self.phase = 'takeoff'
        self.airborne_since = None
        self.empty_plans = 0
        self.failed_views = []
        self.view_yaw = None
        self.view_since = None
        self.view_started = None
        self.surveyed_views = deque(maxlen=100)
        self.transit_heading = PathHeading()
        self.yaw_rate = 0.
        self.path_bearing = None
        self.motion_bearing = None
        self.motion_speed = 0.
        self.travel_velocity = np.zeros(2)
        self.still_since = None
        self.view_log_stream = (output / 'flight-view.csv').open('w', newline='', buffering=1)
        self.view_log = csv.writer(self.view_log_stream)
        self.view_log.writerow((
            'sim_time_s', 'phase', 'local_x_m', 'local_y_m', 'camera_yaw_rad',
            'lookahead_bearing_rad', 'command_travel_bearing_rad', 'command_speed_mps',
            'measured_travel_bearing_rad', 'measured_speed_mps', 'command_yaw_rate_rad_s',
        ))
        self.last_view_log = 0.
        self.last_camera_survey = 0.
        self.retries = 0
        self.last_motion = 0.
        self.motion_anchor = np.zeros(2)
        self.scan_points = np.empty((0, 2))
        self.stop_reason = ''
        self.last_gcs_contact = None
        self.deadline = 820.0
        self.planner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='maze_planner')
        self.pending_plan = None
        self.odometry = ScanOdometry()
        self.home_scan = None
        self.home_lock = False
        self.imu = deque(maxlen=100)
        self.poses = deque(maxlen=100)
        self.trace = [(0., 0.)]
        self.tags = []
        self.route = []
        self.heading = 0.0
        self.altitude = None
        self.vertical_rate = 0.
        self.altitude_time = 0.0
        self.scan_frame = None
        self.scan_time = 0.0
        self.pose_time = 0.0
        self.last_plan = 0.0
        self.initial_yaw = None
        self.mode = 'Waiting for sensors'
        self.coverage = 0.
        self.tag_image = None
        self.overview = None
        self.stall_position = None
        self.stall_elapsed = 0.
        self.last_motion_command_at = None
        self.last_watch_tick = None
        self.grid_cell = None
        self.cell_history = deque(maxlen=12)
        self.grid_dwell = 0.
        self.last_tick = None
        self.escape_cell = False
        self.grid_origin = np.array(self.bounds[:2])

        self.static_tf = StaticTransformBroadcaster(self)
        self.live_tf = TransformBroadcaster(self)
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', retained)
        self.path_pub = self.create_publisher(PathMessage, '/flight_path', retained)
        self.marker_pub = self.create_publisher(MarkerArray, '/survivor_markers', retained)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.enable = self.create_publisher(Bool, '/flight_enable', 10)
        self.status = self.create_publisher(String, '/mission_status', retained)
        self.grid_status = self.create_publisher(OccupancyGrid, '/mission_grid', retained)
        self.gcs_image = self.create_publisher(Image, '/mission_camera', 1)
        self.create_service(Trigger, '/mission_abort', self.abort)
        self.create_service(Trigger, '/emergency_stop', self.emergency_stop)
        self.create_subscription(Float32, '/battery_fraction', self.battery, 10)
        self.create_subscription(Bool, '/gcs/heartbeat', self.hear_gcs, 10)
        self.boxes = self.create_publisher(Detection2DArray, '/person_boxes', 10)
        self.camera_info = self.create_publisher(CameraInfo, '/fusion/camera_info', 10)
        for kind, topic, callback in (
            (Imu, '/imu', self.record_imu),
            (LaserScan, '/scan', self.record_scan),
            (LaserScan, '/down_scan', self.record_height),
            (Image, '/camera/image_raw', self.detect),
            (Image, '/overview/image_raw', self.record_overview),
            (CameraInfo, '/camera/camera_info', self.relay_camera_info),
            (SurvivorDetectionArray, '/survivor_detections', self.record_tags),
        ):
            self.create_subscription(kind, topic, callback, qos_profile_sensor_data)
        self.create_timer(0.08, self.control)
        self.create_timer(1.0, self.publish_map)

    def record_imu(self, imu):
        self.yaw_rate = imu.angular_velocity.z
        q = imu.orientation
        attitude = Rotation.from_quat([q.x, q.y, q.z, q.w])
        if self.initial_yaw is None:
            self.initial_yaw = attitude.as_euler('xyz')[2]
        level = Rotation.from_euler('z', -self.initial_yaw) * attitude
        self.imu.append((stamp_s(imu.header.stamp), level))

    def record_height(self, message):
        if not message.ranges:
            return
        height = message.ranges[len(message.ranges) // 2]
        if np.isneginf(height) and self.phase in ('takeoff', 'land'):
            # Before the motors lift the frame, the floor may stay below
            # minimum range while the other sensors finish starting.
            height = 0.
        if np.isfinite(height):
            up = self.imu[-1][1].as_matrix()[2, 2] if self.imu else 1.
            altitude = (height + 0.081) * up
            timestamp = stamp_s(message.header.stamp)
            dt = timestamp - self.altitude_time
            if self.altitude is not None and 0.045 < dt < 0.40:
                rate = np.clip((altitude - self.altitude) / dt, -2., 2.)
                self.vertical_rate = 0.65 * self.vertical_rate + 0.35 * rate
            self.altitude, self.altitude_time = altitude, timestamp

    def record_scan(self, scan):
        if not self.imu or self.altitude is None:
            return
        if self.scan_frame != scan.header.frame_id:
            self.scan_frame = scan.header.frame_id
            # Gazebo's camera points along body X. ROS optical coordinates are right/down/forward.
            self.static_tf.sendTransform([
                to_transform(scan.header.stamp, 'base_link', self.scan_frame,
                             (0, 0, SENSOR_Z), Rotation.identity()),
                to_transform(scan.header.stamp, 'base_link', CAMERA_FRAME,
                             (0, 0, SENSOR_Z), Rotation.from_matrix(OPTICAL_FROM_BODY.T)),
            ])
        timestamp = stamp_s(scan.header.stamp)
        imu_time, attitude = min(self.imu, key=lambda sample: abs(sample[0] - timestamp))
        if abs(imu_time - timestamp) > 0.15:
            return
        self.scan_time = timestamp
        self.heading = attitude.as_euler('xyz')[2]
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        ranges = np.asarray(scan.ranges)
        finite = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges < scan.range_max)
        directions = attitude.apply(np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles))))
        sensor_offset = attitude.apply([0, 0, SENSOR_Z])
        projected = directions[:, :2]
        height_at_hit = self.altitude + sensor_offset[2] + directions[:, 2] * np.where(finite, ranges, 0.)
        valid = finite & (height_at_hit > 0.28) & (height_at_hit < 2.32)
        points = projected[valid] * ranges[valid, None] + sensor_offset[:2]
        self.scan_points = points
        previous = self.odometry.position.copy()
        if self.altitude < 0.80 or len(points) < 40 or not self.odometry.update(
            points, recovering=bool(self.pose_time and timestamp - self.pose_time > 0.40),
        ):
            return
        if self.home_scan is None:
            self.home_scan = points.copy()
        if self.phase == 'return' and np.linalg.norm(self.odometry.position) < 0.70:
            self.refine_home_pose(points)
        position = self.odometry.position.copy()
        dt = timestamp - self.pose_time
        if self.pose_time and 0.025 <= dt <= 0.30:
            self.travel_velocity = 0.50 * self.travel_velocity + 0.50 * (position - previous) / dt
        else:
            self.travel_velocity[:] = 0.
        xyz = (*position, self.altitude)
        self.pose_time = timestamp
        self.poses.append((timestamp, np.asarray(xyz), attitude))
        self.live_tf.sendTransform(to_transform(scan.header.stamp, 'map', 'base_link', xyz, attitude))
        if np.linalg.norm(position - self.trace[-1]) > 0.08:
            self.trace.append(tuple(position))
        hits = valid[::2]
        length = np.where(finite[::2], ranges[::2], scan.range_max)
        endpoints = position + sensor_offset[:2] + projected[::2] * length[:, None]
        self.mapping.observe(position, endpoints, hits)

    def refine_home_pose(self, points):
        """Align to the takeoff scan before committing to a pad landing."""
        matcher = ScanOdometry()
        matcher.reference = self.home_scan
        if matcher.update(points + self.odometry.position, recovering=True):
            correction = matcher.position
            if np.linalg.norm(correction) < 0.36:
                self.odometry.position += correction * 0.34
                self.home_lock = True

    def relay_camera_info(self, info):
        info.header.frame_id = CAMERA_FRAME
        info.r = np.eye(3).ravel().tolist()
        self.camera_info.publish(info)

    @staticmethod
    def bgr(image):
        if image.encoding not in ('rgb8', 'bgr8'):
            return None
        packed = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.step)
        pixels = packed[:, :image.width * 3].reshape(image.height, image.width, 3)
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR) if image.encoding == 'rgb8' else pixels.copy()

    def record_overview(self, image):
        self.overview = self.bgr(image)

    def detect(self, image):
        bgr = self.bgr(image)
        if bgr is None:
            return
        mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (142, 115, 100), (177, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = Detection2DArray()
        boxes.header.stamp = image.header.stamp
        boxes.header.frame_id = CAMERA_FRAME
        for x, y, width, height, area in stats[1:count]:
            if area < 30 or width < 3 or height < 5:
                continue
            detection = Detection2D()
            detection.header = boxes.header
            detection.bbox.center.position.x = float(x + width / 2)
            detection.bbox.center.position.y = float(y + height / 2)
            detection.bbox.size_x = float(width + 6)
            detection.bbox.size_y = float(height + 6)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'person'
            hypothesis.hypothesis.score = 1.
            detection.results = [hypothesis]
            boxes.detections.append(detection)
            cv2.rectangle(bgr, (x, y), (x + width, y + height), (255, 75, 240), 2)
        self.boxes.publish(boxes)
        now = stamp_s(image.header.stamp)
        if self.poses and now - self.pose_time < 0.25 and now - self.last_camera_survey > 0.23:
            _, xyz, attitude = self.poses[-1]
            self.mapping.camera_view(xyz[:2], attitude.as_euler('xyz')[2])
            self.last_camera_survey = now
        cv2.putText(bgr, self.mode, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                    (255, 255, 255), 1, cv2.LINE_AA)
        progress = f'{self.coverage:.0%} mapped | {sum(count >= 3 for _, count in self.tags)} tagged'
        cv2.putText(bgr, progress, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.49,
                    (255, 255, 255), 1, cv2.LINE_AA)
        feed = Image(header=image.header, height=image.height, width=image.width,
                     encoding='bgr8', step=image.width * 3, data=bgr.tobytes())
        self.gcs_image.publish(feed)
        if boxes.detections and self.altitude is not None and self.altitude > 0.8:
            self.tag_image = bgr

    def record_tags(self, message):
        if not self.poses:
            return
        timestamp = stamp_s(message.header.stamp)
        pose_time, base, attitude = min(self.poses, key=lambda pose: abs(pose[0] - timestamp))
        if abs(pose_time - timestamp) > 0.10:
            return
        for detection in message.detections:
            if not detection.has_position:
                continue
            point = detection.position
            body_point = OPTICAL_FROM_BODY.T @ [point.x, point.y, point.z] + [0, 0, SENSOR_Z]
            position = base + attitude.apply(body_point)
            for i, (estimate, count) in enumerate(self.tags):
                offset = np.linalg.norm(estimate[:2] - position[:2])
                same_cell = self.mission2 and np.array_equal(
                    np.floor(estimate[:2] - self.grid_origin),
                    np.floor(position[:2] - self.grid_origin),
                )
                if offset < 0.72 or same_cell:
                    self.tags[i] = ((estimate * count + position) / (count + 1), count + 1)
                    if count == 2:
                        self.get_logger().info(f'S{i + 1} confirmed at ({position[0]:.2f}, {position[1]:.2f}) m')
                    break
            else:
                self.tags.append((position, 1))

    def request_return(self, reason):
        if self.phase not in ('land', 'complete', 'stopped', 'return'):
            self.phase = 'return'
            self.stop_reason = reason
            self.route = []
            self.view_yaw = None
            self.get_logger().info(f'Return initiated: {reason}')

    def abort(self, _request, response):
        self.request_return('Operator abort')
        response.success = True
        response.message = self.phase
        return response

    def emergency_stop(self, _request, response):
        self.phase = 'stopped'
        self.stop_reason = 'Emergency stop'
        self.enable.publish(Bool(data=False))
        response.success = True
        response.message = 'Motor enable cleared'
        return response

    def battery(self, message):
        if 0.0 <= message.data <= 0.18:
            self.request_return('Low battery')

    def hear_gcs(self, message):
        if message.data:
            self.last_gcs_contact = self.get_clock().now().nanoseconds * 1e-9

    def people(self):
        return [point for point, count in self.tags if count >= 1]

    def drive(self, command, position, target, bearing, now, speed_limit=MAX_SPEED):
        delta = target - position
        distance = np.linalg.norm(delta)
        heading = self.transit_heading.update(bearing, now)
        command.angular.z = self.turn_rate(heading, 1.15)
        if distance < 0.015:
            return
        direction = delta / distance
        travel_bearing = np.arctan2(direction[1], direction[0])
        self.path_bearing = float(travel_bearing)
        scale = camera_speed_scale(travel_bearing, self.heading)
        if scale <= 1e-3:
            self.mode = 'Aligning FPV with path'
            if not self.settled_for_turn(now):
                command.angular.z = 0.
            return
        people = [point[:2] - position for point in self.people()]
        velocity = bounded_velocity(direction, min(speed_limit, 2.1 * distance),
                                    self.scan_points, people, BRAKING, camera_heading=self.heading)
        self.motion_speed = float(np.linalg.norm(velocity))
        if self.motion_speed > 1e-3:
            self.motion_bearing = float(np.arctan2(velocity[1], velocity[0]))
        cosine, sine = np.cos(self.heading), np.sin(self.heading)
        command.linear.x = float(cosine * velocity[0] + sine * velocity[1])
        command.linear.y = float(-sine * velocity[0] + cosine * velocity[1])

    def turn_rate(self, heading, cap):
        error = wrap(heading - self.heading)
        if abs(error) < 0.08:
            return 0.
        return float(np.clip(2.0 * error - 0.24 * self.yaw_rate, -cap, cap))

    def protect_camera_while_coasting(self, command):
        speed = np.linalg.norm(self.travel_velocity)
        if speed <= 0.16 or abs(command.angular.z) < 0.01:
            return
        bearing = np.arctan2(self.travel_velocity[1], self.travel_velocity[0])
        current_error = abs(angle_difference(bearing, self.heading))
        predicted_heading = self.heading + 0.28 * command.angular.z + 0.16 * self.yaw_rate
        predicted_error = abs(angle_difference(bearing, predicted_heading))
        if predicted_error > TRANSIT_CAMERA_CONE - np.deg2rad(5) and predicted_error > current_error:
            command.angular.z = 0.

    def settled_for_turn(self, now):
        if now - self.pose_time > 0.24 or np.linalg.norm(self.travel_velocity) > 0.12:
            self.still_since = None
            return False
        if self.still_since is None:
            self.still_since = now
        return now - self.still_since >= 0.35

    def follow_route(self, command, position, now):
        if not self.route:
            return
        _, _, free = self.mapping.traversable(self.people())
        # If a clearance maneuver puts us beside a later route point, resume
        # there instead of going backwards to collect an already passed point.
        prefix = self.route[:9]
        offsets = np.linalg.norm(np.asarray(prefix) - position, axis=1)
        nearby = min(float(np.min(offsets)) + 0.03, 0.29)
        for index in range(len(prefix) - 1, 0, -1):
            if offsets[index] <= nearby and self.mapping.line_clear(free, position, prefix[index]):
                del self.route[:index]
                break
        while self.route:
            tolerance = 0.07 if self.phase == 'return' and len(self.route) == 1 else 0.13
            if np.linalg.norm(self.route[0] - position) >= tolerance:
                break
            self.route.pop(0)
        if not self.route:
            return
        target = None
        for point in self.route[:8]:
            distance = np.linalg.norm(point - position)
            if distance <= 0.74 and self.mapping.line_clear(free, position, point):
                target = point
        if target is not None:
            # The furthest visible route point sets a repeatable bearing,
            # rather than yawing to follow every short occupancy-grid edge.
            delta = target - position
            speed_limit = MAX_SPEED
            if self.phase == 'return':
                home_distance = np.linalg.norm(position - HOME)
                speed_limit = min(MAX_SPEED, max(0.085, 0.60 * home_distance))
            self.drive(command, position, target, np.arctan2(delta[1], delta[0]), now, speed_limit)
        if np.linalg.norm(position - self.motion_anchor) > 0.10:
            self.last_motion, self.motion_anchor = now, position.copy()
        if self.mode == 'Aligning FPV with path':
            self.last_motion = now
        elif now - self.last_motion > 3.0:
            if self.phase == 'search':
                self.failed_views.append(self.route[-1].copy())
            self.route = []
            self.view_yaw = None
            self.view_since = self.view_started = None
            self.last_motion = now

    def recover_standoff(self, command, position, now):
        if not len(self.scan_points):
            return False
        distances = np.linalg.norm(self.scan_points, axis=1)
        nearest = float(np.min(distances))
        people = self.people()
        near_person = any(np.linalg.norm(person[:2] - position) < SURVIVOR_STANDOFF for person in people)
        if nearest > WALL_STANDOFF + 0.045 and not near_person:
            return False
        angles = np.linspace(-np.pi, np.pi, 24, endpoint=False)
        candidates = position + 0.28 * np.column_stack((np.cos(angles), np.sin(angles)))
        x, y = self.mapping.cell(candidates).T
        height, width = self.mapping.allowed.shape
        inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        x, y = x.clip(0, width - 1), y.clip(0, height - 1)
        possible = inside & self.mapping.allowed[y, x] & (self.mapping.occupancy()[y, x] == 0)
        separation = np.min(np.linalg.norm(
            (candidates - position)[:, None, :] - self.scan_points, axis=-1,
        ), axis=1)
        score = separation
        for person in people:
            score = np.minimum(score, np.linalg.norm(candidates - person[:2], axis=1) - 0.20)
        best = np.argmax(np.where(possible, score, -np.inf))
        if possible[best] and separation[best] > nearest + 0.035:
            safe_delta = (candidates[best] - position) * 0.37
            self.mode = 'Restoring obstacle clearance'
            self.drive(command, position, position + safe_delta, angles[best], now)
            return True
        return False

    def poll_plan(self, position, destination=None):
        """Run the graph and visibility searches outside the flight timer."""
        if self.pending_plan is not None:
            phase, result = self.pending_plan
            if not result.done():
                return None
            self.pending_plan = None
            if phase == self.phase:
                return result.result()
        snapshot = copy(self.mapping)
        snapshot.log_odds = self.mapping.log_odds.copy()
        snapshot.seen_camera = self.mapping.seen_camera.copy()
        job = self.planner.submit(
            snapshot.plan, position.copy(), self.heading, self.people(), destination,
            tuple(self.failed_views[-20:]), self.grid_origin if self.escape_cell else None,
            tuple(self.cell_history), tuple(self.surveyed_views),
        )
        self.pending_plan = (self.phase, job)
        return None

    def control(self):
        command = Twist()
        now = self.get_clock().now().nanoseconds * 1e-9
        self.path_bearing = self.motion_bearing = None
        self.motion_speed = 0.
        if self.phase in ('complete', 'stopped'):
            self.mode = 'Landed on launch pad' if self.phase == 'complete' else self.stop_reason
            self.enable.publish(Bool(data=False))
        elif self.altitude is None or now - self.altitude_time > 0.50:
            self.mode = 'Holding for downward range'
        elif self.phase == 'land':
            self.mode = 'Landing on launch pad'
            if self.altitude <= 0.12:
                self.phase = 'complete'
                self.enable.publish(Bool(data=False))
                self.mode = 'Landed on launch pad'
                self.get_logger().info(f'Mission complete at {now:.1f} s')
            else:
                command.linear.z = -float(np.clip(0.85 * self.altitude, 0.12, 0.45))
        elif not self.scan_time or now - self.scan_time > 0.50:
            self.mode = 'Holding for LiDAR'
        else:
            command.linear.z = float(np.clip(
                1.75 * (HEIGHT - self.altitude) - 0.42 * self.vertical_rate, -0.65, 0.73,
            ))
            if self.phase == 'takeoff':
                self.mode = 'Autonomous takeoff'
                if self.altitude > 0.85 and now - self.pose_time < 0.35:
                    self.airborne_since = now
                    self.phase = 'enter' if self.mission2 else 'search'
            elif not self.pose_time or now - self.pose_time > 0.45:
                self.mode = 'Holding for localization'
            else:
                self.navigate(command, now)
        self.protect_camera_while_coasting(command)
        if self.motion_speed > 0.06:
            self.still_since = None
        self.cmd.publish(command)
        self.watch_grid_dwell(now)
        self.watch_stall(command, now)
        if self.pose_time and now - self.last_view_log >= 0.20:
            self.last_view_log = now
            speed = float(np.linalg.norm(self.travel_velocity))
            travel = float(np.arctan2(self.travel_velocity[1], self.travel_velocity[0])) if speed > 0.06 else ''
            self.view_log.writerow((
                now, self.mode, *self.odometry.position, self.heading, self.path_bearing,
                self.motion_bearing, self.motion_speed, travel, speed, command.angular.z,
            ))

    def watch_grid_dwell(self, now):
        elapsed = 0. if self.last_tick is None else min(now - self.last_tick, 0.22)
        self.last_tick = now
        if not self.mission2 or not self.pose_time:
            return
        cell = tuple(np.floor(self.odometry.position - self.grid_origin).astype(int))
        if cell != self.grid_cell:
            self.grid_cell, self.grid_dwell = cell, 0.
            self.cell_history.append(cell)
            self.escape_cell = False
        active = self.mode in (
            'Frontier transit', 'Restoring obstacle clearance',
            'Entering through launch portal', 'Returning through launch portal',
        )
        if not active:
            return
        distance = np.linalg.norm(self.odometry.position - HOME)
        if self.phase == 'return' and distance < 0.40:
            return
        self.grid_dwell += elapsed
        if self.grid_dwell > 7.0:
            self.get_logger().warn(f'Active motion stayed in grid cell {cell} for 7 s. Replanning from this cell.')
            if self.phase == 'search' and self.route:
                self.failed_views.append(self.route[-1].copy())
            self.route = []
            self.view_yaw = self.view_since = self.view_started = None
            self.escape_cell = self.phase == 'search'
            self.grid_dwell = 0.

    def watch_stall(self, command, now):
        elapsed = 0. if self.last_watch_tick is None else now - self.last_watch_tick
        self.last_watch_tick = now
        moving_command = np.hypot(command.linear.x, command.linear.y) >= 0.12
        if not self.mission2:
            return
        if not moving_command:
            intentional_hold = self.mode.startswith(
                ('Holding', 'Next-best-view', 'Landed', 'Landing', 'Aligning FPV', 'Braking'),
            )
            if intentional_hold or self.last_motion_command_at is None or now - self.last_motion_command_at > 1.0:
                self.stall_position = None
                self.stall_elapsed = 0.
            return
        prev_command_at = self.last_motion_command_at
        self.last_motion_command_at = now
        position = self.odometry.position
        if self.stall_position is None or np.linalg.norm(position - self.stall_position) >= 0.10:
            self.stall_position, self.stall_elapsed = position.copy(), 0.
        elif prev_command_at is not None and now - prev_command_at <= 0.25:
            self.stall_elapsed += elapsed
        if self.stall_elapsed > 5.0:
            self.cmd.publish(Twist())
            self.get_logger().error('Restart requested after 5 s of commanded motion without 0.10 m progress')
            raise SystemExit(75)

    def navigate(self, command, now):
        position = self.odometry.position
        if self.last_gcs_contact is not None and now - self.last_gcs_contact > 3.0:
            self.request_return('Ground station heartbeat lost')
        if self.mission2:
            left, bottom, right, top = self.bounds
            x, y = position
            in_arena = left <= x <= right and bottom <= y <= top
            in_portal = abs(x) <= 0.70 and -0.38 <= y <= bottom
            if not in_arena and not in_portal:
                self.request_return('Local geofence exceeded')
        if self.recover_standoff(command, position, now):
            return
        if self.airborne_since is not None and now - self.airborne_since > self.deadline:
            self.request_return('Time budget reserved for safe exit')

        if self.phase == 'enter' and np.linalg.norm(position - self.entry_point) < 0.25:
            self.phase = 'search'
            self.route = []
            self.get_logger().info('Entered through the designated portal')
        if self.phase == 'return' and np.linalg.norm(position - HOME) < (0.09 if self.home_lock else 0.08):
            if np.linalg.norm(self.travel_velocity) < 0.13:
                self.phase = 'land'
                self.route = []
            else:
                self.mode = 'Braking above launch pad'
            return
        if self.phase in ('enter', 'return'):
            self.mode = 'Entering through launch portal' if self.phase == 'enter' else 'Returning through launch portal'
            if not self.route and (self.pending_plan is not None or now - self.last_plan > 0.45):
                destination = self.entry_point if self.phase == 'enter' else HOME
                plan = self.poll_plan(position, destination=destination)
                if plan is not None:
                    self.route, _ = plan
                    self.last_plan = self.last_motion = now
            self.follow_route(command, position, now)
            return

        if self.route:
            self.mode = 'Frontier transit'
            self.follow_route(command, position, now)
            return
        if self.view_yaw is not None:
            # A zero velocity command alone is insufficient to start a survey
            # turn. Wait for the aircraft's measured translation to settle.
            if not self.settled_for_turn(now):
                self.mode = 'Braking for camera survey'
                return
            self.mode = 'Next-best-view scan'
            error = wrap(self.view_yaw - self.heading)
            self.view_started = now if self.view_started is None else self.view_started
            command.angular.z = self.turn_rate(self.view_yaw, 1.35)
            if abs(error) < 0.12:
                self.view_since = now if self.view_since is None else self.view_since
            else:
                self.view_since = None
            settled = self.view_since is not None and now - self.view_since > 0.52
            if settled or now - self.view_started > 4.2:
                if settled:
                    self.surveyed_views.append((position.copy(), self.view_yaw))
                self.transit_heading = PathHeading()
                self.view_yaw = self.view_since = self.view_started = None
            return
        if now - self.last_plan < 0.55:
            return
        plan = self.poll_plan(position)
        if plan is None:
            self.mode = 'Computing next informative view'
            return
        self.last_plan = self.last_motion = now
        self.route, yaw = plan
        if self.route:
            self.view_yaw = None if self.escape_cell else yaw
            self.empty_plans = 0
        else:
            self.empty_plans += 1
            if self.empty_plans >= 4 and self.mission2:
                coverage = np.mean(self.mapping.occupancy()[self.mapping.arena] >= 0)
                if coverage < 0.82 and self.retries < 3:
                    self.retries += 1
                    self.empty_plans = 0
                    self.failed_views.clear()
                    self.view_yaw = wrap(self.heading + np.pi / 2)
                else:
                    self.request_return('No further reachable informative views')
            else:
                self.view_yaw = wrap(self.heading + np.pi / 2)

    def publish_map(self):
        if not self.poses:
            return
        occupancy = self.mapping.occupancy()
        self.coverage = float(np.mean(occupancy[self.mapping.arena] >= 0))
        stamp = self.get_clock().now().to_msg()
        grid = OccupancyGrid()
        grid.header.stamp = stamp
        grid.header.frame_id = 'map'
        grid.info.resolution = self.mapping.resolution
        grid.info.height, grid.info.width = occupancy.shape
        grid.info.origin.position.x, grid.info.origin.position.y = map(float, self.mapping.origin)
        grid.info.origin.orientation.w = 1.0
        grid.data = occupancy.ravel().tolist()
        self.map_pub.publish(grid)
        path = PathMessage(header=grid.header)
        for x, y in self.trace:
            point = PoseStamped(header=grid.header)
            point.pose.position.x, point.pose.position.y = x, y
            point.pose.orientation.w = 1.
            path.poses.append(point)
        self.path_pub.publish(path)
        markers = MarkerArray()
        aircraft = Marker(header=grid.header, ns='aircraft_pose', id=0, type=Marker.ARROW)
        x, y = self.odometry.position
        aircraft.pose.position = Point(x=float(x), y=float(y), z=0.14)
        aircraft.pose.orientation.z = float(np.sin(self.heading / 2))
        aircraft.pose.orientation.w = float(np.cos(self.heading / 2))
        aircraft.scale.x, aircraft.scale.y, aircraft.scale.z = 0.42, 0.12, 0.12
        aircraft.color.r, aircraft.color.g, aircraft.color.b, aircraft.color.a = 0.10, 0.82, 0.90, 1.
        markers.markers.append(aircraft)
        tags = []
        for index, (point, count) in enumerate(self.tags):
            if count < 3:
                continue
            xyz = Point(x=float(point[0]), y=float(point[1]), z=0.12)
            marker = Marker(header=grid.header, ns='survivors', id=index, type=Marker.SPHERE)
            marker.pose.position = xyz
            marker.pose.orientation.w = 1.
            marker.scale.x = marker.scale.y = marker.scale.z = 0.24
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1., 0.13, 0.44, 1.
            label = Marker(header=grid.header, ns='survivor_labels', id=index, type=Marker.TEXT_VIEW_FACING)
            label.pose.position = Point(x=xyz.x, y=xyz.y, z=0.43)
            label.pose.orientation.w = 1.
            label.scale.z = 0.26
            label.color.r = label.color.g = label.color.b = label.color.a = 1.
            if self.mission2:
                col = int(np.floor(point[0] - self.bounds[0])) + 1
                row = int(np.floor(point[1] - self.bounds[1])) + 1
                label.text = f'S{index + 1} [{col}, {row}]'
            else:
                label.text = f'S{index + 1}'
            markers.markers.extend((marker, label))
            tags.append((index + 1, point[0], point[1], count))
        self.marker_pub.publish(markers)
        self.status.publish(String(data=f'{self.mode} | {self.coverage:.0%} mapped | {len(tags)} survivor tags'))
        if self.mission2:
            self.publish_competition_grid(grid.header, occupancy)
        with (self.output / 'map.next').open('wb') as stream:
            np.savez_compressed(
                stream, occupancy=occupancy, trace=np.asarray(self.trace), tags=np.asarray(tags).reshape(-1, 4),
                origin=self.mapping.origin, resolution=self.mapping.resolution, time=stamp_s(stamp),
                altitude=self.altitude, heading=self.heading, mode=self.mode,
                coverage=self.coverage,
                path_bearing=np.nan if self.path_bearing is None else self.path_bearing,
                motion_bearing=np.nan if self.motion_bearing is None else self.motion_bearing,
                motion_speed=self.motion_speed,
            )
        (self.output / 'map.next').replace(self.output / 'map.npz')
        if self.tag_image is not None:
            cv2.imwrite(str(self.output / 'fpv.png'), self.tag_image)
        if self.overview is not None:
            cv2.imwrite(str(self.output / 'gazebo.png'), self.overview)


    def publish_competition_grid(self, header, occupancy):
        left, bottom, _, _ = self.bounds
        grid = OccupancyGrid(header=header)
        grid.info.resolution = 1.
        grid.info.width = grid.info.height = 15
        grid.info.origin.position.x = left
        grid.info.origin.position.y = bottom
        grid.info.origin.orientation.w = 1.
        x, y = np.moveaxis(self.mapping.centers, -1, 0)
        cols = np.floor(x - left).astype(int)
        rows = np.floor(y - bottom).astype(int)
        inside = (cols >= 0) & (cols < 15) & (rows >= 0) & (rows < 15) & self.mapping.arena
        indices = (15 * rows + cols)[inside]
        counts = np.bincount(indices, minlength=225)
        known = np.bincount(indices[occupancy[inside] >= 0], minlength=225)
        blocked = np.bincount(indices[occupancy[inside] == 100], minlength=225)
        grid.data = np.where(known >= 0.55 * np.maximum(counts, 1),
                             np.where(blocked >= np.maximum(2, 0.09 * counts), 100, 0), -1).tolist()
        self.grid_status.publish(grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mission2', action='store_true')
    parser.add_argument('--layout', choices=LAYOUTS, default='standard')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    demo = RescueDemo(args.output, mission2=args.mission2, layout=LAYOUTS[args.layout])
    try:
        rclpy.spin(demo)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        demo.planner.shutdown(cancel_futures=True)
        demo.view_log_stream.close()
        demo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
