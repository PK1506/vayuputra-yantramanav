"""Associate rectified monocular person boxes with planar scan clusters."""

from collections import deque
from math import isfinite, tau

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from vayuputra_interfaces.msg import SurvivorDetection, SurvivorDetectionArray
from vision_msgs.msg import Detection2DArray


def project_scan(scan, transform, camera, image_stamp_ns, max_skew_s):
    """Project valid, recent returns into rectified pixels."""
    ranges = np.asarray(scan.ranges, dtype=np.float64)
    if not isfinite(scan.angle_min) or not isfinite(scan.angle_increment):
        return None
    if not isfinite(scan.time_increment) or scan.time_increment < 0:
        return None

    indices = np.arange(len(ranges))
    offsets = (Time.from_msg(scan.header.stamp).nanoseconds - image_stamp_ns) * 1e-9
    offsets += indices * scan.time_increment
    valid = (
        np.isfinite(ranges) & (ranges > 0) &
        (ranges >= scan.range_min) & (ranges <= scan.range_max) &
        (np.abs(offsets) <= max_skew_s)
    )
    indices = indices[valid]
    ranges = ranges[valid]
    angles = scan.angle_min + indices * scan.angle_increment
    points = np.column_stack((
        ranges * np.cos(angles), ranges * np.sin(angles), np.zeros_like(ranges),
    ))

    q = transform.rotation
    axis = np.array([q.x, q.y, q.z])
    twice_cross = 2 * np.cross(axis, points)
    points += q.w * twice_cross + np.cross(axis, twice_cross)
    t = transform.translation
    points += [t.x, t.y, t.z]

    projection = np.asarray(camera.p).reshape(3, 4)
    rectified = points @ np.asarray(camera.r).reshape(3, 3).T
    homogeneous = rectified @ projection[:, :3].T + projection[:, 3]
    in_front = (points[:, 2] > 0) & (homogeneous[:, 2] > 0)
    pixels = homogeneous[in_front, :2] / homogeneous[in_front, 2, None]
    return indices[in_front], points[in_front], pixels


def match_cluster(projection, box, min_hits, max_gap_m, ray_count):
    """Return one scan cluster predominantly contained by the detection box."""
    indices, points, pixels = projection
    if len(points) < min_hits:
        return None

    ray_gap = np.diff(indices) != 1
    point_gap = np.linalg.norm(np.diff(points, axis=0), axis=1) > max_gap_m
    clusters = np.split(np.arange(len(points)), np.flatnonzero(ray_gap | point_gap) + 1)
    if (
        len(clusters) > 1 and indices[0] == 0 and indices[-1] == ray_count - 1
        and np.linalg.norm(points[0] - points[-1]) <= max_gap_m
    ):
        clusters[0] = np.concatenate((clusters[-1], clusters[0]))
        clusters.pop()

    center = box.center.position
    dx = pixels[:, 0] - center.x
    dy = pixels[:, 1] - center.y
    cosine, sine = np.cos(box.center.theta), np.sin(box.center.theta)
    inside = (
        (np.abs(cosine * dx + sine * dy) <= box.size_x / 2) &
        (np.abs(-sine * dx + cosine * dy) <= box.size_y / 2)
    )
    candidates = []
    for cluster in clusters:
        hits = cluster[inside[cluster]]
        if len(hits) >= min_hits and len(hits) > len(cluster) / 2:
            candidates.append(hits)
    if len(candidates) != 1:
        return None

    hits = candidates[0]
    inlier_points = points[hits]
    median = np.median(inlier_points, axis=0)
    position = inlier_points[np.argmin(np.linalg.norm(inlier_points - median, axis=1))]
    return hits, position


class PersonScanFusion(Node):
    def __init__(self):
        super().__init__('person_scan_fusion')
        self.person_class_id = self.declare_parameter('person_class_id', 'person').value
        self.min_confidence = self.declare_parameter('min_confidence', 0.5).value
        self.max_skew_s = self.declare_parameter('max_skew_s', 0.08).value
        self.min_hits = self.declare_parameter('min_hits', 3).value
        self.max_gap_m = self.declare_parameter('max_gap_m', 0.25).value
        if not (
            0 <= self.min_confidence <= 1 and isfinite(self.max_skew_s) and self.max_skew_s > 0
            and self.min_hits >= 2 and isfinite(self.max_gap_m) and self.max_gap_m > 0
        ):
            raise ValueError('Check min_confidence, max_skew_s, min_hits and max_gap_m')

        self.scans = deque(maxlen=60)
        self.camera = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.output = self.create_publisher(SurvivorDetectionArray, 'survivor_detections', 10)
        self.create_subscription(LaserScan, 'scan', self.buffer_scan, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera/camera_info', self.set_camera, qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, 'person_boxes', self.fuse, qos_profile_sensor_data)

    def buffer_scan(self, scan):
        self.scans.append(scan)

    def set_camera(self, camera):
        calibrated = (
            camera.width > 0 and camera.height > 0 and camera.p[0] > 0 and camera.p[5] > 0
            and all(map(isfinite, camera.p)) and all(map(isfinite, camera.r))
        )
        self.camera = camera if calibrated and camera.header.frame_id else None

    def scan_projection(self, header):
        camera = self.camera
        if camera is None or not self.scans or camera.header.frame_id != header.frame_id:
            return None, 0

        stamp = Time.from_msg(header.stamp)
        if stamp.nanoseconds == 0:
            return None, 0

        def distance_to_scan(scan):
            offset = (Time.from_msg(scan.header.stamp).nanoseconds - stamp.nanoseconds) * 1e-9
            duration = (len(scan.ranges) - 1) * scan.time_increment
            return abs(offset + duration / 2)

        usable = (
            scan for scan in self.scans
            if scan.ranges and scan.header.frame_id
            and (scan.header.stamp.sec or scan.header.stamp.nanosec)
            and isfinite(scan.time_increment) and scan.time_increment >= 0
        )
        scan = min(usable, key=distance_to_scan, default=None)
        if scan is None or distance_to_scan(scan) > (
            self.max_skew_s + (len(scan.ranges) - 1) * scan.time_increment / 2
        ):
            return None, 0

        try:
            transform = self.tf_buffer.lookup_transform(header.frame_id, scan.header.frame_id, stamp)
        except TransformException:
            return None, 0
        projection = project_scan(scan, transform.transform, camera, stamp.nanoseconds, self.max_skew_s)
        increment = abs(scan.angle_increment)
        full_circle = abs(len(scan.ranges) * increment - tau) <= 1.5 * increment
        return projection, len(scan.ranges) if full_circle else 0

    def fuse(self, message):
        output = SurvivorDetectionArray(header=message.header)
        boxes = []
        for detection in message.detections:
            hypotheses = (
                result.hypothesis for result in detection.results
                if result.hypothesis.class_id == self.person_class_id
                and self.min_confidence <= result.hypothesis.score <= 1
            )
            best = max(hypotheses, key=lambda hypothesis: hypothesis.score, default=None)
            box = detection.bbox
            center = box.center.position
            if best is None or not all(map(isfinite, (center.x, center.y, box.center.theta, box.size_x, box.size_y))):
                continue
            if box.size_x <= 0 or box.size_y <= 0:
                continue
            boxes.append(box)
            output.detections.append(SurvivorDetection(
                class_name='person', confidence=best.score, track_id=detection.id,
                bbox_center_x=center.x, bbox_center_y=center.y,
                bbox_width=box.size_x, bbox_height=box.size_y,
            ))

        if boxes:
            projection, ray_count = self.scan_projection(message.header)
            if projection is not None:
                matches = [
                    match_cluster(projection, box, self.min_hits, self.max_gap_m, ray_count)
                    for box in boxes
                ]
                for i, match in enumerate(matches):
                    if match is None:
                        continue
                    hits, position = match
                    if any(
                        other is not None and np.intersect1d(hits, other[0]).size
                        for j, other in enumerate(matches) if j != i
                    ):
                        continue
                    detection = output.detections[i]
                    detection.position.x, detection.position.y, detection.position.z = map(float, position)
                    detection.has_position = True
        self.output.publish(output)


def main(args=None):
    rclpy.init(args=args)
    try:
        node = PersonScanFusion()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
