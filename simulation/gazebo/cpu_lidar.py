"""Simulation-only box ray casting for systems without working GPU LiDAR."""

import signal
from sys import argv
from threading import Event
import xml.etree.ElementTree as ET

from gz.msgs10.laserscan_pb2 import LaserScan
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node
import numpy as np
from scipy.spatial.transform import Rotation

from maze_world import SENSOR_Z


def elements_pose(element):
    raw = np.fromstring(element.findtext('pose', '0 0 0 0 0 0'), sep=' ')
    return raw[:3], Rotation.from_euler('xyz', raw[3:])


def read_collision_boxes(world_file):
    for model in ET.parse(world_file).findall('./world/model'):
        if model.findtext('static') != 'true':
            continue
        model_position, model_orientation = elements_pose(model)
        for link in model.findall('link'):
            link_position, link_orientation = elements_pose(link)
            for collision in link.findall('collision'):
                size = collision.findtext('geometry/box/size')
                if size:
                    offset, orientation = elements_pose(collision)
                    center = model_position + model_orientation.apply(link_position + link_orientation.apply(offset))
                    inverse = (model_orientation * link_orientation * orientation).inv()
                    yield center, inverse, np.fromstring(size, sep=' ') / 2


def cast(boxes, origin, rays):
    distance = np.full(len(rays), np.inf)
    for center, inverse, size in boxes:
        start = inverse.apply(origin - center)
        direction = inverse.apply(rays)
        parallel = np.abs(direction) < 1e-9
        inside = np.abs(start) <= size
        nonzero = np.where(parallel, 1.0, direction)
        t1 = (-size - start) / nonzero
        t2 = (size - start) / nonzero
        entry = np.max(np.where(parallel, -np.inf, np.minimum(t1, t2)), axis=1)
        exit_ = np.min(np.where(parallel, np.inf, np.maximum(t1, t2)), axis=1)
        entry = np.maximum(0, entry)
        hit = (exit_ >= entry) & np.all(~parallel | inside, axis=1)
        distance = np.minimum(distance, np.where(hit, entry, np.inf))
    return distance


class ScanPublisher:
    def __init__(self, node, topic, frame, offset, angles, maximum, downward=False):
        self.publisher = node.advertise(topic, LaserScan)
        self.frame = frame
        self.offset = offset
        self.angles = angles
        self.maximum = maximum
        cos, sin = np.cos(angles), np.sin(angles)
        self.rays = np.column_stack(
            (np.zeros_like(cos), sin, -cos) if downward else (cos, sin, np.zeros_like(cos))
        )

    def send(self, boxes, stamp, position, attitude):
        origin = position + attitude.apply(self.offset)
        ranges = cast(boxes, origin, attitude.apply(self.rays))
        ranges = np.where(ranges > self.maximum, np.inf, ranges)
        ranges = np.where(ranges < 0.06, -np.inf, ranges)
        scan = LaserScan(
            frame=self.frame, count=len(self.angles), vertical_count=1,
            angle_min=self.angles[0], angle_max=self.angles[-1],
            angle_step=self.angles[1] - self.angles[0], range_min=0.06, range_max=self.maximum,
        )
        scan.header.stamp.CopyFrom(stamp)
        data = scan.header.data.add(key='frame_id')
        data.value.append(self.frame)
        scan.ranges.extend(ranges)
        self.publisher.publish(scan)


def main(world):
    boxes = list(read_collision_boxes(world))
    transport = Node()
    horizontal = ScanPublisher(
        transport, '/scan', 'laser_frame', [0, 0, SENSOR_Z], np.linspace(-np.pi, np.pi, 720, endpoint=False), 8,
    )
    downward = ScanPublisher(
        transport, '/down_scan', 'down_range', [0, 0, -0.081], np.linspace(-0.003, 0.003, 3), 4, downward=True,
    )
    last_scan = -1.

    def update(message):
        nonlocal last_scan
        stamp = message.header.stamp
        now = stamp.sec + stamp.nsec * 1e-9
        if now >= last_scan and now - last_scan < 1 / 12:
            return
        drone = next((pose for pose in message.pose if pose.name == 'vayuputra'), None)
        if drone is None:
            return
        xyz = drone.position
        q = drone.orientation
        attitude = Rotation.from_quat([q.x, q.y, q.z, q.w])
        horizontal.send(boxes, stamp, [xyz.x, xyz.y, xyz.z], attitude)
        downward.send(boxes, stamp, [xyz.x, xyz.y, xyz.z], attitude)
        last_scan = now

    if not transport.subscribe(Pose_V, '/world/rescue_maze/dynamic_pose/info', update):
        raise RuntimeError('Cannot subscribe to Gazebo simulated poses')
    stopped = Event()
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    stopped.wait()


if __name__ == '__main__':
    main(argv[1])
