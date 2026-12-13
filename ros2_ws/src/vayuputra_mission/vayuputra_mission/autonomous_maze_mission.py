import math
import time
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
import tf2_ros

from vayuputra_exploration.nbv_explorer import ExplorationMemory, NBVExplorer
from vayuputra_navigation.global_planner import AStarPlanner


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class AutonomousMazeMission(Node):
    """Coordinates full autonomous takeoff, frontier exploration, RTL, and landing."""

    FAILURE_STATES = {
        'SENSOR_FAILURE',
        'LOCALIZATION_FAILURE',
        'PLANNING_FAILURE',
        'OBSTACLE_BLOCKED',
        'RETURN_PATH_FAILURE',
        'FLIGHT_CONTROLLER_FAILURE',
        'LANDING_FAILURE',
    }

    def __init__(self):
        super().__init__('autonomous_maze_mission')

        self.declare_parameter('auto_start', False)
        self.declare_parameter('robot_radius', 0.28)
        self.declare_parameter('soft_clearance_radius', 0.65)
        self.declare_parameter('frontier_timeout_sec', 30.0)
        self.declare_parameter('max_exploration_sec', 1200.0)
        self.declare_parameter('launch_align_tolerance_m', 0.22)
        self.declare_parameter('launch_yaw_tolerance_rad', 0.18)
        self.declare_parameter('landing_timeout_sec', 45.0)

        self.auto_start = bool(self.get_parameter('auto_start').value)
        self.frontier_timeout_sec = float(self.get_parameter('frontier_timeout_sec').value)
        self.max_exploration_sec = float(self.get_parameter('max_exploration_sec').value)
        self.launch_align_tol = float(self.get_parameter('launch_align_tolerance_m').value)
        self.launch_yaw_tol = float(self.get_parameter('launch_yaw_tolerance_rad').value)
        self.landing_timeout_sec = float(self.get_parameter('landing_timeout_sec').value)

        r_rad = float(self.get_parameter('robot_radius').value)
        s_rad = float(self.get_parameter('soft_clearance_radius').value)

        self.planner = AStarPlanner(
            occupied_threshold=50,
            robot_radius=r_rad,
            soft_clearance_radius=s_rad,
            unknown_cost=2.0,
            virtual_margin_m=4.0,
            max_waypoint_spacing=1.2,
            downsample_factor=2,
        )
        self.explorer = NBVExplorer(
            occupied_threshold=50,
            robot_radius=r_rad,
            lidar_range_m=7.5,
            min_frontier_cells=2,
            min_info_gain_cells=6,
            downsample_factor=2,
        )
        self.memory = ExplorationMemory(visit_radius_m=0.45, cell_size_m=0.50)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Telemetry state
        self.latest_scan: Optional[LaserScan] = None
        self.last_scan_wall: float = 0.0
        self.min_clearance: float = float('inf')

        self.latest_odom: Optional[Odometry] = None
        self.last_odom_wall: float = 0.0
        self.latest_map: Optional[OccupancyGrid] = None
        self.flight_state: str = 'INIT'
        self.nav_status: str = 'IDLE'
        self.avoidance_status: str = 'NAVIGATION_ALLOWED'
        self.cmd_vel: Twist = Twist()

        # Mission state
        self.state: str = 'INITIALIZING'
        self.mission_enabled: bool = self.auto_start
        self.launch_pose: Optional[Tuple[float, float, float]] = None
        self.state_entered_wall: float = time.monotonic()
        self.explore_start_wall: float = 0.0

        self.deferred_retries: int = 0
        self.repeated_selections: int = 0
        self.total_travel_dist_m: float = 0.0
        self.prev_pose_xy: Optional[Tuple[float, float]] = None
        self.current_target: Optional[Tuple[float, float]] = None
        self.target_sent_wall: float = 0.0
        self.last_progress_wall: float = 0.0
        self.last_progress_xy: Optional[Tuple[float, float]] = None
        self.goal_handle = None
        self.goal_seq: int = 0
        self.goal_sending: bool = False
        self.goal_done: bool = False
        self.goal_status: Optional[int] = None
        self.exploration_timed_out: bool = False

        self.replan_events: int = 0
        self.avoid_activations: int = 0
        self.prev_nav_status: Optional[str] = None
        self.prev_avoid_tag: Optional[str] = None
        self.hold_since: Optional[float] = None
        self.last_log_wall: float = 0.0
        self.verify_free_cells: int = 0
        self.no_frontier_cycles: int = 0

        # Subscribers
        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'latest_map', m), 10)
        self.create_subscription(String, '/navigation/flight_state', self._flight_cb, 10)
        self.create_subscription(String, '/navigation/status', self._nav_status_cb, 10)
        self.create_subscription(String, '/avoidance_status', self._avoid_cb, 10)
        self.create_subscription(Twist, '/navigation/cmd_vel', lambda m: setattr(self, 'cmd_vel', m), 10)

        # Publishers
        self.mission_state_pub = self.create_publisher(String, '/mission/state', 10)
        self.strict_known_pub = self.create_publisher(Bool, '/navigation/strict_known_map', 10)
        self.align_yaw_pub = self.create_publisher(Bool, '/navigation/align_goal_yaw', 10)
        self.land_req_pub = self.create_publisher(Bool, '/navigation/land_request', 10)

        self.nav_client = ActionClient(self, NavigateToPose, '/navigate_to')
        self.start_srv = self.create_service(Trigger, '/mission/start', self._start_srv_cb)

        self.timer = self.create_timer(0.25, self._tick)
        self.get_logger().info(f'AutonomousMazeMission ready (auto_start={self.auto_start})')

    def _start_srv_cb(self, request, response):
        if self.state in ('INITIALIZING', 'PREFLIGHT_CHECK', 'MISSION_COMPLETED') or self.state in self.FAILURE_STATES:
            self.mission_enabled = True
            self.memory.clear()
            self.deferred_retries = 0
            self.repeated_selections = 0
            self.total_travel_dist_m = 0.0
            self.exploration_timed_out = False
            self.no_frontier_cycles = 0
            self.replan_events = 0
            self.avoid_activations = 0
            self._publish_bool(self.land_req_pub, False)
            if self.state != 'INITIALIZING':
                self._transition('PREFLIGHT_CHECK')
            response.success = True
            response.message = 'Autonomous maze mission started'
        else:
            self.mission_enabled = True
            response.success = True
            response.message = f'Mission already active in state {self.state}'
        return response

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg
        self.last_scan_wall = time.monotonic()
        r = np.asarray(msg.ranges, dtype=np.float64)
        valid = r[np.isfinite(r) & (r >= max(0.12, msg.range_min)) & (r <= msg.range_max)]
        if len(valid) > 0:
            self.min_clearance = float(np.min(valid))
        else:
            self.min_clearance = float('inf')

    def _odom_cb(self, msg: Odometry):
        self.latest_odom = msg
        self.last_odom_wall = time.monotonic()

    def _flight_cb(self, msg: String):
        self.flight_state = msg.data.split('|')[0].strip()

    def _nav_status_cb(self, msg: String):
        self.nav_status = msg.data.strip()
        if self.nav_status == 'REPLANNING' and self.prev_nav_status != 'REPLANNING':
            self.replan_events += 1
        self.prev_nav_status = self.nav_status

    def _avoid_cb(self, msg: String):
        self.avoidance_status = msg.data.strip()
        tag = self.avoidance_status.split('|')[0].strip()
        if tag == 'AVOIDING' and self.prev_avoid_tag != 'AVOIDING':
            self.avoid_activations += 1
        self.prev_avoid_tag = tag
        if tag == 'HOLD_REQUESTED':
            if self.hold_since is None:
                self.hold_since = time.monotonic()
        else:
            self.hold_since = None

    @staticmethod
    def _publish_bool(pub, val: bool):
        m = Bool()
        m.data = bool(val)
        pub.publish(m)

    def _transition(self, new_state: str):
        if new_state != self.state:
            self.get_logger().info(f'MISSION STATE: {self.state} -> {new_state}')
            self.state = new_state
            self.state_entered_wall = time.monotonic()
        m = String()
        m.data = self.state
        self.mission_state_pub.publish(m)

    def _get_pose_map(self) -> Optional[Tuple[float, float, float, float]]:
        try:
            tr = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
            t = tr.transform.translation
            yaw = _yaw_from_quat(tr.transform.rotation)
            return float(t.x), float(t.y), float(t.z), yaw
        except Exception:
            return None

    def _send_goal(self, x: float, y: float, yaw: float = 0.0, strict_known: bool = True, align_yaw: bool = False, timeout_sec: Optional[float] = None):
        self._cancel_goal()
        self._publish_bool(self.strict_known_pub, strict_known)
        self._publish_bool(self.align_yaw_pub, align_yaw)
        self._publish_bool(self.land_req_pub, False)

        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = 'map'
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x = float(x)
        g.pose.pose.position.y = float(y)
        qx, qy, qz, qw = _quat_from_yaw(yaw)
        g.pose.pose.orientation.x = qx
        g.pose.pose.orientation.y = qy
        g.pose.pose.orientation.z = qz
        g.pose.pose.orientation.w = qw

        self.current_target = (x, y)
        self.target_sent_wall = time.monotonic()
        self.target_timeout_sec = float(timeout_sec) if timeout_sec is not None else self.frontier_timeout_sec
        self.last_progress_wall = self.target_sent_wall
        pose = self._get_pose_map()
        self.last_progress_xy = (pose[0], pose[1]) if pose else None
        self.goal_seq += 1
        seq = self.goal_seq
        self.goal_sending = True
        self.goal_done = False
        self.goal_status = None

        fut = self.nav_client.send_goal_async(g)
        fut.add_done_callback(lambda f, s=seq: self._goal_response_cb(f, s))

    def _goal_response_cb(self, future, seq: int):
        if seq != self.goal_seq:
            return
        self.goal_sending = False
        try:
            gh = future.result()
        except Exception as exc:
            self.get_logger().error(f'Goal send failed: {exc}')
            self.goal_done = True
            self.goal_status = GoalStatus.STATUS_ABORTED
            return
        if not gh or not gh.accepted:
            self.goal_done = True
            self.goal_status = GoalStatus.STATUS_ABORTED
            return
        self.goal_handle = gh
        res_fut = gh.get_result_async()
        res_fut.add_done_callback(lambda f, s=seq: self._goal_result_cb(f, s))

    def _goal_result_cb(self, future, seq: int):
        if seq != self.goal_seq:
            return
        try:
            res = future.result()
            self.goal_status = int(res.status)
        except Exception:
            self.goal_status = GoalStatus.STATUS_ABORTED
        self.goal_done = True

    def _cancel_goal(self):
        if self.goal_handle is not None and not self.goal_done:
            try:
                self.goal_handle.cancel_goal_async()
            except Exception:
                pass
        self.goal_handle = None

    def _check_health(self, now: float) -> bool:
        if self.state in ('INITIALIZING', 'MISSION_COMPLETED') or self.state in self.FAILURE_STATES:
            return True

        if self.state not in ('PREFLIGHT_CHECK', 'LANDING') and (now - self.last_scan_wall) > 2.5:
            self.get_logger().error('LiDAR /scan timeout — SENSOR_FAILURE')
            self._cancel_goal()
            self._transition('SENSOR_FAILURE')
            return False

        if self.state != 'PREFLIGHT_CHECK' and (now - self.last_odom_wall) > 2.5:
            self.get_logger().error('Odometry /odom timeout — LOCALIZATION_FAILURE')
            self._cancel_goal()
            self._transition('LOCALIZATION_FAILURE')
            return False

        if self.flight_state == 'FAILSAFE':
            self.get_logger().error('PX4 FAILSAFE active — FLIGHT_CONTROLLER_FAILURE')
            self._cancel_goal()
            self._transition('FLIGHT_CONTROLLER_FAILURE')
            return False

        if self.state not in ('PREFLIGHT_CHECK', 'ARMING', 'LANDING') and self.flight_state == 'INVALID_DATA':
            self.get_logger().error('PX4 INVALID_DATA while airborne — FLIGHT_CONTROLLER_FAILURE')
            self._cancel_goal()
            self._transition('FLIGHT_CONTROLLER_FAILURE')
            return False

        return True

    def _log_telemetry(self, now: float, pose: Optional[Tuple[float, float, float, float]]):
        if (now - self.last_log_wall) < 4.0:
            return
        self.last_log_wall = now
        free_c, occ_c, unk_c = self.explorer.map_coverage_stats(self.latest_map)
        spd = math.hypot(self.cmd_vel.linear.x, self.cmd_vel.linear.y)
        pos_str = f'({pose[0]:.2f},{pose[1]:.2f},{pose[2]:.2f})' if pose else 'None'
        tgt_str = f'({self.current_target[0]:.2f},{self.current_target[1]:.2f})' if self.current_target else 'None'
        self.get_logger().info(
            f'[{self.state}] pos={pos_str} tgt={tgt_str} clear={self.min_clearance:.2f}m '
            f'vel={spd:.2f}m/s free={free_c} occ={occ_c} unk={unk_c} '
            f'replans={self.replan_events} avoid={self.avoid_activations}'
        )

    def _tick(self):
        now = time.monotonic()
        m = String()
        m.data = self.state
        self.mission_state_pub.publish(m)

        pose = self._get_pose_map()
        if pose is not None:
            if self.state == 'EXPLORATION':
                self.memory.record_pose(pose[0], pose[1])
            if self.prev_pose_xy is not None:
                step_d = math.hypot(pose[0] - self.prev_pose_xy[0], pose[1] - self.prev_pose_xy[1])
                if step_d < 1.0:
                    self.total_travel_dist_m += step_d
            self.prev_pose_xy = (pose[0], pose[1])
        self._log_telemetry(now, pose)

        if not self._check_health(now):
            return

        if self.state == 'INITIALIZING':
            self._publish_bool(self.land_req_pub, False)
            if (
                self.latest_scan is not None
                and self.latest_odom is not None
                and self.latest_map is not None
                and pose is not None
                and self.nav_client.server_is_ready()
            ):
                self._transition('PREFLIGHT_CHECK')
            return

        if self.state == 'PREFLIGHT_CHECK':
            if not self.mission_enabled:
                return
            if self.flight_state in ('READY_ON_GROUND', 'READY', 'HOVERING') and pose is not None:
                self.launch_pose = (pose[0], pose[1], pose[3])
                self.get_logger().info(
                    f'Recorded launch pose: x={pose[0]:.2f}, y={pose[1]:.2f}, yaw={math.degrees(pose[3]):.1f}deg'
                )
                self._send_goal(pose[0], pose[1], pose[3], strict_known=False, align_yaw=False)
                self._transition('ARMING')
            return

        if self.state == 'ARMING':
            if self.flight_state in ('TAKING_OFF', 'READY', 'HOVERING'):
                self._transition('TAKEOFF')
            elif (now - self.state_entered_wall) > 20.0:
                self._transition('FLIGHT_CONTROLLER_FAILURE')
            return

        if self.state == 'TAKEOFF':
            if self.flight_state in ('READY', 'HOVERING'):
                self._cancel_goal()
                self._transition('MAPPING')
            elif (now - self.state_entered_wall) > 25.0:
                self._transition('FLIGHT_CONTROLLER_FAILURE')
            return

        if self.state == 'MAPPING':
            # Allow 2.0 s of stable airborne 360-deg LiDAR mapping at launch
            if (now - self.state_entered_wall) >= 2.0 and self.latest_map is not None:
                self.explore_start_wall = now
                self.current_target = None
                self._transition('EXPLORATION')
            return

        if self.state == 'EXPLORATION':
            if pose is None or self.latest_map is None:
                return
            rx, ry, _, ryaw = pose

            if (now - self.explore_start_wall) > self.max_exploration_sec:
                self.get_logger().warning('Exploration time budget reached — proceeding to MAPPING_VERIFICATION')
                self.exploration_timed_out = True
                self._cancel_goal()
                self._transition('MAPPING_VERIFICATION')
                return

            # Update progress tracker
            if self.last_progress_xy is None or math.hypot(rx - self.last_progress_xy[0], ry - self.last_progress_xy[1]) > 0.22:
                self.last_progress_xy = (rx, ry)
                self.last_progress_wall = now

            if self.current_target is not None:
                dist_t = math.hypot(self.current_target[0] - rx, self.current_target[1] - ry)
                stalled = (now - self.last_progress_wall) > 15.0 or (now - self.target_sent_wall) > getattr(self, 'target_timeout_sec', self.frontier_timeout_sec)
                hold_stuck = self.hold_since is not None and (now - self.hold_since) > 4.0
                already_mapped = (
                    dist_t <= 0.90
                    and not self.explorer.has_unknown_nearby(self.latest_map, self.current_target, radius_m=0.65)
                )

                if (self.goal_done and self.goal_status == GoalStatus.STATUS_SUCCEEDED) or dist_t <= 0.50:
                    self.memory.record_visited_viewpoint(self.current_target[0], self.current_target[1])
                    self.current_target = None
                elif already_mapped:
                    self.memory.record_visited_viewpoint(self.current_target[0], self.current_target[1])
                    self.current_target = None
                elif stalled or hold_stuck or (self.goal_done and self.goal_status != GoalStatus.STATUS_SUCCEEDED):
                    free_now, _, _ = self.explorer.map_coverage_stats(self.latest_map)
                    self.memory.record_failure(self.current_target[0], self.current_target[1], free_now, max_retries=2)
                    self.get_logger().warning(
                        f'NBV viewpoint {self.current_target} stalled/blocked — recorded in exploration memory'
                    )
                    self._cancel_goal()
                    self.current_target = None

            if self.current_target is None:
                free_now, _, _ = self.explorer.map_coverage_stats(self.latest_map)
                if self.memory.reconsider_on_map_growth(free_now, min_growth=150) > 0:
                    self.get_logger().info('Map expanded significantly — reconsidering deferred NBV viewpoints')
                    self.deferred_retries = 0

                vx, ig, plen, total_vp = self.explorer.select_next_best_view(
                    self.latest_map, (rx, ry), ryaw, self.memory, self.planner
                )
                if vx is None and self.memory.failed_viewpoints and self.deferred_retries == 0:
                    self.get_logger().info('Retrying previously deferred NBV viewpoints once before verification')
                    self.deferred_retries += 1
                    self.memory.retry_all_deferred()
                    vx, ig, plen, total_vp = self.explorer.select_next_best_view(
                        self.latest_map, (rx, ry), ryaw, self.memory, self.planner
                    )
                if vx is None:
                    self.no_frontier_cycles += 1
                    if self.no_frontier_cycles >= 8:
                        self.verify_free_cells, _, _ = self.explorer.map_coverage_stats(self.latest_map)
                        self._transition('MAPPING_VERIFICATION')
                    return
                self.no_frontier_cycles = 0
                self.get_logger().info(
                    f'Selected NBV ({vx[0]:.2f}, {vx[1]:.2f}) | IG={ig} | path={plen:.2f}m | '
                    f'viewpoints={total_vp} | cells_visited={self.memory.unique_corridor_cells()}'
                )
                target_timeout = max(35.0, min(140.0, plen / 0.12 + 15.0))
                self._send_goal(vx[0], vx[1], 0.0, strict_known=True, align_yaw=False, timeout_sec=target_timeout)
            return

        if self.state == 'MAPPING_VERIFICATION':
            if (now - self.state_entered_wall) < 3.0:
                return
            if pose is None or self.latest_map is None:
                return
            rx, ry, _, ryaw = pose
            if not self.exploration_timed_out:
                vx, _, _, _ = self.explorer.select_next_best_view(
                    self.latest_map, (rx, ry), ryaw, self.memory, self.planner
                )
                if vx is not None:
                    self.get_logger().info('New reachable NBV viewpoint detected during verification — resuming EXPLORATION')
                    self._transition('EXPLORATION')
                    return
            self.get_logger().info(
                f'Maze mapping verified complete (unique_cells={self.memory.unique_corridor_cells()}, '
                f'unreachable={len(self.memory.unreachable_viewpoints)}) — planning return path to launch'
            )
            self._transition('RETURN_PATH_PLANNING')
            return

        if self.state == 'RETURN_PATH_PLANNING':
            if pose is None or self.latest_map is None or self.launch_pose is None:
                return
            lx, ly, lyaw = self.launch_pose
            rx, ry = pose[0], pose[1]
            ret_path = self.planner.plan(self.latest_map, (rx, ry), (lx, ly), allow_unknown=False)
            if not ret_path:
                if (now - self.state_entered_wall) > 10.0:
                    self.get_logger().error('No safe confirmed-free RTL path found — RETURN_PATH_FAILURE')
                    self._transition('RETURN_PATH_FAILURE')
                return
            plen = sum(
                math.hypot(ret_path[i + 1][0] - ret_path[i][0], ret_path[i + 1][1] - ret_path[i][1])
                for i in range(len(ret_path) - 1)
            )
            self.get_logger().info(
                f'Return path planned ({len(ret_path)} waypoints, {plen:.2f}m, strict_known=True)'
            )
            self._send_goal(lx, ly, lyaw, strict_known=True, align_yaw=True)
            self._transition('RETURNING_TO_LAUNCH')
            return

        if self.state == 'RETURNING_TO_LAUNCH':
            if pose is None or self.launch_pose is None:
                return
            lx, ly, lyaw = self.launch_pose
            dist = math.hypot(lx - pose[0], ly - pose[1])
            if dist <= self.launch_align_tol:
                self._transition('LAUNCH_POSITION_ALIGNMENT')
            elif self.goal_done and self.goal_status != GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().warning('Return goal ended before launch — replanning return path')
                self._transition('RETURN_PATH_PLANNING')
            return

        if self.state == 'LAUNCH_POSITION_ALIGNMENT':
            if pose is None or self.launch_pose is None:
                return
            lx, ly, lyaw = self.launch_pose
            dist = math.hypot(lx - pose[0], ly - pose[1])
            yaw_err = abs(_wrap_angle(lyaw - pose[3]))
            if (self.goal_done and dist <= self.launch_align_tol + 0.15) or (
                dist <= self.launch_align_tol and yaw_err <= self.launch_yaw_tol
            ):
                self.get_logger().info(
                    f'Launch alignment confirmed: dist={dist:.2f}m, yaw_err={math.degrees(yaw_err):.1f}deg — LANDING'
                )
                self._cancel_goal()
                self._publish_bool(self.align_yaw_pub, False)
                self._publish_bool(self.land_req_pub, True)
                self._transition('LANDING')
            elif (now - self.state_entered_wall) > 20.0 and dist <= self.launch_align_tol + 0.25:
                self.get_logger().warning('Alignment timeout reached within launch pad radius — initiating LANDING')
                self._cancel_goal()
                self._publish_bool(self.align_yaw_pub, False)
                self._publish_bool(self.land_req_pub, True)
                self._transition('LANDING')
            return

        if self.state == 'LANDING':
            self._publish_bool(self.land_req_pub, True)
            if self.flight_state == 'LANDED':
                self.get_logger().info(
                    f'Landing and disarm confirmed — MISSION_COMPLETED | '
                    f'dist={self.total_travel_dist_m:.2f}m repeated={self.memory.repeated_travel_dist_m:.2f}m '
                    f'unique_cells={self.memory.unique_corridor_cells()} '
                    f'vp_ok={self.memory.successful_viewpoints} vp_fail={self.memory.failed_viewpoint_count} '
                    f'replans={self.replan_events} avoid={self.avoid_activations}'
                )
                self._transition('MISSION_COMPLETED')
            elif (now - self.state_entered_wall) > self.landing_timeout_sec:
                self.get_logger().error('Landing confirmation timeout — LANDING_FAILURE')
                self._transition('LANDING_FAILURE')
            return

        if self.state == 'MISSION_COMPLETED':
            self._publish_bool(self.land_req_pub, True)
            return


def main(args=None):
    rclpy.init(args=args)
    node = AutonomousMazeMission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
