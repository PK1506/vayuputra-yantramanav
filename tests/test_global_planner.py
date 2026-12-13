import math
import numpy as np
from nav_msgs.msg import OccupancyGrid

from vayuputra_navigation.global_planner import AStarPlanner


def _make_grid(width: int, height: int, res: float, ox: float, oy: float, default: int = 0):
    msg = OccupancyGrid()
    msg.info.resolution = res
    msg.info.width = width
    msg.info.height = height
    msg.info.origin.position.x = ox
    msg.info.origin.position.y = oy
    arr = np.full((height, width), default, dtype=np.int8)
    return msg, arr


def _fill_box(arr, res, ox, oy, x_min, x_max, y_min, y_max, val=100):
    c0 = max(0, int(math.floor((x_min - ox) / res)))
    c1 = min(arr.shape[1], int(math.ceil((x_max - ox) / res)))
    r0 = max(0, int(math.floor((y_min - oy) / res)))
    r1 = min(arr.shape[0], int(math.ceil((y_max - oy) / res)))
    arr[r0:r1, c0:c1] = val


def test_astar_avoids_obstacle_and_replans():
    res = 0.05
    msg, arr = _make_grid(240, 240, res, -6.0, -6.0, default=0)
    # obstacle_1 in airmouse_map: center (2, 1), size 2x2 -> [1, 3] x [0, 2]
    _fill_box(arr, res, -6.0, -6.0, 1.0, 3.0, 0.0, 2.0, 100)
    msg.data = arr.flatten().tolist()

    planner = AStarPlanner()
    path = planner.plan(msg, (0.0, 0.0), (4.5, 2.0))
    assert path is not None and len(path) >= 2
    assert math.hypot(path[-1][0] - 4.5, path[-1][1] - 2.0) < 0.1
    assert not planner.is_path_blocked(msg, path)

    # Verify path avoids [1, 3] x [0, 2]
    for x, y in path:
        assert not (0.75 <= x <= 3.25 and -0.25 <= y <= 2.25)

    # Block the chosen side dynamically and verify replan
    mid_x, mid_y = path[len(path) // 2]
    _fill_box(arr, res, -6.0, -6.0, mid_x - 0.5, mid_x + 0.5, mid_y - 0.5, mid_y + 0.5, 100)
    msg.data = arr.flatten().tolist()
    assert planner.is_path_blocked(msg, path)

    new_path = planner.plan(msg, (0.0, 0.0), (4.5, 2.0))
    assert new_path is not None
    assert not planner.is_path_blocked(msg, new_path)


def test_astar_navigates_narrow_1m_maze_corridor_and_unknown_space():
    res = 0.05
    # 1.0m wide U-shaped corridor with unknown interior (-1)
    msg, arr = _make_grid(120, 120, res, -3.0, -3.0, default=-1)
    # Free corridor from x=-2..2, y=-2..2 walls
    _fill_box(arr, res, -3.0, -3.0, -2.5, 2.5, -2.5, 2.5, 0)
    # Outer walls
    _fill_box(arr, res, -3.0, -3.0, -2.5, -2.35, -2.5, 2.5, 100)
    _fill_box(arr, res, -3.0, -3.0, 2.35, 2.5, -2.5, 2.5, 100)
    _fill_box(arr, res, -3.0, -3.0, -2.5, 2.5, -2.5, -2.35, 100)
    _fill_box(arr, res, -3.0, -3.0, -2.5, 2.5, 2.35, 2.5, 100)
    # Inner wall creating 1.0m wide corridor on the west side (-2.35 to -1.35)
    _fill_box(arr, res, -3.0, -3.0, -1.35, -1.20, -1.35, 2.35, 100)
    msg.data = arr.flatten().tolist()

    planner = AStarPlanner()
    path = planner.plan(msg, (-1.85, 1.5), (0.5, 1.5))
    assert path is not None and len(path) >= 3
    # Must go south below y=-1.35 to get around the inner wall
    min_y = min(p[1] for p in path)
    assert min_y < -1.35
    assert not planner.is_path_blocked(msg, path)


def test_frontier_explorer_selects_reachable_frontier_and_strict_known_rtl():
    from vayuputra_exploration.frontier_explorer import FrontierExplorer

    res = 0.05
    msg, arr = _make_grid(120, 120, res, -3.0, -3.0)
    arr.fill(-1)
    # Confirmed free corridor from (-2.0, -2.0) to (1.5, -1.0)
    _fill_box(arr, res, -3.0, -3.0, -2.2, 1.5, -2.2, -1.0, 0)
    # Walls around bottom/left, leaving right/top edge of corridor open to unknown (-1)
    _fill_box(arr, res, -3.0, -3.0, -2.35, 1.5, -2.35, -2.2, 100)
    _fill_box(arr, res, -3.0, -3.0, -2.35, -2.2, -2.2, -1.0, 100)
    # Disconnected unknown pocket behind wall (unreachable)
    _fill_box(arr, res, -3.0, -3.0, -2.0, 1.0, 0.5, 2.0, 0)
    _fill_box(arr, res, -3.0, -3.0, -2.2, 1.2, 0.35, 0.5, 100)
    msg.data = arr.flatten().tolist()

    planner = AStarPlanner(robot_radius=0.28, soft_clearance_radius=0.65, downsample_factor=2)
    explorer = FrontierExplorer(robot_radius=0.28, min_frontier_cells=4, downsample_factor=2)

    fx, fsize, plen, total = explorer.select_best_frontier(msg, (-1.6, -1.6), 0.0, [], planner)
    assert fx is not None and fsize >= 4 and total >= 1 and plen > 0.0
    # Must select reachable frontier in the lower corridor (y < -0.8), not the unreachable upper pocket
    assert fx[1] < -0.8

    # Strict known-map RTL should succeed within confirmed free corridor and fail to unreachable pocket
    assert planner.plan(msg, (1.0, -1.6), (-1.6, -1.6), allow_unknown=False) is not None
    assert planner.plan(msg, (-1.6, -1.6), (0.0, 1.2), allow_unknown=False) is None


def test_frontier_explorer_prefers_forward_corridor_branch_over_backtracking():
    from vayuputra_exploration.frontier_explorer import FrontierExplorer

    res = 0.05
    msg, arr = _make_grid(160, 120, res, -4.0, -3.0, default=-1)
    # Long east-west corridor from x=-3.5 to x=+3.5, y in [-0.55, +0.55]
    _fill_box(arr, res, -4.0, -3.0, -3.5, 3.5, -0.55, 0.55, 0)
    _fill_box(arr, res, -4.0, -3.0, -3.5, 3.5, -0.70, -0.55, 100)
    _fill_box(arr, res, -4.0, -3.0, -3.5, 3.5, 0.55, 0.70, 100)
    msg.data = arr.flatten().tolist()

    planner = AStarPlanner(robot_radius=0.28, soft_clearance_radius=0.65, downsample_factor=2)
    explorer = FrontierExplorer(robot_radius=0.28, min_frontier_cells=2, downsample_factor=2)

    # Drone at x=0.0 facing east (yaw=0.0): forward frontier at x=+3.5 is slightly farther than x=-3.5 if offset,
    # e.g. robot at x=-0.2 facing east (yaw=0.0) -> backward x=-3.5 is 3.3m, forward x=+3.5 is 3.7m.
    # Branch continuity must pick forward east branch (+x) instead of backtracking!
    fx, _, _, total = explorer.select_best_frontier(msg, (-0.2, 0.0), 0.0, [], planner)
    assert fx is not None and total >= 2
    assert fx[0] > 1.0


def test_nbv_explorer_selects_high_info_gain_reachable_viewpoint_and_memory_prevents_revisit():
    from vayuputra_exploration.nbv_explorer import ExplorationMemory, NBVExplorer

    res = 0.05
    msg, arr = _make_grid(160, 160, res, -4.0, -4.0, default=-1)
    # Main east-west corridor: x in [-3.0, 3.0], y in [-0.55, 0.55]
    _fill_box(arr, res, -4.0, -4.0, -3.0, 3.0, -0.55, 0.55, 0)
    _fill_box(arr, res, -4.0, -4.0, -3.0, 3.0, -0.70, -0.55, 100)
    _fill_box(arr, res, -4.0, -4.0, -3.0, 3.0, 0.55, 0.70, 100)
    # Open a north side branch at x in [0.5, 1.6], y in [0.55, 2.5]
    _fill_box(arr, res, -4.0, -4.0, 0.5, 1.6, 0.55, 2.5, 0)
    _fill_box(arr, res, -4.0, -4.0, 0.35, 0.5, 0.55, 2.5, 100)
    _fill_box(arr, res, -4.0, -4.0, 1.6, 1.75, 0.55, 2.5, 100)
    # Disconnected unknown pocket behind wall (unreachable)
    _fill_box(arr, res, -4.0, -4.0, -2.5, -1.5, 2.0, 3.0, 0)
    msg.data = arr.flatten().tolist()

    planner = AStarPlanner(robot_radius=0.28, soft_clearance_radius=0.65, downsample_factor=2)
    nbv = NBVExplorer(robot_radius=0.28, min_frontier_cells=2, min_info_gain_cells=4, downsample_factor=2)
    mem = ExplorationMemory(visit_radius_m=0.45, cell_size_m=0.50)

    vp, ig, plen, total_vp = nbv.select_next_best_view(msg, (-1.0, 0.0), 0.0, mem, planner)
    assert vp is not None and ig >= 4 and plen > 0.0 and total_vp >= 1
    assert planner.plan(msg, (-1.0, 0.0), vp, allow_unknown=False) is not None

    # Record visited viewpoint -> subsequent NBV must pick a different viewpoint
    mem.record_visited_viewpoint(vp[0], vp[1])
    vp2, _, _, _ = nbv.select_next_best_view(msg, (-1.0, 0.0), 0.0, mem, planner)
    assert vp2 is not None and math.hypot(vp2[0] - vp[0], vp2[1] - vp[1]) > 0.40
