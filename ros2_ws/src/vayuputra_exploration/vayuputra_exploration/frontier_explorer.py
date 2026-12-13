import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


class FrontierExplorer:
    """Detects, filters, and ranks reachable exploration frontiers on an OccupancyGrid."""

    def __init__(
        self,
        occupied_threshold: int = 50,
        robot_radius: float = 0.28,
        min_frontier_cells: int = 2,
        blacklist_radius_m: float = 0.85,
        downsample_factor: int = 2,
    ):
        self.occupied_threshold = int(occupied_threshold)
        self.robot_radius = float(robot_radius)
        self.min_frontier_cells = int(min_frontier_cells)
        self.blacklist_radius_m = float(blacklist_radius_m)
        self.downsample_factor = max(1, int(downsample_factor))

    def _to_grid(self, occupancy_msg) -> Tuple[np.ndarray, float, float, float]:
        res = float(occupancy_msg.info.resolution)
        w = int(occupancy_msg.info.width)
        h = int(occupancy_msg.info.height)
        ox = float(occupancy_msg.info.origin.position.x)
        oy = float(occupancy_msg.info.origin.position.y)
        grid = np.asarray(occupancy_msg.data, dtype=np.int16).reshape((h, w))

        f = self.downsample_factor
        if f > 1:
            pad_h = (-h) % f
            pad_w = (-w) % f
            if pad_h or pad_w:
                grid = np.pad(grid, ((0, pad_h), (0, pad_w)), mode='constant', constant_values=-1)
            nh = grid.shape[0] // f
            nw = grid.shape[1] // f
            blocks = grid.reshape(nh, f, nw, f)
            has_occ = np.any(blocks >= self.occupied_threshold, axis=(1, 3))
            has_free = np.any((blocks >= 0) & (blocks < self.occupied_threshold), axis=(1, 3))
            ds = np.full((nh, nw), -1, dtype=np.int16)
            ds[has_free] = 0
            ds[has_occ] = 100
            grid = ds
            res = res * f

        return grid, ox, oy, res

    def map_coverage_stats(self, occupancy_msg) -> Tuple[int, int, int]:
        """Return (free_cells, occupied_cells, unknown_cells) at native resolution."""
        if occupancy_msg is None or not occupancy_msg.data:
            return 0, 0, 0
        arr = np.asarray(occupancy_msg.data, dtype=np.int16)
        occ = int(np.sum(arr >= self.occupied_threshold))
        free = int(np.sum((arr >= 0) & (arr < self.occupied_threshold)))
        unk = int(np.sum(arr < 0))
        return free, occ, unk

    def detect_frontiers(
        self,
        occupancy_msg,
        blacklist: Optional[List[Tuple[float, float]]] = None,
    ) -> List[Tuple[Tuple[float, float], int]]:
        """Return list of ((x_m, y_m), cluster_size) safe frontier targets."""
        if occupancy_msg is None or not occupancy_msg.data:
            return []

        grid, ox, oy, res = self._to_grid(occupancy_msg)
        occupied = grid >= self.occupied_threshold
        free = (grid >= 0) & (~occupied)
        unknown = grid < 0

        if not np.any(free) or not np.any(unknown):
            return []

        if np.any(occupied):
            dist_m = distance_transform_edt(~occupied) * res
        else:
            dist_m = np.full(grid.shape, 1e6, dtype=np.float64)

        safe_free = free & (dist_m > self.robot_radius)
        # 4-connected adjacency between safe free space and unknown space
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        unknown_adj = binary_dilation(unknown, structure=struct4)
        frontier_mask = safe_free & unknown_adj

        if not np.any(frontier_mask):
            return []

        struct8 = np.ones((3, 3), dtype=bool)
        labeled, num_features = label(frontier_mask, structure=struct8)
        bl = blacklist or []
        results: List[Tuple[Tuple[float, float], int]] = []

        for cid in range(1, num_features + 1):
            pts = np.argwhere(labeled == cid)
            size = int(len(pts))
            if size < self.min_frontier_cells:
                continue

            # Representative point closest to cluster centroid with good obstacle clearance
            centroid_r = float(np.mean(pts[:, 0]))
            centroid_c = float(np.mean(pts[:, 1]))
            d2 = (pts[:, 0] - centroid_r) ** 2 + (pts[:, 1] - centroid_c) ** 2
            clearances = dist_m[pts[:, 0], pts[:, 1]]
            scores = d2 - 2.0 * clearances
            best_pt = pts[int(np.argmin(scores))]
            wx = ox + (float(best_pt[1]) + 0.5) * res
            wy = oy + (float(best_pt[0]) + 0.5) * res

            if any(math.hypot(wx - bx, wy - by) <= self.blacklist_radius_m for bx, by in bl):
                continue

            results.append(((wx, wy), size))

        return results

    def select_best_frontier(
        self,
        occupancy_msg,
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        blacklist: List[Tuple[float, float]],
        planner,
    ) -> Tuple[Optional[Tuple[float, float]], int, float, int]:
        """Select highest-utility reachable frontier via A* on confirmed free space."""
        candidates = self.detect_frontiers(occupancy_msg, blacklist=blacklist)
        if not candidates:
            return None, 0, 0.0, 0

        # Pre-sort by Euclidean heuristic + size so we run A* on closest promising candidates first
        candidates.sort(
            key=lambda item: math.hypot(item[0][0] - robot_xy[0], item[0][1] - robot_xy[1])
            - 0.10 * min(item[1], 30)
        )

        best_xy = None
        best_size = 0
        best_len = 0.0
        best_cost = float('inf')

        reachable_evaluated = 0
        for (fx, fy), size in candidates[:16]:
            if math.hypot(fx - robot_xy[0], fy - robot_xy[1]) < 0.45:
                continue
            path = planner.plan(occupancy_msg, robot_xy, (fx, fy), allow_unknown=False)
            if not path or len(path) < 2:
                continue
            reachable_evaluated += 1
            plen = sum(
                math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                for i in range(len(path) - 1)
            )
            ang = math.atan2(path[1][1] - robot_xy[1], path[1][0] - robot_xy[0])
            ang_diff = abs(math.atan2(math.sin(ang - robot_yaw), math.cos(ang - robot_yaw)))
            branch_bonus = -0.80 if ang_diff <= math.radians(45.0) else 0.0
            backtrack_pen = 2.50 if ang_diff >= math.radians(120.0) else 0.0
            cost = plen + 0.6 * ang_diff + branch_bonus + backtrack_pen - 0.10 * min(size, 30)
            if cost < best_cost:
                best_cost = cost
                best_xy = (fx, fy)
                best_size = size
                best_len = plen
            if reachable_evaluated >= 6:
                break

        return best_xy, best_size, best_len, len(candidates)

    def has_unknown_nearby(self, occupancy_msg, xy: Tuple[float, float], radius_m: float = 0.65) -> bool:
        """Return True if unknown cells still exist within radius_m of xy."""
        if occupancy_msg is None or not occupancy_msg.data:
            return False
        res = float(occupancy_msg.info.resolution)
        w = int(occupancy_msg.info.width)
        h = int(occupancy_msg.info.height)
        ox = float(occupancy_msg.info.origin.position.x)
        oy = float(occupancy_msg.info.origin.position.y)
        c = int(math.floor((xy[0] - ox) / res))
        r = int(math.floor((xy[1] - oy) / res))
        rad = max(1, int(math.ceil(radius_m / res)))
        r0, r1 = max(0, r - rad), min(h, r + rad + 1)
        c0, c1 = max(0, c - rad), min(w, c + rad + 1)
        if r0 >= r1 or c0 >= c1:
            return True
        grid = np.asarray(occupancy_msg.data, dtype=np.int16).reshape((h, w))
        patch = grid[r0:r1, c0:c1]
        return bool(np.any(patch < 0))
