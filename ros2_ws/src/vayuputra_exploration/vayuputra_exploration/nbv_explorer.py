import heapq
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label


class ExplorationMemory:
    """Tracks visited viewpoints, traversed cells, and bounded deferred targets."""

    def __init__(self, visit_radius_m: float = 0.70, cell_size_m: float = 0.50):
        self.visit_radius_m = float(visit_radius_m)
        self.cell_size_m = float(cell_size_m)
        self.visited_viewpoints: List[Tuple[float, float]] = []
        self.traversed_cells: Dict[Tuple[int, int], int] = {}
        # key -> (x, y, free_cells_at_fail, fail_count)
        self.failed_viewpoints: Dict[Tuple[int, int], Tuple[float, float, int, int]] = {}
        self.unreachable_viewpoints: List[Tuple[float, float]] = []
        self.successful_viewpoints: int = 0
        self.failed_viewpoint_count: int = 0
        self.repeated_travel_dist_m: float = 0.0
        self._last_pose_xy: Optional[Tuple[float, float]] = None

    def clear(self):
        self.visited_viewpoints.clear()
        self.traversed_cells.clear()
        self.failed_viewpoints.clear()
        self.unreachable_viewpoints.clear()
        self.successful_viewpoints = 0
        self.failed_viewpoint_count = 0
        self.repeated_travel_dist_m = 0.0
        self._last_pose_xy = None

    def _cell_key(self, x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor(x / self.cell_size_m)), int(math.floor(y / self.cell_size_m)))

    def record_pose(self, x: float, y: float):
        key = self._cell_key(x, y)
        prev_visits = self.traversed_cells.get(key, 0)
        if self._last_pose_xy is not None:
            step = math.hypot(x - self._last_pose_xy[0], y - self._last_pose_xy[1])
            if step < 1.0 and prev_visits > 3:
                self.repeated_travel_dist_m += step
        self._last_pose_xy = (float(x), float(y))
        self.traversed_cells[key] = prev_visits + 1

    def record_visited_viewpoint(self, x: float, y: float):
        self.visited_viewpoints.append((float(x), float(y)))
        self.successful_viewpoints += 1

    def record_failure(self, x: float, y: float, current_free_cells: int, max_retries: int = 2):
        self.failed_viewpoint_count += 1
        key = self._cell_key(x, y)
        prev = self.failed_viewpoints.get(key)
        count = (prev[3] + 1) if prev is not None else 1
        if count >= max_retries:
            self.unreachable_viewpoints.append((float(x), float(y)))
            self.failed_viewpoints.pop(key, None)
        else:
            self.failed_viewpoints[key] = (float(x), float(y), int(current_free_cells), count)

    def reconsider_on_map_growth(self, current_free_cells: int, min_growth: int = 150) -> int:
        reconsidered = 0
        to_remove = []
        for key, (_, _, free_at_fail, _) in self.failed_viewpoints.items():
            if (current_free_cells - free_at_fail) >= min_growth:
                to_remove.append(key)
        for key in to_remove:
            self.failed_viewpoints.pop(key, None)
            reconsidered += 1
        return reconsidered

    def retry_all_deferred(self) -> int:
        n = len(self.failed_viewpoints)
        self.failed_viewpoints.clear()
        return n

    def is_blocked_by_memory(self, x: float, y: float) -> bool:
        for vx, vy in self.visited_viewpoints:
            if math.hypot(x - vx, y - vy) <= self.visit_radius_m:
                return True
        for ux, uy in self.unreachable_viewpoints:
            if math.hypot(x - ux, y - uy) <= self.visit_radius_m:
                return True
        for fx, fy, _, _ in self.failed_viewpoints.values():
            if math.hypot(x - fx, y - fy) <= self.visit_radius_m:
                return True
        return False

    def revisit_penalty(self, x: float, y: float) -> float:
        visits = self.traversed_cells.get(self._cell_key(x, y), 0)
        return 1.0 + 0.15 * min(visits, 10)

    def path_revisit_penalty(self, path: List[Tuple[float, float]]) -> float:
        """Penalize routes that traverse already-explored corridors."""
        if not path:
            return 1.0
        samples = 0
        revisited = 0
        visit_sum = 0
        for i in range(len(path) - 1):
            ax, ay = path[i]
            bx, by = path[i + 1]
            seg = math.hypot(bx - ax, by - ay)
            n = max(1, int(math.ceil(seg / 0.40)))
            for k in range(n + 1):
                t = k / n
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                v = self.traversed_cells.get(self._cell_key(px, py), 0)
                samples += 1
                if v > 0:
                    revisited += 1
                    visit_sum += min(v, 8)
        if samples == 0:
            return 1.0
        frac = revisited / samples
        mean_v = visit_sum / samples
        return 1.0 + 0.30 * frac + 0.04 * mean_v

    def unique_corridor_cells(self) -> int:
        return len(self.traversed_cells)


class NBVExplorer:
    """Next-Best-View (NBV) explorer using wavefront path distance and 2D LiDAR info gain."""

    def __init__(
        self,
        occupied_threshold: int = 50,
        robot_radius: float = 0.28,
        lidar_range_m: float = 7.5,
        min_frontier_cells: int = 2,
        min_info_gain_cells: int = 6,
        downsample_factor: int = 2,
        num_ray_angles: int = 36,
    ):
        self.occupied_threshold = int(occupied_threshold)
        self.robot_radius = float(robot_radius)
        self.lidar_range_m = float(lidar_range_m)
        self.min_frontier_cells = int(min_frontier_cells)
        self.min_info_gain_cells = int(min_info_gain_cells)
        self.downsample_factor = max(1, int(downsample_factor))
        self.ray_angles = np.linspace(-math.pi, math.pi, int(num_ray_angles), endpoint=False)
        self.ray_cos = np.cos(self.ray_angles)
        self.ray_sin = np.sin(self.ray_angles)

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

    @staticmethod
    def map_coverage_stats(occupancy_msg) -> Tuple[int, int, int]:
        if occupancy_msg is None or not occupancy_msg.data:
            return 0, 0, 0
        arr = np.asarray(occupancy_msg.data, dtype=np.int16)
        occ = int(np.sum(arr >= 50))
        free = int(np.sum((arr >= 0) & (arr < 50)))
        unk = int(np.sum(arr < 0))
        return free, occ, unk

    def _wavefront_distances(
        self,
        safe_nav: np.ndarray,
        sr: int,
        sc: int,
        res: float,
    ) -> np.ndarray:
        """Single-source Dijkstra distance over all confirmed-safe free cells."""
        h, w = safe_nav.shape
        dist = np.full((h, w), np.inf, dtype=np.float64)
        sr = max(0, min(h - 1, sr))
        sc = max(0, min(w - 1, sc))
        if not safe_nav[sr, sc]:
            # Snap to nearest safe cell within 0.8 m
            rad = max(2, int(math.ceil(0.8 / res)))
            best = None
            best_d2 = float('inf')
            for nr in range(max(0, sr - rad), min(h, sr + rad + 1)):
                for nc in range(max(0, sc - rad), min(w, sc + rad + 1)):
                    if safe_nav[nr, nc]:
                        d2 = (nr - sr) ** 2 + (nc - sc) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nr, nc)
            if best is None:
                return dist
            sr, sc = best

        dist[sr, sc] = 0.0
        heap: List[Tuple[float, int, int]] = [(0.0, sr, sc)]
        diag = res * math.sqrt(2.0)
        neighbors = (
            (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
            (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
        )
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > dist[r, c]:
                continue
            for dr, dc, step in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and safe_nav[nr, nc]:
                    if dr != 0 and dc != 0 and (not safe_nav[r + dr, c] or not safe_nav[r, c + dc]):
                        continue
                    nd = d + step
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        heapq.heappush(heap, (nd, nr, nc))
        return dist

    def _estimate_info_gain(
        self,
        vr: int,
        vc: int,
        grid: np.ndarray,
        occupied: np.ndarray,
        res: float,
    ) -> int:
        """Raycast 360-deg LiDAR beams from viewpoint (vr, vc) to count visible unknown cells."""
        h, w = grid.shape
        max_steps = int(math.floor(self.lidar_range_m / res))
        seen_unknown: Set[Tuple[int, int]] = set()
        for ca, sa in zip(self.ray_cos, self.ray_sin):
            for step in range(1, max_steps + 1):
                nr = int(round(vr + step * sa))
                nc = int(round(vc + step * ca))
                if not (0 <= nr < h and 0 <= nc < w):
                    break
                if occupied[nr, nc]:
                    break
                if grid[nr, nc] < 0:
                    seen_unknown.add((nr, nc))
        return len(seen_unknown)

    def _generate_viewpoints(
        self,
        occupancy_msg,
        robot_xy: Tuple[float, float],
        memory: ExplorationMemory,
    ) -> Tuple[List[Tuple[float, float, int, float, int]], int, np.ndarray, np.ndarray, float, float, float]:
        """Generate all reachable, safe-free NBV viewpoints with path distance and info gain."""
        grid, ox, oy, res = self._to_grid(occupancy_msg)
        h, w = grid.shape
        occupied = grid >= self.occupied_threshold
        free = (grid >= 0) & (~occupied)
        unknown = grid < 0

        if not np.any(free) or not np.any(unknown):
            return [], 0, grid, occupied, ox, oy, res

        if np.any(occupied):
            dist_occ = distance_transform_edt(~occupied) * res
        else:
            dist_occ = np.full(grid.shape, 1e6, dtype=np.float64)

        # Safe navigable free space (robot footprint clear of walls AND strictly in confirmed free cells)
        safe_nav = free & (dist_occ > self.robot_radius)
        # Unknown adjacency for frontier detection (use free cells, then step back into safe_nav)
        struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        unknown_adj = binary_dilation(unknown, structure=struct4)
        frontier_mask = free & (dist_occ > self.robot_radius * 0.7) & unknown_adj

        if not np.any(frontier_mask):
            return [], 0, grid, occupied, ox, oy, res

        sr = int(math.floor((robot_xy[1] - oy) / res))
        sc = int(math.floor((robot_xy[0] - ox) / res))
        path_dist = self._wavefront_distances(safe_nav, sr, sc, res)

        labeled, num_clusters = label(frontier_mask, structure=np.ones((3, 3), dtype=bool))
        viewpoints: List[Tuple[float, float, int, float, int]] = []
        seen_vp_cells: Set[Tuple[int, int]] = set()
        valid_clusters = 0

        # Search radius around each frontier to place safe observation viewpoints inside confirmed free space
        vp_search_cells = max(3, int(math.ceil(1.8 / res)))

        for cid in range(1, num_clusters + 1):
            pts = np.argwhere(labeled == cid)
            csize = int(len(pts))
            if csize < self.min_frontier_cells:
                continue
            valid_clusters += 1

            fr = int(round(float(np.mean(pts[:, 0]))))
            fc = int(round(float(np.mean(pts[:, 1]))))
            # Prefer a reachable safe_nav cell near the cluster centroid with maximum wall clearance
            r0, r1 = max(0, fr - vp_search_cells), min(h, fr + vp_search_cells + 1)
            c0, c1 = max(0, fc - vp_search_cells), min(w, fc + vp_search_cells + 1)

            patch_nav = safe_nav[r0:r1, c0:c1]
            patch_dist = path_dist[r0:r1, c0:c1]
            reachable = patch_nav & np.isfinite(patch_dist)
            if not np.any(reachable):
                continue

            rr, cc = np.where(reachable)
            # Pick 1 viewpoint for normal clusters, up to 2 for large/elongated clusters
            d_front = ((rr + r0 - fr) ** 2 + (cc + c0 - fc) ** 2) * (res * res)
            occ_clear = dist_occ[rr + r0, cc + c0]
            score_close = d_front - 0.15 * occ_clear
            order = np.argsort(score_close)
            cand_indices = [int(order[0])]
            if csize * res >= 1.2 and len(order) > 1:
                r_first = int(rr[order[0]] + r0)
                c_first = int(cc[order[0]] + c0)
                for idx in order[1:]:
                    ri = int(rr[idx] + r0)
                    ci = int(cc[idx] + c0)
                    if math.hypot(ri - r_first, ci - c_first) * res >= 0.9:
                        cand_indices.append(int(idx))
                        break

            min_ig = max(self.min_info_gain_cells, int(math.ceil(0.06 / (res * res))))
            for best_i in cand_indices:
                vr = int(rr[best_i] + r0)
                vc = int(cc[best_i] + c0)

                vx = ox + (vc + 0.5) * res
                vy = oy + (vr + 0.5) * res
                # Deduplicate viewpoints on a resolution-independent 0.40 m physical grid
                vp_bucket = (int(math.floor(vx / 0.40)), int(math.floor(vy / 0.40)))
                if vp_bucket in seen_vp_cells:
                    continue
                seen_vp_cells.add(vp_bucket)

                if math.hypot(vx - robot_xy[0], vy - robot_xy[1]) < 0.45:
                    continue
                if memory.is_blocked_by_memory(vx, vy):
                    continue

                p_cost = float(path_dist[vr, vc])
                ig = self._estimate_info_gain(vr, vc, grid, occupied, res)
                if ig >= min_ig:
                    viewpoints.append((vx, vy, ig, p_cost, csize))

        return viewpoints, valid_clusters, grid, occupied, ox, oy, res

    def select_next_best_view(
        self,
        occupancy_msg,
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        memory: ExplorationMemory,
        planner,
    ) -> Tuple[Optional[Tuple[float, float]], int, float, int]:
        """Select highest-utility reachable NBV viewpoint verified by A*."""
        if occupancy_msg is None or not occupancy_msg.data:
            return None, 0, 0.0, 0

        viewpoints, valid_clusters, _, _, _, _, _ = self._generate_viewpoints(
            occupancy_msg, robot_xy, memory
        )
        if not viewpoints:
            return None, 0, 0.0, valid_clusters

        res = float(occupancy_msg.info.resolution) * self.downsample_factor
        cell_area = res * res
        scored = []
        for vx, vy, ig, p_cost, csize in viewpoints:
            ang = math.atan2(vy - robot_xy[1], vx - robot_xy[0])
            ang_diff = abs(math.atan2(math.sin(ang - robot_yaw), math.cos(ang - robot_yaw)))
            continuity = 1.35 if ang_diff <= math.radians(55.0) else (0.60 if ang_diff >= math.radians(120.0) else 1.0)
            rev_pen = memory.revisit_penalty(vx, vy)
            ig_m2 = max(1e-4, ig * cell_area)
            utility = ((ig_m2 ** 0.75) / (p_cost + 1.5)) * continuity / rev_pen
            scored.append((utility, vx, vy, ig, p_cost, csize))

        scored.sort(key=lambda item: item[0], reverse=True)

        # Verify top candidates with exact A* planner and pick highest A*-verified utility
        best_choice = None
        best_astar_util = -1.0
        verified = 0
        for _, vx, vy, ig, _, _ in scored[:12]:
            path = planner.plan(occupancy_msg, robot_xy, (vx, vy), allow_unknown=False)
            if not path or len(path) < 2:
                continue
            verified += 1
            plen = sum(
                math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                for i in range(len(path) - 1)
            )
            ang = math.atan2(path[1][1] - robot_xy[1], path[1][0] - robot_xy[0])
            ang_diff = abs(math.atan2(math.sin(ang - robot_yaw), math.cos(ang - robot_yaw)))
            continuity = 1.35 if ang_diff <= math.radians(55.0) else (0.60 if ang_diff >= math.radians(120.0) else 1.0)
            rev_pen = memory.path_revisit_penalty(path)
            ig_m2 = max(1e-4, ig * cell_area)
            astar_util = ((ig_m2 ** 0.75) / (plen + 1.5)) * continuity / rev_pen
            if astar_util > best_astar_util:
                best_astar_util = astar_util
                best_choice = ((vx, vy), ig, plen, len(viewpoints))
            if verified >= 6:
                break

        if best_choice is not None:
            return best_choice
        return None, 0, 0.0, valid_clusters

    @staticmethod
    def has_unknown_nearby(occupancy_msg, xy: Tuple[float, float], radius_m: float = 0.75) -> bool:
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
        return bool(np.any(grid[r0:r1, c0:c1] < 0))
