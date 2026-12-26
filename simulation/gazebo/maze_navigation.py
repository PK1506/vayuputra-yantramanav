"""Planar scan odometry, occupancy mapping and exploration for the maze demo."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


class ScanOdometry:
    def __init__(self):
        self.position = np.zeros(2)
        self.reference = None
        self.delta = np.zeros(2)

    def update(self, points, recovering=False):
        """Estimate translation from scans rotated into the initial IMU frame."""
        if self.reference is None:
            self.reference = points
            return True

        reference = self.reference
        tangents = reference[2:] - reference[:-2]
        length = np.linalg.norm(tangents, axis=1)
        good = (length > 0.008) & (length < 0.42)
        if np.count_nonzero(good) < 25:
            return False
        normals = tangents[good, ::-1] * [-1, 1] / length[good, None]
        targets = reference[1:-1][good]
        tree = cKDTree(targets)
        delta = np.zeros(2) if recovering else self.delta.copy()
        for _ in range(7):
            distance, index = tree.query(points + delta)
            valid = distance < (0.50 if recovering else 0.28)
            if np.count_nonzero(valid) < 25:
                return False
            normal = normals[index[valid]]
            error = np.sum((targets[index[valid]] - points[valid] - delta) * normal, axis=1)
            weight = np.sqrt(np.minimum(1, 0.045 / np.maximum(np.abs(error), 1e-6)))
            step, _, _, singular = np.linalg.lstsq(normal * weight[:, None], error * weight, rcond=None)
            if len(singular) < 2 or singular[-1] < 0.9:
                return False
            delta += step
            if np.linalg.norm(step) < 0.001:
                break
        if np.linalg.norm(delta) > (0.72 if recovering else 0.32) or np.median(np.abs(error)) > 0.07:
            return False
        self.position += delta
        self.reference = points
        self.delta = delta
        return True


WALL_STANDOFF = 0.70
SURVIVOR_STANDOFF = 0.94
VIEW_RADIUS = 4.6
CAMERA_HALF_FOV = np.deg2rad(37)
TRANSIT_CAMERA_CONE = np.deg2rad(30)
FULL_SPEED_CAMERA_CONE = np.deg2rad(17)


def angle_difference(target, current):
    return np.arctan2(np.sin(target - current), np.cos(target - current))


class PathHeading:
    """Commit to a new camera bearing only after the lookahead has settled."""

    def __init__(self):
        self.target = None
        self.candidate = None
        self.candidate_since = None

    def update(self, bearing, now):
        if self.target is None:
            self.target = bearing
        elif abs(angle_difference(bearing, self.target)) < np.deg2rad(16):
            self.candidate = self.candidate_since = None
        elif self.candidate is None or abs(angle_difference(bearing, self.candidate)) > np.deg2rad(11):
            self.candidate = bearing
            self.candidate_since = now
        elif now - self.candidate_since >= 0.32:
            self.target = self.candidate
            self.candidate = self.candidate_since = None
        return self.target


def camera_speed_scale(bearing, yaw):
    """Reduce speed at the camera edge and wait for a turn outside it."""
    error = abs(angle_difference(bearing, yaw))
    return float(np.clip((TRANSIT_CAMERA_CONE - error) /
                         (TRANSIT_CAMERA_CONE - FULL_SPEED_CAMERA_CONE), 0., 1.))


def bounded_velocity(direction, speed, scan, people, braking, camera_heading=None):
    """Sample feasible approaches while retaining speed parallel to nearby surfaces."""
    heading = np.arctan2(direction[1], direction[0])
    offsets = np.linspace(-np.pi / 2, np.pi / 2, 49)
    headings = heading + offsets
    directions = np.column_stack((np.cos(headings), np.sin(headings)))
    limits = np.full(len(headings), speed)
    reaction_time = 0.22
    if camera_heading is not None:
        # Obstacle avoidance may choose another bearing. It must also remain
        # in the usable forward camera cone.
        camera_error = np.abs(angle_difference(headings, camera_heading))
        limits *= np.clip((TRANSIT_CAMERA_CONE - camera_error) /
                          (TRANSIT_CAMERA_CONE - FULL_SPEED_CAMERA_CONE), 0., 1.)

    for points, standoff in ((scan, WALL_STANDOFF), (np.asarray(people).reshape(-1, 2), SURVIVOR_STANDOFF)):
        if not len(points):
            continue
        distances = np.linalg.norm(points, axis=1)
        nearby = distances < 1.45 + standoff
        points, distances = points[nearby], distances[nearby]
        if not len(points):
            continue
        forward = points @ directions.T
        side_squared = np.maximum(0., distances[:, None] ** 2 - forward ** 2)
        meets_disk = (forward > 0) & (side_squared < standoff ** 2)
        travel = np.maximum(0, forward - np.sqrt(np.maximum(0., standoff ** 2 - side_squared)))
        available = np.min(np.where(meets_disk, travel, np.inf), axis=0)
        limits = np.minimum(
            limits, np.sqrt((braking * reaction_time) ** 2 + 2 * braking * available) - braking * reaction_time,
        )

        # Also cap the component towards a nearby surface. A tangent remains available
        # in a narrow passage even when opposing clearances leave no cross-track motion.
        normal_components = forward / np.maximum(distances[:, None], 1e-4)
        inward_limit = 1.5 * np.maximum(0., distances[:, None] - (standoff + 0.035))
        component_limits = np.divide(
            inward_limit, normal_components, out=np.full_like(normal_components, np.inf),
            where=normal_components > 0.025,
        )
        limits = np.minimum(limits, np.min(component_limits, axis=0))

    scores = limits * np.cos(offsets) - 0.035 * np.abs(np.sin(offsets))
    best = int(np.argmax(scores))
    return directions[best] * limits[best]


class ExplorationMap:
    def __init__(self, resolution=0.12, size=182, bounds=None):
        self.resolution = resolution
        self.origin = np.array([-4.5, -4.5])
        self.log_odds = np.zeros((size, size), dtype=np.int16)
        self.seen_camera = np.zeros_like(self.log_odds, dtype=bool)
        rows, cols = np.indices(self.log_odds.shape)
        self.centers = self.world(np.stack((cols, rows), axis=-1))
        self.arena = np.ones_like(self.seen_camera)
        self.allowed = self.arena.copy()
        if bounds is not None:
            left, bottom, right, top = bounds
            x, y = np.moveaxis(self.centers, -1, 0)
            self.arena = (x >= left) & (x < right) & (y >= bottom) & (y < top)
            vestibule = (np.abs(x) < 0.62) & (y > -0.36) & (y < bottom + 0.35)
            self.allowed = self.arena | vestibule

    def cell(self, xy):
        return np.floor((xy - self.origin) / self.resolution).astype(int)

    def world(self, cell):
        return self.origin + (np.asarray(cell) + 0.5) * self.resolution

    def observe(self, position, ray_ends, hits):
        xy = tuple(self.cell(position))
        free = np.zeros(self.log_odds.shape, dtype=np.uint8)
        occupied = np.zeros_like(free)
        limit = len(free)
        for point, hit in zip(self.cell(ray_ends), hits):
            cv2.line(free, xy, tuple(point), 1)
            x, y = point
            if hit and 0 <= x < limit and 0 <= y < limit:
                occupied[y, x] = 1
        self.log_odds += 5 * occupied.astype(np.int16) - 2 * (free & (1 - occupied))
        np.clip(self.log_odds, -18, 25, out=self.log_odds)

    def occupancy(self):
        return np.where(self.log_odds >= 5, 100, np.where(self.log_odds <= -3, 0, -1)).astype(np.int8)

    def camera_view(self, position, heading):
        occupancy = self.occupancy()
        _, visible = self.visible_cells(
            occupancy, position, heading + np.linspace(-CAMERA_HALF_FOV, CAMERA_HALF_FOV, 39),
            VIEW_RADIUS,
        )
        self.seen_camera.ravel()[visible] = True

    def visible_cells(self, occupancy, position, headings, reach):
        index, values, unobstructed = self.trace_view_rays(occupancy, position, self.view_ray_offsets(headings, reach))
        # An unknown cell ends the line of sight. The first such cell is a frontier.
        return np.unique(index[unobstructed & (values == -1)]), np.unique(index[unobstructed & (values == 0)])

    def view_ray_offsets(self, headings, reach):
        directions = np.column_stack((np.cos(headings), np.sin(headings)))
        return directions[:, None] * np.arange(
            self.resolution, reach, self.resolution
        )[None, :, None]

    def trace_view_rays(self, occupancy, position, offsets):
        cells = self.cell(position + offsets)
        height, width = occupancy.shape
        x, y = np.moveaxis(cells, -1, 0)
        in_bounds = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        index = np.clip(y, 0, height - 1) * width + np.clip(x, 0, width - 1)
        values = occupancy.ravel()[index]
        clear = (values == 0) & in_bounds
        unobstructed = np.concatenate(
            (np.ones((len(offsets), 1), dtype=bool), np.logical_and.accumulate(clear, axis=1)[:, :-1]),
            axis=1,
        ) & in_bounds
        return index, values, unobstructed

    def traversable(self, people):
        occupancy = self.occupancy()
        clearance = distance_transform_edt(occupancy != 100) * self.resolution
        free = (occupancy == 0) & self.allowed & (clearance >= WALL_STANDOFF)
        for point in people:
            free &= np.sum((self.centers - point[:2]) ** 2, axis=-1) >= SURVIVOR_STANDOFF ** 2
        return occupancy, clearance, free

    def line_clear(self, free, start, target):
        length = np.linalg.norm(target - start)
        cells = self.cell(start + np.linspace(0, 1, max(2, int(length / 0.04) + 1))[:, None] * (target - start))
        x, y = cells[1:].T
        if np.any(x < 0) or np.any(y < 0) or np.any(x >= free.shape[1]) or np.any(y >= free.shape[0]):
            return False
        same_cell = np.all(cells[1:] == cells[0], axis=1)
        return bool(np.all(free[y, x] | same_cell))

    def plan(self, position, heading, people=(), destination=None, failed=(), escape_origin=None,
             cell_history=(), surveyed_views=()):
        """Route to a return point or choose a frontier together with its viewing yaw."""
        occupancy, clearance, free = self.traversable(people)
        height, width = free.shape
        x, y = self.cell(position)
        if not (1 <= x < width - 1 and 1 <= y < height - 1):
            return [], heading
        free[y, x] = True
        nodes = np.arange(free.size).reshape(free.shape)
        src, dst, weights = [], [], []
        rows, cols = np.nonzero(free[1:-1, 1:-1])
        rows, cols = rows + 1, cols + 1
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            allowed = free[rows + dy, cols + dx].copy()
            if dx and dy:
                allowed &= free[rows, cols + dx] & free[rows + dy, cols]
            r, c = rows[allowed], cols[allowed]
            src.extend(nodes[r, c])
            dst.extend(nodes[r + dy, c + dx])
            walls = np.minimum(clearance[r, c], clearance[r + dy, c + dx])
            weights.extend(np.hypot(dx, dy) * (1.0 + 0.34 / np.maximum(walls, 0.25)))
        graph = coo_matrix((weights, (src, dst)), shape=(free.size, free.size)).tocsr()
        start = nodes[y, x]
        cost, predecessors = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
        reachable = np.isfinite(cost).reshape(free.shape)
        if destination is not None:
            dx, dy = self.cell(destination)
            if not (0 <= dx < width and 0 <= dy < height and reachable[dy, dx]):
                return [], heading
            goal = nodes[dy, dx]
            view_yaw = heading
        elif escape_origin is not None:
            current = np.floor(position - escape_origin)
            grid = self.centers - escape_origin
            cells = np.floor(grid)
            other_cell = np.any(cells != current, axis=-1)
            depth = np.linalg.norm(self.centers - position, axis=-1)
            interior = np.min(np.minimum(grid - cells, cells + 1 - grid), axis=-1)
            candidates = free & reachable & other_cell & (depth > 0.82) & (interior > 0.11)
            if not np.any(candidates):
                candidates = free & reachable & other_cell & (depth > 0.58)
            if not np.any(candidates):
                return [], heading
            score = cost.reshape(free.shape) * self.resolution - 0.8 * np.minimum(clearance, 1.15)
            for index, cell in enumerate(reversed(cell_history[-8:])):
                score += (2.5 / (index + 1)) * np.all(cells == cell, axis=-1)
            goal = int(np.argmin(np.where(candidates, score, np.inf)))
            goal_y, goal_x = divmod(goal, width)
            diff = self.centers[goal_y, goal_x] - position
            view_yaw = np.arctan2(diff[1], diff[0])
        else:
            goal, view_yaw = self.best_view(
                occupancy, clearance, free & reachable, cost, position, heading, failed, surveyed_views,
            )
            if goal is None:
                return [], heading

        route = []
        while goal != start:
            row, col = divmod(goal, width)
            route.append(self.world((col, row)))
            goal = predecessors[goal]
        route.reverse()
        if destination is not None:
            if route:
                route[-1] = destination
            elif np.linalg.norm(destination - position) > 0.025:
                route.append(destination)
        elif not route:
            route.append(position.copy())
        return route, view_yaw

    def best_view(self, occupancy, clearance, reachable, cost, position, heading, failed, surveyed_views):
        unknown_zone = (occupancy < 0) & self.arena
        unseen_zone = (occupancy == 0) & self.arena & ~self.seen_camera
        interest = maximum_filter(unknown_zone | unseen_zone, size=29)
        candidate = reachable & self.arena & interest
        for target in failed:
            candidate &= np.sum((self.centers - target) ** 2, axis=-1) > 0.55 ** 2
        rows, cols = np.nonzero(candidate)
        if not len(rows):
            return None, heading
        ids = np.ravel_multi_index((rows, cols), occupancy.shape)
        positions = self.centers[rows, cols]
        displacement = positions - position
        alignment = displacement @ [np.cos(heading), np.sin(heading)] / np.maximum(
            np.linalg.norm(displacement, axis=1), 0.15
        )
        travel = cost[ids] * self.resolution
        frontier = maximum_filter(unknown_zone, size=13)[rows, cols]
        prefilter = (
            0.85 * frontier + 0.31 * alignment + 0.20 * clearance[rows, cols]
            - 0.23 * np.abs(travel - 3.2) + 0.23 * unseen_zone[rows, cols]
        )
        selected = []
        for k in np.argsort(prefilter)[::-1]:
            if all(np.linalg.norm(positions[k] - positions[j]) >= 0.72 for j in selected):
                selected.append(k)
            if len(selected) >= 26:
                break
        angles = np.linspace(-np.pi, np.pi, 16, endpoint=False)
        camera_angles = angles[:, None] + np.linspace(-CAMERA_HALF_FOV, CAMERA_HALF_FOV, 17)
        camera_offsets = self.view_ray_offsets(camera_angles.ravel(), VIEW_RADIUS)
        unseen_flat = unseen_zone.ravel()
        best_score, goal, yaw = -np.inf, None, heading
        for k in selected:
            candidate_xy = positions[k]
            frontiers, _ = self.visible_cells(occupancy, candidate_xy, angles, 5.2)
            scan_gain = np.count_nonzero(unknown_zone.ravel()[frontiers])
            # Trace every camera heading in one batch and count each new cell once per view.
            indices, _, visible = self.trace_view_rays(occupancy, candidate_xy, camera_offsets)
            new_pixels = visible & unseen_flat[indices]
            yaw_scores = np.array([
                np.unique(index[mask]).size
                for index, mask in zip(indices.reshape(len(angles), -1), new_pixels.reshape(len(angles), -1))
            ])
            arrival = heading if np.linalg.norm(displacement[k]) < 0.3 else np.arctan2(*displacement[k][::-1])
            rotation_cost = 2.5 * (1 - np.cos(angles - arrival))
            fresh = np.ones(len(angles), dtype=bool)
            for previous_xy, previous_yaw in surveyed_views:
                if np.linalg.norm(candidate_xy - previous_xy) < 0.68:
                    fresh &= np.cos(angles - previous_yaw) < np.cos(0.52)
            if not np.any(fresh):
                continue
            best_yaw = np.argmax(np.where(fresh, yaw_scores - rotation_cost, -np.inf))
            camera_gain = yaw_scores[best_yaw]
            # Tiny map-edge slivers do not outweigh a completed search.
            if scan_gain < 3 and camera_gain < 12:
                continue
            score = (
                2.1 * np.log1p(scan_gain) + 1.65 * np.log1p(camera_gain / 8)
                - 0.24 * travel[k] + 0.42 * min(clearance[rows[k], cols[k]], 1.1)
                + 0.18 * alignment[k]
            )
            if score > best_score:
                best_score, goal, yaw = score, ids[k], angles[best_yaw]
        return goal, yaw
