"""Compare Gazebo maze snapshots at the same simulation-time checkpoint."""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def grid_tags(run, detections, bounds):
    world = ET.parse(run / 'rescue_maze.sdf')
    truth = np.array([
        np.fromstring(model.findtext('pose'), sep=' ')[:2]
        for model in world.findall('./world/model')
        if model.get('name', '').startswith('survivor_')
    ])
    if not len(truth) or not len(detections):
        return 0, 0
    points = detections[:, 1:3]
    errors = np.linalg.norm(points[:, None] - truth[None, :], axis=2)
    closest = errors.argmin(axis=1)
    plausible = errors.min(axis=1) <= 1.0
    matches = np.all(np.floor(points - bounds[:2]) == np.floor(truth[closest] - bounds[:2]), axis=1)
    return len(set(closest[plausible])), len(set(closest[plausible & matches]))


def measure(run, snapshot):
    maze = json.loads((run / 'maze.json').read_text())
    with np.load(run / snapshot, allow_pickle=False) as data:
        seconds = float(data['time'])
        path = data['trace']
        tags = data['tags']
        matched, exact = grid_tags(run, tags, np.asarray(maze['bounds']))
        results = {
            'simulation_s': round(seconds, 3),
            'observed_area_pct': round(float(data['coverage']) * 100, 2),
            'estimated_path_m': round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 2),
            'reported_tags': len(tags),
            'unique_survivors_within_1m': matched,
            'exact_grid_tags': exact,
            'phase': str(data['mode']),
        }

    telemetry = run / 'flight-view.csv'
    if telemetry.is_file():
        previous_t = None
        alignment_s = range_hold_s = 0.
        max_command_error = max_motion_error = 0.
        command_samples = motion_samples = 0
        with telemetry.open() as stream:
            for sample in csv.DictReader(stream):
                stamp = float(sample['sim_time_s'])
                if stamp > seconds:
                    break
                dt = min(0.5, stamp - previous_t) if previous_t is not None else 0.
                if sample['phase'] == 'Aligning FPV with path':
                    alignment_s += dt
                if sample['phase'] == 'Holding for downward range':
                    range_hold_s += dt
                if sample['command_travel_bearing_rad'] and float(sample['command_speed_mps']) >= 0.12:
                    error = float(sample['command_travel_bearing_rad']) - float(sample['camera_yaw_rad'])
                    max_command_error = max(max_command_error, abs(np.degrees(np.arctan2(np.sin(error), np.cos(error)))))
                    command_samples += 1
                if sample['measured_travel_bearing_rad'] and float(sample['measured_speed_mps']) >= 0.12:
                    error = float(sample['measured_travel_bearing_rad']) - float(sample['camera_yaw_rad'])
                    max_motion_error = max(max_motion_error, abs(np.degrees(np.arctan2(np.sin(error), np.cos(error)))))
                    motion_samples += 1
                previous_t = stamp
        results['camera_alignment_s'] = round(alignment_s, 1)
        results['downward_range_hold_s'] = round(range_hold_s, 1)
        results['peak_commanded_camera_offset_deg'] = round(float(max_command_error), 1) if command_samples else None
        results['peak_measured_camera_offset_deg'] = round(float(max_motion_error), 1) if motion_samples else None
    return maze, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('revised', type=Path)
    parser.add_argument('--snapshot', default='map.npz')
    args = parser.parse_args()

    maze_a, baseline = measure(args.baseline, args.snapshot)
    maze_b, revised = measure(args.revised, args.snapshot)
    if (maze_a != maze_b or
            (args.baseline / 'rescue_maze.sdf').read_bytes() != (args.revised / 'rescue_maze.sdf').read_bytes()):
        parser.error('the trial worlds differ')
    if abs(baseline['simulation_s'] - revised['simulation_s']) > 2.5:
        parser.error('use snapshots captured within 2.5 seconds of each other')
    print(json.dumps({'maze': maze_a, 'baseline': baseline, 'revised': revised}, indent=2))


if __name__ == '__main__':
    main()
