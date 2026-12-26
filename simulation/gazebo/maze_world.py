"""Generate the self-contained Vayuputra Gazebo Harmonic demonstration world."""

from pathlib import Path
from argparse import ArgumentParser
import json
from secrets import randbits
import xml.etree.ElementTree as ET

import gzmaze_layout

MASS_KG = 3.2
THRUST_KGF = 16.0
GRAVITY = 9.80665
MAX_ROTOR_SPEED = 1000.0
FORCE_CONSTANT = THRUST_KGF * GRAVITY / (4 * MAX_ROTOR_SPEED ** 2)
ARM = 0.1236
GUARD_RADIUS = 0.105

# Translation from the base frame to coincident LiDAR and monocular camera origins.
SENSOR_Z = 0.13


def child(parent, tag, value=None, **attributes):
    element = ET.SubElement(parent, tag, attributes)
    if value is not None:
        element.text = str(value)
    return element


def pose(parent, x=0, y=0, z=0, roll=0, pitch=0, yaw=0):
    child(parent, 'pose', f'{x} {y} {z} {roll} {pitch} {yaw}')


def plugin(parent, library, name):
    return child(parent, 'plugin', filename=f'gz-sim-{library}-system',
                 name=f'gz::sim::systems::{name}')


def shape(link, name, kind, dimensions, xyz, color, collide=False):
    visual = child(link, 'visual', name=name)
    pose(visual, *xyz)
    geometry = child(child(visual, 'geometry'), kind)
    for key, value in dimensions.items():
        child(geometry, key, value)
    material = child(visual, 'material')
    child(material, 'ambient', color)
    child(material, 'diffuse', color)
    if collide:
        collision = child(link, 'collision', name=f'{name}_collision')
        pose(collision, *xyz)
        collision.append(ET.fromstring(ET.tostring(visual.find('geometry'))))


def box(link, name, size, xyz, color, collide=False):
    shape(link, name, 'box', {'size': ' '.join(map(str, size))}, xyz, color, collide)


def cylinder(link, name, radius, length, xyz, color):
    shape(link, name, 'cylinder', {'radius': radius, 'length': length}, xyz, color)


def static_link(world, name, xyz):
    model = child(world, 'model', name=name)
    child(model, 'static', 'true')
    pose(model, *xyz)
    return child(model, 'link', name='link')


def inertia(link, mass, moments):
    properties = child(link, 'inertial')
    child(properties, 'mass', mass)
    values = child(properties, 'inertia')
    for key, value in zip(('ixx', 'iyy', 'izz'), moments):
        child(values, key, value)


def lidar(link, name, topic, xyz_rpy, angle, samples, range_max):
    sensor = child(link, 'sensor', name=name, type='gpu_lidar')
    pose(sensor, *xyz_rpy)
    child(sensor, 'topic', topic)
    child(sensor, 'gz_frame_id', name)
    child(sensor, 'always_on', 'true')
    child(sensor, 'update_rate', 12)
    scan = child(sensor, 'lidar')
    horizontal = child(child(scan, 'scan'), 'horizontal')
    child(horizontal, 'samples', samples)
    child(horizontal, 'min_angle', -angle)
    child(horizontal, 'max_angle', angle)
    limits = child(scan, 'range')
    child(limits, 'min', 0.06)
    child(limits, 'max', range_max)
    child(limits, 'resolution', 0.01)


def add_drone(world, cpu_lidar):
    model = child(world, 'model', name='vayuputra')
    pose(model, z=0.13)
    body = child(model, 'link', name='base_link')
    inertia(body, MASS_KG - 4 * 0.025, (0.062, 0.062, 0.105))
    box(body, 'fuselage', (0.29, 0.20, 0.16), (0, 0, 0), '0.06 0.18 0.26 1', True)
    for index, yaw in enumerate((-0.785398, 0.785398)):
        box(body, f'arm_{index}', (2.83 * ARM, 0.045, 0.045), (0, 0, 0, 0, 0, yaw),
            '0.18 0.26 0.32 1', True)
    cylinder(body, 'lidar', 0.057, 0.035, (0, 0, 0.106), '0.08 0.10 0.11 1')
    box(body, 'front_camera', (0.06, 0.08, 0.06), (0.15, 0, 0.025), '0.9 0.5 0.09 1')

    if not cpu_lidar:
        lidar(body, 'laser_frame', '/scan', (0, 0, SENSOR_Z, 0, 0, 0), 3.14159, 720, 8)
        lidar(body, 'down_range', '/down_scan', (0, 0, -0.081, 0, 1.5707963, 0), 0.003, 3, 4)
    camera = child(body, 'sensor', name='rgb', type='camera')
    pose(camera, z=SENSOR_Z)
    child(camera, 'topic', '/camera/image_raw')
    child(camera, 'gz_frame_id', 'camera_optical')
    child(camera, 'always_on', 'true')
    child(camera, 'update_rate', 10)
    optics = child(camera, 'camera')
    child(optics, 'camera_info_topic', '/camera/camera_info')
    child(optics, 'horizontal_fov', 1.3962634)
    image = child(optics, 'image')
    child(image, 'width', 480)
    child(image, 'height', 320)
    child(image, 'format', 'R8G8B8')
    clip = child(optics, 'clip')
    child(clip, 'near', 0.07)
    child(clip, 'far', 14)
    imu = child(body, 'sensor', name='imu', type='imu')
    child(imu, 'topic', '/imu')
    child(imu, 'always_on', 'true')
    child(imu, 'update_rate', 60)

    control = plugin(model, 'multicopter-control', 'MulticopterVelocityControl')
    for key, value in {
        'robotNamespace': 'vayuputra', 'commandSubTopic': 'cmd_vel', 'enableSubTopic': 'enable',
        'comLinkName': 'base_link', 'velocityGain': '3.2 3.2 3.7',
        'attitudeGain': '3.9 3.9 1.25', 'angularRateGain': '0.78 0.78 0.47',
        'maximumLinearAcceleration': '2.7 2.7 1.8',
    }.items():
        child(control, key, value)
    configuration = child(control, 'rotorConfiguration')

    for i, (x, y) in enumerate(((ARM, ARM), (-ARM, ARM), (-ARM, -ARM), (ARM, -ARM))):
        rotor_name = f'rotor_{i}'
        joint_name = f'{rotor_name}_joint'
        rotor = child(model, 'link', name=rotor_name)
        pose(rotor, x, y, 0.045)
        inertia(rotor, 0.025, (0.00012, 0.00012, 0.00023))
        cylinder(rotor, 'guard', GUARD_RADIUS, 0.012, (0, 0, 0),
                 '0.12 0.65 0.80 1' if i == 0 else '0.24 0.29 0.37 1')
        # Conservative collision proxy for the full swept area of each guard.
        collision = child(rotor, 'collision', name='guard_collision')
        geometry = child(child(collision, 'geometry'), 'cylinder')
        child(geometry, 'radius', GUARD_RADIUS)
        child(geometry, 'length', 0.036)
        box(rotor, 'blade', (0.188, 0.021, 0.012), (0, 0, 0.01), '0.88 0.92 0.93 1')

        joint = child(model, 'joint', name=joint_name, type='revolute')
        child(joint, 'parent', 'base_link')
        child(joint, 'child', rotor_name)
        child(child(joint, 'axis'), 'xyz', '0 0 1')
        direction = 1 if i % 2 == 0 else -1
        motor = plugin(model, 'multicopter-motor-model', 'MulticopterMotorModel')
        for key, value in {
            'robotNamespace': 'vayuputra', 'jointName': joint_name, 'linkName': rotor_name,
            'turningDirection': 'ccw' if direction == 1 else 'cw',
            'timeConstantUp': 0.015, 'timeConstantDown': 0.025,
            'maxRotVelocity': MAX_ROTOR_SPEED, 'motorConstant': FORCE_CONSTANT,
            'momentConstant': 0.016, 'actuator_number': i, 'motorType': 'velocity',
            'commandSubTopic': 'motor_speed', 'rotorDragCoefficient': 0.00008,
            'rollingMomentCoefficient': 0.000001, 'rotorVelocitySlowdownSim': 10,
        }.items():
            child(motor, key, value)
        entry = child(configuration, 'rotor')
        for key, value in {
            'jointName': joint_name, 'forceConstant': FORCE_CONSTANT,
            'momentConstant': 0.016, 'direction': direction,
        }.items():
            child(entry, key, value)


def add_person(world, name, x, y, yaw):
    link = static_link(world, name, (x, y, 0, 0, 0, yaw))
    box(link, 'vest', (0.29, 0.48, 0.52), (0, 0, 1.19), '1 0.02 0.62 1', True)
    shape(link, 'head', 'sphere', {'radius': 0.12}, (0, 0, 1.59), '0.69 0.47 0.34 1')
    for side in (-1, 1):
        box(link, f'leg_{side}', (0.17, 0.16, 0.82), (0, side * 0.13, 0.46), '0.10 0.16 0.25 1')
        box(link, f'arm_{side}', (0.13, 0.13, 0.55), (0, side * 0.30, 1.11), '0.12 0.15 0.19 1')


def show_maze_view(world, renderer, center_x, center_y, height):
    gui = child(world, 'gui')
    scene = child(gui, 'plugin', filename='MinimalScene', name='Maze view')
    display = child(scene, 'gz-gui')
    child(display, 'property', 'false', type='bool', key='showTitleBar')
    child(display, 'property', 'docked', type='string', key='state')
    child(scene, 'engine', renderer)
    child(scene, 'scene', 'scene')
    child(scene, 'camera_pose', f'{center_x} {center_y - 0.25} {height} 0 1.56 1.5707963')
    for filename, name in (('GzSceneManager', 'Scene manager'), ('InteractiveViewControl', 'View controls')):
        system = child(gui, 'plugin', filename=filename, name=name)
        properties = child(system, 'gz-gui')
        child(properties, 'property', 'floating', type='string', key='state')
        child(properties, 'property', 'false', type='bool', key='showTitleBar')
        child(properties, 'property', '5', type='double', key='width')
        child(properties, 'property', '5', type='double', key='height')


def make_world(path, renderer, cpu_lidar, complex_maze=False, seed=None, layout=gzmaze_layout.STANDARD):
    sdf = ET.Element('sdf', version='1.9')
    world = child(sdf, 'world', name='rescue_maze')
    child(world, 'gravity', f'0 0 -{GRAVITY}')
    physics = child(world, 'physics', name='flight', type='ignored')
    child(physics, 'max_step_size', 0.004)
    child(physics, 'real_time_factor', 1.0)
    plugin(world, 'physics', 'Physics')
    plugin(world, 'scene-broadcaster', 'SceneBroadcaster')
    plugin(world, 'user-commands', 'UserCommands')
    plugin(world, 'imu', 'Imu')
    child(plugin(world, 'sensors', 'Sensors'), 'render_engine', renderer)
    scene = child(world, 'scene')
    child(scene, 'ambient', '0.62 0.65 0.72 1')
    child(scene, 'background', '0.11 0.16 0.22 1')
    child(scene, 'shadows', 'false')
    light = child(world, 'light', type='directional', name='overhead')
    pose(light, z=8)
    child(light, 'direction', '-0.3 0.25 -1')
    child(light, 'diffuse', '0.92 0.9 0.85 1')
    child(light, 'specular', '0.05 0.05 0.05 1')
    walls = [
        ('south', 6, -1.5, 15.2, 0.18),
        ('north', 6, 10.5, 15.2, 0.18),
        ('west', -1.5, 4.5, 0.18, 12),
        ('east', 13.5, 4.5, 0.18, 12),
        ('baffle_south', 4.55, 2.8, 12.1, 0.18),
        ('baffle_north', 7.55, 6.3, 11.9, 0.18),
    ]
    survivors = [(5.7, -0.78, 0.1), (7.8, 5.58, 3.14), (6.6, 9.65, 0.1)]
    center_x, center_y, floor_x, floor_y, camera_z = 6, 4.5, 17, 14, 17.4
    if complex_maze:
        seed = randbits(32) if seed is None else seed
        walls_from_mz, survivors, metrics = gzmaze_layout.build(path, seed, layout)
        walls = [(f'mz_wall_{i}', *wall) for i, wall in enumerate(walls_from_mz)]
        west, south, east, north = layout.bounds
        center_x, center_y = (west + east) / 2, (south + north) / 2
        # Keep a solid staging floor under the pad outside the arena envelope.
        floor_x, floor_y = 15.1, 19.8
        camera_z = 24.6
        metrics.update(seed=seed, bounds=layout.bounds, survivors=len(survivors))
        path.with_name('maze.json').write_text(json.dumps(metrics, indent=2) + '\n')
        print(f'gzmaze seed {seed}: {metrics["dead_ends"]} dead ends, '
              f'{metrics["roundabouts"]} roundabouts, {metrics["cycles"]} cycles, {len(survivors)} survivors')

    floor = static_link(world, 'floor', (center_x, center_y, -0.105))
    box(floor, 'slab', (floor_x, floor_y, 0.21), (0, 0, 0), '0.31 0.37 0.44 1', True)
    if complex_maze:
        pad = static_link(world, 'launch_and_landing_pad', (0, 0, 0.003))
        box(pad, 'pad', (0.6096, 0.6096, 0.006), (0, 0, 0), '0.15 0.72 0.32 1')
        roof = static_link(world, 'ceiling_limit', (center_x, center_y, 2.50))
        collision = child(roof, 'collision', name='ceiling')
        dimensions = child(child(collision, 'geometry'), 'box')
        span = layout.size * layout.pitch + gzmaze_layout.WALL_THICKNESS
        child(dimensions, 'size', f'{span} {span} 0.10')
    for name, x, y, width, depth in walls:
        wall = static_link(world, name, (x, y, 0))
        box(wall, 'wall', (width, depth, 2.5), (0, 0, 1.25), '0.70 0.76 0.81 1', True)
        box(wall, 'cap', (width, depth, 0.06), (0, 0, 2.53), '0.13 0.37 0.49 1')
    for index, (x, y, direction) in enumerate(survivors, start=1):
        add_person(world, f'survivor_{index}', x, y, direction)
    if complex_maze:
        for index, (row, col) in enumerate(layout.roundabouts, start=1):
            x, y = layout.center(row, col)
            half = layout.pitch / 2
            island = static_link(world, f'roundabout_{index}', (x + half, y - half, 0))
            for part in range(4):
                box(island, f'island_{part}', (0.82 * layout.pitch / 2.1, 0.36 * layout.pitch / 2.1, 1.24),
                    (0, 0, 0.62, 0, 0, part * 0.7853982), '0.84 0.60 0.18 1', True)
        show_maze_view(world, renderer, center_x, center_y, 31)
    add_drone(world, cpu_lidar)

    overview = static_link(world, 'overview', (center_x, center_y, camera_z, 0, 1.5707963, 1.5707963))
    sensor = child(overview, 'sensor', name='overhead', type='camera')
    child(sensor, 'topic', '/overview/image_raw')
    child(sensor, 'update_rate', 1)
    camera = child(sensor, 'camera')
    child(camera, 'horizontal_fov', 1.02)
    image = child(camera, 'image')
    child(image, 'width', 900)
    child(image, 'height', 720)
    child(image, 'format', 'R8G8B8')
    clip = child(camera, 'clip')
    child(clip, 'near', 0.1)
    child(clip, 'far', 35)

    ET.indent(sdf)
    ET.ElementTree(sdf).write(path, encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--renderer', choices=('ogre', 'ogre2'), default='ogre2')
    parser.add_argument('--cpu-lidar', action='store_true')
    parser.add_argument('--gzmaze', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--layout', choices=gzmaze_layout.LAYOUTS, default='standard')
    args = parser.parse_args()
    make_world(args.output, args.renderer, args.cpu_lidar, args.gzmaze, args.seed, gzmaze_layout.LAYOUTS[args.layout])
