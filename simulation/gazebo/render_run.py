"""Render a Gazebo mission snapshot and its sensor-built occupancy map."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np


def render(run, output):
    data = np.load(run / 'map.npz', allow_pickle=False)
    origin, resolution = data['origin'], float(data['resolution'])
    occupancy, trace, tags = data['occupancy'], data['trace'], data['tags']
    height, width = occupancy.shape
    extent = [origin[0], origin[0] + width * resolution, origin[1], origin[1] + height * resolution]
    distance = np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()
    pink, teal, gray = '#e23574', '#117d98', '#566a7b'

    fig = plt.figure(figsize=(15.8, 8.4), facecolor='#f4f7fa')
    fig.text(0.06, .933, 'Vayuputra  /  GPS-denied rescue maze', fontsize=25, weight='bold', color='#142c40')
    fig.text(0.061, .885, f'Gazebo Harmonic   ·   {float(data["time"]):.0f} s simulation time'
                         f'   ·   {distance:.1f} m estimated flight path   ·   {len(tags)} survivors tagged',
             fontsize=12, color=gray)
    panels = fig.add_gridspec(1, 2, left=.062, right=.96, top=.81, bottom=.17, wspace=.23)

    world = fig.add_subplot(panels[0])
    world.set_title('Gazebo overhead camera', loc='left', pad=14, fontsize=16, weight='bold', color='#142c40')
    if (run / 'gazebo.png').exists():
        world.imshow(plt.imread(run / 'gazebo.png'))
    else:
        world.text(.5, .5, 'Overhead camera frame unavailable', ha='center', va='center', transform=world.transAxes)
    world.axis('off')

    ax = fig.add_subplot(panels[1])
    ax.set_title('LiDAR occupancy map', loc='left', pad=14, fontsize=16, weight='bold', color='#142c40')
    colors = ListedColormap(['#c9d2dc', '#f8fcff', '#243949'])
    ax.imshow(occupancy, origin='lower', extent=extent, cmap=colors,
              norm=BoundaryNorm([-1.5, -.5, 10., 101.], colors.N), interpolation='nearest')
    y, x = np.nonzero(occupancy != -1)
    if len(x):
        lower = origin + (np.array([x.min(), y.min()]) - 4) * resolution
        upper = origin + (np.array([x.max(), y.max()]) + 5) * resolution
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
    ax.plot(trace[:, 0], trace[:, 1], color=teal, lw=2.5, zorder=3)
    ax.scatter(*trace[0], s=62, c=teal, edgecolors='white', linewidths=1.3, zorder=4)
    ax.annotate('Start', trace[0], xytext=(-8, -17), textcoords='offset points', color=teal, fontsize=9)
    heading = float(data['heading'])
    ax.scatter(*trace[-1], marker=(3, 0, np.degrees(heading) - 90), s=185,
               c=teal, edgecolors='white', linewidths=1.2, zorder=5)
    for identity, x, y, _ in tags:
        ax.scatter(x, y, marker='D', s=72, c=pink, edgecolors='white', linewidths=1.25, zorder=6)
        ax.annotate(f'S{int(identity)}', (x, y), xytext=(9, 6), textcoords='offset points',
                    weight='bold', fontsize=10, color='#a42052', zorder=7)
    ax.set_xlabel('Local x (m)', color=gray)
    ax.set_ylabel('Local y (m)', color=gray)
    ax.tick_params(colors=gray)
    for spine in ax.spines.values():
        spine.set_color('#a8b8c7')
    ax.legend(handles=[
        Line2D([], [], color=teal, lw=2.5, label='Flight path'),
        Line2D([], [], color=pink, marker='D', ls='', label='Survivor tag'),
    ], loc='upper center', bbox_to_anchor=(.5, -.16), ncol=2, frameon=False, labelcolor=gray)
    fig.text(0.062, .06, '3.2 kg quadcopter   ·   16 kgf total modeled static thrust   ·   5:1 thrust-to-weight',
             fontsize=11, color=gray)
    fig.savefig(output, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    render(args.run, args.output)
