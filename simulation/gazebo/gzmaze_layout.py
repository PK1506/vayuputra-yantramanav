"""Generate a branching maze in Peter Mitrano's gzmaze .mz wall format."""

from dataclasses import dataclass
from pathlib import Path
from random import Random

DOOR_Y = 0.95
WALL_THICKNESS = 0.20


@dataclass(frozen=True)
class Layout:
    size: int
    pitch: float
    roundabouts: tuple
    min_dead_ends: int
    extra_passages: int = 0

    @property
    def entry(self):
        return self.size - 1, 1

    @property
    def bounds(self):
        return (-1.5 * self.pitch, DOOR_Y, (self.size - 1.5) * self.pitch, DOOR_Y + self.size * self.pitch)

    def center(self, row, col):
        return (col - self.entry[1]) * self.pitch, DOOR_Y + (self.entry[0] - row + 0.5) * self.pitch


STANDARD = Layout(7, 2.1, ((1, 1), (3, 4)), 6)
CHALLENGE = Layout(8, 1.85, ((1, 1), (1, 5), (4, 1), (4, 5)), 8, 3)
LAYOUTS = {'standard': STANDARD, 'challenge': CHALLENGE}


def neighbors(cell, size):
    row, col = cell
    return [(r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
            if 0 <= r < size and 0 <= c < size]


def generate(random, layout):
    """Carve a connected depth-first maze, then join its roundabout rings."""
    cells = {(row, col): set() for row in range(layout.size) for col in range(layout.size)}

    def connect(a, b):
        cells[a].add(b)
        cells[b].add(a)

    visited = {layout.entry}
    stack = [layout.entry]
    while stack:
        cell = stack[-1]
        choices = [other for other in neighbors(cell, layout.size) if other not in visited]
        if not choices:
            stack.pop()
            continue
        other = random.choice(choices)
        visited.add(other)
        connect(cell, other)
        stack.append(other)

    for row, col in layout.roundabouts:
        ring = ((row, col), (row, col + 1), (row + 1, col + 1), (row + 1, col))
        for first, second in zip(ring, ring[1:] + ring[:1]):
            connect(first, second)
    if layout.extra_passages:
        closed = [
            (cell, other) for cell, passages in cells.items() if len(passages) >= 2
            for other in neighbors(cell, layout.size)
            if cell < other and len(cells[other]) >= 2 and other not in passages
        ]
        for first, second in random.sample(closed, k=min(layout.extra_passages, len(closed))):
            connect(first, second)
    return cells


def write_mz(path, cells, layout):
    """Pairs encode a cell's west wall ('|') and south wall ('_')."""
    with path.open('w', encoding='ascii') as stream:
        for row in range(layout.size):
            for col in range(layout.size):
                cell = (row, col)
                west = (row, col - 1) not in cells[cell]
                south = (row + 1, col) not in cells[cell] and cell != layout.entry
                stream.write(('|' if west else ' ') + ('_' if south else ' '))
            stream.write('|\n')


def read_walls(path, layout):
    """Translate .mz walls to scaled SDF boxes, including north/east boundaries."""
    rows = path.read_text(encoding='ascii').splitlines()
    thickness = WALL_THICKNESS
    length = layout.pitch + thickness
    half = layout.pitch / 2
    for row, line in enumerate(rows):
        for col in range(layout.size):
            x, y = layout.center(row, col)
            if line[2 * col] == '|':
                yield x - half, y, thickness, length
            if line[2 * col + 1] == '_':
                yield x, y - half, length, thickness
            if row == 0:
                yield x, y + half, length, thickness
            if col == layout.size - 1:
                yield x + half, y, thickness, length


def build(output: Path, seed: int, layout=STANDARD):
    random = Random(seed)
    for _ in range(500):
        cells = generate(random, layout)
        dead_ends = [cell for cell, passages in cells.items() if len(passages) == 1 and cell != layout.entry]
        if len(dead_ends) >= layout.min_dead_ends:
            break
    else:
        raise RuntimeError('Could not generate a maze with the requested dead ends')
    maze_file = output.with_name('rescue_maze.mz')
    write_mz(maze_file, cells, layout)

    # Put survivors in terminal rooms facing their entrance, so maintaining
    # survivor standoff does not block the only path through a corridor.
    survivors = []
    for row, col in random.sample(dead_ends, k=6):
        x, y = layout.center(row, col)
        approach_row, approach_col = next(iter(cells[row, col]))
        dr, dc = approach_row - row, approach_col - col
        lateral = random.uniform(-0.26, 0.26)
        depth = random.uniform(0.42, 0.53)
        x -= dc * depth + dr * lateral
        y += dr * depth - dc * lateral
        survivors.append((x, y, random.uniform(-3.14159, 3.14159)))
    # The entrance is an extra way out of the maze, not an internal graph cycle.
    edges = sum(map(len, cells.values())) // 2
    metrics = {
        'cells': len(cells), 'dead_ends': len(dead_ends), 'cycles': edges - len(cells) + 1,
        'junctions': sum(len(passages) >= 3 for passages in cells.values()),
        'roundabouts': len(layout.roundabouts), 'straight_clear_width_m': layout.pitch - WALL_THICKNESS,
    }
    return list(read_walls(maze_file, layout)), survivors, metrics
