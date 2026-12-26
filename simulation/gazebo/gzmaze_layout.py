"""Generate a branching maze in Peter Mitrano's gzmaze .mz wall format."""

from pathlib import Path
from random import Random

SIZE = 7
PITCH = 2.1
ENTRY = (SIZE - 1, 1)
LOOPS = ((1, 1), (3, 4))
DOOR_Y = 0.95
MAZE_BOUNDS = (-1.5 * PITCH, DOOR_Y, (SIZE - 1.5) * PITCH, DOOR_Y + SIZE * PITCH)


def neighbors(cell):
    row, col = cell
    return [(r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
            if 0 <= r < SIZE and 0 <= c < SIZE]


def generate(random):
    """Carve a connected depth-first maze, then join two four-cell rings."""
    cells = {(row, col): set() for row in range(SIZE) for col in range(SIZE)}

    def connect(a, b):
        cells[a].add(b)
        cells[b].add(a)

    visited = {ENTRY}
    stack = [ENTRY]
    while stack:
        cell = stack[-1]
        choices = [other for other in neighbors(cell) if other not in visited]
        if not choices:
            stack.pop()
            continue
        other = random.choice(choices)
        visited.add(other)
        connect(cell, other)
        stack.append(other)

    for row, col in LOOPS:
        ring = ((row, col), (row, col + 1), (row + 1, col + 1), (row + 1, col))
        for first, second in zip(ring, ring[1:] + ring[:1]):
            connect(first, second)
    return cells


def center(row, col):
    return (col - ENTRY[1]) * PITCH, DOOR_Y + (ENTRY[0] - row + 0.5) * PITCH


def write_mz(path, cells):
    """Pairs encode a cell's west wall ('|') and south wall ('_')."""
    with path.open('w', encoding='ascii') as stream:
        for row in range(SIZE):
            for col in range(SIZE):
                cell = (row, col)
                west = (row, col - 1) not in cells[cell]
                south = (row + 1, col) not in cells[cell] and cell != ENTRY
                stream.write(('|' if west else ' ') + ('_' if south else ' '))
            stream.write('|\n')


def read_walls(path):
    """Translate .mz walls to scaled SDF boxes, including north/east boundaries."""
    rows = path.read_text(encoding='ascii').splitlines()
    thickness = 0.20
    length = PITCH + thickness
    half = PITCH / 2
    for row, line in enumerate(rows):
        for col in range(SIZE):
            x, y = center(row, col)
            if line[2 * col] == '|':
                yield x - half, y, thickness, length
            if line[2 * col + 1] == '_':
                yield x, y - half, length, thickness
            if row == 0:
                yield x, y + half, length, thickness
            if col == SIZE - 1:
                yield x + half, y, thickness, length


def build(output: Path, seed: int):
    random = Random(seed)
    while True:
        cells = generate(random)
        dead_ends = [cell for cell, passages in cells.items() if len(passages) == 1 and cell != ENTRY]
        if len(dead_ends) >= 6:
            break
    layout = output.with_name('rescue_maze.mz')
    write_mz(layout, cells)

    # Put survivors in terminal rooms facing their entrance, so maintaining
    # survivor standoff does not block the only path through a corridor.
    survivors = []
    for row, col in random.sample(dead_ends, k=6):
        x, y = center(row, col)
        approach_row, approach_col = next(iter(cells[row, col]))
        dr, dc = approach_row - row, approach_col - col
        lateral = random.uniform(-0.26, 0.26)
        depth = random.uniform(0.42, 0.53)
        x -= dc * depth + dr * lateral
        y += dr * depth - dc * lateral
        survivors.append((x, y, random.uniform(-3.14159, 3.14159)))
    return list(read_walls(layout)), survivors, len(dead_ends)
