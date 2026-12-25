"""Shared discrete-grid environment, benchmark maps, metrics, and MST lower bound."""

from collections import deque
import heapq
import math
import random

import random


def generate_map(
    rows,
    cols,
    num_clusters=5,
    cluster_obstacles=40,
    random_obstacles=10,
    seed=42
):
    """
    Generate a binary occupancy grid.

    0 = Free cell
    1 = Obstacle

    Parameters:
        rows: Number of rows.
        cols: Number of columns.
        num_clusters: Number of connected obstacle clusters.
        cluster_obstacles: Total obstacles across all clusters.
        random_obstacles: Number of isolated random obstacles.
        seed: Random seed for reproducibility.
    """

    rng = random.Random(seed)
    grid = [[0 for _ in range(cols)] for _ in range(rows)]

    directions = [
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0)
    ]

    def get_neighbors(cell):
        r, c = cell

        result = []

        for dr, dc in directions:
            nr = r + dr
            nc = c + dc

            if 0 <= nr < rows and 0 <= nc < cols:
                result.append((nr, nc))

        return result

    # --------------------------------------------------
    # 1. Validate parameters
    # --------------------------------------------------

    if rows <= 0 or cols <= 0:
        raise ValueError("Rows and columns must be positive.")

    if num_clusters < 0:
        raise ValueError("Number of clusters cannot be negative.")

    if cluster_obstacles < num_clusters:
        raise ValueError(
            "Each cluster needs at least one obstacle."
        )

    if random_obstacles < 0:
        raise ValueError("Random obstacle count cannot be negative.")

    if cluster_obstacles + random_obstacles > rows * cols:
        raise ValueError("Too many obstacles for the map.")

    if num_clusters == 0 and cluster_obstacles > 0:
        raise ValueError(
            "Cannot have cluster obstacles without clusters."
        )

    # --------------------------------------------------
    # 2. Initialize cluster seeds
    # --------------------------------------------------

    all_cells = [
        (r, c)
        for r in range(rows)
        for c in range(cols)
    ]

    if num_clusters > len(all_cells):
        raise ValueError("Too many clusters.")

    seeds = rng.sample(all_cells, num_clusters)

    obstacles = set(seeds)

    # Keep track of each cluster independently.
    clusters = [{seed_cell} for seed_cell in seeds]

    # --------------------------------------------------
    # 3. Grow connected clusters
    # --------------------------------------------------

    remaining = cluster_obstacles - num_clusters

    while remaining > 0:

        # Find all possible growth candidates.
        candidates = []

        for cluster_id, cluster in enumerate(clusters):

            for cell in cluster:

                for neighbor in get_neighbors(cell):

                    if neighbor in obstacles:
                        continue

                    # Do not allow clusters to touch.
                    touches_other_cluster = any(
                        neighbor in other_cluster
                        for i, other_cluster in enumerate(clusters)
                        if i != cluster_id
                    )

                    if touches_other_cluster:
                        continue

                    candidates.append((cluster_id, neighbor))

        if not candidates:
            raise ValueError(
                "Cannot grow clusters to the requested size. "
                "Try fewer obstacles or fewer clusters."
            )

        # Randomly select a cluster and a growth cell.
        cluster_id, new_cell = rng.choice(candidates)

        clusters[cluster_id].add(new_cell)
        obstacles.add(new_cell)

        remaining -= 1

    # --------------------------------------------------
    # 4. Add isolated random obstacles
    # --------------------------------------------------

    available_cells = []

    for cell in all_cells:

        if cell in obstacles:
            continue

        # Random obstacles must not touch any existing obstacle.
        touches_obstacle = any(
            neighbor in obstacles
            for neighbor in get_neighbors(cell)
        )

        if not touches_obstacle:
            available_cells.append(cell)

    if len(available_cells) < random_obstacles:
        raise ValueError(
            "Not enough space for isolated random obstacles."
        )

    isolated = rng.sample(available_cells, random_obstacles)

    obstacles.update(isolated)

    # --------------------------------------------------
    # 5. Convert obstacle coordinates into binary grid
    # --------------------------------------------------

    for r, c in obstacles:
        grid[r][c] = 1

    return grid


# --------------------------------------------------
# 6. Visualization
# --------------------------------------------------

UNKNOWN, FREE, COVERED, OBSTACLE = "?", ".", "c", "#"

STRAIGHT_DIRECTIONS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
DIAGONAL_DIRECTIONS = {"NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1)}
ALL_DIRS = {**STRAIGHT_DIRECTIONS, **DIAGONAL_DIRECTIONS}
OFFSET_TO_DIR = {offset: name for name, offset in ALL_DIRS.items()}

PRIORITY = ["N", "S", "E", "W"]
PRIORITY8 = PRIORITY + ["NE", "NW", "SE", "SW"]


class Environment:

    def __init__(self, grid, start):
        self._height = len(grid)
        self._width = len(grid[0])
        self._grid = {}
        for r in range(self._height):
            for c in range(self._width):
                self._grid[(c, r)] = OBSTACLE if grid[r][c] == 1 else FREE
        self._pos = (start[1], start[0])
        if self._grid[self._pos] == OBSTACLE:
            raise ValueError("start cell is an obstacle")
        self._visited = {self._pos}

    def sense(self, radius=1, line_of_sight=True):
        """Return {(dx, dy): state} for cells within `radius`, relative to the robot.

        With line_of_sight=True, an obstacle hides everything behind it.
        Cells outside the map are reported as OBSTACLE.
        """
        x, y = self._pos
        out = {}
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if (dx, dy) == (0, 0) or dx * dx + dy * dy > (radius + 0.5) ** 2:
                    continue
                if line_of_sight and not self._visible(x, y, dx, dy):
                    continue
                out[(dx, dy)] = self._grid.get((x + dx, y + dy), OBSTACLE)
        return out

    def _visible(self, x, y, dx, dy):
        """Bresenham line from the robot to (x+dx, y+dy); intermediate cells must be free."""
        x0, y0, x1, y1 = 0, 0, dx, dy
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1
        ax, ay = abs(x1 - x0), abs(y1 - y0)
        err = ax - ay
        cx, cy = x0, y0
        while (cx, cy) != (x1, y1):
            e2 = 2 * err
            if e2 > -ay:
                err -= ay
                cx += sx
            if e2 < ax:
                err += ax
                cy += sy
            if (cx, cy) != (x1, y1):
                if self._grid.get((x + cx, y + cy), OBSTACLE) == OBSTACLE:
                    return False
        return True

    def move(self, direction):
        dx, dy = ALL_DIRS[direction]
        x, y = self._pos
        nxt = (x + dx, y + dy)
        if self._grid.get(nxt, OBSTACLE) == OBSTACLE:
            return False  # collision, robot does not move
        if dx and dy:     # diagonal: no cutting corners
            if (self._grid.get((x + dx, y), OBSTACLE) == OBSTACLE or
                    self._grid.get((x, y + dy), OBSTACLE) == OBSTACLE):
                return False
        self._pos = nxt
        self._visited.add(nxt)
        return True

    # Use for evaluation only. Robot unaware
    def coverage(self):
        free = [p for p, s in self._grid.items() if s != OBSTACLE]
        return len(self._visited) / len(free)

    def render(self, robot_marker="R"):
        lines = []
        for y in range(self._height):
            row = ""
            for x in range(self._width):
                p = (x, y)
                if p == self._pos:
                    row += robot_marker
                elif self._grid[p] == OBSTACLE:
                    row += "#"
                elif p in self._visited:
                    row += "c"
                else:
                    row += "."
            lines.append(row)
        return "\n".join(lines)

"""Drawing helpers for BaStarRobot runs (static path plot + step-by-step animation)."""
import numpy as np


from matplotlib.colors import ListedColormap

# 0 = free, 1 = obstacle, 2 = covered
CMAP = ListedColormap(["white", "black", "#cfe8ff"])


def find_free_start(grid):
    """First free cell scanning from the top-left, as (row, col)."""
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if v == 0:
                return (r, c)
    raise ValueError("map has no free cell")


def trail_to_cells(trail, start):
    """Robot frame (origin = start) -> map (row, col). x is the column, y is the row."""
    return [(start[0] + y, start[1] + x) for x, y in trail]

import math
import time
from collections import deque


def ensure_connected(grid):
    """Keep only the largest 4-connected free component; turn isolated pockets into obstacles."""
    rows, cols = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    visited = set()
    best_comp = []

    for r in range(rows):
        for c in range(cols):
            if out[r][c] == 0 and (r, c) not in visited:
                comp = []
                q = deque([(r, c)])
                visited.add((r, c))
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and out[nr][nc] == 0 and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            q.append((nr, nc))
                if len(comp) > len(best_comp):
                    best_comp = comp

    keep = set(best_comp)
    for r in range(rows):
        for c in range(cols):
            if out[r][c] == 0 and (r, c) not in keep:
                out[r][c] = 1
    return out


def build_random_maps():
    maps = []
    for i in range(20):
        rows = 15 + (i % 4) * 5
        cols = 20 + (i % 5) * 5
        num_clusters = 3 + (i % 6)
        cluster_obstacles = 30 + (i % 7) * 10
        random_obstacles = 5 + (i % 5) * 5
        seed = 42 + i
        g = generate_map(
            rows=rows,
            cols=cols,
            num_clusters=num_clusters,
            cluster_obstacles=cluster_obstacles,
            random_obstacles=random_obstacles,
            seed=seed,
        )
        maps.append((f"rand_{i+1:02d}", ensure_connected(g)))
    return maps


def _fill_rect(grid, r0, c0, r1, c1, val=1):
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            grid[r][c] = val


def build_indoor_maps():
    maps = []

    # 1. Apartment (24x30)
    g1 = [[0] * 30 for _ in range(24)]
    _fill_rect(g1, 0, 11, 10, 11)
    _fill_rect(g1, 6, 11, 8, 11, 0)
    _fill_rect(g1, 10, 0, 10, 11)
    _fill_rect(g1, 10, 4, 10, 6, 0)
    _fill_rect(g1, 0, 20, 10, 20)
    _fill_rect(g1, 6, 20, 8, 20, 0)
    _fill_rect(g1, 10, 20, 10, 29)
    _fill_rect(g1, 10, 24, 10, 26, 0)
    _fill_rect(g1, 14, 0, 14, 13)
    _fill_rect(g1, 14, 8, 14, 10, 0)
    _fill_rect(g1, 14, 13, 23, 13)
    _fill_rect(g1, 18, 13, 20, 13, 0)
    _fill_rect(g1, 3, 3, 5, 6)
    _fill_rect(g1, 3, 24, 5, 26)
    _fill_rect(g1, 17, 3, 20, 6)
    _fill_rect(g1, 16, 20, 19, 25)
    maps.append(("indoor_apartment", ensure_connected(g1)))

    # 2. Office floor (25x35)
    g2 = [[0] * 35 for _ in range(25)]
    _fill_rect(g2, 9, 0, 9, 34)
    _fill_rect(g2, 15, 0, 15, 34)
    for x in (11, 23):
        _fill_rect(g2, 0, x, 9, x)
        _fill_rect(g2, 15, x, 24, x)
    for door_c in (5, 17, 29):
        _fill_rect(g2, 9, door_c, 9, door_c + 1, 0)
        _fill_rect(g2, 15, door_c, 15, door_c + 1, 0)
    for r0, c0 in ((3, 3), (3, 15), (3, 27), (19, 3), (19, 15), (19, 27)):
        _fill_rect(g2, r0, c0, r0 + 2, c0 + 3)
    maps.append(("indoor_office", ensure_connected(g2)))

    # 3. Warehouse aisles (24x32)
    g3 = [[0] * 32 for _ in range(24)]
    for col in (4, 5, 10, 11, 16, 17, 22, 23, 27, 28):
        _fill_rect(g3, 3, col, 9, col)
        _fill_rect(g3, 14, col, 20, col)
    maps.append(("indoor_warehouse", ensure_connected(g3)))

    # 4. Corridors and pillars (26x30)
    g4 = [[0] * 30 for _ in range(26)]
    _fill_rect(g4, 5, 4, 5, 25)
    _fill_rect(g4, 5, 4, 20, 4)
    _fill_rect(g4, 20, 4, 20, 22)
    _fill_rect(g4, 11, 9, 11, 29)
    _fill_rect(g4, 11, 9, 16, 9)
    _fill_rect(g4, 16, 14, 16, 25)
    _fill_rect(g4, 5, 14, 5, 16, 0)
    _fill_rect(g4, 13, 4, 15, 4, 0)
    _fill_rect(g4, 20, 11, 20, 13, 0)
    _fill_rect(g4, 2, 12, 3, 13)
    _fill_rect(g4, 13, 20, 14, 21)
    maps.append(("indoor_corridors", ensure_connected(g4)))

    # 5. Lab with workbenches (22x28)
    g5 = [[0] * 28 for _ in range(22)]
    _fill_rect(g5, 0, 13, 21, 13)
    _fill_rect(g5, 9, 13, 11, 13, 0)
    _fill_rect(g5, 10, 0, 10, 13)
    _fill_rect(g5, 10, 5, 10, 7, 0)
    _fill_rect(g5, 12, 13, 12, 27)
    _fill_rect(g5, 12, 20, 12, 22, 0)
    _fill_rect(g5, 3, 4, 6, 7)
    _fill_rect(g5, 14, 3, 17, 8)
    _fill_rect(g5, 3, 18, 7, 23)
    _fill_rect(g5, 16, 18, 18, 24)
    maps.append(("indoor_lab", ensure_connected(g5)))

    return maps


def compute_metrics(grid, start, trail, elapsed_sec):
    cells = trail_to_cells(trail, start)
    free_cells = sum(1 for row in grid for v in row if v == 0)

    visited_counts = {}
    coverage_curve = []
    for cell in cells:
        visited_counts[cell] = visited_counts.get(cell, 0) + 1
        coverage_curve.append(100.0 * len(visited_counts) / free_cells)

    path_length = 0.0
    total_turn_deg = 0.0
    prev_vec = None
    for i in range(1, len(cells)):
        dr = cells[i][0] - cells[i - 1][0]
        dc = cells[i][1] - cells[i - 1][1]
        path_length += math.hypot(dr, dc)
        vec = (dr, dc)
        if prev_vec is not None and vec != prev_vec:
            dot = prev_vec[0] * vec[0] + prev_vec[1] * vec[1]
            mag = math.hypot(*prev_vec) * math.hypot(*vec)
            cos_a = max(-1.0, min(1.0, dot / mag))
            total_turn_deg += math.degrees(math.acos(cos_a))
        prev_vec = vec

    steps = max(0, len(cells) - 1)
    overlap_cells = sum(1 for cnt in visited_counts.values() if cnt > 1)
    return {
        "free_cells": free_cells,
        "coverage_pct": 100.0 * len(visited_counts) / free_cells,
        "coverage_curve": coverage_curve,
        "steps": steps,
        "path_length": path_length,
        "overlap_pct": 100.0 * overlap_cells / free_cells,
        "num_turns": int(total_turn_deg // 90.0),
        "time_per_step_ms": (elapsed_sec * 1000.0) / max(1, steps),
    }

def minimum_spanning_tree_lower_bound(grid, diagonal=True):
    '''Offline MST lower bound on any complete traversal route (evaluation only).'''
    rows, cols = len(grid), len(grid[0])
    free = {(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 0}
    if not free:
        raise ValueError("grid has no free cells")
    start = min(free)
    seen, heap, total = {start}, [], 0.0

    def push_edges(cell):
        r, c = cell
        directions = (ALL_DIRS.values() if diagonal else
                      (ALL_DIRS[name] for name in ("N", "S", "E", "W")))
        for dc, dr in directions:
            nxt = (r + dr, c + dc)
            if nxt not in free or nxt in seen:
                continue
            if dc and dr and ((r, c + dc) not in free or (r + dr, c) not in free):
                continue
            heapq.heappush(heap, (math.sqrt(2.0) if dc and dr else 1.0, nxt))

    push_edges(start)
    while heap and len(seen) < len(free):
        weight, cell = heapq.heappop(heap)
        if cell in seen:
            continue
        seen.add(cell)
        total += weight
        push_edges(cell)
    if len(seen) != len(free):
        raise ValueError("free cells are disconnected under the selected movement rules")
    return total
