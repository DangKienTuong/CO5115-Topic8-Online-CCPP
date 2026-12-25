"""Simplified grid adaptation of epsilon* using BFS and serpentine tie-breaking."""

from collections import deque
import heapq
import math

from .environment import (
    ALL_DIRS, COVERED, FREE, OBSTACLE, OFFSET_TO_DIR, PRIORITY, PRIORITY8, UNKNOWN,
)

class EpsilonStarRobot:
    '''Online serpentine coverage robot using only ``sense`` and ``move``.'''

    def __init__(self, env, sense_radius=2, diagonal=True, serpentine_priority=True):
        if sense_radius < 1:
            raise ValueError("sense_radius must be positive")
        self.env = env
        self.radius = int(sense_radius)
        self.diagonal = bool(diagonal)
        self.serpentine_priority = bool(serpentine_priority)
        self.pos = (0, 0)
        self.belief = {self.pos: COVERED}
        self.covered = {self.pos}
        self.trail = [self.pos]
        self.path_length = 0.0
        self.sweep_dx = 1
        self.phase = "sweep"
        self._plan = []
        self.plan_count = 0
        self.search_nodes_expanded = 0

    def _sense(self):
        for (dx, dy), state in self.env.sense(self.radius, line_of_sight=True).items():
            cell = (self.pos[0] + dx, self.pos[1] + dy)
            if cell not in self.covered and state in (FREE, OBSTACLE):
                self.belief[cell] = state

    def _passable(self, cell):
        return cell in self.covered or self.belief.get(cell) in (FREE, COVERED)

    def _directions(self):
        if not self.serpentine_priority:
            names = ["E", "S", "W", "N", "SE", "NE", "SW", "NW"]
            return names if self.diagonal else names[:4]
        names = (["E", "S", "W", "N", "SE", "NE", "SW", "NW"]
                 if self.sweep_dx > 0 else
                 ["W", "S", "E", "N", "SW", "NW", "SE", "NE"])
        return names if self.diagonal else names[:4]

    def _find_next_unvisited(self):
        queue = deque([self.pos])
        parent = {self.pos: None}
        target = None
        while queue:
            cell = queue.popleft()
            self.search_nodes_expanded += 1
            if cell != self.pos and self.belief.get(cell) == FREE:
                target = cell
                break
            x, y = cell
            for name in self._directions():
                dx, dy = ALL_DIRS[name]
                nxt = (x + dx, y + dy)
                if nxt in parent or not self._passable(nxt):
                    continue
                if dx and dy and not (self._passable((x + dx, y))
                                      and self._passable((x, y + dy))):
                    continue
                parent[nxt] = cell
                queue.append(nxt)
        if target is None:
            return None
        route = []
        cursor = target
        while cursor != self.pos:
            route.append(cursor)
            cursor = parent[cursor]
        route.reverse()
        return route

    def _step_to(self, cell):
        dx, dy = cell[0] - self.pos[0], cell[1] - self.pos[1]
        direction = OFFSET_TO_DIR.get((dx, dy))
        if direction is None:
            raise RuntimeError(f"non-adjacent route step: {self.pos} -> {cell}")
        if not self.env.move(direction):
            if not (dx and dy):
                self.belief[cell] = OBSTACLE
            self._plan.clear()
            return False
        self.pos = cell
        self.covered.add(cell)
        self.belief[cell] = COVERED
        self.trail.append(cell)
        self.path_length += math.hypot(dx, dy)
        self._sense()
        return True

    def run(self, max_steps=100000):
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        self._sense()
        while len(self.trail) - 1 < max_steps:
            if not self._plan:
                self.phase = "sweep"
                route = self._find_next_unvisited()
                if route is None:
                    return True
                self.plan_count += 1
                next_cell = route[0]
                if self.serpentine_priority:
                    if next_cell[1] != self.pos[1]:
                        self.phase = "advance"
                        self.sweep_dx *= -1
                    elif (next_cell[0] - self.pos[0]) * self.sweep_dx < 0:
                        self.phase = "backtrack"
                        self.sweep_dx *= -1
                self._plan = route
            next_cell = self._plan.pop(0)
            self._step_to(next_cell)
        return self._find_next_unvisited() is None
