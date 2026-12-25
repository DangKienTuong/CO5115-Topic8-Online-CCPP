"""Online Boustrophedon A* (BA*) and BCD-BFS coverage planners."""

from collections import deque
import heapq
import math

from .environment import (
    ALL_DIRS, COVERED, FREE, OBSTACLE, OFFSET_TO_DIR, PRIORITY, PRIORITY8, UNKNOWN,
)

class BaStarRobot:
    def __init__(self, env, sense_radius=1, diagonal=False, start=(0, 0)):
        self.env = env
        self.radius = sense_radius
        self.diagonal = diagonal
        self.dirs = ALL_DIRS if diagonal else STRAIGHT_DIRECTIONS
        self.priority = PRIORITY8 if diagonal else PRIORITY
        self.pos = start                 # robot's own frame, start = origin
        self.belief = {self.pos: COVERED}
        self.trail = [self.pos]        # every cell visited, in order (robot frame)
        self.backtrack = []            # candidates to resume backtracking from
        self.path_length = 0

    # ---- perception / belief ----
    def _sense(self):
        for (dx, dy), state in self.env.sense(self.radius).items():
            cell = (self.pos[0] + dx, self.pos[1] + dy)
            if self.belief.get(cell) != COVERED:
                self.belief[cell] = state

    def _passable(self, cell):
        return self.belief.get(cell) in (FREE, COVERED)

    def _can_move(self, cell, d):
        dx, dy = ALL_DIRS[d]
        if not self._passable((cell[0] + dx, cell[1] + dy)):
            return False
        if dx and dy:  # diagonal: both straight neighbours must be passable, avoid cutting cross the corner of the obstacle
            return (self._passable((cell[0] + dx, cell[1])) and
                    self._passable((cell[0], cell[1] + dy)))
        return True

    def _free_neighbors(self):
        out = []
        for d in self.priority:
            dx, dy = ALL_DIRS[d]
            cell = (self.pos[0] + dx, self.pos[1] + dy)
            if self.belief.get(cell) == FREE and self._can_move(self.pos, d):
                out.append((d, cell))
        return out

    def _step(self, direction):
        if self.env.move(direction):
            dx, dy = ALL_DIRS[direction]
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            self.belief[self.pos] = COVERED
            self.trail.append(self.pos)
            self.path_length += 1
            return True
        # Unexpected collision: correct the belief (straight moves only;
        # a failed diagonal may just be a blocked corner)
        dx, dy = ALL_DIRS[direction]
        if not (dx and dy):
            self.belief[(self.pos[0] + dx, self.pos[1] + dy)] = OBSTACLE
        return False

    # ---- A* over known cells only ----
    def _astar(self, start, goal):
        def _compute_heuristic(p):
            ddx, ddy = abs(p[0] - goal[0]), abs(p[1] - goal[1])
            if self.diagonal:   # octile distance
                return (ddx + ddy) + (2 ** 0.5 - 2) * min(ddx, ddy)
            return ddx + ddy

        open = [(_compute_heuristic(start), 0, start)]
        visited, g = {start: None}, {start: 0}
        while open:
            _, cost, cur = heapq.heappop(open)
            if cur == goal:
                path = []
                while cur != start:
                    path.append(cur)
                    cur = visited[cur]
                return path[::-1]
            if cost > g[cur]:
                continue
            for d, (dx, dy) in self.dirs.items():
                nb = (cur[0] + dx, cur[1] + dy)
                if not self._can_move(cur, d):      # UNKNOWN / OBSTACLE blocked
                    continue
                ncost = cost + (2 ** 0.5 if dx and dy else 1)
                if ncost < g.get(nb, 1e9):
                    g[nb], visited[nb] = ncost, cur
                    heapq.heappush(open, (ncost + _compute_heuristic(nb), ncost, nb))
        return None

    def _follow(self, path):
        for cell in path:
          # Compute the direction by substracting current coordinate with the each point's coordinate and get the first valid point
          offset = (cell[0] - self.pos[0], cell[1] - self.pos[1])
          direction = OFFSET_TO_DIR[offset]
          if not self._step(direction):
            return False        # belief was wrong; the main loop will replan
          self._sense()
        return True

    # ---- main loop ----
    def run(self, max_steps=100000):
        self._sense()
        while self.path_length < max_steps:
            free = self._free_neighbors()
            if free:
                d, _ = free[0]
                for _, cell in free[1:]:
                    if cell not in self.backtrack:
                        self.backtrack.append(cell)
                self._step(d)
                self._sense()
                continue

            # No more free neighbors at this point. Start backtracking
            self.backtrack = [c for c in self.backtrack
                              if self.belief.get(c) == FREE]
            # No backtracking point available, this should be the last point
            if not self.backtrack:
                return True

            best = None
            for c in self.backtrack:
                # Decide the best backtracking point using A*
                p = self._astar(self.pos, c)
                if p is not None and (best is None or len(p) < len(best[1])):
                    best = (c, p)
            if best is None:
                return False                        # remaining points unreachable
            self._follow(best[1])
        return False

from collections import deque


class BCDRobot(BaStarRobot):

    def __init__(self, env, sense_radius=1, diagonal=False, start=(0, 0)):
        super().__init__(env, sense_radius, diagonal, start)

        self.cells = {}
        self.cell_of = {}


    def _decompose(self):

        columns = {}

        for (x, y), state in self.belief.items():
            if state in (FREE, COVERED):
                columns.setdefault(x, []).append(y)

        self.cells = {}
        self.cell_of = {}

        if not columns:
            return

        prev = []  # [(lo, hi, cell_id)]

        next_id = 0

        for x in sorted(columns):

            ys = sorted(set(columns[x]))

            # Find vertically connected intervals.
            intervals = []

            lo = hi = ys[0]

            for y in ys[1:]:
                if y == hi + 1:
                    hi = y
                else:
                    intervals.append((lo, hi))
                    lo = hi = y

            intervals.append((lo, hi))

            overlaps = []

            for lo, hi in intervals:
                parents = []

                for plo, phi, pid in prev:
                    if max(lo, plo) <= min(hi, phi):
                        parents.append(pid)

                overlaps.append(parents)

            child_count = {}

            for parents in overlaps:
                for pid in parents:
                    child_count[pid] = child_count.get(pid, 0) + 1

            current = []

            for (lo, hi), parents in zip(intervals, overlaps):




                if (
                    len(parents) == 1
                    and child_count[parents[0]] == 1
                ):
                    cell_id = parents[0]
                else:
                    cell_id = next_id
                    next_id += 1

                current.append((lo, hi, cell_id))

                for y in range(lo, hi + 1):
                    p = (x, y)

                    self.cell_of[p] = cell_id
                    self.cells.setdefault(cell_id, []).append(p)

            prev = current

    def _coverage_targets(self, cell_id):

        cell = self.cells[cell_id]

        columns = {}

        for x, y in cell:
            if self.belief.get((x, y)) == FREE:
                columns.setdefault(x, []).append(y)

        targets = []

        for i, x in enumerate(sorted(columns)):

            ys = sorted(columns[x])

            if i % 2 == 1:
                ys.reverse()

            targets.extend((x, y) for y in ys)

        return targets
    
    def _bfs(self, start, goal):
        """
        Find a shortest path through known FREE/COVERED cells.

        UNKNOWN and OBSTACLE cells are not traversable.
        """

        if start == goal:
            return []

        queue = deque([start])

        parent = {start: None}

        while queue:

            cur = queue.popleft()

            if cur == goal:
                path = []

                while cur != start:
                    path.append(cur)
                    cur = parent[cur]

                return path[::-1]

            for d in self.priority:

                dx, dy = ALL_DIRS[d]

                nb = (cur[0] + dx, cur[1] + dy)

                if nb in parent:
                    continue

                if not self._can_move(cur, d):
                    continue

                parent[nb] = cur
                queue.append(nb)

        return None

    def _next_target(self):

        self._decompose()

        for cell_id in sorted(self.cells):

            targets = self._coverage_targets(cell_id)

            for target in targets:

                path = self._bfs(self.pos, target)

                if path is not None:
                    return target, path

        return None

    def run(self, max_steps=100000):

        self._sense()

        while self.path_length < max_steps:

            result = self._next_target()

            if result is None:
                return True

            target, path = result

            if not self._follow(path):
                self._sense()
                continue

            self._sense()

        return False
