"""Online C* coverage planner using Rapidly Covering Graphs (RCG)."""

from collections import deque
import heapq
import math
import random

from .environment import (
    ALL_DIRS, COVERED, FREE, OBSTACLE, OFFSET_TO_DIR, PRIORITY, PRIORITY8, UNKNOWN,
)

class CStarRobot:
    def __init__(self, env, sense_radius=2, diagonal=True):
        self.env = env
        self.radius = sense_radius
        self.diagonal = diagonal
        self.dirs = ALL_DIRS if diagonal else STRAIGHT_DIRECTIONS

        self.pos = (0, 0)
        self.belief = {self.pos: COVERED}
        self.trail = [self.pos]
        self.path_length = 0.0

        self.nodes = {}
        self.adj = {}
        self.link_nodes = set()
        self.retreat_nodes = set()
        self.sampled_cells = set()

        self._front_cells = set()
        self._changed_cells = set()
        self.cur_node = self.pos

    def _passable(self, cell):
        return self.belief.get(cell) in (FREE, COVERED)

    def _can_move(self, cell, d):
        dx, dy = ALL_DIRS[d]
        nxt = (cell[0] + dx, cell[1] + dy)
        if not self._passable(nxt):
            return False
        if dx and dy:
            return self._passable((cell[0] + dx, cell[1])) and self._passable((cell[0], cell[1] + dy))
        return True

    def _can_step_between(self, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if abs(dx) > 1 or abs(dy) > 1 or (dx == 0 and dy == 0):
            return False
        if not self.diagonal and dx != 0 and dy != 0:
            return False
        if not (self._passable(a) and self._passable(b)):
            return False
        if dx != 0 and dy != 0:
            return self._passable((a[0] + dx, a[1])) and self._passable((a[0], a[1] + dy))
        return True

    def _sense(self):
        for (dx, dy), state in self.env.sense(self.radius).items():
            cell = (self.pos[0] + dx, self.pos[1] + dy)
            prev = self.belief.get(cell, UNKNOWN)
            if prev != COVERED:
                self.belief[cell] = state
                if prev != state:
                    self._changed_cells.add(cell)
            if state == FREE and cell not in self.sampled_cells:
                self._front_cells.add(cell)

    def _step(self, direction):
        dx, dy = ALL_DIRS[direction]
        if self.env.move(direction):
            self.pos = (self.pos[0] + dx, self.pos[1] + dy)
            self.belief[self.pos] = COVERED
            self.trail.append(self.pos)
            self.path_length += math.hypot(dx, dy)
            self._sense()
            self._update_retreat_after_step(self.pos)
            return True
        if not (dx and dy):
            obs = (self.pos[0] + dx, self.pos[1] + dy)
            self.belief[obs] = OBSTACLE
            self._changed_cells.add(obs)
        return False

    def _update_retreat_after_step(self, cell):
        cx, cy = cell
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = (cx + dx, cy + dy)
                if nb in self.nodes and self.nodes[nb] == "Op":
                    self.retreat_nodes.add(nb)

    def _adjacent_to_unknown(self, cell):
        x, y = cell
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx, dy) != (0, 0) and self.belief.get((x + dx, y + dy), UNKNOWN) == UNKNOWN:
                    return True
        return False

    def _adjacent_to_obs_or_unknown(self, cell):
        x, y = cell
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx, dy) != (0, 0) and self.belief.get((x + dx, y + dy), UNKNOWN) in (OBSTACLE, UNKNOWN):
                    return True
        return False

    def _is_lap_end(self, node):
        x, y = node
        up = self.belief.get((x, y - 1), UNKNOWN)
        dn = self.belief.get((x, y + 1), UNKNOWN)
        return up in (OBSTACLE, UNKNOWN) or dn in (OBSTACLE, UNKNOWN)

    def _add_edge(self, u, v):
        if u != v:
            self.adj[u].add(v)
            self.adj[v].add(u)

    def _remove_edge(self, u, v):
        if u in self.adj:
            self.adj[u].discard(v)
        if v in self.adj:
            self.adj[v].discard(u)

    def _vertical_passable(self, x, y1, y2):
        lo, hi = (y1, y2) if y1 < y2 else (y2, y1)
        for yy in range(lo, hi + 1):
            if not self._passable((x, yy)):
                return False
        return True

    def _add_node(self, cell, state="Op"):
        if cell in self.nodes:
            return
        self.nodes[cell] = state
        self.adj[cell] = set()
        x, y = cell

        same_x = [n for n in self.nodes if n[0] == x and n != cell]
        above = max((n for n in same_x if n[1] < y), key=lambda n: n[1], default=None)
        below = min((n for n in same_x if n[1] > y), key=lambda n: n[1], default=None)

        if above is not None and below is not None and below in self.adj[above]:
            self._remove_edge(above, below)
        if above is not None and self._vertical_passable(x, above[1], y):
            self._add_edge(cell, above)
        if below is not None and self._vertical_passable(x, y, below[1]):
            self._add_edge(cell, below)

        for nx in (x - 1, x + 1):
            for ny in (y - 1, y, y + 1):
                nb = (nx, ny)
                if nb in self.nodes and self._can_step_between(cell, nb):
                    self._add_edge(cell, nb)

    def _remove_node(self, node):
        if node not in self.nodes:
            return
        x, y = node
        same_lap = [m for m in self.adj[node] if m[0] == x]
        above = [m for m in same_lap if m[1] < y]
        below = [m for m in same_lap if m[1] > y]
        if len(above) == 1 and len(below) == 1:
            if self._vertical_passable(x, above[0][1], below[0][1]):
                self._add_edge(above[0], below[0])

        for nb in list(self.adj[node]):
            self.adj[nb].discard(node)
        del self.adj[node]
        del self.nodes[node]
        self.retreat_nodes.discard(node)
        self.link_nodes.discard(node)

    def _set_node_closed(self, node, create_links=False):
        if node not in self.nodes or self.nodes[node] == "Cl":
            return
        self.nodes[node] = "Cl"
        self.retreat_nodes.discard(node)
        self.link_nodes.discard(node)

        # If closed during transit, keep uncovered vertical segments reachable via a link node
        if create_links:
            x, y = node
            for nb in list(self.adj[node]):
                if nb[0] == x and self.nodes.get(nb) == "Op" and abs(nb[1] - y) > 1:
                    step_y = 1 if nb[1] > y else -1
                    link = (x, y + step_y)
                    if self._passable(link) and self.belief.get(link) != COVERED and link not in self.nodes:
                        self._add_node(link, "Op")
                        self.link_nodes.add(link)

    def _edge_boundary_dist(self, u, v):
        mx = 0.5 * (u[0] + v[0])
        my = 0.5 * (u[1] + v[1])
        best = 99.0
        for cx in range(min(u[0], v[0]) - 2, max(u[0], v[0]) + 3):
            for cy in range(min(u[1], v[1]) - 2, max(u[1], v[1]) + 3):
                if self.belief.get((cx, cy), UNKNOWN) in (OBSTACLE, UNKNOWN):
                    d = math.hypot(cx - mx, cy - my)
                    if d < best:
                        best = d
        return best

    def _is_essential_node(self, n):
        if n == self.cur_node or n in self.link_nodes:
            return True
        if self._adjacent_to_unknown(n) or self._is_lap_end(n):
            return True

        x = n[0]
        if self.nodes[n] == "Op":
            for nb in self.adj[n]:
                if nb[0] == x and self.nodes.get(nb) == "Cl":
                    return True

        for nx in self.adj[n]:
            if nx[0] == x or not self._is_lap_end(nx):
                continue
            lap_nbs = [m for m in self.adj[nx] if m[0] == x]
            if len(lap_nbs) == 1:
                return True
            if all(not self._is_lap_end(m) for m in lap_nbs):
                best_m = min(lap_nbs, key=lambda m: (self._edge_boundary_dist(m, nx), m[1], m[0]))
                if best_m == n:
                    return True
        return False

    def _sample_and_update_rcg(self):
        new_samples = []
        if self.pos not in self.nodes:
            new_samples.append(self.pos)
        self.sampled_cells.add(self.pos)

        for cell in sorted(self._front_cells):
            self.sampled_cells.add(cell)
            if self._adjacent_to_obs_or_unknown(cell):
                new_samples.append(cell)
        self._front_cells.clear()

        for s in new_samples:
            state = "Op" if (s == self.cur_node and s not in self.nodes) else (
                "Cl" if self.belief.get(s) == COVERED else "Op"
            )
            self._add_node(s, state)
            if state == "Op":
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if self.belief.get((s[0] + dx, s[1] + dy)) == COVERED:
                            self.retreat_nodes.add(s)
                            break

        check_set = set(new_samples)
        if self._changed_cells:
            for node in self.nodes:
                if any(abs(node[0] - c[0]) <= 2 and abs(node[1] - c[1]) <= 2 for c in self._changed_cells):
                    check_set.add(node)
        self._changed_cells.clear()

        pruned_any = True
        while pruned_any:
            pruned_any = False
            for node in list(check_set):
                if node in self.nodes and not self._is_essential_node(node):
                    nbs = list(self.adj[node])
                    self._remove_node(node)
                    check_set.update(nbs)
                    pruned_any = True

        for nx in list(check_set):
            if nx not in self.nodes:
                continue
            for side_x in (nx[0] - 1, nx[0] + 1):
                side_nbs = [m for m in self.adj[nx] if m[0] == side_x]
                if len(side_nbs) <= 1:
                    continue
                if self._is_lap_end(nx):
                    end_nbs = [m for m in side_nbs if self._is_lap_end(m)]
                    if end_nbs:
                        for m in side_nbs:
                            if m not in end_nbs:
                                self._remove_edge(nx, m)
                    else:
                        keep_m = min(side_nbs, key=lambda m: (self._edge_boundary_dist(nx, m), m[1], m[0]))
                        for m in side_nbs:
                            if m != keep_m:
                                self._remove_edge(nx, m)
                else:
                    horiz = [m for m in side_nbs if m[1] == nx[1]]
                    if horiz:
                        for m in side_nbs:
                            if m != horiz[0] and not self._is_lap_end(m):
                                self._remove_edge(nx, m)

    def _vertical_neighbors(self, node):
        x, y = node
        up = max((nb for nb in self.adj[node] if nb[0] == x and nb[1] < y), key=lambda m: m[1], default=None)
        dn = min((nb for nb in self.adj[node] if nb[0] == x and nb[1] > y), key=lambda m: m[1], default=None)
        return up, dn

    def _select_goal_node(self, node):
        x, y = node
        open_nbs = [nb for nb in self.adj[node] if self.nodes.get(nb) == "Op"]
        left = [nb for nb in open_nbs if nb[0] < x]
        if left:
            return min(left, key=lambda m: (abs(m[1] - y), m[1])), "L"

        up, dn = self._vertical_neighbors(node)
        if up is not None and self.nodes.get(up) == "Op":
            return up, "U"
        if dn is not None and self.nodes.get(dn) == "Op":
            return dn, "D"

        right = [nb for nb in open_nbs if nb[0] > x]
        if right:
            return min(right, key=lambda m: (abs(m[1] - y), m[1])), "R"
        return None, None

    def _update_state(self, cur, nxt, direction_tag):
        up, dn = self._vertical_neighbors(cur)
        up_open = up is not None and self.nodes.get(up) == "Op"
        dn_open = dn is not None and self.nodes.get(dn) == "Op"

        if up_open and dn_open:
            return

        self._set_node_closed(cur, create_links=False)
        if direction_tag == "L":
            x, y = cur
            if up_open and (y - up[1]) > 1:
                link = (x, y - 1)
                if self._passable(link) and self.belief.get(link) != COVERED and link not in self.nodes:
                    self._add_node(link, "Op")
                    self.link_nodes.add(link)
            if dn_open and (dn[1] - y) > 1:
                link = (x, y + 1)
                if self._passable(link) and self.belief.get(link) != COVERED and link not in self.nodes:
                    self._add_node(link, "Op")
                    self.link_nodes.add(link)

    def _detect_coverage_holes(self, cur, nxt):
        open_nbs = [nb for nb in self.adj[cur] if nb != nxt and self.nodes.get(nb) == "Op"]
        if not open_nbs:
            return set()

        visited = set()
        hole_nodes = set()
        for seed in open_nbs:
            if seed in visited:
                continue
            comp = set()
            q = deque([seed])
            visited.add(seed)
            touches_unknown = False
            while q:
                u = q.popleft()
                comp.add(u)
                if self._adjacent_to_unknown(u):
                    touches_unknown = True
                for v in self.adj[u]:
                    if v[0] == u[0] and v != cur and v != nxt:
                        lo, hi = min(u[1], v[1]), max(u[1], v[1])
                        for yy in range(lo, hi + 1):
                            if self._adjacent_to_unknown((u[0], yy)):
                                touches_unknown = True
                                break
                    if v not in visited and v != nxt and self.nodes.get(v) == "Op":
                        visited.add(v)
                        q.append(v)
            if not touches_unknown:
                hole_nodes.update(comp)

        if len(hole_nodes) > 35:
            return set()
        return hole_nodes

    def _append_hole_cells(self, hole_nodes, cur, nxt):
        all_nodes = set(hole_nodes) | {cur, nxt}
        extra = set()
        for u in list(hole_nodes):
            for v in self.adj[u]:
                if v[0] == u[0] and v in all_nodes:
                    lo, hi = min(u[1], v[1]), max(u[1], v[1])
                    for yy in range(lo + 1, hi):
                        c = (u[0], yy)
                        if self._passable(c) and self.belief.get(c) != COVERED:
                            extra.add(c)
        combined = set(hole_nodes) | extra
        if len(combined) > 35:
            return None
        return combined

    def _bfs_distances(self, start, targets):
        dists = {start: 0.0}
        pq = [(0.0, start)]
        remaining = set(targets)
        out = {}
        while pq and remaining:
            d, u = heapq.heappop(pq)
            if d > dists[u]:
                continue
            if u in remaining:
                out[u] = d
                remaining.remove(u)
                if not remaining:
                    break
            for dir_name, (dx, dy) in self.dirs.items():
                if not self._can_move(u, dir_name):
                    continue
                v = (u[0] + dx, u[1] + dy)
                nd = d + (math.sqrt(2.0) if dx and dy else 1.0)
                if nd < dists.get(v, 1e12):
                    dists[v] = nd
                    heapq.heappush(pq, (nd, v))
        return out

    def _solve_tsp_order(self, tsp_nodes, start_idx, end_idx):
        n = len(tsp_nodes)
        if n <= 2:
            if end_idx is not None and end_idx != start_idx:
                return [tsp_nodes[start_idx], tsp_nodes[end_idx]]
            return [tsp_nodes[i] for i in range(n)]

        cost = [[1e9] * n for _ in range(n)]
        for i in range(n):
            dmap = self._bfs_distances(tsp_nodes[i], tsp_nodes)
            for j in range(n):
                if i == j:
                    cost[i][j] = 0.0
                elif tsp_nodes[j] in dmap:
                    cost[i][j] = dmap[tsp_nodes[j]]

        unvisited = set(range(n))
        unvisited.remove(start_idx)
        if end_idx is not None and end_idx != start_idx:
            unvisited.discard(end_idx)

        order = [start_idx]
        cur = start_idx
        while unvisited:
            nxt = min(unvisited, key=lambda idx: cost[cur][idx])
            order.append(nxt)
            unvisited.remove(nxt)
            cur = nxt
        if end_idx is not None:
            order.append(end_idx)

        fixed_end = end_idx is not None
        last_mutable = len(order) - 2 if fixed_end else len(order) - 1
        improved = True
        while improved:
            improved = False
            for i in range(1, last_mutable):
                for j in range(i + 1, last_mutable + 1):
                    a, b = order[i - 1], order[i]
                    c, d = order[j], (order[j + 1] if j + 1 < len(order) else None)
                    before = cost[a][b] + (cost[c][d] if d is not None else 0.0)
                    after = cost[a][c] + (cost[b][d] if d is not None else 0.0)
                    if after + 1e-9 < before:
                        order[i:j + 1] = reversed(order[i:j + 1])
                        improved = True

        return [tsp_nodes[i] for i in order]

    def _handle_coverage_holes(self, cur, nxt, hole_nodes):
        hole_cells = self._append_hole_cells(hole_nodes, cur, nxt)
        if not hole_cells:
            return False

        nxt_outside = any(
            self.nodes.get(m) == "Op" and m not in hole_cells and m != cur
            for m in self.adj.get(nxt, ())
        )
        cur_outside = any(
            self.nodes.get(m) == "Op" and m not in hole_cells and m != nxt
            for m in self.adj.get(cur, ())
        )

        tsp_set = set(hole_cells) | {cur, nxt}
        tsp_nodes = [cur] + sorted(tsp_set - {cur, nxt}) + [nxt]
        start_idx = 0

        if nxt_outside or self._adjacent_to_unknown(nxt):
            end_idx = len(tsp_nodes) - 1
        elif cur_outside:
            end_idx = 0
        else:
            end_idx = None

        tour = self._solve_tsp_order(tsp_nodes, start_idx, end_idx)
        for wp in tour[1:]:
            if wp == self.pos:
                if wp in self.nodes:
                    self._set_node_closed(wp, create_links=True)
                continue
            path = self._astar(self.pos, wp)
            if path is None:
                return False
            self._follow_path(path, mark_nodes=True)

        self.cur_node = self.pos
        if self.cur_node not in self.nodes:
            self._add_node(self.cur_node, "Cl")
        else:
            self._set_node_closed(self.cur_node, create_links=True)
        return True

    def _astar(self, start, goal):
        if start == goal:
            return []

        def h(p):
            ddx, ddy = abs(p[0] - goal[0]), abs(p[1] - goal[1])
            if self.diagonal:
                return (ddx + ddy) + (math.sqrt(2.0) - 2.0) * min(ddx, ddy)
            return ddx + ddy

        open_heap = [(h(start), 0.0, start)]
        parent = {start: None}
        g = {start: 0.0}
        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == goal:
                path = []
                while cur != start:
                    path.append(cur)
                    cur = parent[cur]
                return path[::-1]
            if cost > g[cur]:
                continue
            for d, (dx, dy) in self.dirs.items():
                if not self._can_move(cur, d):
                    continue
                nb = (cur[0] + dx, cur[1] + dy)
                ncost = cost + (math.sqrt(2.0) if dx and dy else 1.0)
                if ncost < g.get(nb, 1e12):
                    g[nb] = ncost
                    parent[nb] = cur
                    heapq.heappush(open_heap, (ncost + h(nb), ncost, nb))
        return None

    def _follow_path(self, path, mark_nodes=False):
        for cell in path:
            offset = (cell[0] - self.pos[0], cell[1] - self.pos[1])
            direction = OFFSET_TO_DIR[offset]
            if not self._step(direction):
                return False
            if mark_nodes and self.pos in self.nodes and self.nodes[self.pos] == "Op":
                self._set_node_closed(self.pos, create_links=True)
        return True

    def _move_on_lap_or_astar(self, target):
        if target[0] == self.pos[0] and self._vertical_passable(target[0], self.pos[1], target[1]):
            step_y = 1 if target[1] > self.pos[1] else -1
            path = [(target[0], yy) for yy in range(self.pos[1] + step_y, target[1] + step_y, step_y)]
        elif self._can_step_between(self.pos, target):
            path = [target]
        else:
            path = self._astar(self.pos, target)

        if path is None:
            return False
        return self._follow_path(path, mark_nodes=True)

    def _escape_dead_end(self):
        self.retreat_nodes = {
            n for n in self.retreat_nodes
            if n in self.nodes and self.nodes[n] == "Op"
        }
        for n, st in self.nodes.items():
            if st == "Op" and n not in self.retreat_nodes:
                if any(self.belief.get((n[0] + dx, n[1] + dy)) == COVERED
                       for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
                    self.retreat_nodes.add(n)

        candidates = list(self.retreat_nodes)
        if not candidates:
            candidates = [n for n, st in self.nodes.items() if st == "Op"]

        best_node, best_path = None, None
        for cand in candidates:
            p = self._astar(self.pos, cand)
            if p is not None and (best_path is None or len(p) < len(best_path)):
                best_node, best_path = cand, p

        if best_node is not None:
            return best_node, best_path

        free_cells = [c for c, st in self.belief.items() if st == FREE]
        if not free_cells:
            return None, None

        free_cells.sort(key=lambda c: abs(c[0] - self.pos[0]) + abs(c[1] - self.pos[1]))
        for fc in free_cells:
            p = self._astar(self.pos, fc)
            if p is not None:
                self._add_node(fc, "Op")
                return fc, p
        return None, None

    def run(self, max_steps=100000):
        self._sense()
        self._sample_and_update_rcg()

        while len(self.trail) - 1 < max_steps:
            nxt, tag = self._select_goal_node(self.cur_node)
            if nxt is not None:
                self._update_state(self.cur_node, nxt, tag)
                holes = self._detect_coverage_holes(self.cur_node, nxt)
                if holes and self._handle_coverage_holes(self.cur_node, nxt, holes):
                    self._sample_and_update_rcg()
                    continue

                if self._move_on_lap_or_astar(nxt):
                    self.cur_node = nxt
                else:
                    self.cur_node = self.pos
                    if self.cur_node not in self.nodes:
                        self._add_node(self.cur_node, "Cl")
                self._sample_and_update_rcg()
                continue

            self._set_node_closed(self.cur_node, create_links=False)
            retreat, rpath = self._escape_dead_end()
            if retreat is None:
                free_left = [c for c, st in self.belief.items() if st == FREE]
                return len(free_left) == 0

            if self._follow_path(rpath, mark_nodes=True):
                self.cur_node = retreat
            else:
                self.cur_node = self.pos
                if self.cur_node not in self.nodes:
                    self._add_node(self.cur_node, "Cl")
            self._sample_and_update_rcg()

        return False
