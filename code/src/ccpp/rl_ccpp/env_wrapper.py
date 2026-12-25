"""Standalone grid environment, zero-leakage observation builder and RL wrapper.

All grid conventions mirror ``Advance_Algorithm_BA_Star.ipynb``:
``grid[row][col]`` with ``0 = FREE, 1 = OBSTACLE``; robot-frame coordinates are
``(x=col_offset, y=row_offset)``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

UNKNOWN = "?"
FREE = "."
COVERED = "c"
OBSTACLE = "#"

STRAIGHT_DIRECTIONS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
DIAGONAL_DIRECTIONS = {"NE": (1, -1), "NW": (-1, -1), "SE": (1, 1), "SW": (-1, 1)}
ALL_DIRS = {**STRAIGHT_DIRECTIONS, **DIAGONAL_DIRECTIONS}
OFFSET_TO_DIR = {offset: name for name, offset in ALL_DIRS.items()}
PRIORITY = ["N", "S", "E", "W"]
PRIORITY8 = PRIORITY + ["NE", "NW", "SE", "SW"]

DEFAULT_OBS_CONFIG = {"m": 4, "scale_factor": 2, "patch_size": 15, "channels_per_scale": 4}
DEFAULT_REWARD_CONFIG = {
    "lambda_area": 1.0,
    "lambda_tv_i": 0.2,
    "lambda_tv_g": 0.0,
    "r_coll": -10.0,
    "r_const": -0.1,
}


class GridEnvironment:
    """Tutorial-faithful implementation of the notebook ``Environment``."""

    def __init__(self, grid: Sequence[Sequence[int]], start: Tuple[int, int]):
        self._height = len(grid)
        self._width = len(grid[0])
        self._grid: Dict[Tuple[int, int], str] = {}
        for r in range(self._height):
            for c in range(self._width):
                self._grid[(c, r)] = OBSTACLE if grid[r][c] == 1 else FREE
        self._pos = (start[1], start[0])
        if self._grid[self._pos] == OBSTACLE:
            raise ValueError("start cell is an obstacle")
        self._visited = {self._pos}

    def sense(self, radius: int = 1, line_of_sight: bool = True):
        """Return {(dx, dy): state} for cells within Euclidean radius."""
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

    def _visible(self, x: int, y: int, dx: int, dy: int) -> bool:
        """Bresenham line; intermediate cells must be non-obstacle."""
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

    def move(self, direction: str) -> bool:
        dx, dy = ALL_DIRS[direction]
        x, y = self._pos
        nxt = (x + dx, y + dy)
        if self._grid.get(nxt, OBSTACLE) == OBSTACLE:
            return False
        if dx and dy:  # diagonal: no cutting corners
            if (self._grid.get((x + dx, y), OBSTACLE) == OBSTACLE or
                    self._grid.get((x, y + dy), OBSTACLE) == OBSTACLE):
                return False
        self._pos = nxt
        self._visited.add(nxt)
        return True

    def coverage(self) -> float:
        free = [p for p, s in self._grid.items() if s != OBSTACLE]
        return len(self._visited) / len(free)

    def render(self, robot_marker: str = "R") -> str:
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


class ActionMask:
    """Builds valid-action masks from robot belief only."""

    @staticmethod
    def action_mask(
        belief: Mapping[Tuple[int, int], str],
        covered: Set[Tuple[int, int]],
        pos: Tuple[int, int],
        action_names: Sequence[str],
    ) -> np.ndarray:
        x, y = pos
        passable = (FREE, COVERED)

        def is_passable(cell: Tuple[int, int]) -> bool:
            return belief.get(cell) in passable or cell in covered

        mask = np.zeros(len(action_names), dtype=bool)
        for i, name in enumerate(action_names):
            dx, dy = ALL_DIRS[name]
            target = (x + dx, y + dy)
            if not is_passable(target):
                continue
            if dx != 0 and dy != 0:
                if not (is_passable((x + dx, y)) and is_passable((x, y + dy))):
                    continue
            mask[i] = True
        return mask


def tv_delta_on_cover(covered: Set[Tuple[int, int]], x: int, y: int) -> float:
    """Exact O(1) change in isotropic TV when (x, y) flips 0 -> 1.

    V(C) = sum_{q} sqrt((C(q+(1,0))-C(q))^2 + (C(q+(0,1))-C(q))^2).
    Only anchors (x,y), (x-1,y), (x,y-1) change.
    """
    if (x, y) in covered:
        return 0.0

    def c(px: int, py: int) -> float:
        return 1.0 if (px, py) in covered else 0.0

    a = c(x + 1, y)
    b = c(x, y + 1)
    west = c(x - 1, y)
    south = c(x - 1, y + 1)  # (x-1, y+1)
    north = c(x, y - 1)
    east_north = c(x + 1, y - 1)  # (x+1, y-1)

    t_before = (
        math.sqrt(a + b)
        + math.sqrt(west + abs(south - west))
        + math.sqrt(abs(east_north - north) + north)
    )
    t_after = (
        math.sqrt((1.0 - a) + (1.0 - b))
        + math.sqrt((1.0 - west) + abs(south - west))
        + math.sqrt(abs(east_north - north) + (1.0 - north))
    )
    return t_after - t_before


class ObsBuilder:
    """Multi-scale egocentric belief tensor builder (zero ground-truth access)."""

    def __init__(self, obs_config: Optional[Mapping] = None):
        cfg = dict(DEFAULT_OBS_CONFIG)
        if obs_config:
            cfg.update(dict(obs_config))
        self.m = int(cfg["m"])
        self.scale_factor = int(cfg["scale_factor"])
        self.patch_size = int(cfg["patch_size"])
        self.channels_per_scale = int(cfg.get("channels_per_scale", 4))
        if self.channels_per_scale != 4:
            raise ValueError("ObsBuilder requires channels_per_scale == 4")
        if self.patch_size % 2 != 1:
            raise ValueError("patch_size must be odd")
        if self.m < 1 or self.scale_factor < 2:
            raise ValueError("invalid m / scale_factor")
        self.h = self.patch_size // 2
        self.block_sizes = [self.scale_factor ** i for i in range(self.m)]
        # Side lengths in finest cells and centering shifts.
        self.window_sides = [self.patch_size * b for b in self.block_sizes]
        self.shifts = [(self.patch_size * b) // 2 for b in self.block_sizes]
        self.coarse_window = self.window_sides[-1]
        self.coarse_shift = self.shifts[-1]
        self._last_pos = (0, 0)
        self._last_covered = {(0, 0)}
        self._last_prev_action = None

    def reset(self, pos: Tuple[int, int] = (0, 0), covered: Optional[Set[Tuple[int, int]]] = None):
        self._last_pos = pos
        self._last_covered = set(covered) if covered is not None else {(0, 0)}
        self._last_prev_action = None
        return self

    def build(
        self,
        belief: Mapping[Tuple[int, int], str],
        covered: Set[Tuple[int, int]],
        pos: Tuple[int, int],
        frontier: Set[Tuple[int, int]],
        prev_action: Optional[int],
        action_names: Sequence[str],
        valid_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        W = self.coarse_window
        shift = self.coarse_shift
        px, py = pos
        known = np.zeros((W, W), dtype=bool)
        obs = np.zeros((W, W), dtype=bool)
        cov = np.zeros((W, W), dtype=bool)
        fr = np.zeros((W, W), dtype=bool)
        lo, hi = -shift, W - shift  # inclusive lo, exclusive hi

        for (bx, by), state in belief.items():
            dx = bx - px
            dy = by - py
            if lo <= dx < hi and lo <= dy < hi:
                iy = dy + shift
                ix = dx + shift
                known[iy, ix] = True
                if state == OBSTACLE:
                    obs[iy, ix] = True
        for (cx, cy) in covered:
            dx = cx - px
            dy = cy - py
            if lo <= dx < hi and lo <= dy < hi:
                cov[dy + shift, dx + shift] = True
        for (fx, fy) in frontier:
            dx = fx - px
            dy = fy - py
            if lo <= dx < hi and lo <= dy < hi:
                fr[dy + shift, dx + shift] = True

        maps = np.zeros((self.m, 4, self.patch_size, self.patch_size), dtype=np.float32)
        for i in range(self.m):
            b = self.block_sizes[i]
            L = self.window_sides[i]
            start = shift - self.shifts[i]
            P = self.patch_size
            cov_s = cov[start:start + L, start:start + L].reshape(P, b, P, b).sum(axis=(1, 3))
            obs_s = obs[start:start + L, start:start + L].reshape(P, b, P, b).sum(axis=(1, 3))
            known_s = known[start:start + L, start:start + L].reshape(P, b, P, b).sum(axis=(1, 3))
            fr_s = fr[start:start + L, start:start + L].reshape(P, b, P, b).max(axis=(1, 3))
            denom = float(b * b)
            maps[i, 0] = cov_s.astype(np.float32) / denom
            maps[i, 1] = obs_s.astype(np.float32) / denom
            maps[i, 2] = (denom - known_s.astype(np.float32)) / denom
            maps[i, 3] = fr_s.astype(np.float32)

        local = np.zeros(48, dtype=np.float32)
        n_actions = len(action_names)
        vm = np.asarray(valid_mask, dtype=np.float32)
        local[0:min(8, n_actions)] = vm[:8]
        if prev_action is not None and 0 <= int(prev_action) < min(8, n_actions):
            local[8 + int(prev_action)] = 1.0
        base = 16
        for k, name in enumerate(PRIORITY8):
            off = base + 4 * k
            dx, dy = ALL_DIRS[name]
            cell = (px + dx, py + dy)
            st = belief.get(cell)
            if cell in covered or st == COVERED:
                local[off] = 1.0
            if st == FREE:
                local[off + 1] = 1.0
            if st == OBSTACLE:
                local[off + 2] = 1.0
            if cell in frontier:
                local[off + 3] = 1.0
        self._last_pos = pos
        self._last_covered = set(covered)
        self._last_prev_action = prev_action
        return maps, local


class GridRLEnv:
    """Zero-leakage RL wrapper around an already-positioned environment."""

    def __init__(
        self,
        env,
        sense_radius: int = 2,
        diagonal: bool = True,
        obs_config: Optional[Mapping] = None,
        reward_config: Optional[Mapping] = None,
        n_free: Optional[int] = None,
        goal_coverage: float = 0.99,
        max_episode_steps: Optional[int] = None,
        stagnation_tau: int = 200,
        seed: int = 0,
    ):
        self.env = env
        self.radius = int(sense_radius)
        self.diagonal = bool(diagonal)
        self.action_names = list(PRIORITY8 if diagonal else PRIORITY)
        self.obs_builder = ObsBuilder(obs_config)
        rc = dict(DEFAULT_REWARD_CONFIG)
        if reward_config:
            rc.update(dict(reward_config))
        self.reward_config = rc
        self.n_free = n_free
        self.goal_coverage = float(goal_coverage)
        self.goal_cells = (
            int(math.ceil(self.goal_coverage * n_free)) if n_free is not None else None
        )
        if max_episode_steps is None:
            if n_free is not None:
                self.max_episode_steps = min(5000, max(1000, 4 * int(n_free)))
            else:
                self.max_episode_steps = 5000
        else:
            self.max_episode_steps = int(max_episode_steps)
        self.stagnation_tau = int(stagnation_tau)
        self.seed = int(seed)

        self.pos: Tuple[int, int] = (0, 0)
        self.belief: Dict[Tuple[int, int], str] = {(0, 0): COVERED}
        self.covered: Set[Tuple[int, int]] = {(0, 0)}
        self.frontier: Set[Tuple[int, int]] = set()
        self.trail: List[Tuple[int, int]] = [(0, 0)]
        self.path_length: float = 0.0
        self.prev_action: Optional[int] = None
        self.no_progress_steps: int = 0
        self.steps: int = 0
        self.episode_return: float = 0.0

    # ------------------------------------------------------------------
    # perception / belief
    # ------------------------------------------------------------------
    def _recompute_frontier(self) -> Set[Tuple[int, int]]:
        out = set()
        for (x, y), st in self.belief.items():
            if st != FREE or (x, y) in self.covered:
                continue
            if any(((x + dx, y + dy) in self.covered)
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                out.add((x, y))
        return out

    def _sense(self) -> None:
        for (dx, dy), state in self.env.sense(self.radius, line_of_sight=True).items():
            cell = (self.pos[0] + dx, self.pos[1] + dy)
            if cell in self.covered:
                self.belief[cell] = COVERED
                self.frontier.discard(cell)
            elif state == FREE:
                self.belief[cell] = FREE
                if cell in self.covered:
                    self.frontier.discard(cell)
                else:
                    x, y = cell
                    if any(((x + ax, y + ay) in self.covered)
                           for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        self.frontier.add(cell)
            elif state == OBSTACLE:
                self.belief[cell] = OBSTACLE
                self.frontier.discard(cell)
            # unexpected states ("c", "?", ...) are ignored: never add coverage

    def _add_frontier_neighbors_of(self, cell: Tuple[int, int]) -> None:
        x, y = cell
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (x + dx, y + dy)
            if self.belief.get(nb) == FREE and nb not in self.covered:
                self.frontier.add(nb)

    # ------------------------------------------------------------------
    # reset / actions
    # ------------------------------------------------------------------
    def reset(self):
        """Reset state (env assumed at start) and return ``(maps, local, mask)``."""
        self.pos = (0, 0)
        self.belief = {(0, 0): COVERED}
        self.covered = {(0, 0)}
        self.frontier = set()
        self.trail = [(0, 0)]
        self.path_length = 0.0
        self.prev_action = None
        self.no_progress_steps = 0
        self.steps = 0
        self.episode_return = 0.0
        self._sense()
        self.frontier = self._recompute_frontier()
        mask = self.action_mask(self.action_names)
        maps, local = self.obs_builder.build(
            self.belief, self.covered, self.pos, self.frontier,
            self.prev_action, self.action_names, mask,
        )
        return maps, local, mask

    def action_mask(self, action_names: Optional[Sequence[str]] = None) -> np.ndarray:
        names = self.action_names if action_names is None else action_names
        return ActionMask.action_mask(self.belief, self.covered, self.pos, names)

    def valid_actions(self, action_names: Optional[Sequence[str]] = None) -> List[str]:
        names = list(self.action_names if action_names is None else action_names)
        mask = self.action_mask(names)
        return [name for name, ok in zip(names, mask) if ok]

    def _apply_move(self, action_idx: int):
        """Execute a move; returns (moved, newly_covered, delta_tv)."""
        name = self.action_names[action_idx]
        dx, dy = ALL_DIRS[name]
        x, y = self.pos
        if not self.env.move(name):
            return False, False, 0.0
        new_pos = (x + dx, y + dy)
        newly_covered = new_pos not in self.covered
        delta_tv = 0.0
        if newly_covered:
            delta_tv = tv_delta_on_cover(self.covered, new_pos[0], new_pos[1])
        self.pos = new_pos
        self.trail.append(new_pos)
        self.path_length += math.hypot(dx, dy)
        if newly_covered:
            self.covered.add(new_pos)
        self.belief[new_pos] = COVERED
        self.frontier.discard(new_pos)
        self._add_frontier_neighbors_of(new_pos)
        self._sense()
        return True, newly_covered, delta_tv

    def step(self, action_idx: int):
        mask_before = self.action_mask(self.action_names)
        valid = (
            isinstance(action_idx, (int, np.integer))
            and 0 <= int(action_idx) < len(self.action_names)
            and bool(mask_before[int(action_idx)])
        )
        idx = int(action_idx) if isinstance(action_idx, (int, np.integer)) else -1
        if valid:
            moved, newly_covered, delta_tv = self._apply_move(idx)
        else:
            moved, newly_covered, delta_tv = False, False, 0.0

        collision = not moved
        rc = self.reward_config
        r_area = float(rc["lambda_area"]) * (1.0 if newly_covered else 0.0)
        r_tv_i = (
            -float(rc["lambda_tv_i"]) * delta_tv / 2.0
            if newly_covered else 0.0
        )
        # Global TV term is disabled in the paper's best setting (lambda_tv_g=0).
        r_coll = float(rc["r_coll"]) if collision else 0.0
        r_const = float(rc["r_const"])
        reward = r_area + r_tv_i + r_coll + r_const
        self.episode_return += reward
        self.steps += 1

        if newly_covered:
            self.no_progress_steps = 0
        else:
            self.no_progress_steps += 1
        self.prev_action = idx if 0 <= idx < len(self.action_names) else None

        next_mask = self.action_mask(self.action_names)
        goal_reached = (
            self.goal_cells is not None and len(self.covered) >= self.goal_cells
        )
        no_valid = not bool(next_mask.any())
        terminated = bool(goal_reached or len(self.frontier) == 0 or no_valid)
        truncated = bool(
            (not terminated)
            and (
                self.no_progress_steps >= self.stagnation_tau
                or self.steps >= self.max_episode_steps
            )
        )
        maps, local = self.obs_builder.build(
            self.belief, self.covered, self.pos, self.frontier,
            self.prev_action, self.action_names, next_mask,
        )
        info = {
            "r_area": r_area,
            "r_tv_i": r_tv_i,
            "r_coll": r_coll,
            "r_const": r_const,
            "delta_tv": delta_tv,
            "newly_covered": 1 if newly_covered else 0,
            "collision": bool(collision),
            "frontier_count": len(self.frontier),
            "valid": bool(valid),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "goal_reached": bool(goal_reached),
            "steps": self.steps,
            "episode_return": float(self.episode_return),
        }
        if self.n_free is not None:
            info["coverage_frac"] = len(self.covered) / float(self.n_free)
        return maps, local, next_mask, float(reward), terminated, truncated, info
