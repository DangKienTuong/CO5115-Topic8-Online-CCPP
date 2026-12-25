"""RLRobot public agent contract and optional honest stagnation escape."""

from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from .env_wrapper import (
    ALL_DIRS,
    COVERED,
    FREE,
    OBSTACLE,
    PRIORITY,
    PRIORITY8,
    ActionMask,
    ObsBuilder,
)
from .models import SGCNN, SGCNNConfig, load_checkpoint, resolve_device


def _passable(belief: Dict[Tuple[int, int], str], covered: Set[Tuple[int, int]],
              cell: Tuple[int, int]) -> bool:
    return belief.get(cell) in (FREE, COVERED) or cell in covered


def _can_move(
    belief: Dict[Tuple[int, int], str],
    covered: Set[Tuple[int, int]],
    cell: Tuple[int, int],
    direction: str,
) -> bool:
    dx, dy = ALL_DIRS[direction]
    if not _passable(belief, covered, (cell[0] + dx, cell[1] + dy)):
        return False
    if dx != 0 and dy != 0:
        return (
            _passable(belief, covered, (cell[0] + dx, cell[1]))
            and _passable(belief, covered, (cell[0], cell[1] + dy))
        )
    return True


def astar_to_nearest_frontier(
    belief: Dict[Tuple[int, int], str],
    covered: Set[Tuple[int, int]],
    pos: Tuple[int, int],
    frontier: Set[Tuple[int, int]],
    action_names: Sequence[str],
    diagonal: bool,
) -> Optional[List[str]]:
    """Shortest path (list of direction names) to nearest reachable frontier.

    Operates only on robot-maintained belief/covered/frontier. Returns None if
    no reachable frontier exists.
    """
    if not frontier or pos in frontier:
        return []
    frontier_list = list(frontier)

    if diagonal:
        def heuristic(cell: Tuple[int, int]) -> float:
            best = float("inf")
            cx, cy = cell
            for fx, fy in frontier_list:
                dx = abs(cx - fx)
                dy = abs(cy - fy)
                h = (dx + dy) + (math.sqrt(2.0) - 2.0) * min(dx, dy)
                if h < best:
                    best = h
            return best
    else:
        def heuristic(cell: Tuple[int, int]) -> float:
            best = float("inf")
            cx, cy = cell
            for fx, fy in frontier_list:
                h = abs(cx - fx) + abs(cy - fy)
                if h < best:
                    best = h
            return best

    start = pos
    start_h = heuristic(start)
    # Heap entries: (f, g, action_priority_index, x, y)
    heap = [(start_h, 0.0, -1, start[0], start[1])]
    g_score = {start: 0.0}
    parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], str]] = {}
    closed: Set[Tuple[int, int]] = set()

    while heap:
        f, g, _, x, y = heapq.heappop(heap)
        cur = (x, y)
        if cur in closed:
            continue
        if g > g_score.get(cur, float("inf")) + 1e-12:
            continue
        if cur in frontier:
            actions: List[str] = []
            node = cur
            while node != start:
                prev, act = parent[node]
                actions.append(act)
                node = prev
            actions.reverse()
            return actions
        closed.add(cur)
        for idx, direction in enumerate(action_names):
            if not _can_move(belief, covered, cur, direction):
                continue
            dx, dy = ALL_DIRS[direction]
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in closed:
                continue
            step_cost = math.sqrt(2.0) if (dx != 0 and dy != 0) else 1.0
            ng = g + step_cost
            # deterministic tie-break: cost, then action priority, then coords
            if ng < g_score.get(nb, float("inf")) - 1e-12:
                g_score[nb] = ng
                parent[nb] = (cur, direction)
                heapq.heappush(
                    heap,
                    (ng + heuristic(nb), ng, idx, nb[0], nb[1]),
                )
    return None


class RLRobot:
    """Pure-RL coverage robot using SGCNN with masked deterministic argmax.

    Only allowed environment interactions: ``env.sense(radius, line_of_sight=True)``
    and ``env.move(direction)``.
    """

    def __init__(
        self,
        env,
        sense_radius: int = 2,
        diagonal: bool = True,
        model_path: Optional[str] = None,
        device: str = "auto",
        *,
        escape_steps: Optional[int] = None,
    ):
        self.env = env
        self.radius = int(sense_radius)
        self.sense_radius = int(sense_radius)
        self.diagonal = bool(diagonal)
        self.action_names = list(PRIORITY8 if self.diagonal else PRIORITY)
        if model_path is None:
            suffix = "diag" if self.diagonal else "ortho"
            model_path = (
                Path(__file__).resolve().parent / "checkpoints"
                / f"ppo_r{self.radius}_{suffix}.pt"
            )
        self.model_path = str(model_path)
        self.device = resolve_device(device)

        model, cfg, payload = load_checkpoint(self.model_path, map_location="cpu")
        config = dict(payload.get("config", {}))

        # Validate compatibility rather than silently mixing checkpoints.
        if config.get("model_type", "SGCNN") != "SGCNN":
            raise ValueError(f"unsupported model_type: {config.get('model_type')}")
        cfg_diag = bool(config.get("diagonal", cfg.diagonal))
        if cfg_diag != self.diagonal:
            raise ValueError(
                f"checkpoint diagonal={cfg_diag} != requested diagonal={self.diagonal}"
            )
        ckpt_radius = config.get(
            "sense_radius", config.get("trained_sense_radius", cfg.sense_radius)
        )
        if ckpt_radius is None or int(ckpt_radius) != self.radius:
            raise ValueError(
                f"checkpoint sense_radius={ckpt_radius} != requested sense_radius={self.radius}"
            )
        ckpt_actions = list(
            config.get("action_names", PRIORITY8 if cfg_diag else PRIORITY)
        )
        if ckpt_actions != self.action_names:
            raise ValueError(
                f"checkpoint action_names={ckpt_actions} != expected {self.action_names}"
            )
        self.m = int(config.get("m", cfg.m))
        self.scale_factor = int(config.get("scale_factor", cfg.scale_factor))
        self.patch_size = int(config.get("patch_size", cfg.patch_size))
        self.channels_per_scale = int(config.get("channels_per_scale", cfg.in_channels))
        self.local_dim = int(config.get("local_dim", cfg.local_dim))
        if self.channels_per_scale != 4:
            raise ValueError("ObsBuilder requires channels_per_scale == 4")
        if self.local_dim != 48:
            raise ValueError("SGCNN/RLRobot requires local_dim == 48")
        if int(cfg.action_dim) != len(self.action_names):
            raise ValueError(
                f"checkpoint action_dim={cfg.action_dim} != {len(self.action_names)}"
            )

        cfg_escape = int(config.get("escape_steps", getattr(cfg, "escape_steps", 0)))
        self.escape_steps = int(cfg_escape if escape_steps is None else escape_steps)
        self.checkpoint_config = config

        self.model = model.to(self.device)
        self.model.eval()
        self.obs_builder = ObsBuilder(
            {
                "m": self.m,
                "scale_factor": self.scale_factor,
                "patch_size": self.patch_size,
                "channels_per_scale": self.channels_per_scale,
            }
        )

        # Robot-maintained state (zero ground-truth leakage).
        self.pos: Tuple[int, int] = (0, 0)
        self.belief: Dict[Tuple[int, int], str] = {(0, 0): COVERED}
        self.covered: Set[Tuple[int, int]] = {(0, 0)}
        self.frontier: Set[Tuple[int, int]] = set()
        self.trail: List[Tuple[int, int]] = [(0, 0)]
        self.path_length: float = 0.0
        self.no_progress_steps: int = 0
        self.prev_action: Optional[int] = None
        self._escape_plan: List[str] = []
        self._escape_disabled = False

        self._sense()
        self.frontier = self._recompute_frontier()
        self.valid_mask = self.action_mask()

    def __repr__(self) -> str:
        return (
            f"RLRobot(sense_radius={self.radius}, diagonal={self.diagonal}, "
            f"escape_steps={self.escape_steps}, model_path={self.model_path!r}, "
            f"device={str(self.device)!r})"
        )

    # ------------------------------------------------------------------
    # belief / frontier / mask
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
            elif state == ".":
                self.belief[cell] = FREE
                x, y = cell
                if any(((x + ax, y + ay) in self.covered)
                       for ax, ay in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                    self.frontier.add(cell)
            elif state == "#":
                self.belief[cell] = OBSTACLE
                self.frontier.discard(cell)
            # "c", "?" and any unexpected states are ignored (never coverage)

    def _add_frontier_neighbors_of(self, cell: Tuple[int, int]) -> None:
        x, y = cell
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (x + dx, y + dy)
            if self.belief.get(nb) == FREE and nb not in self.covered:
                self.frontier.add(nb)

    def action_mask(self) -> np.ndarray:
        return ActionMask.action_mask(
            self.belief, self.covered, self.pos, self.action_names
        )

    # ------------------------------------------------------------------
    # motion
    # ------------------------------------------------------------------
    def _apply_move(self, direction: str) -> Tuple[bool, bool]:
        dx, dy = ALL_DIRS[direction]
        if not self.env.move(direction):
            self.no_progress_steps += 1
            return False, False
        x, y = self.pos
        new_pos = (x + dx, y + dy)
        self.pos = new_pos
        self.trail.append(new_pos)
        self.path_length += math.hypot(dx, dy)
        newly_covered = new_pos not in self.covered
        if newly_covered:
            self.covered.add(new_pos)
        self.belief[new_pos] = COVERED
        self.frontier.discard(new_pos)
        self._add_frontier_neighbors_of(new_pos)
        self._sense()
        if newly_covered:
            self.no_progress_steps = 0
        else:
            self.no_progress_steps += 1
        return True, newly_covered

    # ------------------------------------------------------------------
    # policy / escape
    # ------------------------------------------------------------------
    def _policy_action(self, mask: np.ndarray) -> int:
        maps, local = self.obs_builder.build(
            self.belief, self.covered, self.pos, self.frontier,
            self.prev_action, self.action_names, mask,
        )
        maps_t = torch.from_numpy(maps).unsqueeze(0).to(self.device)
        local_t = torch.from_numpy(local).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, _ = self.model(maps_t, local_t)
        logits_cpu = logits[0].detach().to("cpu").to(torch.float32).clone()
        if not mask.any():
            return 0
        logits_cpu[~torch.from_numpy(mask)] = -1e9
        return int(torch.argmax(logits_cpu).item())

    def _escape_direction(self, mask: np.ndarray) -> Optional[str]:
        if self._escape_disabled:
            return None
        # Follow cached plan while legal; otherwise replan.
        while self._escape_plan:
            d = self._escape_plan[0]
            if d not in self.action_names:
                self._escape_plan.clear()
                break
            idx = self.action_names.index(d)
            if not mask[idx]:
                self._escape_plan.clear()
                break
            self._escape_plan.pop(0)
            return d
        plan = astar_to_nearest_frontier(
            self.belief, self.covered, self.pos, self.frontier,
            self.action_names, self.diagonal,
        )
        if not plan:
            if plan is None:
                self._escape_disabled = True
            return None
        self._escape_plan = plan[1:]
        return plan[0]

    def run(self, max_steps: int = 100000) -> bool:
        steps = 0
        while steps < max_steps:
            if len(self.frontier) == 0:
                return True
            mask = self.action_mask()
            if not bool(mask.any()):
                return False
            action_idx: Optional[int] = None
            direction: Optional[str] = None

            use_escape = (
                self.escape_steps > 0
                and not self._escape_disabled
                and self.no_progress_steps >= self.escape_steps
                and len(self.frontier) > 0
            )
            if use_escape:
                direction = self._escape_direction(mask)
                if direction is not None:
                    action_idx = self.action_names.index(direction)

            if direction is None:
                action_idx = self._policy_action(mask)
                direction = self.action_names[action_idx]

            moved, newly_covered = self._apply_move(direction)
            self.prev_action = (
                action_idx if action_idx is not None and 0 <= action_idx < len(self.action_names)
                else None
            )
            steps += 1
            if newly_covered and self.escape_steps > 0:
                self._escape_plan.clear()
            if not moved:
                # Masked actions should never collide; guard anyway.
                continue
        return False
