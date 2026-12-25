"""Procedural training maps, curriculum, and Masked PPO trainer for CCPP."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .env_wrapper import (
    ALL_DIRS,
    GridEnvironment,
    GridRLEnv,
    PRIORITY,
    PRIORITY8,
)
from .models import SGCNN, SGCNNConfig, resolve_device, save_checkpoint


# ---------------------------------------------------------------------------
# Local copies of geometry helpers (kept independent of the notebook)
# ---------------------------------------------------------------------------
def find_free_start(grid: Sequence[Sequence[int]]) -> Tuple[int, int]:
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if v == 0:
                return (r, c)
    raise ValueError("map has no free cell")


def ensure_connected(grid: Sequence[Sequence[int]]) -> List[List[int]]:
    """Keep only the largest 4-connected free component."""
    rows, cols = len(grid), len(grid[0])
    out = [list(row) for row in grid]
    visited = set()
    best_comp: List[Tuple[int, int]] = []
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
                        if (0 <= nr < rows and 0 <= nc < cols and
                                out[nr][nc] == 0 and (nr, nc) not in visited):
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


# ---------------------------------------------------------------------------
# Curriculum specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageSpec:
    index: int
    rows_range: Tuple[int, int]
    cols_range: Tuple[int, int]
    mix: Tuple[Tuple[str, float], ...]
    goal_coverage: float
    step_budget: int


DEFAULT_CURRICULUM: List[StageSpec] = [
    StageSpec(
        index=0, rows_range=(9, 12), cols_range=(9, 12),
        mix=(("open_room", 1.0),), goal_coverage=0.90, step_budget=80_000,
    ),
    StageSpec(
        index=1, rows_range=(12, 16), cols_range=(12, 20),
        mix=(("open_room", 0.5), ("random_clusters", 0.5)),
        goal_coverage=0.95, step_budget=120_000,
    ),
    StageSpec(
        index=2, rows_range=(15, 20), cols_range=(20, 25),
        mix=(
            ("random_clusters", 0.4),
            ("procedural_floorplan", 0.4),
            ("random_aisles_pillars", 0.2),
        ),
        goal_coverage=0.97, step_budget=160_000,
    ),
    StageSpec(
        index=3, rows_range=(20, 25), cols_range=(30, 35),
        mix=(
            ("random_clusters", 0.4),
            ("procedural_floorplan", 0.4),
            ("random_aisles_pillars", 0.2),
        ),
        goal_coverage=0.99, step_budget=200_000,
    ),
    StageSpec(
        index=4, rows_range=(25, 30), cols_range=(40, 40),
        mix=(
            ("random_clusters", 0.5),
            ("procedural_floorplan", 0.3),
            ("random_aisles_pillars", 0.2),
        ),
        goal_coverage=0.99, step_budget=240_000,
    ),
]


# ---------------------------------------------------------------------------
# Procedural map generators (strictly disjoint from eval templates/seeds)
# ---------------------------------------------------------------------------
def _gen_open_room(rows: int, cols: int, rng: random.Random, stage: int) -> List[List[int]]:
    grid = [[0] * cols for _ in range(rows)]
    max_obs = 6 if stage == 0 else 4
    count = rng.randint(0, max_obs)
    placed = 0
    attempts = 0
    while placed < count and attempts < 500:
        attempts += 1
        r = rng.randrange(rows)
        c = rng.randrange(cols)
        if (r, c) == (0, 0) or grid[r][c] == 1:
            continue
        if any(
            0 <= r + dr < rows and 0 <= c + dc < cols and grid[r + dr][c + dc] == 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
        ):
            continue
        grid[r][c] = 1
        placed += 1
    return grid


def _gen_random_clusters(
    rows: int, cols: int, rng: random.Random, stage: int
) -> List[List[int]]:
    if stage <= 1:
        n_clusters = rng.randint(2, 4)
        cluster_total = rng.randint(10, 22)
        n_random = rng.randint(2, 5)
    elif stage == 2:
        n_clusters = rng.randint(3, 5)
        cluster_total = rng.randint(25, 42)
        n_random = rng.randint(4, 8)
    elif stage == 3:
        n_clusters = rng.randint(4, 6)
        cluster_total = rng.randint(50, 78)
        n_random = rng.randint(6, 10)
    else:
        n_clusters = rng.randint(5, 7)
        cluster_total = rng.randint(80, 115)
        n_random = rng.randint(8, 13)

    cluster_total = max(cluster_total, n_clusters)
    all_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) != (0, 0)]
    n_clusters = min(n_clusters, len(all_cells))
    seeds = rng.sample(all_cells, n_clusters)
    obstacles = set(seeds)
    clusters = [{s} for s in seeds]

    def neighbors4(cell: Tuple[int, int]):
        r, c = cell
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) != (0, 0):
                yield (nr, nc)

    remaining = cluster_total - n_clusters
    while remaining > 0:
        candidates = []
        for cid, cluster in enumerate(clusters):
            for cell in cluster:
                for nb in neighbors4(cell):
                    if nb in obstacles:
                        continue
                    touches_other = False
                    nr, nc = nb
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            q = (nr + dr, nc + dc)
                            if q in obstacles and q not in cluster:
                                touches_other = True
                                break
                        if touches_other:
                            break
                    if not touches_other:
                        candidates.append((cid, nb))
        if not candidates:
            break
        cid, new_cell = rng.choice(candidates)
        clusters[cid].add(new_cell)
        obstacles.add(new_cell)
        remaining -= 1

    # Isolated random obstacles, spaced away from existing obstacles.
    available = []
    for r in range(rows):
        for c in range(cols):
            if (r, c) == (0, 0) or (r, c) in obstacles:
                continue
            ok = True
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    if (r + dr, c + dc) in obstacles:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                available.append((r, c))
    if available:
        take = min(n_random, len(available))
        for cell in rng.sample(available, take):
            obstacles.add(cell)

    grid = [[0] * cols for _ in range(rows)]
    for r, c in obstacles:
        grid[r][c] = 1
    return grid


def _gen_procedural_floorplan(
    rows: int, cols: int, rng: random.Random, stage: int
) -> List[List[int]]:
    grid = [[0] * cols for _ in range(rows)]

    def pick_lines(limit: int, max_count: int, margin: int = 4, spacing: int = 4):
        if limit <= 2 * margin:
            return []
        chosen: List[int] = []
        candidates = list(range(margin, limit - margin))
        rng.shuffle(candidates)
        for p in candidates:
            if len(chosen) >= max_count:
                break
            if all(abs(p - q) >= spacing for q in chosen):
                chosen.append(p)
        return sorted(chosen)

    max_h = 3 if rows >= 16 else 2
    max_v = 3 if cols >= 16 else 2
    h_walls = pick_lines(rows, rng.randint(1, max_h), margin=3 if rows < 12 else 4)
    v_walls = pick_lines(cols, rng.randint(1, max_v), margin=3 if cols < 12 else 4)
    # Occasionally skip one wall entirely (random wall presence).
    if h_walls and rng.random() < 0.2:
        h_walls.pop(rng.randrange(len(h_walls)))
    if v_walls and rng.random() < 0.2:
        v_walls.pop(rng.randrange(len(v_walls)))

    for r in h_walls:
        for c in range(cols):
            grid[r][c] = 1
    for c in v_walls:
        for r in range(rows):
            grid[r][c] = 1

    # Door gaps carved after walls (guaranteed >= 1 cell, sometimes 2).
    for r in h_walls:
        n_doors = rng.randint(1, 2)
        cols_door = [rng.randint(1, cols - 2) for _ in range(n_doors)]
        for c in cols_door:
            width = rng.choice([1, 1, 2])
            for dc in range(width):
                cc = c + dc
                if 0 <= cc < cols:
                    grid[r][cc] = 0
    for c in v_walls:
        n_doors = rng.randint(1, 2)
        rows_door = [rng.randint(1, rows - 2) for _ in range(n_doors)]
        for r in rows_door:
            width = rng.choice([1, 1, 2])
            for dr in range(width):
                rr = r + dr
                if 0 <= rr < rows:
                    grid[rr][c] = 0

    # Optional removed wall segment.
    if (h_walls or v_walls) and rng.random() < 0.3:
        if h_walls and (not v_walls or rng.random() < 0.5):
            r = rng.choice(h_walls)
            length = rng.randint(2, 4)
            c0 = rng.randint(0, max(0, cols - length))
            for c in range(c0, min(cols, c0 + length)):
                grid[r][c] = 0
        elif v_walls:
            c = rng.choice(v_walls)
            length = rng.randint(2, 4)
            r0 = rng.randint(0, max(0, rows - length))
            for r in range(r0, min(rows, r0 + length)):
                grid[r][c] = 0

    # A few furniture/bench blocks inside free space.
    n_blocks = rng.randint(0, 3 if stage <= 3 else 4)
    for _ in range(n_blocks):
        bh = rng.choice([1, 2, 2])
        bw = rng.choice([2, 2, 3])
        if rows <= bh + 2 or cols <= bw + 2:
            continue
        r0 = rng.randint(2, rows - bh - 2)
        c0 = rng.randint(2, cols - bw - 2)
        if r0 <= 1 and c0 <= 1:
            continue
        cells = [(r0 + dr, c0 + dc) for dr in range(bh) for dc in range(bw)]
        if any((r, c) == (0, 0) for r, c in cells):
            continue
        for r, c in cells:
            grid[r][c] = 1
    return grid


def _gen_random_aisles_pillars(
    rows: int, cols: int, rng: random.Random, stage: int
) -> List[List[int]]:
    grid = [[0] * cols for _ in range(rows)]
    n_h = rng.randint(2, 5 if stage <= 2 else 7)
    n_v = rng.randint(2, 5 if stage <= 2 else 7)
    n_blocks = rng.randint(1, 3)
    n_pillars = rng.randint(3, 8)

    for _ in range(n_h):
        if cols < 8 or rows < 5:
            break
        r = rng.randint(2, rows - 3)
        max_len = min(9, cols - 4)
        length = rng.randint(3, max(3, max_len))
        c0 = rng.randint(1, cols - length - 1)
        for c in range(c0, c0 + length):
            grid[r][c] = 1
    for _ in range(n_v):
        if rows < 8 or cols < 5:
            break
        c = rng.randint(2, cols - 3)
        max_len = min(9, rows - 4)
        length = rng.randint(3, max(3, max_len))
        r0 = rng.randint(1, rows - length - 1)
        for r in range(r0, r0 + length):
            grid[r][c] = 1
    for _ in range(n_blocks):
        bh = rng.choice([2, 2, 3])
        bw = rng.choice([2, 3])
        if rows <= bh + 2 or cols <= bw + 2:
            continue
        r0 = rng.randint(1, rows - bh - 1)
        c0 = rng.randint(1, cols - bw - 1)
        for r in range(r0, r0 + bh):
            for c in range(c0, c0 + bw):
                grid[r][c] = 1
    placed = 0
    attempts = 0
    while placed < n_pillars and attempts < 300:
        attempts += 1
        r = rng.randint(1, rows - 2)
        c = rng.randint(1, cols - 2)
        if (r, c) == (0, 0) or grid[r][c] == 1:
            continue
        if any(
            grid[r + dr][c + dc] == 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if 0 <= r + dr < rows and 0 <= c + dc < cols
        ):
            continue
        grid[r][c] = 1
        placed += 1
    return grid


def generate_training_map(stage: int, seed: int) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Procedurally generate a training map strictly disjoint from eval maps."""
    if int(seed) < 100_000:
        raise ValueError(f"training seed must be >= 100_000, got {seed}")
    if 42 <= int(seed) <= 61:
        raise ValueError(f"eval seed {seed} is forbidden for training")
    if not (0 <= int(stage) < len(DEFAULT_CURRICULUM)):
        raise ValueError(f"unknown curriculum stage {stage}")
    spec = DEFAULT_CURRICULUM[stage]
    rng = random.Random(int(seed))

    # Weighted type selection.
    u = rng.random()
    acc = 0.0
    type_name = spec.mix[-1][0]
    for name, prob in spec.mix:
        acc += prob
        if u <= acc:
            type_name = name
            break
    rows = rng.randint(spec.rows_range[0], spec.rows_range[1])
    cols = rng.randint(spec.cols_range[0], spec.cols_range[1])

    grid = None
    for _attempt in range(6):
        if type_name == "open_room":
            grid = _gen_open_room(rows, cols, rng, stage)
        elif type_name == "random_clusters":
            grid = _gen_random_clusters(rows, cols, rng, stage)
        elif type_name == "procedural_floorplan":
            grid = _gen_procedural_floorplan(rows, cols, rng, stage)
        elif type_name == "random_aisles_pillars":
            grid = _gen_random_aisles_pillars(rows, cols, rng, stage)
        else:
            raise ValueError(f"unknown generator type {type_name}")
        grid[0][0] = 0
        grid = ensure_connected(grid)
        n_free = sum(1 for row in grid for v in row if v == 0)
        if n_free >= 20:
            break
    if grid is None:
        raise RuntimeError("map generation failed")
    n_free = sum(1 for row in grid for v in row if v == 0)
    if n_free < 20:
        # Deterministic fallback: open room with a handful of isolated obstacles.
        grid = [[0] * cols for _ in range(rows)]
        grid[0][0] = 0
        n_free = rows * cols
    start = find_free_start(grid)
    if grid[start[0]][start[1]] != 0:
        raise RuntimeError("start cell missing")
    meta = {
        "stage": int(stage),
        "seed": int(seed),
        "type": type_name,
        "rows": int(rows),
        "cols": int(cols),
        "n_free": int(n_free),
    }
    return grid, meta


# ---------------------------------------------------------------------------
# Vectorized environment wrapper (synchronous, auto-reset)
# ---------------------------------------------------------------------------
class VecRLEnv:
    def __init__(
        self,
        num_envs: int = 8,
        sense_radius: int = 2,
        diagonal: bool = True,
        obs_config: Optional[Mapping] = None,
        reward_config: Optional[Mapping] = None,
        seed: int = 0,
        use_multiprocessing: bool = False,
    ):
        self.num_envs = int(num_envs)
        self.sense_radius = int(sense_radius)
        self.diagonal = bool(diagonal)
        self.obs_config = obs_config
        self.reward_config = reward_config
        self.seed = int(seed)
        self.use_multiprocessing = bool(use_multiprocessing)
        if self.use_multiprocessing:
            warnings.warn("multiprocessing VecRLEnv not implemented; using synchronous mode")
        self.envs: List[Optional[GridRLEnv]] = [None] * self.num_envs
        self.metas: List[Optional[Dict[str, Any]]] = [None] * self.num_envs
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float64)
        self.episode_steps = np.zeros(self.num_envs, dtype=np.int64)
        self.completed_episodes: List[Dict[str, Any]] = []
        self.stage = 0
        self.stage_episode_counter = 0
        self._obs_maps: Optional[np.ndarray] = None
        self._obs_local: Optional[np.ndarray] = None
        self._masks: Optional[np.ndarray] = None
        self.reset()

    def _spawn(self, slot: int):
        seed = 100_000 + 10_000 * self.stage + self.stage_episode_counter
        self.stage_episode_counter += 1
        assert 100_000 <= seed and not (42 <= seed <= 61)
        grid, meta = generate_training_map(self.stage, seed)
        start = find_free_start(grid)
        env = GridEnvironment(grid, start)
        spec = DEFAULT_CURRICULUM[self.stage]
        rl_env = GridRLEnv(
            env,
            sense_radius=self.sense_radius,
            diagonal=self.diagonal,
            obs_config=self.obs_config,
            reward_config=self.reward_config,
            n_free=meta["n_free"],
            goal_coverage=spec.goal_coverage,
            seed=seed,
        )
        maps, local, mask = rl_env.reset()
        self.envs[slot] = rl_env
        self.metas[slot] = meta
        self.episode_returns[slot] = 0.0
        self.episode_steps[slot] = 0
        return maps, local, mask, meta

    def set_stage(self, stage: int):
        self.stage = int(stage)
        self.stage_episode_counter = 0
        self.reset()
        return self.current_obs()

    def reset(self):
        maps_l, local_l, mask_l = [], [], []
        for i in range(self.num_envs):
            m, l, mk, _ = self._spawn(i)
            maps_l.append(m)
            local_l.append(l)
            mask_l.append(mk)
        self._obs_maps = np.stack(maps_l, axis=0).astype(np.float32)
        self._obs_local = np.stack(local_l, axis=0).astype(np.float32)
        self._masks = np.stack(mask_l, axis=0).astype(bool)
        return self.current_obs()

    def current_obs(self):
        return self._obs_maps, self._obs_local, self._masks

    def step(self, actions: Sequence[int]):
        """Step all envs; returns next-state obs before any auto-reset.

        Done slots are recorded and auto-reset immediately; their fresh initial
        observation is available via ``current_obs()`` for the next rollout step.
        """
        N = self.num_envs
        next_maps, next_local, next_masks = [], [], []
        rewards = np.zeros(N, dtype=np.float32)
        terminated = np.zeros(N, dtype=bool)
        truncated = np.zeros(N, dtype=bool)
        infos: List[Dict[str, Any]] = []
        for i in range(N):
            rl_env = self.envs[i]
            assert rl_env is not None
            m, l, mk, r, term, trunc, info = rl_env.step(int(actions[i]))
            self.episode_returns[i] += r
            self.episode_steps[i] += 1
            next_maps.append(m)
            next_local.append(l)
            next_masks.append(mk)
            rewards[i] = r
            terminated[i] = term
            truncated[i] = trunc
            infos.append(info)
            if term or trunc:
                meta = self.metas[i]
                assert meta is not None
                n_free = max(1, int(meta["n_free"]))
                coverage = float(info.get("coverage_frac", len(rl_env.covered) / n_free))
                goal_cells = rl_env.goal_cells
                goal_reached = (
                    bool(len(rl_env.covered) >= goal_cells)
                    if goal_cells is not None else bool(term)
                )
                rec = {
                    "stage": int(self.stage),
                    "seed": int(meta["seed"]),
                    "type": meta["type"],
                    "rows": int(meta["rows"]),
                    "cols": int(meta["cols"]),
                    "n_free": int(meta["n_free"]),
                    "episode_return": float(self.episode_returns[i]),
                    "episode_steps": int(self.episode_steps[i]),
                    "coverage": coverage,
                    "goal_reached": bool(goal_reached),
                    "success": bool(goal_reached),
                    "terminated": bool(term),
                    "truncated": bool(trunc),
                    "goal_coverage": float(DEFAULT_CURRICULUM[self.stage].goal_coverage),
                }
                self.completed_episodes.append(rec)
                rm, rl, rmk, _ = self._spawn(i)
                assert self._obs_maps is not None and self._obs_local is not None and self._masks is not None
                self._obs_maps[i] = rm
                self._obs_local[i] = rl
                self._masks[i] = rmk
            else:
                assert self._obs_maps is not None and self._obs_local is not None and self._masks is not None
                self._obs_maps[i] = m
                self._obs_local[i] = l
                self._masks[i] = mk
        return (
            np.stack(next_maps, axis=0).astype(np.float32),
            np.stack(next_local, axis=0).astype(np.float32),
            np.stack(next_masks, axis=0).astype(bool),
            rewards,
            terminated,
            truncated,
            infos,
        )


# ---------------------------------------------------------------------------
# Masked PPO trainer
# ---------------------------------------------------------------------------
class MaskedPPOTrainer:
    def __init__(
        self,
        model: SGCNN,
        cfg: SGCNNConfig,
        vec_env: VecRLEnv,
        device: torch.device,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ppo_epochs: int = 4,
        minibatch_size: int = 64,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        lr_start: float = 3e-4,
        lr_end: float = 3e-5,
        rollout_steps: int = 128,
        total_timesteps: int = 800_000,
        seed: int = 0,
    ):
        self.model = model
        self.cfg = cfg
        self.vec_env = vec_env
        self.device = device
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_coef = float(clip_coef)
        self.ppo_epochs = int(ppo_epochs)
        self.minibatch_size = int(minibatch_size)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.lr_start = float(lr_start)
        self.lr_end = float(lr_end)
        self.rollout_steps = int(rollout_steps)
        self.total_timesteps = int(total_timesteps)
        self.seed = int(seed)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr_start, betas=(0.9, 0.999),
            eps=1e-5, weight_decay=0.0,
        )
        self.rng = np.random.RandomState(seed)
        self._alloc_buffers()

    def _alloc_buffers(self):
        m, l, _ = self.vec_env.current_obs()
        N = self.vec_env.num_envs
        T = self.rollout_steps
        A = self.cfg.action_dim
        self.rb_maps = np.zeros((T, N) + m.shape[1:], dtype=np.float32)
        self.rb_local = np.zeros((T, N, l.shape[1]), dtype=np.float32)
        self.rb_masks = np.zeros((T, N, A), dtype=bool)
        self.rb_actions = np.zeros((T, N), dtype=np.int64)
        self.rb_old_logp = np.zeros((T, N), dtype=np.float32)
        self.rb_values = np.zeros((T, N), dtype=np.float32)
        self.rb_rewards = np.zeros((T, N), dtype=np.float32)
        self.rb_terminated = np.zeros((T, N), dtype=bool)
        self.rb_truncated = np.zeros((T, N), dtype=bool)
        self.rb_bootstrap = np.zeros((T, N), dtype=np.float32)

    @staticmethod
    def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
        safe = mask.clone()
        no_valid = ~safe.any(dim=-1)
        if no_valid.any():
            safe[no_valid, 0] = True
        return safe

    def collect_rollout(self):
        self.model.eval()
        T = self.rollout_steps
        N = self.vec_env.num_envs
        current_maps, current_local, current_masks = self.vec_env.current_obs()
        with torch.no_grad():
            for t in range(T):
                self.rb_maps[t] = current_maps
                self.rb_local[t] = current_local
                self.rb_masks[t] = current_masks
                maps_t = torch.from_numpy(current_maps).to(self.device)
                local_t = torch.from_numpy(current_local).to(self.device)
                mask_t = torch.from_numpy(current_masks).to(self.device)
                logits, values = self.model(maps_t, local_t)
                safe_mask = self._safe_mask(mask_t)
                masked_logits = logits.masked_fill(~safe_mask, -1e9)
                dist = torch.distributions.Categorical(logits=masked_logits)
                actions = dist.sample()
                old_logp = dist.log_prob(actions)
                self.rb_actions[t] = actions.detach().cpu().numpy()
                self.rb_old_logp[t] = old_logp.detach().cpu().numpy()
                self.rb_values[t] = values.detach().cpu().numpy()

                actions_list = actions.detach().cpu().numpy().tolist()
                (next_maps, next_local, next_masks, rewards,
                 terminated, truncated, infos) = self.vec_env.step(actions_list)
                self.rb_rewards[t] = rewards
                self.rb_terminated[t] = terminated
                self.rb_truncated[t] = truncated

                boot = np.zeros(N, dtype=np.float32)
                trunc_only = truncated & ~terminated
                if trunc_only.any():
                    idx = np.where(trunc_only)[0]
                    tm = torch.from_numpy(next_maps[idx]).to(self.device)
                    tl = torch.from_numpy(next_local[idx]).to(self.device)
                    _, tv = self.model(tm, tl)
                    boot[idx] = tv.detach().cpu().numpy()
                self.rb_bootstrap[t] = boot

                current_maps, current_local, current_masks = self.vec_env.current_obs()

            # Value of final state for non-done envs at last rollout step.
            final_maps, final_local, _ = self.vec_env.current_obs()
            fm = torch.from_numpy(final_maps).to(self.device)
            fl = torch.from_numpy(final_local).to(self.device)
            _, final_values = self.model(fm, fl)
            final_values_np = final_values.detach().cpu().numpy().reshape(-1)

        return self._compute_gae(final_values_np)

    def _compute_gae(self, final_values: np.ndarray):
        T = self.rollout_steps
        N = self.vec_env.num_envs
        values = self.rb_values
        advantages = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            done_t = self.rb_terminated[t] | self.rb_truncated[t]
            if t == T - 1:
                v_next = final_values.astype(np.float32)
            else:
                v_next = values[t + 1]
            v_next = np.where(done_t, self.rb_bootstrap[t], v_next)
            delta = self.rb_rewards[t] + self.gamma * v_next - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * np.where(
                done_t, 0.0, last_gae
            )
            advantages[t] = last_gae.astype(np.float32)
        returns = advantages + values
        return advantages, returns

    def update(self, rollout_data, progress: float) -> Dict[str, float]:
        advantages, returns = rollout_data
        T = self.rollout_steps
        N = self.vec_env.num_envs
        total = T * N
        A = self.cfg.action_dim

        lr = self.lr_start + (self.lr_end - self.lr_start) * min(1.0, max(0.0, progress))
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        maps_flat = self.rb_maps.reshape((total,) + self.rb_maps.shape[2:])
        local_flat = self.rb_local.reshape(total, self.rb_local.shape[-1])
        masks_flat = self.rb_masks.reshape(total, A)
        actions_flat = self.rb_actions.reshape(total)
        old_logp_flat = self.rb_old_logp.reshape(total)
        adv_flat = advantages.reshape(total)
        returns_flat = returns.reshape(total)

        self.model.train()
        stats = {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "approx_kl": 0.0, "clipfrac": 0.0, "n_minibatches": 0,
        }
        indices = np.arange(total)
        for _epoch in range(self.ppo_epochs):
            self.rng.shuffle(indices)
            for start in range(0, total, self.minibatch_size):
                mb = indices[start:start + self.minibatch_size]
                if len(mb) == 0:
                    continue
                maps_t = torch.from_numpy(maps_flat[mb]).to(self.device)
                local_t = torch.from_numpy(local_flat[mb]).to(self.device)
                mask_t = torch.from_numpy(masks_flat[mb]).to(self.device)
                act_t = torch.from_numpy(actions_flat[mb].astype(np.int64)).to(self.device)
                oldlp_t = torch.from_numpy(old_logp_flat[mb]).to(self.device)
                adv_mb = adv_flat[mb].astype(np.float32)
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                adv_t = torch.from_numpy(adv_mb).to(self.device)
                ret_t = torch.from_numpy(returns_flat[mb].astype(np.float32)).to(self.device)

                logits, values = self.model(maps_t, local_t)
                safe_mask = self._safe_mask(mask_t)
                masked_logits = logits.masked_fill(~safe_mask, -1e9)
                dist = torch.distributions.Categorical(logits=masked_logits)
                new_logp = dist.log_prob(act_t)
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_logp - oldlp_t)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * adv_t
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(values, ret_t)
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((oldlp_t - new_logp) ** 2).mean() * 0.5
                    clipfrac = ((ratio - 1.0).abs() > self.clip_coef).float().mean()
                stats["policy_loss"] += float(policy_loss.item())
                stats["value_loss"] += float(value_loss.item())
                stats["entropy"] += float(entropy.item())
                stats["approx_kl"] += float(approx_kl.item())
                stats["clipfrac"] += float(clipfrac.item())
                stats["n_minibatches"] += 1
        nb = max(1, stats["n_minibatches"])
        out_stats = {k: (v / nb if k != "n_minibatches" else v) for k, v in stats.items()}
        out_stats["lr"] = lr
        return out_stats


# ---------------------------------------------------------------------------
# Driver / CLI
# ---------------------------------------------------------------------------
def _scaled_stage_budgets(total_timesteps: int) -> List[int]:
    total_orig = sum(s.step_budget for s in DEFAULT_CURRICULUM)
    budgets: List[int] = []
    allocated = 0
    for i, spec in enumerate(DEFAULT_CURRICULUM):
        if i == len(DEFAULT_CURRICULUM) - 1:
            b = max(0, total_timesteps - allocated)
        else:
            b = int(round(spec.step_budget / total_orig * total_timesteps))
            allocated += b
        budgets.append(b)
    return budgets


def default_output_paths(
    sense_radius: int, diagonal: bool = True
) -> Tuple[str, str]:
    """Default checkpoint and log JSONL paths inside the package directory."""
    suffix = "diag" if diagonal else "ortho"
    base = Path(__file__).resolve().parent
    return (
        str(base / "checkpoints" / f"ppo_r{int(sense_radius)}_{suffix}.pt"),
        str(base / "logs" / f"train_r{int(sense_radius)}_{suffix}.jsonl"),
    )


def train(args: argparse.Namespace) -> Dict[str, Any]:
    sense_radius = int(getattr(args, "sense_radius", 2))
    diagonal = bool(getattr(args, "diagonal", True))
    total_timesteps = int(getattr(args, "total_timesteps", 800_000))
    seed = int(getattr(args, "seed", 0))
    num_envs = int(getattr(args, "num_envs", 8))
    rollout_steps = int(getattr(args, "rollout_steps", 128))
    threads = int(getattr(args, "threads", 2))
    device = resolve_device(getattr(args, "device", "auto"))
    if getattr(args, "out", None) is None or getattr(args, "log_json", None) is None:
        default_out, default_log = default_output_paths(sense_radius, diagonal)
        if getattr(args, "out", None) is None:
            args.out = default_out
        if getattr(args, "log_json", None) is None:
            args.log_json = default_log

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.set_num_threads(max(1, threads))
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    action_names = list(PRIORITY8 if diagonal else PRIORITY)
    cfg = SGCNNConfig(
        m=4, scale_factor=2, patch_size=15, in_channels=4,
        conv_channels=(16, 24, 24, 16), map_hidden=128, local_dim=48,
        local_hidden=128, fusion_hidden=256,
        action_dim=len(action_names), diagonal=diagonal,
        sense_radius=sense_radius, escape_steps=int(getattr(args, "escape_steps", 0)),
    )
    model = SGCNN(cfg).to(device)
    vec_env = VecRLEnv(
        num_envs=num_envs, sense_radius=sense_radius, diagonal=diagonal,
        seed=seed,
    )
    trainer = MaskedPPOTrainer(
        model=model, cfg=cfg, vec_env=vec_env, device=device,
        gamma=0.99, gae_lambda=0.95, clip_coef=0.2,
        ppo_epochs=int(getattr(args, "ppo_epochs", 4)),
        minibatch_size=int(getattr(args, "minibatch_size", 64)), value_coef=0.5,
        entropy_coef=float(getattr(args, "entropy_coef", 0.01)),
        max_grad_norm=0.5, lr_start=float(getattr(args, "lr_start", 3e-4)),
        lr_end=float(getattr(args, "lr_end", 3e-5)),
        rollout_steps=rollout_steps, total_timesteps=total_timesteps, seed=seed,
    )

    out_path = Path(args.out)
    log_path = Path(args.log_json) if args.log_json else (
        Path(__file__).resolve().parent / "logs"
        / f"train_r{sense_radius}_{'diag' if diagonal else 'ortho'}.jsonl"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    budgets = _scaled_stage_budgets(total_timesteps)
    stage = 0
    vec_env.set_stage(stage)
    stage_start_ep_idx = len(vec_env.completed_episodes)
    stage_steps = 0
    global_env_steps = 0
    update_idx = 0
    t_start = time.perf_counter()
    history: List[Dict[str, Any]] = []
    log_every = max(1, int(getattr(args, "log_every", 5)))
    save_every = int(getattr(args, "save_every", 0))
    last_stage_change_time = t_start
    print(
        f"[train] r={sense_radius} diagonal={diagonal} device={device} "
        f"total_timesteps={total_timesteps} num_envs={num_envs} "
        f"rollout_steps={rollout_steps} minibatch={trainer.minibatch_size} "
        f"threads={threads} out={out_path} log={log_path}",
        flush=True,
    )
    print(f"[train] stage budgets (scaled) = {budgets}", flush=True)

    while global_env_steps < total_timesteps:
        rollout_data = trainer.collect_rollout()
        transitions = rollout_steps * num_envs
        global_env_steps += transitions
        stage_steps += transitions
        update_idx += 1
        progress = global_env_steps / float(max(1, total_timesteps))
        update_stats = trainer.update(rollout_data, progress=progress)

        # Stage progression.
        stage_eps = vec_env.completed_episodes[stage_start_ep_idx:]
        success_window = [e["success"] for e in stage_eps[-20:]]
        early_advance = (
            len(stage_eps) >= 20
            and len(success_window) == 20
            and float(np.mean(success_window)) >= 0.70
        )
        budget_reached = stage_steps >= budgets[stage]
        if stage < len(DEFAULT_CURRICULUM) - 1 and (early_advance or budget_reached):
            reason = "success" if early_advance else "budget"
            window_success = (
                float(np.mean(success_window)) if success_window else float("nan")
            )
            print(
                f"[train] stage {stage} -> {stage + 1} at step {global_env_steps} "
                f"({reason}, episodes={len(stage_eps)}, "
                f"success={window_success:.3f})",
                flush=True,
            )
            stage += 1
            vec_env.set_stage(stage)
            stage_start_ep_idx = len(vec_env.completed_episodes)
            stage_steps = 0
            last_stage_change_time = time.perf_counter()

        recent = vec_env.completed_episodes[-20:]
        if recent:
            mean_ep_reward = float(np.mean([e["episode_return"] for e in recent]))
            mean_cov = float(np.mean([e["coverage"] for e in recent]))
            mean_steps = float(np.mean([e["episode_steps"] for e in recent]))
            success_rate = float(np.mean([e["success"] for e in recent]))
        else:
            mean_ep_reward = mean_cov = mean_steps = success_rate = float("nan")
        elapsed = time.perf_counter() - t_start
        rec = {
            "update": update_idx,
            "env_steps": global_env_steps,
            "stage": stage,
            "stage_steps": stage_steps,
            "mean_episode_reward": mean_ep_reward,
            "mean_coverage": mean_cov,
            "mean_episode_steps": mean_steps,
            "success_rate": success_rate,
            "episodes_completed": len(vec_env.completed_episodes),
            "entropy": update_stats["entropy"],
            "approx_kl": update_stats["approx_kl"],
            "clipfrac": update_stats["clipfrac"],
            "policy_loss": update_stats["policy_loss"],
            "value_loss": update_stats["value_loss"],
            "lr": update_stats["lr"],
            "wall_time_s": elapsed,
        }
        history.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if update_idx % log_every == 0 or update_idx == 1:
            print(
                f"[train] upd={update_idx:4d} steps={global_env_steps:7d} "
                f"stage={stage} eps={rec['episodes_completed']:4d} "
                f"rew={mean_ep_reward:7.2f} cov={mean_cov*100:5.1f}% "
                f"succ={success_rate:4.2f} ent={update_stats['entropy']:.3f} "
                f"kl={update_stats['approx_kl']:.4f} vloss={update_stats['value_loss']:.3f} "
                f"wall={elapsed:6.1f}s",
                flush=True,
            )
        if save_every > 0 and update_idx % save_every == 0:
            extra = {
                "sense_radius": sense_radius,
                "trained_sense_radius": sense_radius,
                "action_names": action_names,
                "escape_steps": int(getattr(args, "escape_steps", 0)),
                "total_timesteps": total_timesteps,
                "env_steps_completed": global_env_steps,
                "stage": stage,
                "seed": seed,
            }
            save_checkpoint(out_path, model, cfg, extra)

    elapsed = time.perf_counter() - t_start
    extra = {
        "sense_radius": sense_radius,
        "trained_sense_radius": sense_radius,
        "action_names": action_names,
        "escape_steps": int(getattr(args, "escape_steps", 0)),
        "total_timesteps": total_timesteps,
        "env_steps_completed": global_env_steps,
        "final_stage": stage,
        "seed": seed,
        "training_wall_time_s": elapsed,
    }
    save_checkpoint(out_path, model, cfg, extra)
    summary = {
        "config": cfg.to_dict(),
        "extra": extra,
        "total_env_steps": global_env_steps,
        "updates": update_idx,
        "wall_time_s": elapsed,
        "episodes_completed": len(vec_env.completed_episodes),
        "log_path": str(log_path),
        "checkpoint": str(out_path),
        "device": str(device),
    }
    summary_path = log_path.with_suffix(".summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[train] done steps={global_env_steps} updates={update_idx} "
        f"episodes={len(vec_env.completed_episodes)} wall={elapsed:.1f}s "
        f"checkpoint={out_path}",
        flush=True,
    )
    return summary


def train_agent(
    sense_radius: int = 2,
    diagonal: bool = True,
    total_timesteps: int = 800_000,
    out: Optional[str] = None,
    log_json: Optional[str] = None,
    num_envs: int = 8,
    rollout_steps: int = 128,
    minibatch_size: int = 64,
    ppo_epochs: int = 4,
    entropy_coef: float = 0.01,
    lr_start: float = 3e-4,
    lr_end: float = 3e-5,
    threads: int = 2,
    seed: int = 0,
    device: str = "auto",
    escape_steps: int = 0,
    log_every: int = 5,
    save_every: int = 0,
) -> Dict[str, Any]:
    """Callable PPO training API for notebooks / Colab.

    Trains a fresh Masked-PPO SGCNN policy on procedurally generated training
    maps (seeds >= 100_000, disjoint from eval seeds 42..61 and the 5 indoor
    maps), saves the checkpoint and JSONL log, and returns a summary dict.

    Defaults match the CLI and ``SPEC.md``. ``out``/``log_json`` default to
    ``rl_ccpp/checkpoints/ppo_r{sense_radius}_{diag|ortho}.pt`` and
    ``rl_ccpp/logs/train_r{sense_radius}_{diag|ortho}.jsonl``.
    """
    args = argparse.Namespace(
        sense_radius=int(sense_radius),
        diagonal=bool(diagonal),
        total_timesteps=int(total_timesteps),
        out=out,
        log_json=log_json,
        num_envs=int(num_envs),
        rollout_steps=int(rollout_steps),
        minibatch_size=int(minibatch_size),
        ppo_epochs=int(ppo_epochs),
        entropy_coef=float(entropy_coef),
        lr_start=float(lr_start),
        lr_end=float(lr_end),
        threads=int(threads),
        seed=int(seed),
        device=str(device),
        escape_steps=int(escape_steps),
        log_every=int(log_every),
        save_every=int(save_every),
    )
    return train(args)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Masked PPO SGCNN for Grid CCPP")
    p.add_argument("--sense-radius", type=int, default=2, choices=[2, 5])
    p.add_argument("--diagonal", action="store_true",
                   help="use 8-direction diagonal actions (default: orthogonal only)")
    p.add_argument("--total-timesteps", type=int, default=800_000)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--log-json", type=str, default=None)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--lr-start", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--escape-steps", type=int, default=0,
                   help="stored in checkpoint config (pure RL training uses 0)")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=0)
    return p


def main(argv: Optional[Sequence[str]] = None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.out is None or args.log_json is None:
        default_out, default_log = default_output_paths(
            int(args.sense_radius), bool(args.diagonal)
        )
        if args.out is None:
            args.out = default_out
        if args.log_json is None:
            args.log_json = default_log
    train(args)


if __name__ == "__main__":
    main()
