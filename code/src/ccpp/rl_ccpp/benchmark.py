"""Reproducible RL benchmark helpers mirroring notebook metric definitions."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agent import RLRobot
from .env_wrapper import GridEnvironment


def find_free_start(grid: Sequence[Sequence[int]]) -> Tuple[int, int]:
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if v == 0:
                return (r, c)
    raise ValueError("map has no free cell")


def trail_to_cells(trail, start):
    return [(start[0] + y, start[1] + x) for x, y in trail]


def compute_metrics(grid, start, trail, elapsed_sec):
    """Exact notebook metric definitions (traversal coverage)."""
    cells = trail_to_cells(trail, start)
    free_cells = sum(1 for row in grid for v in row if v == 0)

    visited_counts: Dict[Tuple[int, int], int] = {}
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


def run_rl_suite(
    maps,
    sense_radius: int = 2,
    model_path: Optional[str] = None,
    diagonal: bool = True,
    max_steps: int = 100000,
    device: str = "auto",
    escape_steps: Optional[int] = None,
):
    results: List[Dict[str, Any]] = []
    trails: Dict[str, Any] = {}
    for name, grid in maps:
        start = find_free_start(grid)
        env = GridEnvironment(grid, start=start)
        robot = RLRobot(
            env,
            sense_radius=sense_radius,
            diagonal=diagonal,
            model_path=model_path,
            device=device,
            escape_steps=escape_steps,
        )
        t0 = time.perf_counter()
        ok = robot.run(max_steps=max_steps)
        dt = time.perf_counter() - t0
        m = compute_metrics(grid, start, robot.trail, dt)
        m["name"] = name
        m["ok"] = bool(ok)
        m["path_length_robot"] = float(robot.path_length)
        m["escape_steps"] = int(robot.escape_steps)
        results.append(m)
        trails[name] = (grid, start, robot.trail)
    return results, trails


def print_summary(label: str, results) -> None:
    print(f"\n{label}")
    print(
        f"{'Map':18s} {'Cov(%)':>8s} {'Length':>8s} {'Overlap(%)':>11s} "
        f"{'Turns':>7s} {'ms/step':>9s}"
    )
    for r in results:
        print(
            f"{r['name']:18s} {r['coverage_pct']:8.2f} {r['path_length']:8.1f} "
            f"{r['overlap_pct']:11.2f} {r['num_turns']:7d} "
            f"{r['time_per_step_ms']:9.3f}"
        )
    n = max(1, len(results))
    print(
        f"{'MEAN':18s} {sum(r['coverage_pct'] for r in results)/n:8.2f} "
        f"{sum(r['path_length'] for r in results)/n:8.1f} "
        f"{sum(r['overlap_pct'] for r in results)/n:11.2f} "
        f"{sum(r['num_turns'] for r in results)/n:7.1f} "
        f"{sum(r['time_per_step_ms'] for r in results)/n:9.3f}"
    )
