"""Statistical tests, Held-Karp exact open-path DP solver, and log-log scaling utilities."""

from __future__ import annotations

import heapq
import math
from typing import Iterable, Sequence

import numpy as np


def compute_stats(values: Sequence[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _exact_wilcoxon_p(w_obs: float, n: int) -> float:
    total_sum = n * (n + 1) // 2
    dp = [0] * (total_sum + 1)
    dp[0] = 1
    for rank in range(1, n + 1):
        for s in range(total_sum, rank - 1, -1):
            dp[s] += dp[s - rank]
    tail = min(int(round(w_obs)), total_sum - int(round(w_obs)))
    cdf = sum(dp[: tail + 1]) / (2 ** n)
    return min(1.0, 2.0 * cdf)


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> dict:
    diffs = [float(a - b) for a, b in zip(x, y) if abs(a - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {
            "n_eff": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "w_stat": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "method": "degenerate_all_zero",
            "median_diff": 0.0,
            "mean_diff": 0.0,
        }
    abs_indexed = sorted(((abs(d), i, d) for i, d in enumerate(diffs)), key=lambda t: t[0])
    ranks = [0.0] * n
    tie_groups = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_indexed[j][0] - abs_indexed[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[abs_indexed[k][1]] = avg_rank
        if j - i > 1:
            tie_groups.append(j - i)
        i = j

    w_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t * t * t - t for t in tie_groups) / 48.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
    if var_w <= 0:
        z_score, p_val, method = 0.0, 1.0, "zero_variance"
    else:
        cc = 0.5 if w_stat < mean_w else (-0.5 if w_stat > mean_w else 0.0)
        z_score = (w_stat - mean_w + cc) / math.sqrt(var_w)
        p_norm = math.erfc(abs(z_score) / math.sqrt(2.0))
        if not tie_groups and n <= 20:
            p_val, method = _exact_wilcoxon_p(w_stat, n), "exact"
        else:
            p_val, method = p_norm, "normal_approx_cc"

    raw_diffs = [float(a - b) for a, b in zip(x, y)]
    return {
        "n_eff": n,
        "w_plus": float(w_plus),
        "w_minus": float(w_minus),
        "w_stat": float(w_stat),
        "z_score": float(z_score),
        "p_value": float(p_val),
        "method": method,
        "median_diff": float(np.median(raw_diffs)),
        "mean_diff": float(np.mean(raw_diffs)),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def loglog_ols(x: Iterable[float], y: Iterable[float]) -> dict:
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    mask = (xa > 0) & (ya > 0)
    lx = np.log(xa[mask])
    ly = np.log(ya[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r2),
        "n": int(lx.size),
    }


def exact_held_karp_open_path(grid, start, diagonal: bool = True) -> float:
    """Exact minimum-length open path visiting every free cell starting at start."""
    h, w = len(grid), len(grid[0])
    free = [(r, c) for r in range(h) for c in range(w) if grid[r][c] == 0]
    n = len(free)
    if n <= 1:
        return 0.0
    if n > 19:
        raise ValueError(f"Grid has {n} free cells; Held-Karp limited to <= 19.")
    idx_of = {cell: i for i, cell in enumerate(free)}
    start_idx = idx_of[start]

    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    if diagonal:
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]

    def can_step(r, c, dr, dc):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < h and 0 <= nc < w) or grid[nr][nc] == 1:
            return False
        if dr != 0 and dc != 0:
            if grid[r + dr][c] == 1 or grid[r][c + dc] == 1:
                return False
        return True

    dist = [[1e9] * n for _ in range(n)]
    for i, (sr, sc) in enumerate(free):
        dmap = {(sr, sc): 0.0}
        pq = [(0.0, sr, sc)]
        while pq:
            d, r, c = heapq.heappop(pq)
            if d > dmap[(r, c)]:
                continue
            j = idx_of[(r, c)]
            dist[i][j] = d
            for dr, dc in moves:
                if can_step(r, c, dr, dc):
                    nr, nc = r + dr, c + dc
                    nd = d + (math.sqrt(2.0) if dr and dc else 1.0)
                    if nd < dmap.get((nr, nc), 1e9):
                        dmap[(nr, nc)] = nd
                        heapq.heappush(pq, (nd, nr, nc))

    full_mask = (1 << n) - 1
    inf = 1e12
    dp: dict[tuple[int, int], float] = {(1 << start_idx, start_idx): 0.0}
    layers: list[list[int]] = [[] for _ in range(n + 1)]
    for mask in range(1, full_mask + 1):
        if mask & (1 << start_idx):
            layers[mask.bit_count()].append(mask)

    for size in range(1, n):
        for mask in layers[size]:
            for u in range(n):
                if not (mask & (1 << u)):
                    continue
                cur = dp.get((mask, u))
                if cur is None:
                    continue
                rem = full_mask ^ mask
                while rem:
                    lsb = rem & -rem
                    v = lsb.bit_length() - 1
                    rem ^= lsb
                    nmask = mask | lsb
                    cand = cur + dist[u][v]
                    key = (nmask, v)
                    if cand < dp.get(key, inf):
                        dp[key] = cand

    return float(min(dp[(full_mask, u)] for u in range(n) if (full_mask, u) in dp))
