"""Unified benchmark runner, parity verifier, Held-Karp 3-way optimality, and summary aggregator."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
SRC_DIR = CODE_DIR / "src"
DATA_DIR = CODE_DIR / "data"
RL_RES = DATA_DIR / "rl_ccpp_artifact" / "results"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ccpp import (
    BCDRobot,
    BaStarRobot,
    CStarRobot,
    Environment,
    EpsilonStarRobot,
    build_indoor_maps,
    build_random_maps,
    compute_metrics,
    ensure_connected,
    find_free_start,
    minimum_spanning_tree_lower_bound,
)
from ccpp.analysis import (
    compute_stats,
    exact_held_karp_open_path,
    loglog_ols,
    wilcoxon_signed_rank,
)


def build_small_optimality_maps() -> list[tuple[str, list[list[int]]]]:
    maps = [
        ("small_open_4x4", [[0] * 4 for _ in range(4)]),
        (
            "small_pillar_4x5",
            ensure_connected([
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
            ]),
        ),
        (
            "small_utrap_5x5",
            ensure_connected([
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 1, 0, 1, 0],
                [0, 1, 0, 0, 0],
                [0, 0, 0, 1, 1],
            ]),
        ),
        (
            "small_doorway_5x5",
            ensure_connected([
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [1, 1, 1, 0, 1],
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 1],
            ]),
        ),
        (
            "small_comb_5x5",
            ensure_connected([
                [0, 1, 0, 1, 0],
                [0, 1, 0, 1, 0],
                [0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0],
                [1, 0, 1, 0, 1],
            ]),
        ),
        (
            "small_lshape_5x4",
            ensure_connected([
                [0, 0, 1, 1],
                [0, 0, 1, 1],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ]),
        ),
        (
            "small_alcoves_5x5",
            ensure_connected([
                [0, 0, 0, 1, 1],
                [1, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 1, 1, 0, 1],
                [0, 0, 0, 0, 0],
            ]),
        ),
        (
            "small_split_5x5",
            ensure_connected([
                [0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0],
                [0, 0, 0, 0, 0],
                [1, 0, 1, 1, 0],
                [0, 0, 0, 0, 1],
            ]),
        ),
    ]
    for nm, g in maps:
        fc = sum(1 for row in g for v in row if v == 0)
        assert 10 <= fc <= 18, f"{nm} has {fc} free cells"
    return maps


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_robot(cls, grid, sense_radius: int, diagonal: bool = True, max_steps: int = 100000, measure_mem: bool = False):
    start = find_free_start(grid)
    env = Environment(grid, start=start)
    robot = cls(env, sense_radius=sense_radius, diagonal=diagonal)
    t0 = time.perf_counter()
    ok = robot.run(max_steps=max_steps)
    elapsed = time.perf_counter() - t0
    metrics = compute_metrics(grid, start, robot.trail, elapsed)
    metrics["ok"] = bool(ok)
    metrics["elapsed_sec"] = float(elapsed)
    metrics["mst_lower_bound"] = float(minimum_spanning_tree_lower_bound(grid, diagonal=diagonal))
    metrics["path_to_mst_ratio"] = metrics["path_length"] / max(1.0, metrics["mst_lower_bound"])
    peak_kb = None
    if measure_mem:
        env_m = Environment(grid, start=start)
        robot_m = cls(env_m, sense_radius=sense_radius, diagonal=diagonal)
        tracemalloc.start()
        robot_m.run(max_steps=max_steps)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = peak_bytes / 1024.0
    metrics["peak_memory_kb"] = peak_kb
    return metrics, robot.trail, start


def main() -> None:
    print("Building 25 shared benchmark maps (20 random seeds 42-61 + 5 indoor)...")
    random_maps = [("random", nm, g) for nm, g in build_random_maps()]
    indoor_maps = [("indoor", nm, g) for nm, g in build_indoor_maps()]
    all_maps = random_maps + indoor_maps
    assert len(all_maps) == 25

    # 1. Exact parity check vs canonical comparison_4way_r{2,5}.csv
    parity_report = {}
    canonical_rows = {
        2: load_csv_rows(RL_RES / "comparison_4way_r2.csv"),
        5: load_csv_rows(RL_RES / "comparison_4way_r5.csv"),
    }
    algo_classes = {
        "BA*": BaStarRobot,
        "C*": CStarRobot,
        "ε*": EpsilonStarRobot,
    }

    live_runs = {}
    bastar_scaling_points = {2: [], 5: []}

    for r in (2, 5):
        ref_idx = {(row["algorithm"], row["name"]): row for row in canonical_rows[r]}
        max_diffs = {k: 0.0 for k in ("coverage_pct", "path_length", "overlap_pct", "num_turns", "steps")}
        checked = 0
        for alg_name, cls in algo_classes.items():
            for split, map_name, grid in all_maps:
                m, trail, start = run_robot(cls, grid, sense_radius=r, diagonal=True)
                ref = ref_idx[(alg_name, map_name)]
                for key in max_diffs:
                    diff = abs(float(m[key]) - float(ref[key]))
                    if diff > max_diffs[key]:
                        max_diffs[key] = diff
                    assert diff <= 1e-6, (
                        f"Parity mismatch r={r} alg={alg_name} map={map_name} "
                        f"key={key}: got {m[key]} vs ref {ref[key]} (diff={diff})"
                    )
                checked += 1
                if alg_name == "BA*":
                    bastar_scaling_points[r].append({
                        "name": map_name,
                        "free_cells": int(m["free_cells"]),
                        "elapsed_sec": float(m["elapsed_sec"]),
                        "time_per_step_ms": float(m["time_per_step_ms"]),
                    })
                if map_name in ("rand_04", "indoor_office", "indoor_warehouse"):
                    live_runs[(alg_name, r, map_name)] = {
                        "start": list(start),
                        "free_cells": int(m["free_cells"]),
                        "steps": int(m["steps"]),
                        "path_length": float(m["path_length"]),
                        "overlap_pct": float(m["overlap_pct"]),
                        "num_turns": int(m["num_turns"]),
                        "coverage_curve": [float(v) for v in m["coverage_curve"]],
                        "trail": [[int(x), int(y)] for x, y in trail],
                    }
        parity_report[str(r)] = {"checked_runs": checked, "max_abs_diffs": max_diffs}
        print(f"Parity r={r}: {checked}/75 runs matched canonical CSV within 1e-6 (max diffs: {max_diffs})")

    # 2. BCD-BFS 25-map verification (r=2)
    print("Running BCD-BFS on all 25 maps (r=2)...")
    bcd_rows = []
    ba_live_r2 = []
    for split, map_name, grid in all_maps:
        mb, _, _ = run_robot(BCDRobot, grid, sense_radius=2, diagonal=True)
        ma, _, _ = run_robot(BaStarRobot, grid, sense_radius=2, diagonal=True)
        bcd_rows.append({
            "split": split,
            "name": map_name,
            "free_cells": int(mb["free_cells"]),
            "coverage_pct": float(mb["coverage_pct"]),
            "path_length": float(mb["path_length"]),
            "overlap_pct": float(mb["overlap_pct"]),
            "num_turns": int(mb["num_turns"]),
            "steps": int(mb["steps"]),
            "time_per_step_ms": float(mb["time_per_step_ms"]),
            "elapsed_sec": float(mb["elapsed_sec"]),
            "mst_lower_bound": float(mb["mst_lower_bound"]),
            "path_to_mst_ratio": float(mb["path_to_mst_ratio"]),
        })
        ba_live_r2.append({
            "split": split,
            "name": map_name,
            "free_cells": int(ma["free_cells"]),
            "path_length": float(ma["path_length"]),
            "overlap_pct": float(ma["overlap_pct"]),
            "num_turns": int(ma["num_turns"]),
            "steps": int(ma["steps"]),
            "time_per_step_ms": float(ma["time_per_step_ms"]),
            "elapsed_sec": float(ma["elapsed_sec"]),
            "path_to_mst_ratio": float(ma["path_to_mst_ratio"]),
        })
    bcd_summary = {
        k: float(np.mean([row[k] for row in bcd_rows]))
        for k in ("coverage_pct", "path_length", "overlap_pct", "num_turns", "steps", "time_per_step_ms", "elapsed_sec", "path_to_mst_ratio")
    }
    ba_live_summary = {
        k: float(np.mean([row[k] for row in ba_live_r2]))
        for k in ("path_length", "overlap_pct", "num_turns", "steps", "time_per_step_ms", "elapsed_sec", "path_to_mst_ratio")
    }
    print(f"BCD-BFS mean: length={bcd_summary['path_length']:.2f}, overlap={bcd_summary['overlap_pct']:.2f}%, turns={bcd_summary['num_turns']:.2f}, elapsed={bcd_summary['elapsed_sec']:.4f}s")
    print(f"BA* (same session) mean: length={ba_live_summary['path_length']:.2f}, overlap={ba_live_summary['overlap_pct']:.2f}%, turns={ba_live_summary['num_turns']:.2f}, elapsed={ba_live_summary['elapsed_sec']:.4f}s")

    # 3. 3-way Held-Karp exact optimality gap on 8 small grids (|F| in [16, 18])
    print("Computing exact Held-Karp DP optima on 8 small grids...")
    small_maps = build_small_optimality_maps()
    opt_rows = []
    for map_name, grid in small_maps:
        start = find_free_start(grid)
        fc = sum(1 for row in grid for v in row if v == 0)
        l_opt = exact_held_karp_open_path(grid, start, diagonal=True)
        entry = {"name": map_name, "free_cells": fc, "l_opt": float(l_opt), "results": {}}
        for r in (2, 5):
            for alg_name, cls in algo_classes.items():
                m, _, _ = run_robot(cls, grid, sense_radius=r, diagonal=True, max_steps=5000)
                gap_pct = 100.0 * (m["path_length"] - l_opt) / l_opt
                entry["results"][f"{alg_name}_r{r}"] = {
                    "coverage_pct": float(m["coverage_pct"]),
                    "path_length": float(m["path_length"]),
                    "overlap_pct": float(m["overlap_pct"]),
                    "num_turns": int(m["num_turns"]),
                    "gap_pct": float(gap_pct),
                    "ratio": float(m["path_length"] / l_opt),
                }
        opt_rows.append(entry)
        print(
            f"  {map_name} (|F|={fc}, L_OPT={l_opt:.2f}): "
            f"BA*={entry['results']['BA*_r2']['gap_pct']:+.1f}%, "
            f"C*(r2)={entry['results']['C*_r2']['gap_pct']:+.1f}%, "
            f"C*(r5)={entry['results']['C*_r5']['gap_pct']:+.1f}%, "
            f"ε*={entry['results']['ε*_r2']['gap_pct']:+.1f}%"
        )

    # 4. Aggregate canonical 4-way stats from frozen artifacts
    def summarize_canonical(rows: list[dict], alg: str, split_filter: str | None = None) -> dict:
        sel = [row for row in rows if row["algorithm"] == alg and (split_filter is None or row["split"] == split_filter)]
        out = {
            "n": len(sel),
            "completed": sum(1 for row in sel if row["completed"] == "True"),
        }
        for key in ("coverage_pct", "path_length", "overlap_pct", "num_turns", "steps", "time_per_step_ms", "elapsed_sec"):
            vals = [float(row[key]) for row in sel if row.get(key) not in (None, "")]
            if vals:
                out[key] = compute_stats(vals)
        ratios = [float(row["path_to_mst_ratio"]) for row in sel if row.get("path_to_mst_ratio") not in (None, "")]
        if ratios:
            out["path_to_mst_ratio"] = compute_stats(ratios)
        mems = [float(row["peak_memory_kb"]) for row in sel if row.get("peak_memory_kb") not in (None, "")]
        if mems:
            out["peak_memory_kb"] = compute_stats(mems)
        return out

    four_way_summary = {}
    for r in (2, 5):
        four_way_summary[str(r)] = {}
        for alg in ("BA*", "C*", "ε*", "RL"):
            four_way_summary[str(r)][alg] = {
                "all": summarize_canonical(canonical_rows[r], alg, None),
                "random": summarize_canonical(canonical_rows[r], alg, "random"),
                "indoor": summarize_canonical(canonical_rows[r], alg, "indoor"),
            }

    # 5. Load supporting canonical JSON/CSV artifacts
    pairwise_r2 = json.loads((RL_RES / "pairwise_stats_r2.json").read_text(encoding="utf-8"))
    pairwise_r5 = json.loads((RL_RES / "pairwise_stats_r5.json").read_text(encoding="utf-8"))
    prof_r2 = json.loads((RL_RES / "profiling_r2.json").read_text(encoding="utf-8"))
    prof_r5 = json.loads((RL_RES / "profiling_r5.json").read_text(encoding="utf-8"))
    eps_analysis = json.loads((RL_RES / "epsilon_star_analysis.json").read_text(encoding="utf-8"))
    eps_scaling = json.loads((RL_RES / "epsilon_star_scaling.json").read_text(encoding="utf-8"))
    stoch_r2 = json.loads((RL_RES / "stochastic_rl_r2_summary.json").read_text(encoding="utf-8"))
    stoch_r5 = json.loads((RL_RES / "stochastic_rl_r5_summary.json").read_text(encoding="utf-8"))
    cstar_full = json.loads((DATA_DIR / "cstar_results.json").read_text(encoding="utf-8"))
    adv_r2 = load_csv_rows(RL_RES / "adversarial_r2.csv")
    adv_r5 = load_csv_rows(RL_RES / "adversarial_r5.csv")
    esc_r2 = load_csv_rows(RL_RES / "rl_escape_r2.csv")
    esc_r5 = load_csv_rows(RL_RES / "rl_escape_r5.csv")

    # Compute BA* live log-log scaling fit (local Windows pass)
    # Also compute BA* scaling fit from canonical Dec 23 profiling_r{2,5}.json for consistent cross-algo comparison
    prof_scaling = {}
    for r_str, pdata in (("2", prof_r2), ("5", prof_r5)):
        prof_scaling[r_str] = {}
        for alg in ("BA*", "C*", "ε*"):
            pm = pdata["per_map"][alg]
            prof_scaling[r_str][alg] = {
                "total_elapsed": loglog_ols([d["free_cells"] for d in pm], [d["elapsed_sec"] for d in pm]),
                "per_step_ms": loglog_ols([d["free_cells"] for d in pm], [d["time_per_step_ms"] for d in pm]),
            }

    # RL deterministic per-step scaling from rl_r{2,5}.json
    for r_str, fname in (("2", "rl_r2.json"), ("5", "rl_r5.json")):
        rl_rows = [row for row in canonical_rows[int(r_str)] if row["algorithm"] == "RL"]
        prof_scaling[r_str]["RL"] = {
            "per_step_ms": loglog_ols([float(d["free_cells"]) for d in rl_rows], [float(d["time_per_step_ms"]) for d in rl_rows]),
        }

    # Adversarial aggregates
    def summarize_adv(rows: list[dict]) -> dict:
        out = {}
        for alg in ("BA*", "C*", "ε*", "RL"):
            sel = [row for row in rows if row["algorithm"] == alg]
            out[alg] = {
                "completed": sum(1 for row in sel if row["completed"] == "True"),
                "n": len(sel),
                "coverage_pct": float(np.mean([float(r["coverage_pct"]) for r in sel])),
                "path_length": float(np.mean([float(r["path_length"]) for r in sel])),
                "overlap_pct": float(np.mean([float(r["overlap_pct"]) for r in sel])),
                "num_turns": float(np.mean([float(r["num_turns"]) for r in sel])),
                "time_per_step_ms": float(np.mean([float(r["time_per_step_ms"]) for r in sel])),
                "rows": sel,
            }
        return out

    # Escape hybrid summary
    def summarize_escape(rows: list[dict]) -> dict:
        return {
            "completed": sum(1 for row in rows if row["completed"] == "True"),
            "n": len(rows),
            "coverage_pct": float(np.mean([float(r["coverage_pct"]) for r in rows])),
            "path_length": float(np.mean([float(r["path_length"]) for r in rows])),
            "overlap_pct": float(np.mean([float(r["overlap_pct"]) for r in rows])),
            "num_turns": float(np.mean([float(r["num_turns"]) for r in rows])),
            "steps": float(np.mean([float(r["steps"]) for r in rows])),
            "path_to_mst_ratio": float(np.mean([float(r["path_to_mst_ratio"]) for r in rows])),
            "elapsed_sec_total": float(sum(float(r["time_per_step_ms"]) * float(r["steps"]) / 1000.0 for r in rows)),
        }

    # Live grid copies for trajectory plotting
    selected_grids = {}
    for _, nm, g in all_maps:
        if nm in ("rand_04", "indoor_office", "indoor_warehouse"):
            selected_grids[nm] = g

    unified = {
        "parity_report": parity_report,
        "four_way_summary": four_way_summary,
        "bcd_vs_bastar_r2": {
            "bcd_summary": bcd_summary,
            "bastar_summary": ba_live_summary,
            "bcd_rows": bcd_rows,
            "bastar_rows": ba_live_r2,
            "wilcoxon_path_length": wilcoxon_signed_rank(
                [r["path_length"] for r in ba_live_r2], [r["path_length"] for r in bcd_rows]
            ),
            "wilcoxon_overlap_pct": wilcoxon_signed_rank(
                [r["overlap_pct"] for r in ba_live_r2], [r["overlap_pct"] for r in bcd_rows]
            ),
            "wilcoxon_num_turns": wilcoxon_signed_rank(
                [r["num_turns"] for r in ba_live_r2], [r["num_turns"] for r in bcd_rows]
            ),
        },
        "held_karp_3way": opt_rows,
        "profiling_scaling_fits": prof_scaling,
        "adversarial_summary": {
            "2": summarize_adv(adv_r2),
            "5": summarize_adv(adv_r5),
        },
        "rl_escape_summary": {
            "2": summarize_escape(esc_r2),
            "5": summarize_escape(esc_r5),
        },
        "stochastic_rl_summary": {
            "2": stoch_r2,
            "5": stoch_r5,
        },
        "epsilon_star_analysis": eps_analysis,
        "epsilon_star_scaling": eps_scaling,
        "pairwise_stats": {
            "2": pairwise_r2,
            "5": pairwise_r5,
        },
        "cstar_extra": {
            "radius_sweep": cstar_full["experiment_b"]["radius_sweep"],
            "ablation": cstar_full["experiment_b"]["ablation"],
            "ablation_wilcoxon": cstar_full["experiment_b"]["ablation_wilcoxon"],
            "adversarial": cstar_full["experiment_d"]["adversarial_maps"],
            "scaling": cstar_full["experiment_c"]["scaling"],
            "profiling": cstar_full["experiment_c"]["profiling"],
            "metadata": cstar_full["metadata"],
            "exp_a_summary": cstar_full["experiment_a"]["summary"],
            "exp_a_wilcoxon": cstar_full["experiment_a"]["wilcoxon_r5_vs_r2"],
        },
        "selected_grids": selected_grids,
        "live_runs": {f"{k[0]}|r{k[1]}|{k[2]}": v for k, v in live_runs.items()},
    }

    out_path = DATA_DIR / "unified_summary.json"
    out_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    print("Unified log-log total runtime slopes (Dec 23 25-map profiling pass):")
    for r_str in ("2", "5"):
        for alg in ("BA*", "C*", "ε*"):
            f = prof_scaling[r_str][alg]["total_elapsed"]
            print(f"  r={r_str} {alg}: slope={f['slope']:.3f}, R^2={f['r_squared']:.3f}")
        f_rl = prof_scaling[r_str]["RL"]["per_step_ms"]
        print(f"  r={r_str} RL (per-step): slope={f_rl['slope']:.3f}, R^2={f_rl['r_squared']:.3f}")


if __name__ == "__main__":
    main()
