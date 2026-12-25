"""Generate publication-grade vector PDF (and 300 DPI PNG) figures for CO5115 Topic 8 final report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
DATA_DIR = CODE_DIR / "data"
RL_RES = DATA_DIR / "rl_ccpp_artifact" / "results"
RL_LOGS = DATA_DIR / "rl_ccpp_artifact" / "logs"
OUT_DIR = CODE_DIR.parent / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLORS = {
    "BA*": "#1f4e79",
    "C*": "#2e7d32",
    "ε*": "#d97706",
    "RL": "#b91c1c",
    "BCD": "#6b7280",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=240)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def fig1_4way_metrics(summary: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4))
    algs = ["BA*", "C*", "ε*", "RL"]
    labels = ["BA*", "C*", "Simp. ε*", "Pure RL*"]
    x = np.arange(len(algs))

    for row_i, r_str in enumerate(("2", "5")):
        fw = summary["four_way_summary"][r_str]
        # Panel 0: Coverage (%)
        ax = axes[row_i, 0]
        cov_means = [fw[a]["all"]["coverage_pct"]["mean"] for a in algs]
        cov_stds = [fw[a]["all"]["coverage_pct"]["std"] for a in algs]
        bars = ax.bar(x, cov_means, color=[COLORS[a] for a in algs], width=0.62, edgecolor="#222222", linewidth=0.5)
        ax.errorbar(x[3:], cov_means[3:], yerr=cov_stds[3:], fmt="none", ecolor="#222222", capsize=3, linewidth=1.0)
        ax.set_ylim(0, 118)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(f"r = {r_str}\nCoverage (%)")
        if row_i == 0:
            ax.set_title("Coverage (%)")
        for i, v in enumerate(cov_means):
            if i < 3:
                ax.text(i, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
            else:
                ax.text(i, v + cov_stds[i] + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

        # Panel 1: Path Length (complete planners + RL callout)
        ax = axes[row_i, 1]
        comp_algs = ["BA*", "C*", "ε*"]
        cx = np.arange(3)
        pl_m = [fw[a]["all"]["path_length"]["mean"] for a in comp_algs]
        pl_s = [fw[a]["all"]["path_length"]["std"] for a in comp_algs]
        ax.bar(cx, pl_m, color=[COLORS[a] for a in comp_algs], width=0.56, edgecolor="#222222", linewidth=0.5)
        ax.errorbar(cx, pl_m, yerr=pl_s, fmt="none", ecolor="#222222", capsize=3, linewidth=1.0)
        ax.set_xticks(cx)
        ax.set_xticklabels(["BA*", "C*", "Simp. ε*"])
        ax.set_ylim(0, 1290)
        if row_i == 0:
            ax.set_title("Path Length (complete)")
        for i, v in enumerate(pl_m):
            ax.text(i, v + pl_s[i] + 18, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        rl_pl = fw["RL"]["all"]["path_length"]["mean"]
        ax.text(0.5, 0.965, f"Pure RL (100k cap):\n{rl_pl:,.0f} (0/25 done)", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.7, color=COLORS["RL"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor=COLORS["RL"], linewidth=0.6))

        # Panel 2: Overlap (%)
        ax = axes[row_i, 2]
        ov_m = [fw[a]["all"]["overlap_pct"]["mean"] for a in algs]
        ov_s = [fw[a]["all"]["overlap_pct"]["std"] for a in algs]
        ax.bar(x, ov_m, color=[COLORS[a] for a in algs], width=0.62, edgecolor="#222222", linewidth=0.5)
        ax.errorbar(x, ov_m, yerr=ov_s, fmt="none", ecolor="#222222", capsize=3, linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 29)
        if row_i == 0:
            ax.set_title("Overlap (%)")
        for i, v in enumerate(ov_m):
            ax.text(i, v + ov_s[i] + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

        # Panel 3: Turn Score (complete planners + RL callout)
        ax = axes[row_i, 3]
        tn_m = [fw[a]["all"]["num_turns"]["mean"] for a in comp_algs]
        tn_s = [fw[a]["all"]["num_turns"]["std"] for a in comp_algs]
        ax.bar(cx, tn_m, color=[COLORS[a] for a in comp_algs], width=0.56, edgecolor="#222222", linewidth=0.5)
        ax.errorbar(cx, tn_m, yerr=tn_s, fmt="none", ecolor="#222222", capsize=3, linewidth=1.0)
        ax.set_xticks(cx)
        ax.set_xticklabels(["BA*", "C*", "Simp. ε*"])
        ax.set_ylim(0, 340)
        if row_i == 0:
            ax.set_title("Turn Score (complete)")
        for i, v in enumerate(tn_m):
            ax.text(i, v + tn_s[i] + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
        rl_tn = fw["RL"]["all"]["num_turns"]["mean"]
        ax.text(0.5, 0.93, f"Pure RL (100k cap):\n{rl_tn:,.0f} (incomplete)", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.9, color=COLORS["RL"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor=COLORS["RL"], linewidth=0.6))

    fig.subplots_adjust(wspace=0.28, hspace=0.35)
    save_fig(fig, "fig1_4way_metrics")


def fig2_coverage_curves(summary: dict) -> None:
    maps = [("rand_04", "rand_04 (970 free cells)"), ("indoor_office", "indoor_office (709 free cells)"), ("indoor_warehouse", "indoor_warehouse (628 free cells)")]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.35), sharey=True)
    rl_r2 = json.loads((RL_RES / "rl_r2.json").read_text(encoding="utf-8"))
    rl_r5 = json.loads((RL_RES / "rl_r5.json").read_text(encoding="utf-8"))
    rl_r2_rows = rl_r2["results"]["random"] + rl_r2["results"]["indoor"]
    rl_r5_rows = rl_r5["results"]["random"] + rl_r5["results"]["indoor"]
    rl_r2_map = {d["name"]: d["coverage_pct"] for d in rl_r2_rows}
    rl_r5_map = {d["name"]: d["coverage_pct"] for d in rl_r5_rows}

    for ax, (mname, mtitle) in zip(axes, maps):
        runs = summary["live_runs"]
        for alg, r, ls, lbl in [
            ("BA*", 2, "-", "BA* (r=2,5)"),
            ("C*", 2, "-", "C* (r=2)"),
            ("C*", 5, "--", "C* (r=5)"),
            ("ε*", 2, "-.", "Simp. ε* (r=2,5)"),
        ]:
            c = runs[f"{alg}|r{r}|{mname}"]["coverage_curve"]
            steps = np.arange(len(c))
            ax.plot(steps, c, color=COLORS[alg], linestyle=ls, linewidth=1.6, label=lbl)
            ax.scatter([steps[-1]], [c[-1]], color=COLORS[alg], s=18, zorder=5)
        ax.axhline(rl_r2_map[mname], color=COLORS["RL"], linestyle=":", linewidth=1.1, label=f"Pure RL r=2 @100k")
        ax.axhline(rl_r5_map[mname], color=COLORS["RL"], linestyle="--", linewidth=0.9, alpha=0.7, label=f"Pure RL r=5 @100k")
        ax.set_title(mtitle)
        ax.set_xlabel("Steps executed")
        ax.set_ylim(0, 106)
    axes[0].set_ylabel("Coverage (%)")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2)
    fig.subplots_adjust(wspace=0.12)
    save_fig(fig, "fig2_coverage_curves")


def fig3_trajectories(summary: dict) -> None:
    map_list = [("rand_04", "rand_04"), ("indoor_office", "indoor_office")]
    algs = [("BA*", "BA*"), ("C*", "C*"), ("ε*", "Simp. ε*")]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.7))
    for ri, (mname, mlabel) in enumerate(map_list):
        grid = np.array(summary["selected_grids"][mname], dtype=int)
        h, w = grid.shape
        for ci, (alg, alabel) in enumerate(algs):
            ax = axes[ri, ci]
            rec = summary["live_runs"][f"{alg}|r2|{mname}"]
            sr, sc = rec["start"]
            visits = np.zeros((h, w), dtype=int)
            for dx, dy in rec["trail"]:
                visits[sr + dy, sc + dx] += 1
            # RGB canvas: obstacle dark gray, visited once light blue, revisited orange
            img = np.ones((h, w, 3), dtype=float) * 0.96
            img[grid == 1] = [0.16, 0.18, 0.22]
            img[(grid == 0) & (visits == 1)] = [0.78, 0.89, 0.97]
            img[(grid == 0) & (visits >= 2)] = [0.98, 0.72, 0.42]
            ax.imshow(img, interpolation="nearest")
            xs = [sc + dx for dx, _ in rec["trail"]]
            ys = [sr + dy for _, dy in rec["trail"]]
            ax.plot(xs, ys, color="#111827", linewidth=0.55, alpha=0.65)
            ax.scatter([xs[0]], [ys[0]], color="#16a34a", s=26, zorder=5, edgecolors="white", linewidths=0.4)
            ax.scatter([xs[-1]], [ys[-1]], color="#dc2626", marker="*", s=46, zorder=6)
            ax.set_title(f"{mlabel} | {alabel} (r=2)\nL={rec['path_length']:.1f}, OR={rec['overlap_pct']:.1f}%, T={rec['num_turns']}", fontsize=8.8)
            ax.set_xticks([])
            ax.set_yticks([])

    patches = [
        mpatches.Patch(color=[0.16, 0.18, 0.22], label="Obstacle"),
        mpatches.Patch(color=[0.78, 0.89, 0.97], label="Visited once"),
        mpatches.Patch(color=[0.98, 0.72, 0.42], label="Revisited (>=2)"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0.06, hspace=0.22)
    save_fig(fig, "fig3_trajectories")


def fig5_scaling_profiling(summary: dict) -> None:
    prof_r2 = json.loads((RL_RES / "profiling_r2.json").read_text(encoding="utf-8"))
    prof_r5 = json.loads((RL_RES / "profiling_r5.json").read_text(encoding="utf-8"))
    rl_r2 = json.loads((RL_RES / "rl_r2.json").read_text(encoding="utf-8"))
    rl_r5 = json.loads((RL_RES / "rl_r5.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): log-log per-step time vs free cells (all 4 algorithms, r=2 solid / r=5 dashed)
    for alg, marker in [("BA*", "o"), ("C*", "s"), ("ε*", "^")]:
        pm2 = prof_r2["per_map"][alg]
        xs = np.array([d["free_cells"] for d in pm2], dtype=float)
        ys = np.array([d["time_per_step_ms"] for d in pm2], dtype=float)
        fit = summary["profiling_scaling_fits"]["2"][alg]["per_step_ms"]
        ax1.scatter(xs, ys, s=16, alpha=0.65, color=COLORS[alg], marker=marker)
        xx = np.linspace(xs.min(), xs.max(), 50)
        ax1.plot(xx, np.exp(fit["intercept"]) * (xx ** fit["slope"]), color=COLORS[alg], linewidth=1.6,
                 label=f"{alg} r=2 (slope {fit['slope']:.2f}, R²={fit['r_squared']:.2f})")
        pm5 = prof_r5["per_map"][alg]
        ys5 = np.array([d["time_per_step_ms"] for d in pm5], dtype=float)
        fit5 = summary["profiling_scaling_fits"]["5"][alg]["per_step_ms"]
        ax1.plot(xx, np.exp(fit5["intercept"]) * (xx ** fit5["slope"]), color=COLORS[alg], linestyle="--", linewidth=1.2,
                 label=f"{alg} r=5 (slope {fit5['slope']:.2f})")

    rl_r2 = json.loads((RL_RES / "rl_r2.json").read_text(encoding="utf-8"))
    rl_r2_rows = rl_r2["results"]["random"] + rl_r2["results"]["indoor"]
    xr = np.array([d["free_cells"] for d in rl_r2_rows], dtype=float)
    yr = np.array([d["time_per_step_ms"] for d in rl_r2_rows], dtype=float)
    fitr = summary["profiling_scaling_fits"]["2"]["RL"]["per_step_ms"]
    ax1.scatter(xr, yr, s=16, alpha=0.65, color=COLORS["RL"], marker="D")
    xx = np.linspace(xr.min(), xr.max(), 50)
    ax1.plot(xx, np.exp(fitr["intercept"]) * (xx ** fitr["slope"]), color=COLORS["RL"], linewidth=1.6,
             label=f"RL* r=2 (slope {fitr['slope']:.2f}, Kaggle)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Free cells |F| (log scale)")
    ax1.set_ylabel("Mean time per step, ms (log scale)")
    ax1.set_title("(a) Per-step runtime scaling across 25 maps")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.43), fontsize=6.1, framealpha=0.92, facecolor="white", ncol=1)

    # Panel (b): Stacked component shares (%)
    labels = ["BA*\nr=2", "BA*\nr=5", "C*\nr=2", "C*\nr=5", "ε*\nr=2", "ε*\nr=5", "RL\nr=2", "RL\nr=5"]
    sense = [
        prof_r2["algorithms"]["BA*"]["sense_share_pct"],
        prof_r5["algorithms"]["BA*"]["sense_share_pct"],
        prof_r2["algorithms"]["C*"]["sense_share_pct"],
        prof_r5["algorithms"]["C*"]["sense_share_pct"],
        prof_r2["algorithms"]["ε*"]["sense_share_pct"],
        prof_r5["algorithms"]["ε*"]["sense_share_pct"],
        1.8, 7.4,
    ]
    move_misc = [
        prof_r2["algorithms"]["BA*"]["move_share_pct"],
        prof_r5["algorithms"]["BA*"]["move_share_pct"],
        prof_r2["algorithms"]["C*"]["move_share_pct"],
        prof_r5["algorithms"]["C*"]["move_share_pct"],
        prof_r2["algorithms"]["ε*"]["move_share_pct"],
        prof_r5["algorithms"]["ε*"]["move_share_pct"],
        11.3, 11.6,
    ]
    plan_obs = [
        prof_r2["algorithms"]["BA*"]["plan_excl_move_share_pct"],
        prof_r5["algorithms"]["BA*"]["plan_excl_move_share_pct"],
        prof_r2["algorithms"]["C*"]["plan_excl_move_share_pct"],
        prof_r5["algorithms"]["C*"]["plan_excl_move_share_pct"],
        prof_r2["algorithms"]["ε*"]["plan_excl_move_share_pct"],
        prof_r5["algorithms"]["ε*"]["plan_excl_move_share_pct"],
        41.3, 39.0,
    ]
    nn_fwd = [0, 0, 0, 0, 0, 0, 45.7, 42.0]

    bx = np.arange(len(labels))
    p1 = np.array(sense)
    p2 = np.array(plan_obs)
    p3 = np.array(nn_fwd)
    p4 = np.array(move_misc)
    ax2.bar(bx, p1, color="#3b82f6", label="Sensing (env.sense)", width=0.62, edgecolor="#222222", linewidth=0.4)
    ax2.bar(bx, p2, bottom=p1, color="#f59e0b", label="Planning / Obs. build", width=0.62, edgecolor="#222222", linewidth=0.4)
    ax2.bar(bx, p3, bottom=p1 + p2, color="#b91c1c", label="SGCNN forward (RL)", width=0.62, edgecolor="#222222", linewidth=0.4)
    ax2.bar(bx, p4, bottom=p1 + p2 + p3, color="#9ca3af", label="Move / mask / other", width=0.62, edgecolor="#222222", linewidth=0.4)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, 117)
    ax2.set_ylabel("Share of step time (%)")
    ax2.set_title("(b) Step-time component breakdown")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 0.995), frameon=True, facecolor="white")

    fig.subplots_adjust(wspace=0.26)
    save_fig(fig, "fig5_scaling_profiling")


def fig6_ablations_sensitivity(summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))

    # Panel (a): BA* vs BCD-BFS (normalized ratios BCD / BA*)
    ax = axes[0]
    bs = summary["bcd_vs_bastar_r2"]["bastar_summary"]
    cd = summary["bcd_vs_bastar_r2"]["bcd_summary"]
    metrics = ["Length", "Overlap", "Turns", "Runtime"]
    ba_vals = [bs["path_length"], bs["overlap_pct"], bs["num_turns"], bs["elapsed_sec"]]
    cd_vals = [cd["path_length"], cd["overlap_pct"], cd["num_turns"], cd["elapsed_sec"]]
    ratios = [c / b for b, c in zip(ba_vals, cd_vals)]
    xp = np.arange(len(metrics))
    ax.bar(xp, [1.0] * 4, width=0.36, color=COLORS["BA*"], label="BA* (ref = 1.0)", align="edge")
    ax.bar(xp - 0.36, ratios, width=0.36, color=COLORS["BCD"], label="BCD-BFS / BA*", align="edge")
    ax.axhline(1.0, color="#222222", linewidth=0.7, linestyle="--")
    for i, r in enumerate(ratios):
        ax.text(i - 0.18, r + 0.08, f"{r:.2f}x", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xp)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("Ratio relative to BA*")
    ax.set_title("(a) BA* vs. BCD-BFS (r=2)")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel (b): Simplified ε* sweep ablation
    ax = axes[1]
    es = summary["epsilon_star_analysis"]["2"]
    on = es["epsilon_star_mean"]
    off = es["ablation_mean"]
    cats = ["Length", "Turns", "Overlap\n(x10)"]
    v_on = [on["path_length"], on["num_turns"], on["overlap_pct"] * 10]
    v_off = [off["path_length"], off["num_turns"], off["overlap_pct"] * 10]
    xp = np.arange(3)
    ax.bar(xp - 0.19, v_on, width=0.38, color=COLORS["ε*"], label="Sweep ON")
    ax.bar(xp + 0.19, v_off, width=0.38, color="#fde68a", edgecolor="#92400e", linewidth=0.6, label="Sweep OFF")
    for i in range(3):
        ax.text(i - 0.19, v_on[i] + 14, f"{v_on[i]:.0f}" if i < 2 else f"{on['overlap_pct']:.1f}%", ha="center", fontsize=6.8)
        ax.text(i + 0.19, v_off[i] + 14, f"{v_off[i]:.0f}" if i < 2 else f"{off['overlap_pct']:.1f}%", ha="center", fontsize=6.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 820)
    ax.set_ylabel("Value (25-map mean)")
    ax.set_title("(b) Simp. ε* sweep tie-break")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel (c): C* radius sweep (overlap + Euler violations)
    ax = axes[2]
    rs = summary["cstar_extra"]["radius_sweep"]
    radii = [int(k) for k in sorted(rs.keys(), key=int)]
    ov = [rs[str(r)]["all_25"]["overlap_pct"]["mean"] for r in radii]
    ev = [rs[str(r)]["all_25"]["euler_violation_count"] for r in radii]
    ax.plot(radii, ov, color=COLORS["C*"], marker="o", linewidth=1.8, label="Mean overlap (%)")
    ax.set_xlabel("Sensor radius r")
    ax.set_ylabel("Mean overlap (%)", color=COLORS["C*"])
    ax.tick_params(axis="y", labelcolor=COLORS["C*"])
    ax.set_ylim(4, 17)
    ax.set_xticks(radii)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar([r + 0.22 for r in radii], ev, width=0.45, color="#dc2626", alpha=0.45, label="Euler viol. (/25)")
    ax2.set_ylabel("Euler violations (/25)", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.set_ylim(0, 14)
    ax.set_title("(c) C* radius sweep & planarity")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="upper center")

    fig.subplots_adjust(wspace=0.33)
    save_fig(fig, "fig6_ablations_sensitivity")


def fig7_optimality_adversarial(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Held-Karp exact ratio L / L_OPT across 8 small maps
    hk = summary["held_karp_3way"]
    short_names = [d["name"].replace("small_", "").replace("_", "\n") for d in hk]
    x = np.arange(len(hk))
    w = 0.20
    series = [
        ("BA*_r2", "BA* (r=2,5)", COLORS["BA*"]),
        ("C*_r2", "C* (r=2)", "#4ade80"),
        ("C*_r5", "C* (r=5)", COLORS["C*"]),
        ("ε*_r2", "Simp. ε* (r=2,5)", COLORS["ε*"]),
    ]
    for i, (key, lbl, col) in enumerate(series):
        vals = [d["results"][key]["ratio"] for d in hk]
        ax1.bar(x + (i - 1.5) * w, vals, width=w, color=col, edgecolor="#222222", linewidth=0.35, label=lbl)
    ax1.axhline(1.0, color="#111827", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=7.3)
    ax1.set_ylim(0.95, 1.38)
    ax1.set_ylabel("Exact optimality ratio L / L_OPT")
    ax1.set_title("(a) Exact Held-Karp DP gap (8 small grids, |F|≤18)")
    ax1.legend(ncol=2, fontsize=7.0, loc="upper left")

    # Panel (b): 5-layout adversarial Path/MST (complete) + RL coverage annotation
    adv_r2 = summary["adversarial_summary"]["2"]
    layouts = ["adv_corridor_1cell", "adv_comb_maze", "adv_narrow_doorways", "adv_bottleneck_rooms", "adv_spiral"]
    lnames = ["Corridor", "Comb\nmaze", "Narrow\ndoors", "Bottle-\nneck", "Inward\nspiral"]
    x2 = np.arange(len(layouts))
    w2 = 0.25
    for i, alg in enumerate(("BA*", "C*", "ε*")):
        rmap = {r["name"]: float(r["path_to_mst_ratio"]) for r in adv_r2[alg]["rows"]}
        vals = [rmap[l] for l in layouts]
        ax2.bar(x2 + (i - 1) * w2, vals, width=w2, color=COLORS[alg], edgecolor="#222222", linewidth=0.35, label=f"{alg} (r=2, 100%)")
    ax2.axhline(1.0, color="#111827", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lnames, fontsize=7.8)
    ax2.set_ylim(0, 2.38)
    ax2.set_ylabel("Path / MST lower-bound ratio")
    ax2.set_title("(b) Adversarial stress test (5 layouts, r=2)")
    ax2.legend(fontsize=7.2, loc="upper right")
    ax2.text(0.02, 0.975, "Pure RL (3k cap):\nr=2: 0/5 done (23.3% cov.)\nr=5: 1/5 done (65.0% cov.)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.6, color=COLORS["RL"],
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor=COLORS["RL"], linewidth=0.6))

    fig.subplots_adjust(wspace=0.25)
    save_fig(fig, "fig7_optimality_adversarial")


def fig8_rl_training_stochastic(summary: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.85), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): PPO training curves from train_r{2,5}_diag.jsonl
    for r_str, col, lbl in [("2", "#1f4e79", "r = 2"), ("5", "#b91c1c", "r = 5")]:
        recs = [json.loads(line) for line in (RL_LOGS / f"train_r{r_str}_diag.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        steps = np.array([d["env_steps"] for d in recs], dtype=float) / 1000.0
        cov = np.array([d.get("mean_coverage", np.nan) for d in recs], dtype=float)
        if np.nanmax(cov) <= 1.5:
            cov = cov * 100.0
        succ = np.array([d.get("success_rate", np.nan) for d in recs], dtype=float) * 100.0
        # 7-point moving average
        kernel = np.ones(7) / 7.0
        valid = np.isfinite(cov)
        ax1.plot(steps[valid], cov[valid], color=col, alpha=0.20, linewidth=0.8)
        if valid.sum() >= 7:
            sm = np.convolve(cov[valid], kernel, mode="valid")
            ax1.plot(steps[valid][3:-3], sm, color=col, linewidth=1.6, label=f"Mean ep. cov. ({lbl})")
        vs = np.isfinite(succ)
        if vs.sum() >= 7:
            sms = np.convolve(succ[vs], kernel, mode="valid")
            ax1.plot(steps[vs][3:-3], sms, color=col, linestyle="--", linewidth=1.2, label=f"Success rate ({lbl})")
        if r_str == "2":
            prev_stage = recs[0].get("stage", 0)
            for d in recs[1:]:
                st = d.get("stage", prev_stage)
                if st != prev_stage:
                    ax1.axvline(d["env_steps"] / 1000.0, color="#6b7280", linestyle=":", linewidth=0.8)
                    prev_stage = st

    ax1.set_xlabel("Training environment steps (thousands)")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(-3, 106)
    ax1.set_title("(a) PPO curriculum training (dotted: r=2 stages)")
    ax1.legend(fontsize=6.8, loc="center right", facecolor="white", framealpha=0.92)

    # Panel (b): Per-map stochastic RL medians + IQR vs deterministic
    # Align ordering: rand_01..rand_20, then indoor_*
    def _sort_key(d):
        n = d["name"]
        return (0 if n.startswith("rand_") else 1, n)

    s2 = sorted(summary["stochastic_rl_summary"]["2"]["per_map"], key=_sort_key)
    s5 = sorted(summary["stochastic_rl_summary"]["5"]["per_map"], key=_sort_key)
    rl_r2_data = json.loads((RL_RES / "rl_r2.json").read_text(encoding="utf-8"))
    rl_det2 = {d["name"]: d["coverage_pct"] for d in (rl_r2_data["results"]["random"] + rl_r2_data["results"]["indoor"])}
    names = [d["name"] for d in s2]
    idx = np.arange(len(names))
    short = [n.replace("rand_", "R").replace("indoor_apartment", "Apt").replace("indoor_office", "Off")
             .replace("indoor_warehouse", "Whs").replace("indoor_corridors", "Cor").replace("indoor_lab", "Lab")
             for n in names]

    med2 = [d["coverage_pct"]["median"] for d in s2]
    err2 = [[d["coverage_pct"]["median"] - d["coverage_pct"]["q1"] for d in s2],
            [d["coverage_pct"]["q3"] - d["coverage_pct"]["median"] for d in s2]]
    med5 = [d["coverage_pct"]["median"] for d in s5]
    err5 = [[d["coverage_pct"]["median"] - d["coverage_pct"]["q1"] for d in s5],
            [d["coverage_pct"]["q3"] - d["coverage_pct"]["median"] for d in s5]]

    ax2.errorbar(idx - 0.16, med2, yerr=err2, fmt="o", markersize=3.2, color="#1f4e79", capsize=2, linewidth=0.9, label="Stoch. r=2 median (IQR)")
    ax2.errorbar(idx + 0.16, med5, yerr=err5, fmt="s", markersize=3.2, color="#b91c1c", capsize=2, linewidth=0.9, label="Stoch. r=5 median (IQR)")
    ax2.scatter(idx, [rl_det2[n] for n in names], marker="x", s=16, color="#374151", linewidths=0.8, label="Det. r=2 (100k cap)")
    ax2.axvline(19.5, color="#6b7280", linestyle=":", linewidth=0.9)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(short, rotation=60, ha="right", fontsize=6.8)
    ax2.set_ylim(-2, 104)
    ax2.set_ylabel("Coverage (%)")
    ax2.set_title("(b) Per-map stochastic RL (30 trials, 5k cap) vs. det.")
    ax2.legend(fontsize=6.9, loc="lower left", facecolor="white", framealpha=0.92)

    fig.subplots_adjust(wspace=0.23)
    save_fig(fig, "fig8_rl_training_stochastic")


def main() -> None:
    summary = json.loads((DATA_DIR / "unified_summary.json").read_text(encoding="utf-8"))
    print("Generating unified figures...")
    fig1_4way_metrics(summary)
    fig2_coverage_curves(summary)
    fig3_trajectories(summary)
    fig5_scaling_profiling(summary)
    fig6_ablations_sensitivity(summary)
    fig7_optimality_adversarial(summary)
    fig8_rl_training_stochastic(summary)
    print("Done generating all figures.")


if __name__ == "__main__":
    main()
