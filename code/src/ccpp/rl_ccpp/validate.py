"""Held-out training-distribution validation (seeds 900_000..900_049).

Never uses evaluation maps (rand_01..20 seeds 42..61 or indoor_*).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .benchmark import compute_metrics, find_free_start, print_summary, run_rl_suite
from .env_wrapper import GridEnvironment
from .train import DEFAULT_CURRICULUM, generate_training_map


# Validation suite spanning eval-like map sizes (stages 2-4) with disjoint seeds.
VALIDATION_STAGES = [2, 2, 2, 3, 3, 3, 4, 4, 4, 4]
VALIDATION_SEED_BASE = 900_000


def build_validation_maps(
    seed_base: int = VALIDATION_SEED_BASE,
    stages: Sequence[int] = VALIDATION_STAGES,
):
    maps = []
    for i, stage in enumerate(stages):
        seed = seed_base + i
        assert not (42 <= seed <= 61)
        grid, meta = generate_training_map(int(stage), seed)
        maps.append((f"val_{i:02d}_s{stage}_{meta['type'][:4]}", grid))
    return maps


def evaluate(
    sense_radius: int,
    model_path: Optional[str] = None,
    diagonal: bool = True,
    escape_steps: Optional[int] = None,
    max_steps: int = 100000,
    device: str = "auto",
    stages: Sequence[int] = VALIDATION_STAGES,
    seed_base: int = VALIDATION_SEED_BASE,
):
    maps = build_validation_maps(seed_base=seed_base, stages=stages)
    results, trails = run_rl_suite(
        maps, sense_radius=sense_radius, model_path=model_path,
        diagonal=diagonal, max_steps=max_steps, device=device,
        escape_steps=escape_steps,
    )
    label = (
        f"RL validation (r={sense_radius}, diagonal={diagonal}, "
        f"escape_steps={escape_steps}, device={device})"
    )
    print_summary(label, results)
    n = max(1, len(results))
    mean = {
        "coverage_pct": sum(r["coverage_pct"] for r in results) / n,
        "overlap_pct": sum(r["overlap_pct"] for r in results) / n,
        "path_length": sum(r["path_length"] for r in results) / n,
        "num_turns": sum(r["num_turns"] for r in results) / n,
        "steps": sum(r["steps"] for r in results) / n,
        "time_per_step_ms": sum(r["time_per_step_ms"] for r in results) / n,
        "ok_rate": sum(1 for r in results if r["ok"]) / n,
    }
    print(
        f"\nSUMMARY n={n} mean_cov={mean['coverage_pct']:.2f}% "
        f"mean_overlap={mean['overlap_pct']:.2f}% mean_len={mean['path_length']:.1f} "
        f"mean_turns={mean['num_turns']:.1f} mean_steps={mean['steps']:.1f} "
        f"mean_ms_step={mean['time_per_step_ms']:.3f} ok_rate={mean['ok_rate']:.2f}"
    )
    return results, trails, mean


def main(argv=None):
    p = argparse.ArgumentParser(description="Held-out training-distribution validation")
    p.add_argument("--sense-radius", type=int, default=2, choices=[2, 5])
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--diagonal", action="store_true", default=True)
    p.add_argument("--ortho", action="store_true")
    p.add_argument("--escape-steps", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--json-out", type=str, default=None)
    args = p.parse_args(argv)
    diagonal = not args.ortho
    results, _trails, mean = evaluate(
        sense_radius=args.sense_radius,
        model_path=args.model_path,
        diagonal=diagonal,
        escape_steps=args.escape_steps,
        max_steps=args.max_steps,
        device=args.device,
    )
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {"results": [{k: v for k, v in r.items() if k != "coverage_curve"}
                             for r in results], "mean": mean},
                f, indent=2,
            )


if __name__ == "__main__":
    main()
