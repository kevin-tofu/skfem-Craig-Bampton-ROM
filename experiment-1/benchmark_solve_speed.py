#!/usr/bin/env python
"""Compare per-pattern solve speed of full FEM and CB-ROM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from evaluate_fixture_cb_rom import (  # noqa: E402
    _build_cb_basis,
    _force_matrix,
    _master_dofs,
    _predict_patterns_cb_rom,
)
from benchmarks.fixture_plate.benchmark import FixturePatternBenchmark, assemble_solid_plate_base_system  # noqa: E402


def benchmark_solve_speed(
    *,
    input_npz: str | Path = "benchmarks/cb_fixture_rom/results/generated/random_fixture_results.npz",
    output_dir: str | Path = "benchmarks/cb_fixture_rom/results/solve_speed_comparison",
    n_patterns: int = 50,
    repeats: int = 5,
    seed: int = 0,
    internal_modes: int = 80,
    ridge: float = 1e-12,
) -> dict[str, Path]:
    input_npz = Path(input_npz)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(input_npz)
    patterns_all = data["patterns"].astype(np.int8)
    if n_patterns <= 0:
        raise ValueError("n_patterns must be positive.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    n_patterns = min(n_patterns, patterns_all.shape[0])

    rng = np.random.default_rng(seed)
    indices = rng.choice(patterns_all.shape[0], size=n_patterns, replace=False)
    patterns = patterns_all[indices]

    benchmark = FixturePatternBenchmark.default(n_support_candidates=patterns.shape[1])
    base_system = assemble_solid_plate_base_system(
        benchmark.mesh_data,
        thickness=benchmark.thickness,
        young_modulus=benchmark.young_modulus,
        poisson_ratio=benchmark.poisson_ratio,
        density=benchmark.density,
    )
    force_matrix = _force_matrix(benchmark, base_system.points_3d)

    cb_build_start = time.perf_counter()
    master_dofs = _master_dofs(benchmark, base_system, force_matrix)
    cb_basis, internal_dofs, eigenvalues = _build_cb_basis(
        base_system.stiffness_matrix,
        base_system.mass_matrix,
        master_dofs,
        internal_modes=internal_modes,
    )
    reduced_k = cb_basis.T @ (base_system.stiffness_matrix @ cb_basis)
    reduced_m = cb_basis.T @ (base_system.mass_matrix @ cb_basis)
    reduced_f = cb_basis.T @ force_matrix
    master_reduced_index = {int(dof): i for i, dof in enumerate(master_dofs)}
    cb_build_seconds = time.perf_counter() - cb_build_start

    full_times = []
    cb_times = []
    full_values = []
    cb_values = []
    for _ in range(repeats):
        full_start = time.perf_counter()
        full_result = _evaluate_full_fem_patterns(benchmark, base_system, patterns)
        full_times.append(time.perf_counter() - full_start)
        full_values.append(full_result)

        cb_start = time.perf_counter()
        cb_result = _predict_patterns_cb_rom(
            benchmark,
            patterns,
            reduced_k,
            reduced_m,
            reduced_f,
            base_system.nodal_dofs,
            master_reduced_index,
            ridge=ridge,
        )
        cb_times.append(time.perf_counter() - cb_start)
        cb_values.append(cb_result)

    full_times = np.asarray(full_times, dtype=float)
    cb_times = np.asarray(cb_times, dtype=float)
    error = np.asarray(full_values[-1]) - np.asarray(cb_values[-1])

    rows = [
        _row("Full FEM", full_times, n_patterns),
        _row("CB-ROM", cb_times, n_patterns, build_seconds=cb_build_seconds),
    ]
    speedup = float(np.mean(full_times) / np.mean(cb_times))
    summary = {
        "input_npz": str(input_npz),
        "output_dir": str(output_dir),
        "n_patterns": int(n_patterns),
        "repeats": int(repeats),
        "seed": int(seed),
        "internal_modes": int(eigenvalues.size),
        "n_master_dofs": int(master_dofs.size),
        "n_internal_dofs": int(internal_dofs.size),
        "n_reduced_dofs": int(cb_basis.shape[1]),
        "cb_build_seconds": float(cb_build_seconds),
        "speedup_full_fem_over_cb_rom": speedup,
        "max_abs_metric_error_last_repeat": float(np.max(np.abs(error))),
        "mean_abs_metric_error_last_repeat": float(np.mean(np.abs(error))),
        "methods": rows,
    }

    csv_path = output_dir / "solve_speed_comparison.csv"
    json_path = output_dir / "solve_speed_comparison.json"
    plot_path = output_dir / "solve_speed_comparison.png"
    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_speed(plot_path, rows)
    return {"csv": csv_path, "json": json_path, "plot": plot_path}


def _evaluate_full_fem_patterns(
    benchmark: FixturePatternBenchmark,
    base_system,
    patterns: np.ndarray,
) -> np.ndarray:
    return np.asarray([benchmark._evaluate_one_from_base(base_system, pattern) for pattern in patterns])


def _row(name: str, times: np.ndarray, n_patterns: int, *, build_seconds: float | None = None) -> dict[str, float | str]:
    return {
        "method": name,
        "repeats": int(times.size),
        "n_patterns": int(n_patterns),
        "mean_total_seconds": float(np.mean(times)),
        "std_total_seconds": float(np.std(times)),
        "min_total_seconds": float(np.min(times)),
        "max_total_seconds": float(np.max(times)),
        "mean_seconds_per_pattern": float(np.mean(times) / n_patterns),
        "std_seconds_per_pattern": float(np.std(times / n_patterns)),
        "build_seconds": build_seconds,
    }


def _write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    fieldnames = [
        "method",
        "repeats",
        "n_patterns",
        "mean_total_seconds",
        "std_total_seconds",
        "min_total_seconds",
        "max_total_seconds",
        "mean_seconds_per_pattern",
        "std_seconds_per_pattern",
        "build_seconds",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_speed(path: Path, rows: list[dict[str, float | str]]) -> None:
    import matplotlib.pyplot as plt

    labels = [str(row["method"]) for row in rows]
    values_ms = [1000.0 * float(row["mean_seconds_per_pattern"]) for row in rows]
    errors_ms = [1000.0 * float(row["std_seconds_per_pattern"]) for row in rows]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.bar(labels, values_ms, yerr=errors_ms, capsize=5)
    ax.set_ylabel("Milliseconds / pattern solve")
    ax.set_title("Full FEM vs CB-ROM solve time")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npz", default="benchmarks/cb_fixture_rom/results/generated/random_fixture_results.npz")
    parser.add_argument("--output-dir", default="benchmarks/cb_fixture_rom/results/solve_speed_comparison")
    parser.add_argument("--n-patterns", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--internal-modes", type=int, default=80)
    parser.add_argument("--ridge", type=float, default=1e-12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = benchmark_solve_speed(
        input_npz=args.input_npz,
        output_dir=args.output_dir,
        n_patterns=args.n_patterns,
        repeats=args.repeats,
        seed=args.seed,
        internal_modes=args.internal_modes,
        ridge=args.ridge,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
