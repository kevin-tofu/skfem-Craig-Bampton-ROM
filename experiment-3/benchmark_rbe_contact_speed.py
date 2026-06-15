#!/usr/bin/env python
"""Benchmark experiment-3 active RBE/contact modal-analysis costs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import evaluate_rbe_contact_modal_analysis as modal


def time_call(fn, *, repeats: int):
    result = fn()
    start = time.perf_counter()
    for _ in range(repeats):
        result = fn()
    return result, (time.perf_counter() - start) / max(repeats, 1)


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_speed_comparison(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row["case"]) for row in rows]
    x = np.arange(len(rows))

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4), constrained_layout=True)
    axes = axes.ravel()

    first_freq = np.asarray([float(row["first_frequency_hz"]) for row in rows])
    axes[0].bar(x, first_freq, width=0.55)
    axes[0].set_ylabel("Frequency [Hz]")
    axes[0].set_title("First Mode")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].grid(True, axis="y", alpha=0.25)

    dofs = np.asarray([float(row["free_dofs"]) for row in rows])
    axes[1].bar(x, dofs, width=0.55, color="#667085")
    axes[1].set_ylabel("Free DoF")
    axes[1].set_title("System Size")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)

    build_ms = 1000.0 * np.asarray([float(row["build_seconds"]) for row in rows])
    axes[2].bar(x, build_ms, width=0.55, color="#2f7d59")
    axes[2].set_ylabel("Milliseconds")
    axes[2].set_title("Build K/M")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right")
    axes[2].grid(True, axis="y", alpha=0.25)

    solve_ms = 1000.0 * np.asarray([float(row["modal_solve_seconds"]) for row in rows])
    axes[3].bar(x, solve_ms, width=0.55, color="#8c4f2b")
    axes[3].set_ylabel("Milliseconds / solve")
    axes[3].set_title("Modal Solve")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, rotation=20, ha="right")
    axes[3].grid(True, axis="y", alpha=0.25)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def benchmark_case(
    case: str,
    *,
    mode_count: int,
    repeats: int,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
    preload_stiffness: float,
) -> dict[str, float | int | str]:
    if case == "rbe3_preload_active":
        build_start = time.perf_counter()
        workpiece, fixtures, active_names, stiffness, mass, fixed_dofs = modal.build_rbe3_preload_system(
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
            preload_stiffness=preload_stiffness,
        )
        build_seconds = time.perf_counter() - build_start
    elif case == "tied_contact_active":
        build_start = time.perf_counter()
        workpiece, fixtures, active_names, fixture_maps, stiffness, mass, fixed_dofs = modal.build_tied_contact_system(
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
        )
        build_seconds = time.perf_counter() - build_start
    else:
        raise ValueError(f"unknown case: {case}")

    result, modal_solve_seconds = time_call(
        lambda: modal.solve_generalized_modes(stiffness, mass, fixed_dofs, mode_count=mode_count),
        repeats=repeats,
    )
    rows = modal.mode_rows(result.eigenvalues)
    first_frequency = float(rows[0]["frequency_hz"]) if rows else float("nan")

    return {
        "case": case,
        "mode_count": int(result.eigenvalues.size),
        "workpiece_dofs": int(workpiece.stiffness.shape[0]),
        "system_dofs_before_fixed": int(result.full_dofs),
        "free_dofs": int(result.free_dofs),
        "n_active_fixtures": int(len(active_names)),
        "first_frequency_hz": first_frequency,
        "build_seconds": float(build_seconds),
        "modal_solve_seconds": float(modal_solve_seconds),
        "total_seconds_per_run": float(build_seconds + modal_solve_seconds),
        "young_modulus": float(young_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "preload_stiffness": float(preload_stiffness if case == "rbe3_preload_active" else 0.0),
    }


def benchmark_speed(
    *,
    output_dir: str | Path = "results/experiment3_rbe_contact_speed",
    mode_count: int = 12,
    repeats: int = 3,
    young_modulus: float = modal.ALUMINUM_YOUNG_MODULUS,
    poisson_ratio: float = modal.ALUMINUM_POISSON_RATIO,
    density: float = modal.ALUMINUM_DENSITY,
    preload_stiffness: float = modal.DEFAULT_PRELOAD_STIFFNESS,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        benchmark_case(
            "rbe3_preload_active",
            mode_count=mode_count,
            repeats=repeats,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
            preload_stiffness=preload_stiffness,
        ),
        benchmark_case(
            "tied_contact_active",
            mode_count=mode_count,
            repeats=repeats,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
            preload_stiffness=preload_stiffness,
        ),
    ]

    csv_path = output_dir / "speed_comparison.csv"
    json_path = output_dir / "speed_comparison.json"
    plot_path = output_dir / "speed_comparison.png"
    write_csv(csv_path, rows)
    plot_speed_comparison(plot_path, rows)
    summary = {
        "sample": "experiment3_rbe_contact_speed",
        "meaning": "Build and active constrained modal-solve timing for experiment-3 RBE/contact systems.",
        "mode_count": int(mode_count),
        "repeats": int(repeats),
        "rows": rows,
        "outputs": {
            "csv": str(csv_path),
            "json": str(json_path),
            "plot": str(plot_path),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/experiment3_rbe_contact_speed")
    parser.add_argument("--mode-count", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--young-modulus", type=float, default=modal.ALUMINUM_YOUNG_MODULUS)
    parser.add_argument("--poisson-ratio", type=float, default=modal.ALUMINUM_POISSON_RATIO)
    parser.add_argument("--density", type=float, default=modal.ALUMINUM_DENSITY)
    parser.add_argument("--preload-stiffness", type=float, default=modal.DEFAULT_PRELOAD_STIFFNESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = benchmark_speed(
        output_dir=args.output_dir,
        mode_count=args.mode_count,
        repeats=args.repeats,
        young_modulus=args.young_modulus,
        poisson_ratio=args.poisson_ratio,
        density=args.density,
        preload_stiffness=args.preload_stiffness,
    )
    print(f"wrote: {summary['outputs']['json']}")
    for row in summary["rows"]:
        print(
            f"{row['case']}: modes={row['mode_count']}, free_dofs={row['free_dofs']}, "
            f"build_ms={1000.0 * row['build_seconds']:.3f}, "
            f"solve_ms={1000.0 * row['modal_solve_seconds']:.3f}, "
            f"first_frequency_hz={row['first_frequency_hz']:.6g}"
        )
    print(f"plot: {summary['outputs']['plot']}")


if __name__ == "__main__":
    main()
