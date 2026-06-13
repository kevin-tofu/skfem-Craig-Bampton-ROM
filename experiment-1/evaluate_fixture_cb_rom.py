#!/usr/bin/env python
"""Evaluate fixture support patterns with a Craig-Bampton ROM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarks.fixture_plate.benchmark import (  # noqa: E402
    FixturePatternBenchmark,
    assemble_solid_plate_base_system,
    make_solid_force_vector,
    support_pattern_to_fixed_solid_nodes,
)


def evaluate_fixture_cb_rom(
    *,
    input_npz: str | Path = "benchmarks/cb_fixture_rom/results/generated/random_fixture_results.npz",
    output_dir: str | Path = "benchmarks/cb_fixture_rom/results/fixture_cb_rom_evaluation",
    max_patterns: int | None = None,
    internal_modes: int = 80,
    ridge: float = 1e-12,
) -> dict[str, Path]:
    total_start = time.perf_counter()
    input_npz = Path(input_npz)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(input_npz)
    patterns = data["patterns"].astype(np.int8)
    metrics = data["metrics"].astype(float)
    metric_names = [str(value) for value in data["metric_names"].tolist()]
    n_samples = patterns.shape[0]
    n_metrics, n_loads = metrics.shape[1], metrics.shape[2]
    target_names = [
        f"{metric_name}_load_{load_index + 1}"
        for metric_name in metric_names
        for load_index in range(n_loads)
    ]
    if max_patterns is None:
        eval_indices = np.arange(n_samples, dtype=np.int64)
    else:
        if max_patterns <= 0:
            raise ValueError("max_patterns must be positive.")
        eval_indices = np.arange(min(max_patterns, n_samples), dtype=np.int64)

    benchmark = FixturePatternBenchmark.default(n_support_candidates=patterns.shape[1])
    base_system = assemble_solid_plate_base_system(
        benchmark.mesh_data,
        thickness=benchmark.thickness,
        young_modulus=benchmark.young_modulus,
        poisson_ratio=benchmark.poisson_ratio,
        density=benchmark.density,
    )
    force_matrix = _force_matrix(benchmark, base_system.points_3d)

    build_start = time.perf_counter()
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
    build_seconds = time.perf_counter() - build_start

    solve_start = time.perf_counter()
    y_pred = _predict_patterns_cb_rom(
        benchmark,
        patterns[eval_indices],
        reduced_k,
        reduced_m,
        reduced_f,
        base_system.nodal_dofs,
        master_reduced_index,
        ridge=ridge,
    )
    solve_seconds = time.perf_counter() - solve_start

    n_eval = int(eval_indices.size)
    y_true = metrics[eval_indices].reshape(n_eval, n_metrics * n_loads)
    y_pred_flat = y_pred.reshape(n_eval, n_metrics * n_loads)

    rows: list[dict[str, int | float | str]] = []
    summaries: list[dict[str, int | float | str]] = []
    for target_index, target_name in enumerate(target_names):
        metric_index = target_index // n_loads
        load_case = target_index % n_loads + 1
        summary = _summary_row_all(
            target_name,
            metric_names[metric_index],
            load_case,
            y_true[:, target_index],
            y_pred_flat[:, target_index],
        )
        summaries.append(summary)
        rows.extend(_comparison_rows_all(target_name, eval_indices, y_true[:, target_index], y_pred_flat[:, target_index]))
        _plot_ground_truth_vs_cb_rom_all(
            output_dir / f"{target_name}_ground_truth_vs_cb_rom.png",
            target_name,
            y_true[:, target_index],
            y_pred_flat[:, target_index],
            summary,
        )

    elapsed_seconds = time.perf_counter() - total_start
    comparison_npz = output_dir / "metric_comparison.npz"
    comparison_csv = output_dir / "metric_comparison.csv"
    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    model_npz = output_dir / "cb_rom_model.npz"
    np.savez_compressed(
        comparison_npz,
        eval_indices=eval_indices.astype(np.int64),
        target_names=np.asarray(target_names),
        y_true=y_true,
        y_cb_rom=y_pred_flat,
    )
    np.savez_compressed(
        model_npz,
        cb_basis=cb_basis.astype(np.float32),
        master_dofs=master_dofs.astype(np.int64),
        internal_dofs=internal_dofs.astype(np.int64),
        reduced_k=reduced_k.astype(np.float64),
        reduced_m=reduced_m.astype(np.float64),
        reduced_f=reduced_f.astype(np.float64),
        fixed_interface_eigenvalues=eigenvalues.astype(np.float64),
        target_names=np.asarray(target_names),
        ridge=np.asarray(ridge),
    )
    _write_metric_comparison_csv(comparison_csv, rows)
    _write_summary_csv(summary_csv, summaries)
    summary_json.write_text(
        json.dumps(
            {
                "model": "fixture_cb_rom",
                "meaning": (
                    "Craig-Bampton ROM evaluation of a single fixture-plate benchmark; "
                    "support-candidate and load DOFs are retained as masters, and each "
                    "fixture pattern changes only the active Dirichlet constraints on "
                    "those retained master DOFs."
                ),
                "input_npz": str(input_npz),
                "output_dir": str(output_dir),
                "n_samples": int(n_samples),
                "n_eval_patterns": n_eval,
                "max_patterns": max_patterns,
                "internal_modes": int(eigenvalues.size),
                "n_master_dofs": int(master_dofs.size),
                "n_internal_dofs": int(internal_dofs.size),
                "n_reduced_dofs": int(cb_basis.shape[1]),
                "ridge": ridge,
                "elapsed_seconds": elapsed_seconds,
                "build_seconds": build_seconds,
                "solve_seconds": solve_seconds,
                "solve_seconds_per_condition": solve_seconds / n_eval,
                "targets": summaries,
                "outputs": {
                    "metric_comparison_npz": str(comparison_npz),
                    "metric_comparison_csv": str(comparison_csv),
                    "summary_csv": str(summary_csv),
                    "summary_json": str(summary_json),
                    "model_npz": str(model_npz),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "metric_comparison_npz": comparison_npz,
        "metric_comparison_csv": comparison_csv,
        "summary_csv": summary_csv,
        "summary_json": summary_json,
        "model_npz": model_npz,
    }


def _summary_row_all(
    target: str,
    metric_name: str,
    load_case: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int | float | str]:
    error = y_true - y_pred
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {
        "target": target,
        "metric_name": metric_name,
        "load_case": int(load_case),
        "n_eval": int(y_true.size),
        "eval_rmse": float(np.sqrt(np.mean(error**2))),
        "eval_mae": float(np.mean(np.abs(error))),
        "eval_max_abs_error": float(np.max(np.abs(error))),
        "eval_mean_error": float(np.mean(error)),
        "eval_std_error": float(np.std(error)),
        "eval_r2": float(r2),
    }


def _comparison_rows_all(
    target: str,
    pattern_indices: np.ndarray,
    y_true: np.ndarray,
    y_cb_rom: np.ndarray,
) -> list[dict[str, int | float | str]]:
    return [
        {
            "target": target,
            "pattern_index": int(pattern_index),
            "ground_truth": float(truth),
            "cb_rom": float(cb_rom),
            "error": float(truth - cb_rom),
            "abs_error": float(abs(truth - cb_rom)),
        }
        for pattern_index, truth, cb_rom in zip(pattern_indices, y_true, y_cb_rom, strict=True)
    ]


def _write_metric_comparison_csv(path: Path, rows: list[dict[str, int | float | str]]) -> None:
    fieldnames = ["target", "pattern_index", "ground_truth", "cb_rom", "error", "abs_error"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_csv(path: Path, rows: list[dict[str, int | float | str]]) -> None:
    fieldnames = [
        "target",
        "metric_name",
        "load_case",
        "n_eval",
        "eval_rmse",
        "eval_mae",
        "eval_max_abs_error",
        "eval_mean_error",
        "eval_std_error",
        "eval_r2",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_ground_truth_vs_cb_rom_all(
    path: Path,
    target: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    summary: dict[str, int | float | str],
) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.concatenate([y_true, y_pred])
    lower = float(np.min(values))
    upper = float(np.max(values))
    padding = 0.04 * (upper - lower) if upper > lower else max(abs(upper), 1.0) * 0.04
    limits = (lower - padding, upper + padding)

    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.scatter(y_true, y_pred, s=9, alpha=0.35, linewidths=0)
    ax.plot(limits, limits, color="black", linewidth=0.9)
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Ground Truth")
    ax.set_ylabel("CB-ROM")
    ax.set_title(f"{target}\nR2={float(summary['eval_r2']):.6g}, MAE={float(summary['eval_mae']):.3g}")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _force_matrix(benchmark: FixturePatternBenchmark, points_3d: np.ndarray) -> np.ndarray:
    forces = []
    for load in benchmark.loads:
        force_vector, _, _ = make_solid_force_vector(
            points_3d,
            (load,),
            spread_radius=benchmark.load_spread_radius,
        )
        forces.append(force_vector)
    return np.column_stack(forces)


def _master_dofs(benchmark: FixturePatternBenchmark, base_system, force_matrix: np.ndarray) -> np.ndarray:
    all_supported_pattern = np.ones(benchmark.n_variables, dtype=np.int8)
    fixed_nodes = support_pattern_to_fixed_solid_nodes(
        all_supported_pattern,
        benchmark.mesh_data,
        support_radius=benchmark.support_radius,
    )
    support_dofs = base_system.nodal_dofs[:, fixed_nodes].reshape(-1)
    load_dofs = np.flatnonzero(np.any(np.abs(force_matrix) > 0.0, axis=1))
    return np.unique(np.concatenate([support_dofs, load_dofs])).astype(np.int64)


def _build_cb_basis(k_matrix, m_matrix, master_dofs: np.ndarray, *, internal_modes: int):
    from scipy.sparse.linalg import eigsh, splu

    n_dofs = int(k_matrix.shape[0])
    master_dofs = np.asarray(master_dofs, dtype=np.int64)
    is_master = np.zeros(n_dofs, dtype=bool)
    is_master[master_dofs] = True
    internal_dofs = np.flatnonzero(~is_master).astype(np.int64)

    k_ii = k_matrix[internal_dofs, :][:, internal_dofs].tocsc()
    k_ib = k_matrix[internal_dofs, :][:, master_dofs].tocsc()
    m_ii = m_matrix[internal_dofs, :][:, internal_dofs].tocsc()

    solver = splu(k_ii)
    constraint_modes = solver.solve(-k_ib.toarray())
    n_modes = min(internal_modes, max(int(k_ii.shape[0]) - 2, 0))
    if n_modes > 0:
        eigenvalues, fixed_interface_modes = eigsh(
            k_ii,
            k=n_modes,
            M=m_ii,
            sigma=0.0,
            which="LM",
        )
        order = np.argsort(eigenvalues)
        eigenvalues = np.real(eigenvalues[order])
        fixed_interface_modes = np.real(fixed_interface_modes[:, order])
    else:
        eigenvalues = np.asarray([], dtype=float)
        fixed_interface_modes = np.zeros((internal_dofs.size, 0), dtype=float)

    n_master = master_dofs.size
    basis = np.zeros((n_dofs, n_master + fixed_interface_modes.shape[1]), dtype=float)
    basis[master_dofs, :n_master] = np.eye(n_master)
    basis[internal_dofs, :n_master] = constraint_modes
    basis[internal_dofs, n_master:] = fixed_interface_modes
    return basis, internal_dofs, eigenvalues


def _predict_patterns_cb_rom(
    benchmark: FixturePatternBenchmark,
    patterns: np.ndarray,
    reduced_k: np.ndarray,
    reduced_m: np.ndarray,
    reduced_f: np.ndarray,
    nodal_dofs: np.ndarray,
    master_reduced_index: dict[int, int],
    *,
    ridge: float,
) -> np.ndarray:
    omega = 2.0 * np.pi * benchmark.dynamic_frequency_hz
    n_reduced = reduced_k.shape[0]
    all_reduced = np.arange(n_reduced)
    cb_rom_values = []
    for pattern in patterns:
        fixed_dofs = _fixed_dofs_for_pattern(benchmark, pattern, nodal_dofs)
        constrained = np.asarray(
            [master_reduced_index[int(dof)] for dof in fixed_dofs if int(dof) in master_reduced_index],
            dtype=np.int64,
        )
        free_reduced = np.setdiff1d(all_reduced, np.unique(constrained), assume_unique=False)
        static = _active_set_static(reduced_k, reduced_f, free_reduced, ridge=ridge)
        dynamic = _active_set_dynamic(
            reduced_k,
            reduced_m,
            reduced_f,
            free_reduced,
            omega=omega,
            loss_factor=benchmark.loss_factor,
            ridge=ridge,
        )
        cb_rom_values.append(np.vstack([static, dynamic]))
    return np.asarray(cb_rom_values, dtype=float)


def _fixed_dofs_for_pattern(
    benchmark: FixturePatternBenchmark,
    pattern: np.ndarray,
    nodal_dofs: np.ndarray,
) -> np.ndarray:
    fixed_nodes = support_pattern_to_fixed_solid_nodes(
        pattern,
        benchmark.mesh_data,
        support_radius=benchmark.support_radius,
    )
    return np.unique(nodal_dofs[:, fixed_nodes].reshape(-1)).astype(np.int64)


def _active_set_static(
    reduced_k: np.ndarray,
    reduced_f: np.ndarray,
    free_reduced: np.ndarray,
    *,
    ridge: float,
) -> np.ndarray:
    k_ff = reduced_k[np.ix_(free_reduced, free_reduced)]
    f_f = reduced_f[free_reduced, :]
    coeffs = _solve_dense(_regularize(k_ff, ridge), f_f)
    q = np.zeros((reduced_k.shape[0], reduced_f.shape[1]), dtype=float)
    q[free_reduced, :] = coeffs
    return np.einsum("ij,ij->j", reduced_f, q)


def _active_set_dynamic(
    reduced_k: np.ndarray,
    reduced_m: np.ndarray,
    reduced_f: np.ndarray,
    free_reduced: np.ndarray,
    *,
    omega: float,
    loss_factor: float,
    ridge: float,
) -> np.ndarray:
    a = (1.0 + 1j * loss_factor) * reduced_k - (omega**2) * reduced_m
    a_ff = a[np.ix_(free_reduced, free_reduced)]
    f_f = reduced_f[free_reduced, :]
    coeffs = _solve_dense(_regularize(a_ff, ridge), f_f.astype(complex))
    q = np.zeros((reduced_k.shape[0], reduced_f.shape[1]), dtype=complex)
    q[free_reduced, :] = coeffs
    return np.abs(np.einsum("ij,ij->j", reduced_f, q))


def _regularize(matrix: np.ndarray, ridge: float) -> np.ndarray:
    if ridge <= 0.0:
        return matrix
    scale = max(float(np.mean(np.abs(np.diag(matrix)))), 1.0)
    return matrix + ridge * scale * np.eye(matrix.shape[0], dtype=matrix.dtype)


def _solve_dense(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix) @ rhs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-npz", default="benchmarks/cb_fixture_rom/results/generated/random_fixture_results.npz")
    parser.add_argument("--output-dir", default="benchmarks/cb_fixture_rom/results/fixture_cb_rom_evaluation")
    parser.add_argument("--max-patterns", type=int, default=None)
    parser.add_argument("--internal-modes", type=int, default=80)
    parser.add_argument("--ridge", type=float, default=1e-12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = evaluate_fixture_cb_rom(
        input_npz=args.input_npz,
        output_dir=args.output_dir,
        max_patterns=args.max_patterns,
        internal_modes=args.internal_modes,
        ridge=args.ridge,
    )
    for key, path in paths.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
