#!/usr/bin/env python
"""Evaluate fixed-interface modes used by the 3D experiment-2 CB-ROM samples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scikit_fem_explicit_ref_rbe3_preload_cb_rom as rbe3_sample  # noqa: E402
import scikit_fem_tied_fixture_cb_rom as tied_sample  # noqa: E402


def build_tied_problem():
    workpiece = tied_sample.assemble_workpiece(young_modulus=1.0, poisson_ratio=0.30)
    fixtures = [
        tied_sample.build_fixture(
            name=spec.name,
            workpiece=workpiece,
            x_range=spec.x_range,
            y_range=spec.y_range,
            height=0.20,
            nx=spec.nx,
            ny=spec.ny,
            nz=2,
            young_modulus=10.0,
            poisson_ratio=0.30,
        )
        for spec in tied_sample.fixture_specs("fixture")
    ]
    force = tied_sample.make_workpiece_force(workpiece)
    return workpiece, fixtures, force


def build_rbe3_problem():
    workpiece = rbe3_sample.assemble_workpiece()
    fixed_dofs = rbe3_sample.spatial_321_constraint_dofs(workpiece)
    fixtures = [
        rbe3_sample.make_preload_fixture(
            spec.name,
            workpiece,
            x_range=spec.x_range,
            y_range=spec.y_range,
            stiffness=25.0,
            target_displacement=0.030,
        )
        for spec in rbe3_sample.fixture_specs("preload")
    ]
    return workpiece, fixtures, fixed_dofs


def nodal_vectors(part, displacement: np.ndarray) -> np.ndarray:
    return displacement[part.nodal_dofs].T.copy()


def write_mode_vtu(path: Path, part, mode_vector: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = nodal_vectors(part, mode_vector)
    part.mesh.save(
        path,
        point_data={
            "mode_displacement": vectors,
        },
    )


def mode_rows(eigenvalues: np.ndarray) -> list[dict[str, float | int]]:
    rows = []
    for index, eigenvalue in enumerate(eigenvalues, start=1):
        value = max(float(eigenvalue), 0.0)
        angular = float(np.sqrt(value))
        rows.append(
            {
                "mode_index": index,
                "eigenvalue": float(eigenvalue),
                "angular_frequency_unit_mass": angular,
                "frequency_unit_mass": angular / (2.0 * np.pi),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_modes(path: Path, rows: list[dict[str, float | int]], title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.asarray([int(row["mode_index"]) for row in rows])
    frequencies = np.asarray([float(row["frequency_unit_mass"]) for row in rows])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(indices, frequencies, marker="o", linewidth=1.4)
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Frequency, unit mass")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate_tied_modes(output_dir: Path, *, mode_count: int) -> dict[str, object]:
    workpiece, fixtures, force = build_tied_problem()
    rom = tied_sample.build_cb_rom(workpiece, force, fixtures, internal_modes=mode_count)
    n_master = int(rom.master_dofs.size)
    eigenvalues = rom.fixed_interface_eigenvalues
    rows = mode_rows(eigenvalues)

    case_dir = output_dir / "tied_fixture"
    csv_path = case_dir / "fixed_interface_modes.csv"
    plot_path = case_dir / "fixed_interface_modes.png"
    write_csv(csv_path, rows)
    plot_modes(plot_path, rows, "Tied Fixture Fixed-Interface Modes")

    mode_paths = []
    for mode_index in range(eigenvalues.size):
        mode_vector = rom.basis[:, n_master + mode_index]
        vtu_path = case_dir / "vtu" / f"mode_{mode_index + 1:03d}.vtu"
        write_mode_vtu(vtu_path, workpiece, mode_vector)
        mode_paths.append(str(vtu_path))

    return {
        "case": "tied_fixture",
        "workpiece_full_dofs": int(workpiece.stiffness.shape[0]),
        "master_dofs": int(rom.master_dofs.size),
        "internal_dofs": int(rom.internal_dofs.size),
        "mode_count": int(eigenvalues.size),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "vtu": mode_paths,
        "modes": rows,
    }


def evaluate_rbe3_modes(output_dir: Path, *, mode_count: int) -> dict[str, object]:
    workpiece, fixtures, fixed_dofs = build_rbe3_problem()
    rom = rbe3_sample.build_cb_rom(workpiece, fixtures, fixed_dofs, internal_modes=mode_count)
    n_master = int(rom.master_dofs.size)
    eigenvalues = rom.fixed_interface_eigenvalues
    rows = mode_rows(eigenvalues)

    case_dir = output_dir / "rbe3_preload"
    csv_path = case_dir / "fixed_interface_modes.csv"
    plot_path = case_dir / "fixed_interface_modes.png"
    write_csv(csv_path, rows)
    plot_modes(plot_path, rows, "RBE3 Preload Fixed-Interface Modes")

    mode_paths = []
    for mode_index in range(eigenvalues.size):
        mode_vector = rom.basis[:, n_master + mode_index]
        vtu_path = case_dir / "vtu" / f"mode_{mode_index + 1:03d}.vtu"
        write_mode_vtu(vtu_path, workpiece, mode_vector)
        mode_paths.append(str(vtu_path))

    return {
        "case": "rbe3_preload",
        "workpiece_full_dofs": int(workpiece.stiffness.shape[0]),
        "master_dofs": int(rom.master_dofs.size),
        "internal_dofs": int(rom.internal_dofs.size),
        "mode_count": int(eigenvalues.size),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "vtu": mode_paths,
        "modes": rows,
    }


def evaluate_component_modal_analysis(
    *,
    output_dir: str | Path = "results/experiment2_modal_analysis",
    mode_count: int = 12,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tied = evaluate_tied_modes(output_dir, mode_count=mode_count)
    rbe3 = evaluate_rbe3_modes(output_dir, mode_count=mode_count)
    summary = {
        "sample": "experiment2_component_modal_analysis",
        "meaning": (
            "Fixed-interface modal analysis of the 3D workpiece internal DOFs "
            "used by the experiment-2 Craig-Bampton ROMs. Unit mass is used, "
            "matching the static sample implementations."
        ),
        "mode_count": int(mode_count),
        "cases": [tied, rbe3],
    }
    json_path = output_dir / "modal_analysis_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["json"] = str(json_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/experiment2_modal_analysis")
    parser.add_argument("--mode-count", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = evaluate_component_modal_analysis(output_dir=args.output_dir, mode_count=args.mode_count)
    print(f"wrote: {summary['json']}")
    for case in summary["cases"]:
        print(
            f"{case['case']}: modes={case['mode_count']}, "
            f"full_dofs={case['workpiece_full_dofs']}, "
            f"master_dofs={case['master_dofs']}, "
            f"internal_dofs={case['internal_dofs']}"
        )
        print(f"  csv: {case['csv']}")
        print(f"  plot: {case['plot']}")
        print(f"  vtu_dir: {Path(case['vtu'][0]).parent if case['vtu'] else ''}")


if __name__ == "__main__":
    main()
