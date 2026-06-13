"""Shared geometry helpers for experiment-2 component CB-ROM samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


WORKPIECE_X_RANGE = (0.0, 4.0)
WORKPIECE_Y_RANGE = (0.0, 3.0)
WORKPIECE_Z_RANGE = (0.0, 0.25)
WORKPIECE_NX = 32
WORKPIECE_NY = 12
WORKPIECE_NZ = 2
FIXTURE_RANDOM_SEED = 20260614
MIN_FIXTURES_PER_EDGE = 2
MAX_FIXTURES_PER_EDGE = 5
FIXTURES_PER_EDGE = 5

@dataclass(frozen=True)
class OuterFixtureSpec:
    name: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    nx: int
    ny: int


def workpiece_notches() -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    """Two rectangular edge cutouts in the plate footprint."""

    return (
        ((0.875, 1.375), (0.0, 0.25)),
        ((2.625, 3.125), (2.5, 3.0)),
    )


def workpiece_holes() -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    """Two internal rectangular through-holes near the center of the footprint."""

    return (
        ((1.25, 1.625), (1.25, 1.75)),
        ((2.375, 2.75), (1.25, 1.75)),
    )


def fixture_specs(prefix: str) -> list[OuterFixtureSpec]:
    """Fixture patches on each outer edge.

    Each edge gets at least MIN_FIXTURES_PER_EDGE and at most
    MAX_FIXTURES_PER_EDGE valid fixture candidates.

    A candidate is accepted only if its patch contains enough mesh grid
    coordinates on the top surface. This avoids creating a fixture range that
    later finds no contact nodes.
    """

    def overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return max(a[0], b[0]) < min(a[1], b[1])

    def count_grid_points(values: np.ndarray, r: tuple[float, float], tol: float = 1e-10) -> int:
        return int(np.count_nonzero((values >= r[0] - tol) & (values <= r[1] + tol)))

    def valid_patch(x_range: tuple[float, float], y_range: tuple[float, float]) -> bool:
        # make_preload_fixture needs at least two top nodes.
        # For stability, require at least 2 x-grid points and 2 y-grid points.
        return (
            count_grid_points(x_grid, x_range) >= 2
            and count_grid_points(y_grid, y_range) >= 2
        )

    def pick_evenly(candidates: list[OuterFixtureSpec], edge: str) -> list[OuterFixtureSpec]:
        if len(candidates) < MIN_FIXTURES_PER_EDGE:
            raise ValueError(
                f"{edge}: only {len(candidates)} valid fixture candidates are available, "
                f"but at least {MIN_FIXTURES_PER_EDGE} are required."
            )

        n = int(np.clip(FIXTURES_PER_EDGE, MIN_FIXTURES_PER_EDGE, MAX_FIXTURES_PER_EDGE))
        n = min(n, len(candidates))

        if n == len(candidates):
            return candidates

        indices = np.linspace(0, len(candidates) - 1, n)
        indices = np.unique(np.rint(indices).astype(int))

        # np.unique may reduce count for very small candidate sets.
        # Fill missing indices from left to right.
        if indices.size < n:
            missing = [i for i in range(len(candidates)) if i not in set(indices)]
            indices = np.asarray([*indices.tolist(), *missing[: n - indices.size]], dtype=int)
            indices = np.sort(indices)

        return [candidates[int(i)] for i in indices[:n]]

    patch = 0.25

    x_grid = np.linspace(WORKPIECE_X_RANGE[0], WORKPIECE_X_RANGE[1], WORKPIECE_NX + 1)
    y_grid = np.linspace(WORKPIECE_Y_RANGE[0], WORKPIECE_Y_RANGE[1], WORKPIECE_NY + 1)

    bottom_notch_x, _ = workpiece_notches()[0]
    top_notch_x, _ = workpiece_notches()[1]

    by_edge: dict[str, list[OuterFixtureSpec]] = {
        "bottom": [],
        "top": [],
        "left": [],
        "right": [],
    }

    x_edges = np.arange(WORKPIECE_X_RANGE[0], WORKPIECE_X_RANGE[1], patch)
    y_edges = np.arange(WORKPIECE_Y_RANGE[0], WORKPIECE_Y_RANGE[1], patch)

    for i, x0 in enumerate(x_edges):
        x_range = (float(x0), float(x0 + patch))

        bottom_y_range = (WORKPIECE_Y_RANGE[0], WORKPIECE_Y_RANGE[0] + patch)
        if not overlaps(x_range, bottom_notch_x) and valid_patch(x_range, bottom_y_range):
            by_edge["bottom"].append(
                OuterFixtureSpec(
                    f"{prefix}_bottom_{i:02d}",
                    x_range,
                    bottom_y_range,
                    2,
                    2,
                )
            )

        top_y_range = (WORKPIECE_Y_RANGE[1] - patch, WORKPIECE_Y_RANGE[1])
        if not overlaps(x_range, top_notch_x) and valid_patch(x_range, top_y_range):
            by_edge["top"].append(
                OuterFixtureSpec(
                    f"{prefix}_top_{i:02d}",
                    x_range,
                    top_y_range,
                    2,
                    2,
                )
            )

    for j, y0 in enumerate(y_edges[1:-1], start=1):
        y_range = (float(y0), float(y0 + patch))

        left_x_range = (WORKPIECE_X_RANGE[0], WORKPIECE_X_RANGE[0] + patch)
        if valid_patch(left_x_range, y_range):
            by_edge["left"].append(
                OuterFixtureSpec(
                    f"{prefix}_left_{j:02d}",
                    left_x_range,
                    y_range,
                    2,
                    2,
                )
            )

        right_x_range = (WORKPIECE_X_RANGE[1] - patch, WORKPIECE_X_RANGE[1])
        if valid_patch(right_x_range, y_range):
            by_edge["right"].append(
                OuterFixtureSpec(
                    f"{prefix}_right_{j:02d}",
                    right_x_range,
                    y_range,
                    2,
                    2,
                )
            )

    FIXTURE_RANDOM_SEED = 20260614
    rng = np.random.default_rng(FIXTURE_RANDOM_SEED)
    specs: list[OuterFixtureSpec] = []

    for edge in ("bottom", "top", "left", "right"):
        candidates = by_edge[edge]

        if len(candidates) < 2:
            raise ValueError(
                f"{edge}: only {len(candidates)} fixture candidates are available, "
                "but at least 2 are required."
            )

        sample_size = int(rng.integers(2, min(5, len(candidates)) + 1))

        indices = np.sort(
            rng.choice(len(candidates), size=sample_size, replace=False)
        )

        specs.extend(candidates[int(index)] for index in indices)

    return specs


def fixture_case_sets(fixture_names: list[str]) -> list[set[str]]:
    """Build active-fixture cases.

    fixture_specs() already selects 2-5 fixtures per edge.
    Therefore the main evaluation should use all selected fixtures together
    as one active case.
    """

    return [set(fixture_names)]

def make_notched_workpiece_mesh():
    """Create a long thin tetrahedral plate with two rectangular edge notches."""

    from skfem import MeshTet

    full_mesh = MeshTet.init_tensor(
        np.linspace(WORKPIECE_X_RANGE[0], WORKPIECE_X_RANGE[1], WORKPIECE_NX + 1),
        np.linspace(WORKPIECE_Y_RANGE[0], WORKPIECE_Y_RANGE[1], WORKPIECE_NY + 1),
        np.linspace(WORKPIECE_Z_RANGE[0], WORKPIECE_Z_RANGE[1], WORKPIECE_NZ + 1),
    )
    points = full_mesh.p.T.copy()
    tetrahedra = full_mesh.t.T.copy()
    centroids = points[tetrahedra].mean(axis=1)

    keep = np.ones(tetrahedra.shape[0], dtype=bool)
    for x_range, y_range in (*workpiece_notches(), *workpiece_holes()):
        in_cutout = (
            (centroids[:, 0] >= x_range[0])
            & (centroids[:, 0] <= x_range[1])
            & (centroids[:, 1] >= y_range[0])
            & (centroids[:, 1] <= y_range[1])
        )
        keep &= ~in_cutout

    tetrahedra = tetrahedra[keep]
    used_nodes = np.unique(tetrahedra)
    old_to_new = -np.ones(points.shape[0], dtype=np.int64)
    old_to_new[used_nodes] = np.arange(used_nodes.size, dtype=np.int64)
    compact_points = points[used_nodes]
    compact_tetrahedra = old_to_new[tetrahedra]
    return MeshTet(compact_points.T, compact_tetrahedra.T)
