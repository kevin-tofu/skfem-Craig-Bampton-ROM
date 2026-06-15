#!/usr/bin/env python
"""scikit-fem sample: 3D workpiece CB-ROM with explicit RBE3 reference points.

Each fixture owns a virtual reference point at the centroid of its contact patch.
The reference point has six rigid-body DOFs: three translations and three
rotations.  It is connected to workpiece surface nodes by exact linear
RBE3-style MPC constraints,

    q_ref - B @ u_wp = 0,  q_ref = [u_ref_x, u_ref_y, u_ref_z, rx, ry, rz].

The matrix B recovers the best-fit rigid motion of the contact patch by
weighted least squares:

    u_i ~= u_ref + theta_ref x (x_i - x_ref).

The preload spring is applied to the reference point DOF, not directly to the
weighted workpiece row.  Therefore fixture activation only changes a small
reference-point spring term.  The RBE3 constraints are handled with Lagrange
multipliers in both the full model and the CB-ROM.
"""

from __future__ import annotations

import csv
import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/cvae4co-matplotlib")

from component_geometry import fixture_case_sets, fixture_specs, make_notched_workpiece_mesh

REFERENCE_DOFS_PER_FIXTURE = 6
TRANSLATION_DOFS = 3


@dataclass(frozen=True)
class ElasticPart:
    name: str
    mesh: object
    stiffness: object
    nodal_dofs: np.ndarray
    points: np.ndarray


@dataclass(frozen=True)
class PreloadFixture:
    name: str
    contact_nodes: np.ndarray
    weights: np.ndarray
    reference_point: np.ndarray
    direction: np.ndarray
    stiffness: float
    target_displacement: float


@dataclass(frozen=True)
class WorkpieceRom:
    basis: np.ndarray
    stiffness: np.ndarray
    master_dofs: np.ndarray
    internal_dofs: np.ndarray
    fixed_interface_eigenvalues: np.ndarray


@dataclass(frozen=True)
class ReducedPreloadFixture:
    name: str
    ref_dofs: np.ndarray
    constraint_matrix_rom: np.ndarray


def assemble_workpiece() -> ElasticPart:
    from skfem import Basis, ElementTetP1, ElementVector, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = make_notched_workpiece_mesh()
    basis = Basis(mesh, ElementVector(ElementTetP1(), dim=3))
    lambda_, mu = lame_parameters(1.0, 0.30)
    stiffness = asm(linear_elasticity(lambda_, mu), basis)
    return ElasticPart(
        name="workpiece",
        mesh=mesh,
        stiffness=stiffness,
        nodal_dofs=np.asarray(basis.nodal_dofs, dtype=np.int64),
        points=mesh.p.T.copy(),
    )


def nodes_on(
    part: ElasticPart,
    *,
    x: float | None = None,
    y: float | None = None,
    z: float | None = None,
    tol: float = 1e-10,
) -> np.ndarray:
    mask = np.ones(part.points.shape[0], dtype=bool)
    if x is not None:
        mask &= np.isclose(part.points[:, 0], x, atol=tol)
    if y is not None:
        mask &= np.isclose(part.points[:, 1], y, atol=tol)
    if z is not None:
        mask &= np.isclose(part.points[:, 2], z, atol=tol)
    return np.flatnonzero(mask).astype(np.int64)


def nodes_in_box(
    nodes: np.ndarray,
    part: ElasticPart,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    tol: float = 1e-10,
) -> np.ndarray:
    points = part.points[nodes]
    return nodes[
        (points[:, 0] >= x_range[0] - tol)
        & (points[:, 0] <= x_range[1] + tol)
        & (points[:, 1] >= y_range[0] - tol)
        & (points[:, 1] <= y_range[1] + tol)
    ]


def sorted_by_xy(nodes: np.ndarray, part: ElasticPart) -> np.ndarray:
    points = part.points[nodes]
    return nodes[np.lexsort((points[:, 1], points[:, 0]))]


def dofs_for_nodes(part: ElasticPart, nodes: np.ndarray) -> np.ndarray:
    return part.nodal_dofs[:, nodes].T.reshape(-1).astype(np.int64)


def spatial_321_constraint_dofs(part: ElasticPart) -> np.ndarray:
    """Return a 3D 3-2-1-style minimal rigid-body constraint set.

    The first point is fixed in x/y/z, the second in y/z, and the third in z.
    """

    left_front_bottom = nodes_on(part, x=0.0, y=0.0, z=0.0)[0]
    right_front_bottom = nodes_on(part, x=4.0, y=0.0, z=0.0)[0]
    left_back_bottom = nodes_on(part, x=0.0, y=1.0, z=0.0)[0]
    return np.asarray(
        [
            part.nodal_dofs[0, left_front_bottom],
            part.nodal_dofs[1, left_front_bottom],
            part.nodal_dofs[2, left_front_bottom],
            part.nodal_dofs[1, right_front_bottom],
            part.nodal_dofs[2, right_front_bottom],
            part.nodal_dofs[2, left_back_bottom],
        ],
        dtype=np.int64,
    )


def make_preload_fixture(
    name: str,
    part: ElasticPart,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    stiffness: float,
    target_displacement: float,
) -> PreloadFixture:
    top_nodes = sorted_by_xy(
        nodes_in_box(nodes_on(part, z=0.25), part, x_range, y_range),
        part,
    )
    if top_nodes.size < 2:
        raise ValueError(f"{name}: expected at least two workpiece surface nodes.")
    weights = np.ones(top_nodes.size, dtype=float) / top_nodes.size
    reference_point = np.average(part.points[top_nodes], axis=0, weights=weights)
    return PreloadFixture(
        name=name,
        contact_nodes=top_nodes,
        weights=weights,
        reference_point=reference_point,
        direction=np.asarray([0.0, 0.0, 1.0], dtype=float),
        stiffness=float(stiffness),
        target_displacement=float(target_displacement),
    )


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=float)
    return np.asarray(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )


def rbe3_rigid_motion_matrix(part: ElasticPart, fixture: PreloadFixture) -> np.ndarray:
    """Build B such that B @ u_wp is the 6D weighted best-fit patch motion.

    The explicit reference point is constrained by

        q_ref - B @ u_wp = 0.

    q_ref contains three translations followed by three small rotations.  For
    each contact node, the least-squares fit uses

        u_i ~= u_ref + theta_ref x (x_i - x_ref).

    The returned operator is dense because the ROM projection uses it directly.
    """

    contact_nodes = np.asarray(fixture.contact_nodes, dtype=np.int64)
    weights = np.asarray(fixture.weights, dtype=float)
    weights = weights / np.sum(weights)

    a = np.zeros((TRANSLATION_DOFS * contact_nodes.size, REFERENCE_DOFS_PER_FIXTURE), dtype=float)
    weighted_selector = np.zeros((TRANSLATION_DOFS * contact_nodes.size, part.stiffness.shape[0]), dtype=float)

    for local, (node, weight) in enumerate(zip(contact_nodes, weights, strict=True)):
        row = slice(TRANSLATION_DOFS * local, TRANSLATION_DOFS * local + TRANSLATION_DOFS)
        relative_point = part.points[int(node)] - fixture.reference_point
        a[row, :TRANSLATION_DOFS] = np.eye(TRANSLATION_DOFS)
        a[row, TRANSLATION_DOFS:] = -_skew(relative_point)
        for component in range(3):
            weighted_selector[TRANSLATION_DOFS * local + component, int(part.nodal_dofs[component, node])] = weight

    normal_matrix = a.T @ (weights.repeat(TRANSLATION_DOFS)[:, None] * a)
    recovery = np.linalg.pinv(normal_matrix) @ a.T
    return recovery @ weighted_selector


def reference_dof_offset(part: ElasticPart, fixture_index: int) -> int:
    return int(part.stiffness.shape[0] + REFERENCE_DOFS_PER_FIXTURE * fixture_index)


def reference_dofs(part: ElasticPart, fixture_index: int) -> np.ndarray:
    offset = reference_dof_offset(part, fixture_index)
    return np.arange(offset, offset + REFERENCE_DOFS_PER_FIXTURE, dtype=np.int64)


def reference_translation_dofs(part: ElasticPart, fixture_index: int) -> np.ndarray:
    return reference_dofs(part, fixture_index)[:TRANSLATION_DOFS]


def assemble_reference_preload(
    part: ElasticPart,
    fixtures: list[PreloadFixture],
    active_names: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return spring additions on explicit reference point DOFs."""

    n_aug = part.stiffness.shape[0] + REFERENCE_DOFS_PER_FIXTURE * len(fixtures)
    delta_k = np.zeros((n_aug, n_aug), dtype=float)
    delta_f = np.zeros(n_aug, dtype=float)
    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        r = reference_translation_dofs(part, fixture_index)
        d = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)
        delta_k[np.ix_(r, r)] += fixture.stiffness * np.outer(d, d)
        delta_f[r] += fixture.stiffness * fixture.target_displacement * d
    return delta_k, delta_f


def build_rbe3_constraint_matrix(part: ElasticPart, fixtures: list[PreloadFixture]) -> np.ndarray:
    """Build C for all fixture constraints C @ [u_wp, u_ref_all] = 0."""

    n_wp = part.stiffness.shape[0]
    n_aug = n_wp + REFERENCE_DOFS_PER_FIXTURE * len(fixtures)
    c = np.zeros((REFERENCE_DOFS_PER_FIXTURE * len(fixtures), n_aug), dtype=float)
    for fixture_index, fixture in enumerate(fixtures):
        rows = slice(
            REFERENCE_DOFS_PER_FIXTURE * fixture_index,
            REFERENCE_DOFS_PER_FIXTURE * fixture_index + REFERENCE_DOFS_PER_FIXTURE,
        )
        c[rows, :n_wp] = -rbe3_rigid_motion_matrix(part, fixture)
        c[rows, reference_dofs(part, fixture_index)] = np.eye(REFERENCE_DOFS_PER_FIXTURE)
    return c


def solve_kkt(k: np.ndarray, f: np.ndarray, c: np.ndarray, fixed_dofs: np.ndarray) -> np.ndarray:
    """Solve a symmetric KKT system with zero-valued fixed displacement DOFs."""

    n = k.shape[0]
    fixed = np.unique(fixed_dofs).astype(np.int64)
    free = np.setdiff1d(np.arange(n, dtype=np.int64), fixed, assume_unique=False)
    kff = k[np.ix_(free, free)]
    cf = c[:, free]
    lhs = np.block([[kff, cf.T], [cf, np.zeros((c.shape[0], c.shape[0]))]])
    rhs = np.concatenate([f[free], np.zeros(c.shape[0], dtype=float)])
    sol = np.linalg.solve(lhs, rhs)
    u = np.zeros(n, dtype=float)
    u[free] = sol[: free.size]
    return u


def solve_full_preload(
    part: ElasticPart,
    fixtures: list[PreloadFixture],
    active_names: set[str],
    fixed_dofs: np.ndarray,
) -> np.ndarray:
    """Solve full model with direct workpiece external force and fixture preload springs.

    External force:
        applied directly to the workpiece surface, e.g. z=0.

    Fixture preload:
        applied to explicit RBE3 reference point DOFs as virtual springs.
    """

    from scipy.sparse import block_diag

    k_aug = block_diag(
        (
            part.stiffness.tocsc(),
            np.zeros(
                (
                    REFERENCE_DOFS_PER_FIXTURE * len(fixtures),
                    REFERENCE_DOFS_PER_FIXTURE * len(fixtures),
                )
            ),
        ),
        format="csc",
    ).toarray()

    delta_k, delta_f = assemble_reference_preload(part, fixtures, active_names)

    f_ext_wp = assemble_workpiece_external_force(
        part,
        x_range=(1.5, 2.5),
        y_range=(1.0, 2.0),
        z=0.0,
        force=np.asarray([0.0, 0.0, -1.0], dtype=float),
    )

    delta_f[: part.stiffness.shape[0]] += f_ext_wp

    c = build_rbe3_constraint_matrix(part, fixtures)

    return solve_kkt(k_aug + delta_k, delta_f, c, fixed_dofs)


def workpiece_displacement(part: ElasticPart, augmented_u: np.ndarray) -> np.ndarray:
    return augmented_u[: part.stiffness.shape[0]].copy()


def reference_displacement(part: ElasticPart, fixture_index: int, augmented_u: np.ndarray) -> np.ndarray:
    return augmented_u[reference_dofs(part, fixture_index)].copy()

def build_cb_rom(
    part: ElasticPart,
    fixtures: list[PreloadFixture],
    fixed_dofs: np.ndarray,
    *,
    internal_modes: int,
) -> WorkpieceRom:
    from scipy.sparse import eye
    from scipy.sparse.linalg import eigsh, splu

    fixture_dofs = [
        dofs_for_nodes(part, fixture.contact_nodes)
        for fixture in fixtures
    ]

    external_force_nodes = sorted_by_xy(
        nodes_in_box(
            nodes_on(part, z=0.0),
            part,
            x_range=(1.5, 2.5),
            y_range=(1.0, 2.0),
        ),
        part,
    )

    if external_force_nodes.size == 0:
        raise ValueError("external force patch has no nodes; cannot add it to CB master DOFs.")

    external_force_dofs = dofs_for_nodes(part, external_force_nodes)

    master_dofs = np.unique(
        np.concatenate(
            [
                *fixture_dofs,
                fixed_dofs,
                external_force_dofs,
            ]
        )
    ).astype(np.int64)

    n_dofs = part.stiffness.shape[0]

    is_master = np.zeros(n_dofs, dtype=bool)
    is_master[master_dofs] = True

    internal_dofs = np.flatnonzero(~is_master).astype(np.int64)

    k_ii = part.stiffness[internal_dofs, :][:, internal_dofs].tocsc()
    k_ib = part.stiffness[internal_dofs, :][:, master_dofs].tocsc()

    constraint_modes = splu(k_ii).solve(-k_ib.toarray())

    n_modes = min(internal_modes, max(int(k_ii.shape[0]) - 2, 0))

    if n_modes > 0:
        eigenvalues, fixed_interface_modes = eigsh(
            k_ii,
            k=n_modes,
            M=eye(k_ii.shape[0], format="csc"),
            sigma=0.0,
        )
        order = np.argsort(eigenvalues)
        eigenvalues = np.real(eigenvalues[order])
        fixed_interface_modes = np.real(fixed_interface_modes[:, order])
    else:
        eigenvalues = np.asarray([], dtype=float)
        fixed_interface_modes = np.zeros((internal_dofs.size, 0), dtype=float)

    n_master = master_dofs.size

    basis = np.zeros(
        (n_dofs, n_master + fixed_interface_modes.shape[1]),
        dtype=float,
    )

    basis[master_dofs, :n_master] = np.eye(n_master)
    basis[internal_dofs, :n_master] = constraint_modes
    basis[internal_dofs, n_master:] = fixed_interface_modes

    return WorkpieceRom(
        basis=basis,
        stiffness=basis.T @ (part.stiffness @ basis),
        master_dofs=master_dofs,
        internal_dofs=internal_dofs,
        fixed_interface_eigenvalues=eigenvalues,
    )

def precompute_reduced_preload_fixtures(
    part: ElasticPart,
    rom: WorkpieceRom,
    fixtures: list[PreloadFixture],
) -> list[ReducedPreloadFixture]:
    """Project each RBE3 MPC once.

    The reduced unknown vector is [q_rom, u_ref_all].
    For each fixture, the projected constraint is

        q_ref - B V q_rom = 0.
    """

    reduced = []
    n_rom = rom.stiffness.shape[0]
    n_ref = REFERENCE_DOFS_PER_FIXTURE * len(fixtures)
    for fixture_index, fixture in enumerate(fixtures):
        c_rom = np.zeros((REFERENCE_DOFS_PER_FIXTURE, n_rom + n_ref), dtype=float)
        c_rom[:, :n_rom] = -(rbe3_rigid_motion_matrix(part, fixture) @ rom.basis)
        ref_start = n_rom + REFERENCE_DOFS_PER_FIXTURE * fixture_index
        local_ref = slice(ref_start, ref_start + REFERENCE_DOFS_PER_FIXTURE)
        c_rom[:, local_ref] = np.eye(REFERENCE_DOFS_PER_FIXTURE)
        reduced.append(
            ReducedPreloadFixture(
                name=fixture.name,
                ref_dofs=np.arange(ref_start, ref_start + REFERENCE_DOFS_PER_FIXTURE, dtype=np.int64),
                constraint_matrix_rom=c_rom,
            )
        )
    return reduced


def solve_rom_preload(
    part: ElasticPart,
    rom: WorkpieceRom,
    fixtures: list[PreloadFixture],
    reduced_fixtures: list[ReducedPreloadFixture],
    active_names: set[str],
    fixed_dofs: np.ndarray,
) -> np.ndarray:
    """Solve ROM with direct workpiece external force and fixture preload springs."""

    n_rom = rom.stiffness.shape[0]
    n_ref = REFERENCE_DOFS_PER_FIXTURE * len(fixtures)

    k = np.zeros((n_rom + n_ref, n_rom + n_ref), dtype=float)
    k[:n_rom, :n_rom] = rom.stiffness

    f = np.zeros(n_rom + n_ref, dtype=float)

    # 1. Direct external force on the workpiece surface, projected to ROM.
    f_ext_wp = assemble_workpiece_external_force(
        part,
        x_range=(1.5, 2.5),
        y_range=(1.0, 2.0),
        z=0.0,
        force=np.asarray([0.0, 0.0, -1.0], dtype=float),
    )

    f[:n_rom] += rom.basis.T @ f_ext_wp

    # 2. Fixture preload springs on explicit RBE3 reference point DOFs.
    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue

        ref_start = n_rom + REFERENCE_DOFS_PER_FIXTURE * fixture_index
        r = np.arange(ref_start, ref_start + TRANSLATION_DOFS, dtype=np.int64)
        d = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)

        k[np.ix_(r, r)] += fixture.stiffness * np.outer(d, d)
        f[r] += fixture.stiffness * fixture.target_displacement * d

    # 3. RBE3 MPC constraints in reduced coordinates.
    c = np.vstack([fixture.constraint_matrix_rom for fixture in reduced_fixtures])

    master_to_reduced = {int(dof): i for i, dof in enumerate(rom.master_dofs)}
    constrained = np.asarray(
        [master_to_reduced[int(dof)] for dof in fixed_dofs],
        dtype=np.int64,
    )

    sol = solve_kkt(k, f, c, constrained)

    return np.concatenate([rom.basis @ sol[:n_rom], sol[n_rom:]])


def report_fixture_forces(part: ElasticPart, fixtures: list[PreloadFixture], active_names: set[str], u: np.ndarray) -> list[str]:
    rows = []
    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        u_ref = reference_displacement(part, fixture_index, u)
        direction = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)
        u_rep = float(direction @ u_ref[:TRANSLATION_DOFS])
        force = float(direction @ preload_force_vector(fixture, u_ref))
        rows.append(f"{fixture.name}: u_ref={u_ref}, preload_force={force:+.6e}")
    return rows


def active_label(active: set[str]) -> str:
    return "active_random_fixtures"


def assemble_workpiece_external_force(
    part: ElasticPart,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z: float = 0.0,
    force: np.ndarray = np.asarray([0.0, 0.0, -1.0]),
) -> np.ndarray:
    """Apply an external force directly to workpiece surface nodes.

    This is independent from fixture preload springs.
    """

    n_aug = part.stiffness.shape[0]
    f = np.zeros(n_aug, dtype=float)

    surface_nodes = sorted_by_xy(
        nodes_in_box(nodes_on(part, z=z), part, x_range, y_range),
        part,
    )

    if surface_nodes.size == 0:
        raise ValueError("external force patch has no surface nodes.")

    weights = np.ones(surface_nodes.size, dtype=float) / surface_nodes.size

    force = np.asarray(force, dtype=float)

    for node, weight in zip(surface_nodes, weights, strict=True):
        for component in range(3):
            dof = int(part.nodal_dofs[component, node])
            f[dof] += weight * force[component]

    return f



def time_solve(fn, *, repeats: int) -> tuple[object, float]:
    result = fn()
    start = time.perf_counter()
    for _ in range(repeats):
        result = fn()
    return result, (time.perf_counter() - start) / repeats


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def displacement_point_vectors(part: ElasticPart, displacement: np.ndarray) -> np.ndarray:
    return displacement[part.nodal_dofs].T.copy()


def preload_force_vector(fixture: PreloadFixture, reference_u: np.ndarray) -> np.ndarray:
    d = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)
    representative_u = float(d @ reference_u[:TRANSLATION_DOFS])
    return fixture.stiffness * (fixture.target_displacement - representative_u) * d


def add_workpiece_contact_force_distribution(
    point_vectors: np.ndarray,
    part: ElasticPart,
    fixture: PreloadFixture,
    force_vector: np.ndarray,
) -> None:
    for node, weight in zip(fixture.contact_nodes, fixture.weights, strict=True):
        point_vectors[int(node)] += weight * force_vector


def fixture_force_distribution(mesh, force_vector: np.ndarray) -> np.ndarray:
    """Distribute the reference preload force over a visual fixture mesh."""

    return np.tile(force_vector / mesh.p.shape[1], (mesh.p.shape[1], 1))


def fixture_visual_mesh(part: ElasticPart, fixture: PreloadFixture):
    """Create a visual-only 3D fixture block over the RBE3 contact patch."""

    from skfem import MeshTet

    contact_points = part.points[fixture.contact_nodes]
    x_values = np.unique(contact_points[:, 0])
    y_values = np.unique(contact_points[:, 1])
    top_z = float(np.max(part.points[:, 2]))
    height = 0.20
    return MeshTet.init_tensor(
        x_values,
        y_values,
        np.linspace(top_z, top_z + height, 3),
    )

def write_displacement_vtu(
    path: Path,
    part: ElasticPart,
    fixtures: list[PreloadFixture],
    active_names: set[str],
    full_augmented_u: np.ndarray,
    rom_augmented_u: np.ndarray,
) -> None:
    import meshio

    path.parent.mkdir(parents=True, exist_ok=True)

    full_wp_u = workpiece_displacement(part, full_augmented_u)
    rom_wp_u = workpiece_displacement(part, rom_augmented_u)

    points = [part.mesh.p.T.copy()]
    tetra = [part.mesh.t.T.copy()]
    part_id = [np.zeros(part.mesh.p.shape[1], dtype=np.int32)]

    full_vectors = [displacement_point_vectors(part, full_wp_u)]
    rom_vectors = [displacement_point_vectors(part, rom_wp_u)]

    n_wp_points = part.mesh.p.shape[1]

    # Force fields on points.
    # These are visualization-only nodal force distributions.
    full_workpiece_external_forces = [np.zeros((n_wp_points, 3), dtype=float)]
    rom_workpiece_external_forces = [np.zeros((n_wp_points, 3), dtype=float)]

    full_fixture_reaction_on_workpiece = [np.zeros((n_wp_points, 3), dtype=float)]
    rom_fixture_reaction_on_workpiece = [np.zeros((n_wp_points, 3), dtype=float)]

    full_fixture_preload_forces = [np.zeros((n_wp_points, 3), dtype=float)]
    rom_fixture_preload_forces = [np.zeros((n_wp_points, 3), dtype=float)]

    # ------------------------------------------------------------
    # 1. Direct external force on workpiece z=0 surface.
    #    This must match solve_full_preload / solve_rom_preload.
    # ------------------------------------------------------------
    external_force_vector = np.asarray([0.0, 0.0, -1.0], dtype=float)
    external_force_nodes = sorted_by_xy(
        nodes_in_box(
            nodes_on(part, z=0.0),
            part,
            x_range=(1.5, 2.5),
            y_range=(1.0, 2.0),
        ),
        part,
    )

    if external_force_nodes.size == 0:
        raise ValueError("VTU external force patch has no z=0 surface nodes.")

    external_weights = np.ones(external_force_nodes.size, dtype=float) / external_force_nodes.size

    for node, weight in zip(external_force_nodes, external_weights, strict=True):
        full_workpiece_external_forces[0][int(node)] += weight * external_force_vector
        rom_workpiece_external_forces[0][int(node)] += weight * external_force_vector

    # ------------------------------------------------------------
    # 2. Fixture visualization and reaction force visualization.
    # ------------------------------------------------------------
    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue

        mesh = fixture_visual_mesh(part, fixture)
        point_offset = sum(block.shape[0] for block in points)

        points.append(mesh.p.T.copy())
        tetra.append(mesh.t.T.copy() + point_offset)
        part_id.append(np.full(mesh.p.shape[1], fixture_index + 1, dtype=np.int32))

        full_ref = reference_displacement(part, fixture_index, full_augmented_u)
        rom_ref = reference_displacement(part, fixture_index, rom_augmented_u)

        full_vectors.append(np.tile(full_ref[:TRANSLATION_DOFS], (mesh.p.shape[1], 1)))
        rom_vectors.append(np.tile(rom_ref[:TRANSLATION_DOFS], (mesh.p.shape[1], 1)))

        # Preload spring force acting on the fixture reference DOF.
        full_preload_force = preload_force_vector(fixture, full_ref)
        rom_preload_force = preload_force_vector(fixture, rom_ref)

        # The equal-and-opposite reaction visualized on the workpiece contact nodes.
        # This is not the directly applied external force.
        full_reaction_on_workpiece = -full_preload_force
        rom_reaction_on_workpiece = -rom_preload_force

        add_workpiece_contact_force_distribution(
            full_fixture_reaction_on_workpiece[0],
            part,
            fixture,
            full_reaction_on_workpiece,
        )
        add_workpiece_contact_force_distribution(
            rom_fixture_reaction_on_workpiece[0],
            part,
            fixture,
            rom_reaction_on_workpiece,
        )

        full_workpiece_external_forces.append(np.zeros((mesh.p.shape[1], 3), dtype=float))
        rom_workpiece_external_forces.append(np.zeros((mesh.p.shape[1], 3), dtype=float))

        full_fixture_reaction_on_workpiece.append(np.zeros((mesh.p.shape[1], 3), dtype=float))
        rom_fixture_reaction_on_workpiece.append(np.zeros((mesh.p.shape[1], 3), dtype=float))

        full_fixture_preload_forces.append(fixture_force_distribution(mesh, full_preload_force))
        rom_fixture_preload_forces.append(fixture_force_distribution(mesh, rom_preload_force))

    all_points = np.vstack(points)
    all_tetra = np.vstack(tetra)
    all_part_id = np.concatenate(part_id)

    all_full = np.vstack(full_vectors)
    all_rom = np.vstack(rom_vectors)
    all_error = all_full - all_rom

    all_full_workpiece_external_forces = np.vstack(full_workpiece_external_forces)
    all_rom_workpiece_external_forces = np.vstack(rom_workpiece_external_forces)

    all_full_fixture_reaction_on_workpiece = np.vstack(full_fixture_reaction_on_workpiece)
    all_rom_fixture_reaction_on_workpiece = np.vstack(rom_fixture_reaction_on_workpiece)

    all_full_fixture_preload_forces = np.vstack(full_fixture_preload_forces)
    all_rom_fixture_preload_forces = np.vstack(rom_fixture_preload_forces)

    all_full_total_workpiece_force = (
        all_full_workpiece_external_forces + all_full_fixture_reaction_on_workpiece
    )
    all_rom_total_workpiece_force = (
        all_rom_workpiece_external_forces + all_rom_fixture_reaction_on_workpiece
    )

    meshio.write(
        path,
        meshio.Mesh(
            all_points,
            [("tetra", all_tetra)],
            point_data={
                "part_id": all_part_id,
                "full_displacement": all_full,
                "cb_rom_displacement": all_rom,
                "displacement_error": all_error,

                # Direct external force applied to workpiece z=0 surface.
                "full_workpiece_external_force": all_full_workpiece_external_forces,
                "cb_rom_workpiece_external_force": all_rom_workpiece_external_forces,

                # Fixture reaction visualized on the workpiece contact patch.
                "full_fixture_reaction_on_workpiece": all_full_fixture_reaction_on_workpiece,
                "cb_rom_fixture_reaction_on_workpiece": all_rom_fixture_reaction_on_workpiece,

                # Preload spring force visualized on the fixture body.
                "full_fixture_preload_force": all_full_fixture_preload_forces,
                "cb_rom_fixture_preload_force": all_rom_fixture_preload_forces,

                # Total workpiece-side force visualization.
                "full_total_workpiece_force": all_full_total_workpiece_force,
                "cb_rom_total_workpiece_force": all_rom_total_workpiece_force,
            },
        ),
    )


def compact_case_label(label: str) -> str:
    replacements = {
        "preload_": "",
        "left": "L",
        "right": "R",
        "bottom": "B",
        "top": "T",
        "+": "\n",
    }
    for old, new in replacements.items():
        label = label.replace(old, new)
    return label


def plot_comparison(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [compact_case_label(str(row["active_fixtures"])) for row in rows]
    x = np.arange(len(rows))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), constrained_layout=True)
    axes = axes.ravel()

    full_values = np.asarray([float(row["full_compliance"]) for row in rows])
    rom_values = np.asarray([float(row["rom_compliance"]) for row in rows])
    axes[0].bar(x - width / 2, full_values, width, label="Full")
    axes[0].bar(x + width / 2, rom_values, width, label="CB-ROM")
    axes[0].set_ylabel("Compliance-like work")
    axes[0].set_title("Compliance")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend()

    max_errors = np.asarray([float(row["max_abs_displacement_error"]) for row in rows])
    axes[1].bar(x, max_errors, width=0.58, color="#8c4f2b")
    axes[1].set_ylabel("Max abs displacement error")
    axes[1].set_title("Max |Full - CB-ROM|")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].grid(True, axis="y", alpha=0.25)

    full_dofs = np.asarray([float(row["full_dofs"]) for row in rows])
    rom_dofs = np.asarray([float(row["rom_dofs"]) for row in rows])
    axes[2].bar(x - width / 2, full_dofs, width, label="Full")
    axes[2].bar(x + width / 2, rom_dofs, width, label="CB-ROM")
    axes[2].set_ylabel("DoF")
    axes[2].set_title("Degrees of Freedom")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=35, ha="right")
    axes[2].grid(True, axis="y", alpha=0.25)
    axes[2].legend()

    full_ms = 1000.0 * np.asarray([float(row["full_seconds"]) for row in rows])
    rom_ms = 1000.0 * np.asarray([float(row["rom_seconds"]) for row in rows])
    axes[3].bar(x - width / 2, full_ms, width, label="Full")
    axes[3].bar(x + width / 2, rom_ms, width, label="CB-ROM")
    axes[3].set_ylabel("Milliseconds / solve")
    axes[3].set_title("Solve Speed")
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, rotation=35, ha="right")
    axes[3].grid(True, axis="y", alpha=0.25)
    axes[3].legend()

    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate_rbe3_preload_sample(
    *,
    output_dir: str | Path = "results/rbe3_preload_component_sample",
    timing_repeats: int = 5,
    internal_modes: int = 20,
) -> dict[str, Path | list[dict[str, float | int | str]]]:
    output_dir = Path(output_dir)
    part = assemble_workpiece()
    fixed_dofs = spatial_321_constraint_dofs(part)
    fixtures = [
        make_preload_fixture(
            spec.name,
            part,
            x_range=spec.x_range,
            y_range=spec.y_range,
            stiffness=25.0,
            target_displacement=0.030,
        )
        for spec in fixture_specs("preload")
    ]
    build_start = time.perf_counter()
    rom = build_cb_rom(part, fixtures, fixed_dofs, internal_modes=internal_modes)
    reduced_fixtures = precompute_reduced_preload_fixtures(part, rom, fixtures)
    rom_build_seconds = time.perf_counter() - build_start
    cases = fixture_case_sets([fixture.name for fixture in fixtures])

    rows: list[dict[str, float | int | str]] = []
    force_rows: list[dict[str, float | str]] = []
    vtu_paths: list[str] = []
    for active in cases:
        full_u, full_seconds = time_solve(
            lambda active=active: solve_full_preload(part, fixtures, active, fixed_dofs),
            repeats=timing_repeats,
        )
        rom_u, rom_seconds = time_solve(
            lambda active=active: solve_rom_preload(part, rom, fixtures, reduced_fixtures, active, fixed_dofs),
            repeats=timing_repeats,
        )
        full_wp_u = workpiece_displacement(part, full_u)
        rom_wp_u = workpiece_displacement(part, rom_u)
        rel_displacement_error = np.linalg.norm(full_wp_u - rom_wp_u) / max(np.linalg.norm(full_wp_u), 1e-15)
        max_abs_displacement_error = np.max(np.abs(full_wp_u - rom_wp_u))
        _, augmented_preload_force = assemble_reference_preload(part, fixtures, active)
        full_compliance = float(augmented_preload_force @ full_u)
        rom_compliance = float(augmented_preload_force @ rom_u)
        abs_compliance_error = abs(full_compliance - rom_compliance)
        rel_compliance_error = abs_compliance_error / max(abs(full_compliance), 1e-15)
        work_energy = 0.5 * float(full_wp_u @ (part.stiffness @ full_wp_u))
        label = active_label(active)
        vtu_path = output_dir / "vtu" / f"{label}_full_vs_cb_rom.vtu"
        write_displacement_vtu(vtu_path, part, fixtures, active, full_u, rom_u)
        vtu_paths.append(str(vtu_path))
        rows.append(
            {
                "active_fixtures": label,
                "n_active": len(active),
                "full_compliance": float(full_compliance),
                "rom_compliance": float(rom_compliance),
                "abs_compliance_error": float(abs_compliance_error),
                "rel_compliance_error": float(rel_compliance_error),
                "full_displacement_norm": float(np.linalg.norm(full_wp_u)),
                "rom_displacement_norm": float(np.linalg.norm(rom_wp_u)),
                "rel_displacement_error": float(rel_displacement_error),
                "max_abs_displacement_error": float(max_abs_displacement_error),
                "work_energy": float(work_energy),
                "full_dofs": int(part.stiffness.shape[0]),
                "rom_dofs": int(rom.stiffness.shape[0]),
                "full_seconds": float(full_seconds),
                "rom_seconds": float(rom_seconds),
                "speedup_full_over_rom": float(full_seconds / rom_seconds),
                "vtu": str(vtu_path),
            }
        )
        for fixture_index, fixture in enumerate(fixtures):
            if fixture.name not in active:
                continue
            u_ref = reference_displacement(part, fixture_index, full_u)
            direction = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)
            u_rep = float(direction @ u_ref[:TRANSLATION_DOFS])
            preload_force = float(direction @ preload_force_vector(fixture, u_ref))
            force_rows.append(
                {
                    "active_fixtures": label,
                    "fixture": fixture.name,
                    "reference_x": float(fixture.reference_point[0]),
                    "reference_y": float(fixture.reference_point[1]),
                    "reference_z": float(fixture.reference_point[2]),
                    "reference_displacement_x": float(u_ref[0]),
                    "reference_displacement_y": float(u_ref[1]),
                    "reference_displacement_z": float(u_ref[2]),
                    "reference_rotation_x": float(u_ref[3]),
                    "reference_rotation_y": float(u_ref[4]),
                    "reference_rotation_z": float(u_ref[5]),
                    "representative_displacement": float(u_rep),
                    "preload_force": float(preload_force),
                }
            )

    csv_path = output_dir / "comparison.csv"
    force_csv_path = output_dir / "fixture_forces.csv"
    json_path = output_dir / "comparison.json"
    plot_path = output_dir / "comparison.png"
    write_csv(csv_path, rows)
    write_csv(force_csv_path, force_rows)
    plot_comparison(plot_path, rows)
    summary = {
        "sample": "explicit_reference_point_rbe3_preload_component",
        "timing_repeats": timing_repeats,
        "internal_modes": int(internal_modes),
        "workpiece_full_dofs": int(part.stiffness.shape[0]),
        "workpiece_rom_dofs": int(rom.stiffness.shape[0]),
        "workpiece_master_dofs": int(rom.master_dofs.size),
        "workpiece_internal_dofs": int(rom.internal_dofs.size),
        "spatial_321_fixed_dofs": fixed_dofs.tolist(),
        "n_rbe3_reference_points": len(fixtures),
        "rbe3_reference_dofs_per_point": REFERENCE_DOFS_PER_FIXTURE,
        "n_reduced_fixture_operators": len(reduced_fixtures),
        "rom_build_seconds": float(rom_build_seconds),
        "rows": rows,
        "fixture_forces": force_rows,
        "outputs": {
            "csv": str(csv_path),
            "fixture_forces_csv": str(force_csv_path),
            "json": str(json_path),
            "plot": str(plot_path),
            "vtu": vtu_paths,
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "csv": csv_path,
        "fixture_forces_csv": force_csv_path,
        "json": json_path,
        "plot": plot_path,
        "rows": rows,
        "vtu": vtu_paths,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/rbe3_preload_component_sample")
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--internal-modes", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_rbe3_preload_sample(
        output_dir=args.output_dir,
        timing_repeats=args.timing_repeats,
        internal_modes=args.internal_modes,
    )
    rows = result["rows"]
    json_path = result["json"]
    plot_path = result["plot"]

    with Path(json_path).open() as f:
        summary = json.load(f)
    print("workpiece full dofs:", summary["workpiece_full_dofs"])
    print("workpiece ROM dofs:", summary["workpiece_rom_dofs"])
    print("workpiece master dofs:", summary["workpiece_master_dofs"])
    print("workpiece internal dofs:", summary["workpiece_internal_dofs"])
    print("3D 3-2-1 fixed dofs:", summary["spatial_321_fixed_dofs"])
    print("RBE3 reference dofs per point:", summary["rbe3_reference_dofs_per_point"])
    print("precomputed reduced fixture operators:", summary["n_reduced_fixture_operators"])
    print("ROM build seconds:", f"{summary['rom_build_seconds']:.6e}")
    print()
    print("active preload fixtures | full ||u|| | rom ||u|| | rel disp error | full ms | rom ms | speedup")
    for row in rows:
        print(
            f"{str(row['active_fixtures']):48s} "
            f"{float(row['full_displacement_norm']): .8e} "
            f"{float(row['rom_displacement_norm']): .8e} "
            f"{float(row['rel_displacement_error']): .3e} "
            f"{1000.0 * float(row['full_seconds']): .3f} "
            f"{1000.0 * float(row['rom_seconds']): .3f} "
            f"{float(row['speedup_full_over_rom']): .2f}x"
        )
    print()
    print("The fixture preload springs were switched on explicit RBE3 reference point DOFs without rebuilding the workpiece CB-ROM.")
    print(f"wrote: {result['csv']}")
    print(f"wrote: {result['fixture_forces_csv']}")
    print(f"wrote: {plot_path}")
    print(f"wrote VTU files under: {Path(args.output_dir) / 'vtu'}")


if __name__ == "__main__":
    main()
