#!/usr/bin/env python
"""scikit-fem sample: 3D workpiece CB-ROM with switchable tied fixture parts.

This example keeps the workpiece ROM independent of fixture placement.  Each
fixture is a separate small mesh.  Its contact side is tied to the workpiece by
a supermesh mortar projection with Lagrange multipliers, while the opposite
side is fixed by Dirichlet conditions.

RBE3 and preload are intentionally left out; they can be added later as another
boundary operator acting on the retained workpiece interface coordinates.

Run from the repository root:

    PYTHONPATH=src:. python benchmarks/cb_fixture_rom/notes/scikit_fem_tied_fixture_cb_rom.py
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


@dataclass(frozen=True)
class ElasticPart:
    name: str
    mesh: object
    stiffness: object
    nodal_dofs: np.ndarray
    points: np.ndarray


@dataclass(frozen=True)
class FixturePart:
    name: str
    part: ElasticPart
    work_contact_nodes: np.ndarray
    fixture_contact_nodes: np.ndarray
    fixed_dofs: np.ndarray
    free_dofs: np.ndarray
    stiffness_free: object
    contact_free_columns: np.ndarray
    mortar_master_nodes: np.ndarray
    mortar_slave_nodes: np.ndarray
    mortar_projection: np.ndarray


@dataclass(frozen=True)
class WorkpieceRom:
    basis: np.ndarray
    stiffness: np.ndarray
    force: np.ndarray
    master_dofs: np.ndarray
    internal_dofs: np.ndarray
    fixed_interface_eigenvalues: np.ndarray


def assemble_elastic_part(
    name: str,
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    nx: int,
    ny: int,
    nz: int,
    young_modulus: float,
    poisson_ratio: float,
) -> ElasticPart:
    """Assemble a small 3D linear-elastic tetrahedral part."""

    from skfem import Basis, ElementTetP1, ElementVector, MeshTet, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = MeshTet.init_tensor(
        np.linspace(x_range[0], x_range[1], nx + 1),
        np.linspace(y_range[0], y_range[1], ny + 1),
        np.linspace(z_range[0], z_range[1], nz + 1),
    )
    basis = Basis(mesh, ElementVector(ElementTetP1(), dim=3))
    lambda_, mu = lame_parameters(young_modulus, poisson_ratio)
    stiffness = asm(linear_elasticity(lambda_, mu), basis)
    return ElasticPart(
        name=name,
        mesh=mesh,
        stiffness=stiffness,
        nodal_dofs=np.asarray(basis.nodal_dofs, dtype=np.int64),
        points=mesh.p.T.copy(),
    )


def assemble_workpiece(
    *,
    young_modulus: float = 1.0,
    poisson_ratio: float = 0.30,
) -> ElasticPart:
    """Assemble the shared notched workpiece geometry for experiment-2."""

    from skfem import Basis, ElementTetP1, ElementVector, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = make_notched_workpiece_mesh()
    basis = Basis(mesh, ElementVector(ElementTetP1(), dim=3))
    lambda_, mu = lame_parameters(young_modulus, poisson_ratio)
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
    points = part.points
    mask = np.ones(points.shape[0], dtype=bool)
    if x is not None:
        mask &= np.isclose(points[:, 0], x, atol=tol)
    if y is not None:
        mask &= np.isclose(points[:, 1], y, atol=tol)
    if z is not None:
        mask &= np.isclose(points[:, 2], z, atol=tol)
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
    keep = (
        (points[:, 0] >= x_range[0] - tol)
        & (points[:, 0] <= x_range[1] + tol)
        & (points[:, 1] >= y_range[0] - tol)
        & (points[:, 1] <= y_range[1] + tol)
    )
    return nodes[keep]


def sorted_by_xy(nodes: np.ndarray, part: ElasticPart) -> np.ndarray:
    points = part.points[nodes]
    return nodes[np.lexsort((points[:, 1], points[:, 0]))]


def dofs_for_nodes(part: ElasticPart, nodes: np.ndarray) -> np.ndarray:
    return part.nodal_dofs[:, nodes].T.reshape(-1).astype(np.int64)


def horizontal_surface_tri_mesh(part: ElasticPart, nodes: np.ndarray):
    from skfem import MeshTri

    node_set = {int(node) for node in nodes}
    face_counts: dict[tuple[int, int, int], int] = {}
    for tet in part.mesh.t.T:
        for face in (
            (int(tet[0]), int(tet[1]), int(tet[2])),
            (int(tet[0]), int(tet[1]), int(tet[3])),
            (int(tet[0]), int(tet[2]), int(tet[3])),
            (int(tet[1]), int(tet[2]), int(tet[3])),
        ):
            if all(node in node_set for node in face):
                key = tuple(sorted(face))
                face_counts[key] = face_counts.get(key, 0) + 1

    faces = [face for face, count in face_counts.items() if count == 1]
    if not faces:
        raise ValueError("surface extraction found no boundary triangles.")

    used = np.asarray(sorted({node for face in faces for node in face}), dtype=np.int64)
    old_to_new = {int(node): i for i, node in enumerate(used)}
    t = np.asarray([[old_to_new[int(node)] for node in face] for face in faces], dtype=np.int64).T
    p = part.points[used, :2].T.copy()
    return MeshTri(p, t), used


def p1_triangle_values(reference_point: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            1.0 - reference_point[0] - reference_point[1],
            reference_point[0],
            reference_point[1],
        ],
        dtype=float,
    )


def integrate_mortar_projection(master_mesh, slave_mesh) -> np.ndarray:
    """Project slave contact displacement onto master contact displacement."""

    from skfem.supermeshing import elementwise_quadrature, intersect

    supermesh, ix_master, ix_slave = intersect(master_mesh, slave_mesh)
    x_master, _ = elementwise_quadrature(master_mesh, supermesh=supermesh, tind=ix_master, intorder=2)
    x_slave, w_slave = elementwise_quadrature(slave_mesh, supermesh=supermesh, tind=ix_slave, intorder=2)

    d_slave = np.zeros((slave_mesh.p.shape[1], slave_mesh.p.shape[1]), dtype=float)
    d_master = np.zeros((slave_mesh.p.shape[1], master_mesh.p.shape[1]), dtype=float)

    for super_elem, (master_elem, slave_elem) in enumerate(zip(ix_master, ix_slave, strict=True)):
        master_nodes = master_mesh.t[:, int(master_elem)]
        slave_nodes = slave_mesh.t[:, int(slave_elem)]
        for q_index in range(w_slave.shape[1]):
            n_master = p1_triangle_values(x_master[:, super_elem, q_index])
            n_slave = p1_triangle_values(x_slave[:, super_elem, q_index])
            weight = float(w_slave[super_elem, q_index])
            d_slave[np.ix_(slave_nodes, slave_nodes)] += weight * np.outer(n_slave, n_slave)
            d_master[np.ix_(slave_nodes, master_nodes)] += weight * np.outer(n_slave, n_master)

    return np.linalg.solve(d_slave, d_master)


def build_fixture(
    *,
    name: str,
    workpiece: ElasticPart,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    height: float,
    nx: int,
    ny: int,
    nz: int,
    young_modulus: float,
    poisson_ratio: float,
) -> FixturePart:
    """Create a fixture above the workpiece and prepare its tied-contact data."""

    top_z = float(np.max(workpiece.points[:, 2]))
    fixture = assemble_elastic_part(
        name,
        x_range=x_range,
        y_range=y_range,
        z_range=(top_z, top_z + height),
        nx=nx,
        ny=ny,
        nz=nz,
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
    )

    work_contact = sorted_by_xy(
        nodes_in_box(nodes_on(workpiece, z=top_z), workpiece, x_range, y_range),
        workpiece,
    )
    fixture_contact = sorted_by_xy(nodes_on(fixture, z=top_z), fixture)
    if work_contact.size < 3 or fixture_contact.size < 3:
        raise ValueError(f"{name}: mortar contact requires at least three nodes on both sides.")

    master_mesh, mortar_master_nodes = horizontal_surface_tri_mesh(workpiece, work_contact)
    slave_mesh, mortar_slave_nodes = horizontal_surface_tri_mesh(fixture, fixture_contact)
    mortar_projection = integrate_mortar_projection(master_mesh, slave_mesh)

    fixed_nodes = nodes_on(fixture, z=top_z + height)
    fixed_dofs = dofs_for_nodes(fixture, fixed_nodes)
    all_dofs = np.arange(fixture.stiffness.shape[0], dtype=np.int64)
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=False)
    stiffness_free = fixture.stiffness[free_dofs, :][:, free_dofs].tocsc()

    free_index = {int(dof): i for i, dof in enumerate(free_dofs)}
    contact_dofs = dofs_for_nodes(fixture, fixture_contact)
    contact_free_columns = np.asarray([free_index[int(dof)] for dof in contact_dofs], dtype=np.int64)

    return FixturePart(
        name=name,
        part=fixture,
        work_contact_nodes=work_contact,
        fixture_contact_nodes=fixture_contact,
        fixed_dofs=fixed_dofs,
        free_dofs=free_dofs,
        stiffness_free=stiffness_free,
        contact_free_columns=contact_free_columns,
        mortar_master_nodes=mortar_master_nodes,
        mortar_slave_nodes=mortar_slave_nodes,
        mortar_projection=mortar_projection,
    )


def make_workpiece_force(workpiece: ElasticPart) -> np.ndarray:
    """Apply a -Z force distributed over the z=0 face."""

    force = np.zeros(workpiece.stiffness.shape[0], dtype=float)
    bottom_nodes = nodes_on(workpiece, z=float(np.min(workpiece.points[:, 2])))
    force[workpiece.nodal_dofs[2, bottom_nodes]] = -1.0 / bottom_nodes.size
    return force


def build_cb_rom(
    workpiece: ElasticPart,
    force: np.ndarray,
    fixtures: list[FixturePart],
    *,
    internal_modes: int,
) -> WorkpieceRom:
    """Build a CB-ROM for the workpiece only.

    Master DOFs include every possible tied-contact DOF and all loaded DOFs.
    Fixture meshes and tied constraints are deliberately not included in this
    basis construction.
    """

    from scipy.sparse import eye
    from scipy.sparse.linalg import eigsh, splu

    contact_dofs = [dofs_for_nodes(workpiece, fixture.work_contact_nodes) for fixture in fixtures]
    load_dofs = np.flatnonzero(np.abs(force) > 0.0).astype(np.int64)
    # One extra anchor removes rigid-body modes from internal fixed-interface
    # solves without representing a switchable fixture.
    anchor_node = nodes_on(
        workpiece,
        x=float(np.min(workpiece.points[:, 0])),
        y=float(np.min(workpiece.points[:, 1])),
        z=float(np.min(workpiece.points[:, 2])),
    )[0]
    anchor_dofs = workpiece.nodal_dofs[:, anchor_node].astype(np.int64)
    master_dofs = np.unique(np.concatenate([*contact_dofs, load_dofs, anchor_dofs])).astype(np.int64)

    n_dofs = int(workpiece.stiffness.shape[0])
    is_master = np.zeros(n_dofs, dtype=bool)
    is_master[master_dofs] = True
    internal_dofs = np.flatnonzero(~is_master).astype(np.int64)

    k_ii = workpiece.stiffness[internal_dofs, :][:, internal_dofs].tocsc()
    k_ib = workpiece.stiffness[internal_dofs, :][:, master_dofs].tocsc()
    solver = splu(k_ii)
    constraint_modes = solver.solve(-k_ib.toarray())

    n_modes = min(internal_modes, max(int(k_ii.shape[0]) - 2, 0))
    if n_modes > 0:
        # Use a unit mass matrix to keep the sample focused on static tied
        # coupling; this is enough to produce fixed-interface shape functions.
        eigenvalues, fixed_interface_modes = eigsh(k_ii, k=n_modes, M=eye(k_ii.shape[0], format="csc"), sigma=0.0)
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

    return WorkpieceRom(
        basis=basis,
        stiffness=basis.T @ (workpiece.stiffness @ basis),
        force=basis.T @ force,
        master_dofs=master_dofs,
        internal_dofs=internal_dofs,
        fixed_interface_eigenvalues=eigenvalues,
    )


def solve_full_tied(
    workpiece: ElasticPart,
    force: np.ndarray,
    fixtures: list[FixturePart],
    active_names: set[str],
) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """Solve the full workpiece + active fixture tied system."""

    from scipy.sparse import bmat, csc_matrix
    from scipy.sparse.linalg import spsolve

    active = [fixture for fixture in fixtures if fixture.name in active_names]
    blocks = [[workpiece.stiffness.tocsc()]]
    rhs_parts = [force]
    offsets = [0]
    total = workpiece.stiffness.shape[0]
    for fixture in active:
        offsets.append(total)
        total += fixture.stiffness_free.shape[0]
        rhs_parts.append(np.zeros(fixture.stiffness_free.shape[0], dtype=float))
    offsets.append(total)

    n_constraints = sum(3 * fixture.mortar_slave_nodes.size for fixture in active)
    c = np.zeros((n_constraints, total), dtype=float)
    row = 0
    for fixture_index, fixture in enumerate(active):
        fixture_offset = offsets[fixture_index + 1]
        free_index = {int(dof): i for i, dof in enumerate(fixture.free_dofs)}
        slave_node_to_surface = {int(node): i for i, node in enumerate(fixture.mortar_slave_nodes)}
        for slave_node in fixture.mortar_slave_nodes:
            slave_surface_index = slave_node_to_surface[int(slave_node)]
            for component in range(3):
                fixture_dof = int(fixture.part.nodal_dofs[component, int(slave_node)])
                c[row, fixture_offset + free_index[fixture_dof]] = 1.0
                master_dofs = workpiece.nodal_dofs[component, fixture.mortar_master_nodes]
                for master_local, value in enumerate(fixture.mortar_projection[slave_surface_index, :]):
                    if abs(value) > 1e-14:
                        c[row, int(master_dofs[master_local])] -= float(value)
                row += 1

    k_blocks = [[None for _ in range(len(active) + 1)] for _ in range(len(active) + 1)]
    k_blocks[0][0] = workpiece.stiffness.tocsc()
    for i, fixture in enumerate(active, start=1):
        k_blocks[i][i] = fixture.stiffness_free
    k_all = bmat(k_blocks, format="csc")
    saddle = bmat(
        [[k_all, csc_matrix(c.T)], [csc_matrix(c), csc_matrix((n_constraints, n_constraints))]],
        format="csc",
    )
    rhs = np.concatenate([*rhs_parts, np.zeros(n_constraints, dtype=float)])
    solution = spsolve(saddle, rhs)
    work_u = np.asarray(solution[: workpiece.stiffness.shape[0]], dtype=float)
    fixture_displacements: dict[str, np.ndarray] = {}
    for fixture_index, fixture in enumerate(active):
        fixture_offset = offsets[fixture_index + 1]
        free_solution = np.asarray(
            solution[fixture_offset : fixture_offset + fixture.free_dofs.size],
            dtype=float,
        )
        fixture_u = np.zeros(fixture.part.stiffness.shape[0], dtype=float)
        fixture_u[fixture.free_dofs] = free_solution
        fixture_displacements[fixture.name] = fixture_u
    return work_u, float(force @ work_u), fixture_displacements


def solve_rom_tied(
    workpiece: ElasticPart,
    rom: WorkpieceRom,
    fixtures: list[FixturePart],
    active_names: set[str],
) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """Solve the reduced workpiece + active full fixture tied system."""

    from scipy.sparse import bmat, csc_matrix
    from scipy.sparse.linalg import spsolve

    active = [fixture for fixture in fixtures if fixture.name in active_names]
    n_rom = rom.stiffness.shape[0]
    blocks = [[csc_matrix(rom.stiffness)]]
    rhs_parts = [rom.force]
    offsets = [0]
    total = n_rom
    for fixture in active:
        offsets.append(total)
        total += fixture.stiffness_free.shape[0]
        rhs_parts.append(np.zeros(fixture.stiffness_free.shape[0], dtype=float))
    offsets.append(total)

    n_constraints = sum(3 * fixture.mortar_slave_nodes.size for fixture in active)
    c = np.zeros((n_constraints, total), dtype=float)
    row = 0
    for fixture_index, fixture in enumerate(active):
        fixture_offset = offsets[fixture_index + 1]
        free_index = {int(dof): i for i, dof in enumerate(fixture.free_dofs)}
        slave_node_to_surface = {int(node): i for i, node in enumerate(fixture.mortar_slave_nodes)}
        for slave_node in fixture.mortar_slave_nodes:
            slave_surface_index = slave_node_to_surface[int(slave_node)]
            for component in range(3):
                fixture_dof = int(fixture.part.nodal_dofs[component, int(slave_node)])
                c[row, fixture_offset + free_index[fixture_dof]] = 1.0
                master_dofs = workpiece.nodal_dofs[component, fixture.mortar_master_nodes]
                projected_trace = fixture.mortar_projection[slave_surface_index, :] @ rom.basis[master_dofs, :]
                c[row, :n_rom] -= projected_trace
                row += 1

    k_blocks = [[None for _ in range(len(active) + 1)] for _ in range(len(active) + 1)]
    k_blocks[0][0] = csc_matrix(rom.stiffness)
    for i, fixture in enumerate(active, start=1):
        k_blocks[i][i] = fixture.stiffness_free
    k_all = bmat(k_blocks, format="csc")
    saddle = bmat(
        [[k_all, csc_matrix(c.T)], [csc_matrix(c), csc_matrix((n_constraints, n_constraints))]],
        format="csc",
    )
    rhs = np.concatenate([*rhs_parts, np.zeros(n_constraints, dtype=float)])
    solution = spsolve(saddle, rhs)
    q = np.asarray(solution[:n_rom], dtype=float)
    work_u = rom.basis @ q
    fixture_displacements: dict[str, np.ndarray] = {}
    for fixture_index, fixture in enumerate(active):
        fixture_offset = offsets[fixture_index + 1]
        free_solution = np.asarray(
            solution[fixture_offset : fixture_offset + fixture.free_dofs.size],
            dtype=float,
        )
        fixture_u = np.zeros(fixture.part.stiffness.shape[0], dtype=float)
        fixture_u[fixture.free_dofs] = free_solution
        fixture_displacements[fixture.name] = fixture_u
    return work_u, float(rom.force @ q), fixture_displacements


def active_label(active: set[str]) -> str:
    if len(active) > 1:
        if all("_bottom_" in name for name in active):
            return "bottom_edge"
        if all("_top_" in name for name in active):
            return "top_edge"
        if all("_left_" in name for name in active):
            return "left_edge"
        if all("_right_" in name for name in active):
            return "right_edge"
        if len(active) > 8:
            return "all_fixture_candidates"
    return "+".join(sorted(active))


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


def nodal_force_vectors(part: ElasticPart, force: np.ndarray) -> np.ndarray:
    return force[part.nodal_dofs].T.copy()


def write_displacement_vtu(
    path: Path,
    part: ElasticPart,
    fixtures: list[FixturePart],
    active_names: set[str],
    force: np.ndarray,
    full_u: np.ndarray,
    rom_u: np.ndarray,
    full_fixture_u: dict[str, np.ndarray],
    rom_fixture_u: dict[str, np.ndarray],
) -> None:
    import meshio

    path.parent.mkdir(parents=True, exist_ok=True)
    points = [part.mesh.p.T.copy()]
    tetra = [part.mesh.t.T.copy()]
    part_id = [np.zeros(part.mesh.p.shape[1], dtype=np.int32)]
    full_vectors = [displacement_point_vectors(part, full_u)]
    rom_vectors = [displacement_point_vectors(part, rom_u)]
    external_forces = [nodal_force_vectors(part, force)]

    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        point_offset = sum(block.shape[0] for block in points)
        points.append(fixture.part.mesh.p.T.copy())
        tetra.append(fixture.part.mesh.t.T.copy() + point_offset)
        part_id.append(np.full(fixture.part.mesh.p.shape[1], fixture_index + 1, dtype=np.int32))
        full_vectors.append(displacement_point_vectors(fixture.part, full_fixture_u[fixture.name]))
        rom_vectors.append(displacement_point_vectors(fixture.part, rom_fixture_u[fixture.name]))
        external_forces.append(np.zeros((fixture.part.mesh.p.shape[1], 3), dtype=float))

    all_points = np.vstack(points)
    all_tetra = np.vstack(tetra)
    all_part_id = np.concatenate(part_id)
    all_full = np.vstack(full_vectors)
    all_rom = np.vstack(rom_vectors)
    all_error = all_full - all_rom
    all_external_force = np.vstack(external_forces)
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
                "external_force": all_external_force,
            },
        ),
    )


def compact_case_label(label: str) -> str:
    replacements = {
        "fixture_": "",
        "left": "L",
        "right": "R",
        "bottom": "B",
        "top": "T",
        "lower": "lo",
        "upper": "up",
        "mid": "M",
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
    axes[0].bar(x + width / 2, rom_values, width, label="ROM")
    axes[0].set_ylabel("Compliance")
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


def evaluate_tied_fixture_sample(
    *,
    output_dir: str | Path = "results/tied_fixture_component_sample",
    timing_repeats: int = 5,
    internal_modes: int = 12,
) -> dict[str, Path | list[dict[str, float | int | str]]]:
    output_dir = Path(output_dir)
    workpiece = assemble_workpiece(young_modulus=1.0, poisson_ratio=0.30)
    fixtures = [
        build_fixture(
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
        for spec in fixture_specs("fixture")
    ]
    force = make_workpiece_force(workpiece)
    build_start = time.perf_counter()
    rom = build_cb_rom(workpiece, force, fixtures, internal_modes=internal_modes)
    rom_build_seconds = time.perf_counter() - build_start

    patterns = fixture_case_sets([fixture.name for fixture in fixtures])

    rows: list[dict[str, float | int | str]] = []
    vtu_paths: list[str] = []
    for active in patterns:
        (full_u, full_compliance, full_fixture_u), full_seconds = time_solve(
            lambda active=active: solve_full_tied(workpiece, force, fixtures, active),
            repeats=timing_repeats,
        )
        (rom_u, rom_compliance, rom_fixture_u), rom_seconds = time_solve(
            lambda active=active: solve_rom_tied(workpiece, rom, fixtures, active),
            repeats=timing_repeats,
        )
        abs_error = abs(full_compliance - rom_compliance)
        rel_error = abs_error / max(abs(full_compliance), 1e-15)
        rel_displacement_error = np.linalg.norm(full_u - rom_u) / max(np.linalg.norm(full_u), 1e-15)
        max_abs_displacement_error = np.max(np.abs(full_u - rom_u))
        label = active_label(active)
        vtu_path = output_dir / "vtu" / f"{label}_full_vs_cb_rom.vtu"
        write_displacement_vtu(vtu_path, workpiece, fixtures, active, force, full_u, rom_u, full_fixture_u, rom_fixture_u)
        vtu_paths.append(str(vtu_path))
        rows.append(
            {
                "active_fixtures": label,
                "n_active": len(active),
                "full_compliance": float(full_compliance),
                "rom_compliance": float(rom_compliance),
                "abs_compliance_error": float(abs_error),
                "rel_compliance_error": float(rel_error),
                "rel_displacement_error": float(rel_displacement_error),
                "max_abs_displacement_error": float(max_abs_displacement_error),
                "full_dofs": int(workpiece.stiffness.shape[0]),
                "rom_dofs": int(rom.stiffness.shape[0]),
                "full_seconds": float(full_seconds),
                "rom_seconds": float(rom_seconds),
                "speedup_full_over_rom": float(full_seconds / rom_seconds),
                "vtu": str(vtu_path),
            }
        )

    csv_path = output_dir / "comparison.csv"
    json_path = output_dir / "comparison.json"
    plot_path = output_dir / "comparison.png"
    write_csv(csv_path, rows)
    plot_comparison(plot_path, rows)
    summary = {
        "sample": "tied_fixture_component",
        "timing_repeats": timing_repeats,
        "internal_modes": int(internal_modes),
        "workpiece_full_dofs": int(workpiece.stiffness.shape[0]),
        "workpiece_rom_dofs": int(rom.stiffness.shape[0]),
        "workpiece_master_dofs": int(rom.master_dofs.size),
        "workpiece_internal_dofs": int(rom.internal_dofs.size),
        "rom_build_seconds": float(rom_build_seconds),
        "rows": rows,
        "outputs": {"csv": str(csv_path), "json": str(json_path), "plot": str(plot_path), "vtu": vtu_paths},
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"csv": csv_path, "json": json_path, "plot": plot_path, "rows": rows, "vtu": vtu_paths}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/tied_fixture_component_sample")
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--internal-modes", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_tied_fixture_sample(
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
    print("ROM build seconds:", f"{summary['rom_build_seconds']:.6e}")
    print()
    print("active fixtures | full compliance | rom compliance | rel error | full ms | rom ms | speedup")
    for row in rows:
        print(
            f"{str(row['active_fixtures']):43s} "
            f"{float(row['full_compliance']): .8e} "
            f"{float(row['rom_compliance']): .8e} "
            f"{float(row['rel_compliance_error']): .3e} "
            f"{1000.0 * float(row['full_seconds']): .3f} "
            f"{1000.0 * float(row['rom_seconds']): .3f} "
            f"{float(row['speedup_full_over_rom']): .2f}x"
        )

    print()
    print("The same workpiece CB-ROM was reused for every fixture combination.")
    print(f"wrote: {result['csv']}")
    print(f"wrote: {plot_path}")
    print(f"wrote VTU files under: {Path(args.output_dir) / 'vtu'}")


if __name__ == "__main__":
    main()
