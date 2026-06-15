#!/usr/bin/env python
"""Constraint-aware modal analysis for experiment-2 style RBE/contact models.

This script evaluates active-system modes, not Craig-Bampton fixed-interface
modes.  RBE3 reference DOFs are eliminated into an equivalent workpiece
stiffness, and tied-contact fixture DOFs are merged exactly with matching
workpiece contact DOFs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP2 = ROOT / "experiment-2"
sys.path.insert(0, str(EXP2))

import scikit_fem_explicit_ref_rbe3_preload_cb_rom as rbe3_sample  # noqa: E402
import scikit_fem_tied_fixture_cb_rom as tied_sample  # noqa: E402

ALUMINUM_YOUNG_MODULUS = 69.0e9
ALUMINUM_POISSON_RATIO = 0.33
ALUMINUM_DENSITY = 2700.0
DEFAULT_PRELOAD_STIFFNESS = 25.0


@dataclass(frozen=True)
class ModalResult:
    eigenvalues: np.ndarray
    modes: np.ndarray
    full_dofs: int
    free_dofs: int


@dataclass(frozen=True)
class FrfSystem:
    case: str
    workpiece: object
    fixtures: list[object]
    active_names: set[str]
    stiffness: object
    mass: object
    fixed_dofs: np.ndarray
    fixture_maps: dict[str, np.ndarray] | None = None


def mode_rows(eigenvalues: np.ndarray) -> list[dict[str, float | int]]:
    rows = []
    for index, eigenvalue in enumerate(eigenvalues, start=1):
        value = max(float(eigenvalue), 0.0)
        angular = float(np.sqrt(value))
        rows.append(
            {
                "mode_index": index,
                "eigenvalue": float(eigenvalue),
                "angular_frequency_rad_s": angular,
                "frequency_hz": angular / (2.0 * np.pi),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_modes(path: Path, rows: list[dict[str, float | int]], title: str) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.asarray([int(row["mode_index"]) for row in rows])
    frequencies = np.asarray([float(row["frequency_hz"]) for row in rows])

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(indices, frequencies, marker="o", linewidth=1.4)
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def displacement_point_vectors(part, displacement: np.ndarray) -> np.ndarray:
    return displacement[part.nodal_dofs].T.copy()


def complex_displacement_point_vectors(part, displacement: np.ndarray) -> np.ndarray:
    return displacement[part.nodal_dofs].T.copy()


def assemble_vector_mass(part, *, density: float):
    from skfem import Basis, BilinearForm, ElementTetP1, ElementVector, asm
    from skfem.helpers import dot

    @BilinearForm
    def vector_mass(u, v, _w):
        return density * dot(u, v)

    basis = Basis(part.mesh, ElementVector(ElementTetP1(), dim=3))
    return asm(vector_mass, basis).tocsc()


def solve_generalized_modes(
    stiffness,
    mass,
    fixed_dofs: np.ndarray,
    *,
    mode_count: int,
) -> ModalResult:
    from scipy.sparse import csc_matrix
    from scipy.sparse.linalg import eigsh

    n_dofs = int(stiffness.shape[0])
    fixed = np.unique(fixed_dofs).astype(np.int64)
    free = np.setdiff1d(np.arange(n_dofs, dtype=np.int64), fixed, assume_unique=False)
    k_free = csc_matrix(stiffness)[free, :][:, free]
    m_free = csc_matrix(mass)[free, :][:, free]
    n_modes = min(int(mode_count), max(int(free.size) - 2, 0))

    if n_modes <= 0:
        return ModalResult(np.asarray([], dtype=float), np.zeros((n_dofs, 0), dtype=float), n_dofs, int(free.size))

    eigenvalues, free_modes = eigsh(k_free, k=n_modes, M=m_free, sigma=0.0)
    order = np.argsort(eigenvalues)
    eigenvalues = np.real(eigenvalues[order])
    free_modes = np.real(free_modes[:, order])

    modes = np.zeros((n_dofs, n_modes), dtype=float)
    modes[free, :] = free_modes
    return ModalResult(eigenvalues, modes, n_dofs, int(free.size))


def build_rbe3_preload_system(
    *,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
    preload_stiffness: float,
):
    from scipy.sparse import csc_matrix

    workpiece = tied_sample.assemble_workpiece(young_modulus=young_modulus, poisson_ratio=poisson_ratio)
    fixed_dofs = rbe3_sample.spatial_321_constraint_dofs(workpiece)
    fixtures = [
        rbe3_sample.make_preload_fixture(
            spec.name,
            workpiece,
            x_range=spec.x_range,
            y_range=spec.y_range,
            stiffness=preload_stiffness,
            target_displacement=0.030,
        )
        for spec in rbe3_sample.fixture_specs("preload")
    ]
    active_names = {fixture.name for fixture in fixtures}

    k = workpiece.stiffness.toarray()
    for fixture in fixtures:
        if fixture.name not in active_names:
            continue
        b = rbe3_sample.rbe3_rigid_motion_matrix(workpiece, fixture)
        d = fixture.direction / max(np.linalg.norm(fixture.direction), 1e-15)
        k_ref = np.zeros((rbe3_sample.REFERENCE_DOFS_PER_FIXTURE, rbe3_sample.REFERENCE_DOFS_PER_FIXTURE), dtype=float)
        k_ref[: rbe3_sample.TRANSLATION_DOFS, : rbe3_sample.TRANSLATION_DOFS] = fixture.stiffness * np.outer(d, d)
        k += b.T @ k_ref @ b

    mass = assemble_vector_mass(workpiece, density=density)
    return workpiece, fixtures, active_names, csc_matrix(k), mass, fixed_dofs


def build_tied_contact_system(
    *,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
):
    from scipy.sparse import coo_matrix, csc_matrix

    workpiece = tied_sample.assemble_workpiece(young_modulus=young_modulus, poisson_ratio=poisson_ratio)
    top_z = float(np.max(workpiece.points[:, 2]))
    top_nodes = tied_sample.nodes_on(workpiece, z=top_z)
    fixtures = []
    for spec in tied_sample.fixture_specs("fixture"):
        work_contact = tied_sample.sorted_by_xy(
            tied_sample.nodes_in_box(top_nodes, workpiece, spec.x_range, spec.y_range),
            workpiece,
        )
        contact_points = workpiece.points[work_contact]
        nx = max(int(np.unique(contact_points[:, 0]).size) - 1, 1)
        ny = max(int(np.unique(contact_points[:, 1]).size) - 1, 1)
        fixtures.append(
            tied_sample.build_fixture(
                name=spec.name,
                workpiece=workpiece,
                x_range=spec.x_range,
                y_range=spec.y_range,
                height=0.20,
                nx=nx,
                ny=ny,
                nz=2,
                young_modulus=young_modulus,
                poisson_ratio=poisson_ratio,
            )
        )
    active_names = {fixture.name for fixture in fixtures}

    n_work = int(workpiece.stiffness.shape[0])
    next_dof = n_work
    fixture_maps: dict[str, np.ndarray] = {}
    for fixture in fixtures:
        local_to_global = np.empty(fixture.free_dofs.size, dtype=np.int64)
        work_dofs = tied_sample.dofs_for_nodes(workpiece, fixture.work_contact_nodes)
        contact_global = {
            int(local_col): int(work_dof)
            for local_col, work_dof in zip(fixture.contact_free_columns, work_dofs, strict=True)
        }
        for local_col in range(fixture.free_dofs.size):
            if local_col in contact_global:
                local_to_global[local_col] = contact_global[local_col]
            else:
                local_to_global[local_col] = next_dof
                next_dof += 1
        fixture_maps[fixture.name] = local_to_global

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []
    mass_rows: list[np.ndarray] = []
    mass_cols: list[np.ndarray] = []
    mass_data: list[np.ndarray] = []

    k_work = workpiece.stiffness.tocoo()
    rows.append(k_work.row.astype(np.int64))
    cols.append(k_work.col.astype(np.int64))
    data.append(k_work.data.astype(float))

    m_work = assemble_vector_mass(workpiece, density=density).tocoo()
    mass_rows.append(m_work.row.astype(np.int64))
    mass_cols.append(m_work.col.astype(np.int64))
    mass_data.append(m_work.data.astype(float))

    for fixture in fixtures:
        if fixture.name not in active_names:
            continue
        local_to_global = fixture_maps[fixture.name]
        k_fixture = fixture.stiffness_free.tocoo()
        rows.append(local_to_global[k_fixture.row])
        cols.append(local_to_global[k_fixture.col])
        data.append(k_fixture.data.astype(float))

        fixture_mass = assemble_vector_mass(fixture.part, density=density)
        m_fixture_free = fixture_mass[fixture.free_dofs, :][:, fixture.free_dofs].tocoo()
        mass_rows.append(local_to_global[m_fixture_free.row])
        mass_cols.append(local_to_global[m_fixture_free.col])
        mass_data.append(m_fixture_free.data.astype(float))

    stiffness = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(next_dof, next_dof),
    ).tocsc()
    mass = coo_matrix(
        (np.concatenate(mass_data), (np.concatenate(mass_rows), np.concatenate(mass_cols))),
        shape=(next_dof, next_dof),
    ).tocsc()

    anchor_node = tied_sample.nodes_on(
        workpiece,
        x=float(np.min(workpiece.points[:, 0])),
        y=float(np.min(workpiece.points[:, 1])),
        z=float(np.min(workpiece.points[:, 2])),
    )[0]
    fixed_dofs = workpiece.nodal_dofs[:, anchor_node].astype(np.int64)
    return workpiece, fixtures, active_names, fixture_maps, csc_matrix(stiffness), mass, fixed_dofs


def horizontal_surface_tri_mesh(part, nodes: np.ndarray):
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


def integrate_mortar_projection(master_mesh, slave_mesh) -> tuple[np.ndarray, np.ndarray]:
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
            scaled_weight = float(w_slave[super_elem, q_index])
            d_slave[np.ix_(slave_nodes, slave_nodes)] += scaled_weight * np.outer(n_slave, n_slave)
            d_master[np.ix_(slave_nodes, master_nodes)] += scaled_weight * np.outer(n_slave, n_master)

    projection = np.linalg.solve(d_slave, d_master)
    return projection, np.asarray([supermesh.t.shape[1], master_mesh.t.shape[1], slave_mesh.t.shape[1]], dtype=np.int64)


def build_mortar_contact_system(
    *,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
):
    from scipy.sparse import block_diag, csc_matrix, lil_matrix

    workpiece = tied_sample.assemble_workpiece(young_modulus=young_modulus, poisson_ratio=poisson_ratio)
    top_z = float(np.max(workpiece.points[:, 2]))
    top_nodes = tied_sample.nodes_on(workpiece, z=top_z)
    specs = tied_sample.fixture_specs("fixture")
    fixtures = []
    active_names: set[str] = set()
    projections: dict[str, np.ndarray] = {}
    projection_stats: dict[str, list[int]] = {}
    work_contact_nodes_by_fixture: dict[str, np.ndarray] = {}
    fixture_contact_nodes_by_fixture: dict[str, np.ndarray] = {}

    for spec in specs:
        work_contact = tied_sample.sorted_by_xy(
            tied_sample.nodes_in_box(top_nodes, workpiece, spec.x_range, spec.y_range),
            workpiece,
        )
        if work_contact.size < 3:
            raise ValueError(f"{spec.name}: expected at least three workpiece contact nodes.")

        fixture = tied_sample.assemble_elastic_part(
            spec.name,
            x_range=spec.x_range,
            y_range=spec.y_range,
            z_range=(top_z, top_z + 0.20),
            nx=max(spec.nx + 1, 1),
            ny=max(spec.ny + 2, 1),
            nz=2,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
        )
        fixture_contact = tied_sample.sorted_by_xy(tied_sample.nodes_on(fixture, z=top_z), fixture)
        fixed_nodes = tied_sample.nodes_on(fixture, z=top_z + 0.20)
        fixed_dofs = tied_sample.dofs_for_nodes(fixture, fixed_nodes)
        all_dofs = np.arange(fixture.stiffness.shape[0], dtype=np.int64)
        free_dofs = np.setdiff1d(all_dofs, fixed_dofs, assume_unique=False)
        free_index = {int(dof): i for i, dof in enumerate(free_dofs)}
        contact_dofs = tied_sample.dofs_for_nodes(fixture, fixture_contact)
        contact_free_columns = np.asarray([free_index[int(dof)] for dof in contact_dofs], dtype=np.int64)
        fixture_part = tied_sample.FixturePart(
            name=spec.name,
            part=fixture,
            work_contact_nodes=work_contact,
            fixture_contact_nodes=fixture_contact,
            fixed_dofs=fixed_dofs,
            free_dofs=free_dofs,
            stiffness_free=fixture.stiffness[free_dofs, :][:, free_dofs].tocsc(),
            contact_free_columns=contact_free_columns,
        )
        master_mesh, master_nodes = horizontal_surface_tri_mesh(workpiece, work_contact)
        slave_mesh, slave_nodes = horizontal_surface_tri_mesh(fixture, fixture_contact)
        projection, stats = integrate_mortar_projection(master_mesh, slave_mesh)
        projections[spec.name] = projection
        projection_stats[spec.name] = stats.tolist()
        work_contact_nodes_by_fixture[spec.name] = master_nodes
        fixture_contact_nodes_by_fixture[spec.name] = slave_nodes
        fixtures.append(fixture_part)
        active_names.add(spec.name)

    n_work = int(workpiece.stiffness.shape[0])
    fixture_offsets: dict[str, int] = {}
    total_full = n_work
    blocks = [workpiece.stiffness.tocsc()]
    mass_blocks = [assemble_vector_mass(workpiece, density=density)]
    for fixture in fixtures:
        fixture_offsets[fixture.name] = total_full
        total_full += fixture.free_dofs.size
        blocks.append(fixture.stiffness_free)
        fixture_mass = assemble_vector_mass(fixture.part, density=density)
        mass_blocks.append(fixture_mass[fixture.free_dofs, :][:, fixture.free_dofs].tocsc())

    k_full = block_diag(blocks, format="csc")
    m_full = block_diag(mass_blocks, format="csc")

    reduced_index: dict[tuple[str, int], int] = {}
    n_reduced = n_work
    fixture_maps: dict[str, np.ndarray] = {}
    for fixture in fixtures:
        local_to_reduced = np.full(fixture.free_dofs.size, -1, dtype=np.int64)
        contact_set = set(int(col) for col in fixture.contact_free_columns)
        for local_col in range(fixture.free_dofs.size):
            if local_col not in contact_set:
                local_to_reduced[local_col] = n_reduced
                reduced_index[(fixture.name, local_col)] = n_reduced
                n_reduced += 1
        fixture_maps[fixture.name] = local_to_reduced

    transform = lil_matrix((total_full, n_reduced), dtype=float)
    transform.setdiag(np.ones(n_work, dtype=float))

    for fixture in fixtures:
        full_offset = fixture_offsets[fixture.name]
        local_to_reduced = fixture_maps[fixture.name]
        for local_col in range(fixture.free_dofs.size):
            row = full_offset + local_col
            if local_to_reduced[local_col] >= 0:
                transform[row, int(local_to_reduced[local_col])] = 1.0

        projection = projections[fixture.name]
        master_nodes = work_contact_nodes_by_fixture[fixture.name]
        slave_nodes = fixture_contact_nodes_by_fixture[fixture.name]
        slave_node_to_surface = {int(node): i for i, node in enumerate(slave_nodes)}
        master_dofs_by_component = [workpiece.nodal_dofs[component, master_nodes] for component in range(3)]
        for surface_node in slave_nodes:
            for component in range(3):
                fixture_dof = int(fixture.part.nodal_dofs[component, int(surface_node)])
                local_col = int(np.flatnonzero(fixture.free_dofs == fixture_dof)[0])
                row = full_offset + local_col
                slave_local = slave_node_to_surface[int(surface_node)]
                for master_local, value in enumerate(projection[slave_local, :]):
                    if abs(value) > 1e-14:
                        transform[row, int(master_dofs_by_component[component][master_local])] = float(value)

    transform = transform.tocsc()
    stiffness = transform.T @ (k_full @ transform)
    mass = transform.T @ (m_full @ transform)

    anchor_node = tied_sample.nodes_on(
        workpiece,
        x=float(np.min(workpiece.points[:, 0])),
        y=float(np.min(workpiece.points[:, 1])),
        z=float(np.min(workpiece.points[:, 2])),
    )[0]
    fixed_dofs = workpiece.nodal_dofs[:, anchor_node].astype(np.int64)
    return (
        workpiece,
        fixtures,
        active_names,
        fixture_maps,
        stiffness.tocsc(),
        mass.tocsc(),
        fixed_dofs,
        projections,
        projection_stats,
        work_contact_nodes_by_fixture,
        fixture_contact_nodes_by_fixture,
    )


def write_rbe3_mode_vtu(
    path: Path,
    workpiece,
    fixtures,
    active_names: set[str],
    mode_vector: np.ndarray,
) -> None:
    import meshio

    path.parent.mkdir(parents=True, exist_ok=True)
    points = [workpiece.mesh.p.T.copy()]
    tetra = [workpiece.mesh.t.T.copy()]
    part_id = [np.zeros(workpiece.mesh.p.shape[1], dtype=np.int32)]
    vectors = [displacement_point_vectors(workpiece, mode_vector)]

    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        mesh = rbe3_sample.fixture_visual_mesh(workpiece, fixture)
        point_offset = sum(block.shape[0] for block in points)
        points.append(mesh.p.T.copy())
        tetra.append(mesh.t.T.copy() + point_offset)
        part_id.append(np.full(mesh.p.shape[1], fixture_index + 1, dtype=np.int32))
        ref_motion = rbe3_sample.rbe3_rigid_motion_matrix(workpiece, fixture) @ mode_vector
        vectors.append(np.tile(ref_motion[: rbe3_sample.TRANSLATION_DOFS], (mesh.p.shape[1], 1)))

    meshio.write(
        path,
        meshio.Mesh(
            np.vstack(points),
            [("tetra", np.vstack(tetra))],
            point_data={
                "part_id": np.concatenate(part_id),
                "mode_displacement": np.vstack(vectors),
            },
        ),
    )


def write_tied_mode_vtu(
    path: Path,
    workpiece,
    fixtures,
    active_names: set[str],
    fixture_maps: dict[str, np.ndarray],
    mode_vector: np.ndarray,
) -> None:
    import meshio

    path.parent.mkdir(parents=True, exist_ok=True)
    points = [workpiece.mesh.p.T.copy()]
    tetra = [workpiece.mesh.t.T.copy()]
    part_id = [np.zeros(workpiece.mesh.p.shape[1], dtype=np.int32)]
    vectors = [displacement_point_vectors(workpiece, mode_vector[: workpiece.stiffness.shape[0]])]

    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        point_offset = sum(block.shape[0] for block in points)
        points.append(fixture.part.mesh.p.T.copy())
        tetra.append(fixture.part.mesh.t.T.copy() + point_offset)
        part_id.append(np.full(fixture.part.mesh.p.shape[1], fixture_index + 1, dtype=np.int32))
        fixture_u = np.zeros(fixture.part.stiffness.shape[0], dtype=float)
        fixture_u[fixture.free_dofs] = mode_vector[fixture_maps[fixture.name]]
        vectors.append(displacement_point_vectors(fixture.part, fixture_u))

    meshio.write(
        path,
        meshio.Mesh(
            np.vstack(points),
            [("tetra", np.vstack(tetra))],
            point_data={
                "part_id": np.concatenate(part_id),
                "mode_displacement": np.vstack(vectors),
            },
        ),
    )


def write_mortar_mode_vtu(
    path: Path,
    workpiece,
    fixtures,
    active_names: set[str],
    fixture_maps: dict[str, np.ndarray],
    projections: dict[str, np.ndarray],
    work_contact_nodes_by_fixture: dict[str, np.ndarray],
    fixture_contact_nodes_by_fixture: dict[str, np.ndarray],
    mode_vector: np.ndarray,
) -> None:
    import meshio

    path.parent.mkdir(parents=True, exist_ok=True)
    n_work = int(workpiece.stiffness.shape[0])
    work_u = mode_vector[:n_work]
    points = [workpiece.mesh.p.T.copy()]
    tetra = [workpiece.mesh.t.T.copy()]
    part_id = [np.zeros(workpiece.mesh.p.shape[1], dtype=np.int32)]
    vectors = [displacement_point_vectors(workpiece, work_u)]

    for fixture_index, fixture in enumerate(fixtures):
        if fixture.name not in active_names:
            continue
        point_offset = sum(block.shape[0] for block in points)
        points.append(fixture.part.mesh.p.T.copy())
        tetra.append(fixture.part.mesh.t.T.copy() + point_offset)
        part_id.append(np.full(fixture.part.mesh.p.shape[1], fixture_index + 1, dtype=np.int32))

        fixture_u = np.zeros(fixture.part.stiffness.shape[0], dtype=float)
        local_to_reduced = fixture_maps[fixture.name]
        for local_col, reduced_col in enumerate(local_to_reduced):
            fixture_dof = int(fixture.free_dofs[local_col])
            if reduced_col >= 0:
                fixture_u[fixture_dof] = mode_vector[int(reduced_col)]

        projection = projections[fixture.name]
        master_nodes = work_contact_nodes_by_fixture[fixture.name]
        slave_nodes = fixture_contact_nodes_by_fixture[fixture.name]
        for slave_local, slave_node in enumerate(slave_nodes):
            for component in range(3):
                master_dofs = workpiece.nodal_dofs[component, master_nodes]
                fixture_dof = int(fixture.part.nodal_dofs[component, int(slave_node)])
                fixture_u[fixture_dof] = float(projection[slave_local, :] @ work_u[master_dofs])

        vectors.append(displacement_point_vectors(fixture.part, fixture_u))

    meshio.write(
        path,
        meshio.Mesh(
            np.vstack(points),
            [("tetra", np.vstack(tetra))],
            point_data={
                "part_id": np.concatenate(part_id),
                "mode_displacement": np.vstack(vectors),
            },
        ),
    )


def evaluate_rbe3_modes(
    output_dir: Path,
    *,
    mode_count: int,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
    preload_stiffness: float,
) -> dict[str, object]:
    workpiece, fixtures, active_names, stiffness, mass, fixed_dofs = build_rbe3_preload_system(
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
        preload_stiffness=preload_stiffness,
    )
    result = solve_generalized_modes(stiffness, mass, fixed_dofs, mode_count=mode_count)
    rows = mode_rows(result.eigenvalues)

    case_dir = output_dir / "rbe3_preload_active"
    csv_path = case_dir / "constrained_modes.csv"
    plot_path = case_dir / "constrained_modes.png"
    write_csv(csv_path, rows)
    plot_modes(plot_path, rows, "RBE3 Preload Active-System Modes")

    mode_paths = []
    for mode_index in range(result.eigenvalues.size):
        vtu_path = case_dir / "vtu" / f"mode_{mode_index + 1:03d}.vtu"
        write_rbe3_mode_vtu(vtu_path, workpiece, fixtures, active_names, result.modes[:, mode_index])
        mode_paths.append(str(vtu_path))

    return {
        "case": "rbe3_preload_active",
        "meaning": "6-DOF RBE3 reference DOFs eliminated into active preload stiffness.",
        "young_modulus": float(young_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "preload_stiffness": float(preload_stiffness),
        "active_fixtures": sorted(active_names),
        "full_dofs_before_fixed": result.full_dofs,
        "free_dofs": result.free_dofs,
        "mode_count": int(result.eigenvalues.size),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "vtu": mode_paths,
        "modes": rows,
    }


def evaluate_tied_contact_modes(
    output_dir: Path,
    *,
    mode_count: int,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
) -> dict[str, object]:
    workpiece, fixtures, active_names, fixture_maps, stiffness, mass, fixed_dofs = build_tied_contact_system(
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
    )
    result = solve_generalized_modes(stiffness, mass, fixed_dofs, mode_count=mode_count)
    rows = mode_rows(result.eigenvalues)

    case_dir = output_dir / "tied_contact_active"
    csv_path = case_dir / "constrained_modes.csv"
    plot_path = case_dir / "constrained_modes.png"
    write_csv(csv_path, rows)
    plot_modes(plot_path, rows, "Tied Contact Active-System Modes")

    mode_paths = []
    for mode_index in range(result.eigenvalues.size):
        vtu_path = case_dir / "vtu" / f"mode_{mode_index + 1:03d}.vtu"
        write_tied_mode_vtu(vtu_path, workpiece, fixtures, active_names, fixture_maps, result.modes[:, mode_index])
        mode_paths.append(str(vtu_path))

    return {
        "case": "tied_contact_active",
        "meaning": "Fixture contact DOFs merged exactly with matching workpiece contact DOFs.",
        "young_modulus": float(young_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "active_fixtures": sorted(active_names),
        "full_dofs_before_fixed": result.full_dofs,
        "free_dofs": result.free_dofs,
        "mode_count": int(result.eigenvalues.size),
        "csv": str(csv_path),
        "plot": str(plot_path),
        "vtu": mode_paths,
        "modes": rows,
    }


def evaluate_mortar_contact_modes(
    output_dir: Path,
    *,
    mode_count: int,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
) -> dict[str, object]:
    (
        workpiece,
        fixtures,
        active_names,
        fixture_maps,
        stiffness,
        mass,
        fixed_dofs,
        projections,
        projection_stats,
        work_contact_nodes_by_fixture,
        fixture_contact_nodes_by_fixture,
    ) = build_mortar_contact_system(
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
    )
    result = solve_generalized_modes(stiffness, mass, fixed_dofs, mode_count=mode_count)
    rows = mode_rows(result.eigenvalues)

    case_dir = output_dir / "mortar_contact_active"
    csv_path = case_dir / "constrained_modes.csv"
    plot_path = case_dir / "constrained_modes.png"
    write_csv(csv_path, rows)
    plot_modes(plot_path, rows, "Mortar Contact Active-System Modes")

    mode_paths = []
    for mode_index in range(result.eigenvalues.size):
        vtu_path = case_dir / "vtu" / f"mode_{mode_index + 1:03d}.vtu"
        write_mortar_mode_vtu(
            vtu_path,
            workpiece,
            fixtures,
            active_names,
            fixture_maps,
            projections,
            work_contact_nodes_by_fixture,
            fixture_contact_nodes_by_fixture,
            result.modes[:, mode_index],
        )
        mode_paths.append(str(vtu_path))

    return {
        "case": "mortar_contact_active",
        "meaning": "Non-matching fixture contact surfaces coupled by scikit-fem supermesh mortar projection.",
        "young_modulus": float(young_modulus),
        "poisson_ratio": float(poisson_ratio),
        "density": float(density),
        "active_fixtures": sorted(active_names),
        "full_dofs_before_fixed": result.full_dofs,
        "free_dofs": result.free_dofs,
        "mode_count": int(result.eigenvalues.size),
        "projection_stats": projection_stats,
        "csv": str(csv_path),
        "plot": str(plot_path),
        "vtu": mode_paths,
        "modes": rows,
    }


def evaluate_modal_analysis(
    *,
    output_dir: str | Path = "results/experiment3_rbe_contact_modal_analysis",
    mode_count: int = 12,
    cases: tuple[str, ...] = ("rbe3", "contact", "mortar"),
    young_modulus: float = ALUMINUM_YOUNG_MODULUS,
    poisson_ratio: float = ALUMINUM_POISSON_RATIO,
    density: float = ALUMINUM_DENSITY,
    preload_stiffness: float = DEFAULT_PRELOAD_STIFFNESS,
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_results = []
    if "rbe3" in cases:
        case_results.append(
            evaluate_rbe3_modes(
                output_dir,
                mode_count=mode_count,
                young_modulus=young_modulus,
                poisson_ratio=poisson_ratio,
                density=density,
                preload_stiffness=preload_stiffness,
            )
        )
    if "contact" in cases:
        case_results.append(
            evaluate_tied_contact_modes(
                output_dir,
                mode_count=mode_count,
                young_modulus=young_modulus,
                poisson_ratio=poisson_ratio,
                density=density,
            )
        )
    if "mortar" in cases:
        case_results.append(
            evaluate_mortar_contact_modes(
                output_dir,
                mode_count=mode_count,
                young_modulus=young_modulus,
                poisson_ratio=poisson_ratio,
                density=density,
            )
        )

    summary = {
        "sample": "experiment3_rbe_contact_modal_analysis",
        "meaning": (
            "Active-system constrained modal analysis for experiment-2 style "
            "RBE3 preload, matching tied-contact, and supermesh mortar-contact "
            "fixture models. The default material is aluminum and physical mass "
            "matrices are assembled from density."
        ),
        "mode_count": int(mode_count),
        "material": {
            "young_modulus": float(young_modulus),
            "poisson_ratio": float(poisson_ratio),
            "density": float(density),
        },
        "preload_stiffness": float(preload_stiffness),
        "cases": case_results,
    }
    json_path = output_dir / "modal_analysis_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["json"] = str(json_path)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results/experiment3_rbe_contact_modal_analysis")
    parser.add_argument("--mode-count", type=int, default=12)
    parser.add_argument("--young-modulus", type=float, default=ALUMINUM_YOUNG_MODULUS)
    parser.add_argument("--poisson-ratio", type=float, default=ALUMINUM_POISSON_RATIO)
    parser.add_argument("--density", type=float, default=ALUMINUM_DENSITY)
    parser.add_argument("--preload-stiffness", type=float, default=DEFAULT_PRELOAD_STIFFNESS)
    parser.add_argument(
        "--case",
        choices=("all", "rbe3", "contact", "mortar"),
        default="all",
        help="Which active constrained system to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = ("rbe3", "contact", "mortar") if args.case == "all" else (args.case,)
    summary = evaluate_modal_analysis(
        output_dir=args.output_dir,
        mode_count=args.mode_count,
        cases=cases,
        young_modulus=args.young_modulus,
        poisson_ratio=args.poisson_ratio,
        density=args.density,
        preload_stiffness=args.preload_stiffness,
    )
    print(f"wrote: {summary['json']}")
    for case in summary["cases"]:
        print(
            f"{case['case']}: modes={case['mode_count']}, "
            f"full_dofs_before_fixed={case['full_dofs_before_fixed']}, "
            f"free_dofs={case['free_dofs']}"
        )
        print(f"  csv: {case['csv']}")
        print(f"  plot: {case['plot']}")
        print(f"  vtu_dir: {Path(case['vtu'][0]).parent if case['vtu'] else ''}")


if __name__ == "__main__":
    main()
