#!/usr/bin/env python
"""Minimal scikit-fem Craig-Bampton ROM example for the fixture plate.

This file is intentionally educational.  The production benchmark code lives in:

    benchmarks/fixture_plate/benchmark.py
    benchmarks/cb_fixture_rom/experiment-1/evaluate_fixture_cb_rom.py

Run from the repository root:

    PYTHONPATH=src:. python benchmarks/fixture_plate/notes/scikit_fem_cb_rom_basic.py
"""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np

from benchmarks.fixture_plate.benchmark import (
    FixturePatternBenchmark,
    PlateMeshData,
    extrude_plate_to_tetrahedra,
    make_solid_force_vector,
    support_pattern_to_fixed_solid_nodes,
)


@dataclass(frozen=True)
class BaseFEM:
    k: object
    m: object
    nodal_dofs: np.ndarray
    points_3d: np.ndarray
    tetrahedra: np.ndarray


@dataclass(frozen=True)
class CBRom:
    basis: np.ndarray
    kr: np.ndarray
    mr: np.ndarray
    fr: np.ndarray
    master_dofs: np.ndarray
    internal_dofs: np.ndarray
    fixed_interface_eigenvalues: np.ndarray


def assemble_scikit_fem_solid_plate(
    mesh_data: PlateMeshData,
    *,
    thickness: float,
    young_modulus: float,
    poisson_ratio: float,
    density: float,
) -> BaseFEM:
    """Assemble full 3D linear-elastic K and M with scikit-fem."""

    from skfem import Basis, BilinearForm, ElementTetP1, ElementVector, MeshTet, asm
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    @BilinearForm
    def vector_mass(u, v, _w):
        return density * dot(u, v)

    points_3d, tetrahedra = extrude_plate_to_tetrahedra(mesh_data, thickness=thickness)
    mesh = MeshTet(points_3d.T, tetrahedra.T)
    basis = Basis(mesh, ElementVector(ElementTetP1(), dim=3))

    lambda_, mu = lame_parameters(young_modulus, poisson_ratio)
    k = asm(linear_elasticity(lambda_, mu), basis)
    m = asm(vector_mass, basis)

    return BaseFEM(
        k=k,
        m=m,
        nodal_dofs=np.asarray(basis.nodal_dofs, dtype=np.int64),
        points_3d=points_3d,
        tetrahedra=tetrahedra,
    )


def build_force_matrix(benchmark: FixturePatternBenchmark, fem: BaseFEM) -> np.ndarray:
    """Create one force vector per independent load case."""

    force_vectors = []
    for load in benchmark.loads:
        force_vector, _, _ = make_solid_force_vector(
            fem.points_3d,
            (load,),
            spread_radius=benchmark.load_spread_radius,
        )
        force_vectors.append(force_vector)
    return np.column_stack(force_vectors)


def master_dofs_for_fixture_problem(
    benchmark: FixturePatternBenchmark,
    fem: BaseFEM,
    force_matrix: np.ndarray,
) -> np.ndarray:
    """Retain support-candidate DOFs and load DOFs as Craig-Bampton masters."""

    all_supported = np.ones(benchmark.n_variables, dtype=np.int8)
    candidate_fixed_nodes = support_pattern_to_fixed_solid_nodes(
        all_supported,
        benchmark.mesh_data,
        support_radius=benchmark.support_radius,
    )
    support_dofs = fem.nodal_dofs[:, candidate_fixed_nodes].reshape(-1)
    load_dofs = np.flatnonzero(np.any(np.abs(force_matrix) > 0.0, axis=1))
    return np.unique(np.concatenate([support_dofs, load_dofs])).astype(np.int64)


def build_cb_rom(
    fem: BaseFEM,
    force_matrix: np.ndarray,
    master_dofs: np.ndarray,
    *,
    internal_modes: int,
) -> CBRom:
    """Build Craig-Bampton basis and reduced K/M/F.

    Partition DOFs into retained masters b and internal DOFs i:

        U ~= [ I      0     ] [U_b]
             [ Psi_c  Phi_i] [q_i]

        Psi_c = -K_ii^{-1} K_ib
        K_ii Phi_i = lambda M_ii Phi_i
    """

    from scipy.sparse.linalg import eigsh, splu

    n_dofs = int(fem.k.shape[0])
    master_dofs = np.asarray(master_dofs, dtype=np.int64)

    is_master = np.zeros(n_dofs, dtype=bool)
    is_master[master_dofs] = True
    internal_dofs = np.flatnonzero(~is_master).astype(np.int64)

    k_ii = fem.k[internal_dofs, :][:, internal_dofs].tocsc()
    k_ib = fem.k[internal_dofs, :][:, master_dofs].tocsc()
    m_ii = fem.m[internal_dofs, :][:, internal_dofs].tocsc()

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

    kr = basis.T @ (fem.k @ basis)
    mr = basis.T @ (fem.m @ basis)
    fr = basis.T @ force_matrix

    return CBRom(
        basis=basis,
        kr=kr,
        mr=mr,
        fr=fr,
        master_dofs=master_dofs,
        internal_dofs=internal_dofs,
        fixed_interface_eigenvalues=eigenvalues,
    )


def active_support_reduced_free_dofs(
    benchmark: FixturePatternBenchmark,
    fem: BaseFEM,
    rom: CBRom,
    pattern: np.ndarray,
) -> np.ndarray:
    """Map active support DOFs to reduced master coordinates and remove them."""

    fixed_nodes = support_pattern_to_fixed_solid_nodes(
        pattern,
        benchmark.mesh_data,
        support_radius=benchmark.support_radius,
    )
    fixed_dofs = np.unique(fem.nodal_dofs[:, fixed_nodes].reshape(-1)).astype(np.int64)
    master_to_reduced = {int(dof): i for i, dof in enumerate(rom.master_dofs)}
    constrained = np.asarray(
        [master_to_reduced[int(dof)] for dof in fixed_dofs if int(dof) in master_to_reduced],
        dtype=np.int64,
    )
    return np.setdiff1d(np.arange(rom.kr.shape[0]), np.unique(constrained), assume_unique=False)


def static_compliance_cb(rom: CBRom, free_reduced: np.ndarray, *, ridge: float = 1e-12) -> np.ndarray:
    kff = regularize(rom.kr[np.ix_(free_reduced, free_reduced)], ridge)
    ff = rom.fr[free_reduced, :]
    qf = solve_dense(kff, ff)
    q = np.zeros((rom.kr.shape[0], rom.fr.shape[1]), dtype=float)
    q[free_reduced, :] = qf
    return np.einsum("ij,ij->j", rom.fr, q)


def dynamic_compliance_cb(
    rom: CBRom,
    free_reduced: np.ndarray,
    *,
    frequency_hz: float,
    loss_factor: float,
    ridge: float = 1e-12,
) -> np.ndarray:
    omega = 2.0 * pi * frequency_hz
    ar = (1.0 + 1j * loss_factor) * rom.kr - (omega**2) * rom.mr
    aff = regularize(ar[np.ix_(free_reduced, free_reduced)], ridge)
    ff = rom.fr[free_reduced, :]
    qf = solve_dense(aff, ff.astype(complex))
    q = np.zeros((rom.kr.shape[0], rom.fr.shape[1]), dtype=complex)
    q[free_reduced, :] = qf
    return np.abs(np.einsum("ij,ij->j", rom.fr, q))


def regularize(matrix: np.ndarray, ridge: float) -> np.ndarray:
    if ridge <= 0.0:
        return matrix
    scale = max(float(np.mean(np.abs(np.diag(matrix)))), 1.0)
    return matrix + ridge * scale * np.eye(matrix.shape[0], dtype=matrix.dtype)


def solve_dense(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(matrix) @ rhs


def main() -> None:
    benchmark = FixturePatternBenchmark.default()
    fem = assemble_scikit_fem_solid_plate(
        benchmark.mesh_data,
        thickness=benchmark.thickness,
        young_modulus=benchmark.young_modulus,
        poisson_ratio=benchmark.poisson_ratio,
        density=benchmark.density,
    )
    force_matrix = build_force_matrix(benchmark, fem)
    master_dofs = master_dofs_for_fixture_problem(benchmark, fem, force_matrix)
    rom = build_cb_rom(fem, force_matrix, master_dofs, internal_modes=20)

    pattern = np.zeros(benchmark.n_variables, dtype=np.int8)
    pattern[[0, 9, 18, 27]] = 1
    free_reduced = active_support_reduced_free_dofs(benchmark, fem, rom, pattern)

    static = static_compliance_cb(rom, free_reduced)
    dynamic = dynamic_compliance_cb(
        rom,
        free_reduced,
        frequency_hz=benchmark.dynamic_frequency_hz,
        loss_factor=benchmark.loss_factor,
    )

    print(f"full dofs: {fem.k.shape[0]}")
    print(f"master dofs: {rom.master_dofs.size}")
    print(f"internal dofs: {rom.internal_dofs.size}")
    print(f"reduced dofs: {rom.kr.shape[0]}")
    print(f"free reduced dofs for pattern: {free_reduced.size}")
    print("static compliance:", static)
    print("dynamic compliance:", dynamic)


if __name__ == "__main__":
    main()
