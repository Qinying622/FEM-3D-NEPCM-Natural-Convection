"""Fully coupled SNES solver for the 2D dimensionless NEPCM cavity."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Any

import numpy as np
import ufl
from dolfinx import default_scalar_type, fem
from dolfinx.fem.petsc import NonlinearProblem
from petsc4py import PETSc

from fem_spaces import CavitySpaces, create_finite_element_spaces
from mesh import CavityMesh
from parameters import DEFAULT_PARAMETERS, ModelParameters
from weak_forms import WeakFormResiduals, build_weak_forms


@dataclass
class NonlinearSolve:
    """Problem, unknown, pressure gauge and solve diagnostics."""

    problem: Any
    residuals: WeakFormResiduals
    spaces: CavitySpaces
    boundary_conditions: list
    boundary_values: list
    pressure_reference_bc: Any
    pressure_reference_dofs: np.ndarray
    pressure_reference_owned_count: int
    initial_solution: fem.Function
    jacobian: Any
    converged_reason: int | None = None
    iterations: int | None = None
    residual_norm: float | None = None
    continuation_history: list[dict[str, float | int | bool]] | None = None

    @property
    def solution(self) -> fem.Function:
        return self.residuals.solution

    @property
    def converged(self) -> bool:
        return self.converged_reason is not None and self.converged_reason > 0


def create_pressure_reference_bc(
    cavity: CavityMesh, spaces: CavitySpaces
) -> tuple[Any, np.ndarray, int, fem.Function]:
    """Pin the single P1 pressure dof at the paper's top-left point (0, 1).

    The paired mixed/collapsed dof map is used so the condition acts on the
    pressure subspace. The global count is based on owned mixed-space dofs;
    exactly one owned dof must match. This implementation deliberately raises
    if distributed point ownership is ambiguous instead of switching gauges.
    """
    pressure_value = fem.Function(spaces.pressure)
    pressure_value.x.array[:] = default_scalar_type(0.0)
    pressure_value.x.scatter_forward()
    tol = 1.0e-10
    located = fem.locate_dofs_geometrical(
        (spaces.pressure_subspace, spaces.pressure),
        lambda x: np.isclose(x[0], 0.0, atol=tol, rtol=0.0)
        & np.isclose(x[1], 1.0, atol=tol, rtol=0.0),
    )
    # DOLFINx builds may expose paired-space dofs either as an (N, 2) array
    # or as a two-array list, matching the Stage 3 boundary adapter.
    if isinstance(located, np.ndarray):
        if located.size == 0:
            located = located.reshape((0, 2))
        if located.ndim != 2 or located.shape[1] != 2:
            raise RuntimeError("Expected paired mixed/collapsed pressure dofs")
        paired_dofs = [
            located[:, 0].astype(np.int32, copy=False),
            located[:, 1].astype(np.int32, copy=False),
        ]
    elif isinstance(located, (tuple, list)) and len(located) == 2:
        paired_dofs = [np.asarray(dofs, dtype=np.int32) for dofs in located]
    else:
        raise RuntimeError("Expected paired mixed/collapsed pressure dofs")

    index_map = spaces.mixed.dofmap.index_map
    block_size = spaces.mixed.dofmap.index_map_bs
    owned_limit = index_map.size_local * block_size
    local_owned = int(np.count_nonzero(paired_dofs[0] < owned_limit))
    global_owned = cavity.domain.comm.allreduce(local_owned)
    if global_owned != 1:
        raise RuntimeError(
            "Top-left pressure reference must identify exactly one globally "
            f"owned pressure dof; found {global_owned}. Corner pinning is not "
            "being replaced by another gauge strategy."
        )

    pressure_bc = fem.dirichletbc(
        pressure_value, paired_dofs, spaces.pressure_subspace
    )
    # Retain the zero-valued Function for the lifetime of the BC via a
    # reference held by the BC; DOLFINx BC owns its value object.
    return pressure_bc, paired_dofs[0].copy(), global_owned, pressure_value


def set_initial_state(solution: fem.Function) -> fem.Function:
    """Set U=V=P=0 and theta=1-X in the existing mixed Function."""
    solution.x.array[:] = default_scalar_type(0.0)
    solution.sub(2).interpolate(lambda x: 1.0 - x[0])
    solution.x.scatter_forward()
    return solution


def build_nonlinear_solver(
    cavity: CavityMesh,
    *,
    parameters: ModelParameters = DEFAULT_PARAMETERS,
    spaces: CavitySpaces | None = None,
    energy_quadrature_degree: int = 8,
    snes_rtol: float = 1.0e-8,
    snes_atol: float = 1.0e-10,
    snes_max_it: int = 50,
    petsc_options: dict[str, Any] | None = None,
) -> NonlinearSolve:
    """Construct the monolithic UFL Jacobian and DOLFINx 0.11 SNES problem."""
    if spaces is None:
        spaces = create_finite_element_spaces(cavity)
    residuals = build_weak_forms(
        cavity,
        spaces,
        parameters,
        energy_quadrature_degree=energy_quadrature_degree,
    )
    solution = residuals.solution
    set_initial_state(solution)

    from fem_spaces import create_mixed_boundary_conditions

    wall_bcs, wall_values = create_mixed_boundary_conditions(cavity, spaces)
    (
        pressure_bc,
        pressure_dofs,
        pressure_owned_count,
        pressure_value,
    ) = create_pressure_reference_bc(cavity, spaces)
    all_bcs = [*wall_bcs, pressure_bc]

    # Explicit consistent Newton Jacobian as requested for Stage 4.
    increment = ufl.TrialFunction(spaces.mixed)
    jacobian = ufl.derivative(residuals.combined, solution, increment)
    options: dict[str, Any] = {
        "snes_type": "newtonls",
        "snes_linesearch_type": "bt",
        "snes_rtol": snes_rtol,
        "snes_atol": snes_atol,
        "snes_max_it": snes_max_it,
        "snes_error_if_not_converged": False,
        "ksp_type": "preonly",
        "pc_type": "lu",
    }
    # The native PETSc LU has no pivoting and can break down on this mixed
    # saddle-point Jacobian. Prefer pivoting MUMPS when this PETSc build has it.
    if PETSc.Sys.hasExternalPackage("mumps"):
        options["pc_factor_mat_solver_type"] = "mumps"
    if petsc_options:
        options.update(petsc_options)
    prefix = f"nepcm_stage4_{id(solution):x}_"
    problem = NonlinearProblem(
        residuals.combined,
        solution,
        J=jacobian,
        bcs=all_bcs,
        petsc_options_prefix=prefix,
        petsc_options=options,
    )
    return NonlinearSolve(
        problem=problem,
        residuals=residuals,
        spaces=spaces,
        boundary_conditions=all_bcs,
        boundary_values=[*wall_values, pressure_value],
        pressure_reference_bc=pressure_bc,
        pressure_reference_dofs=pressure_dofs,
        pressure_reference_owned_count=pressure_owned_count,
        initial_solution=solution,
        jacobian=jacobian,
    )


def solve(system: NonlinearSolve) -> NonlinearSolve:
    """Run SNES and record its reason, iteration count and final norm."""
    system.problem.solve()
    system.solution.x.scatter_forward()
    snes = system.problem.solver
    system.converged_reason = int(snes.getConvergedReason())
    system.iterations = int(snes.getIterationNumber())
    system.residual_norm = float(snes.getFunctionNorm())
    return system


def solve_with_continuation(
    cavity: CavityMesh,
    *,
    parameters: ModelParameters = DEFAULT_PARAMETERS,
    rayleigh_levels: tuple[float, ...] = (1.0e3, 1.0e4, 2.5e4, 5.0e4, 7.5e4, 1.0e5),
    energy_quadrature_degree: int = 8,
    snes_max_it: int = 100,
) -> tuple[NonlinearSolve, list[dict[str, float | int | bool]]]:
    """Try an explicitly requested Ra continuation, retaining the final target.

    This is an implementation aid, not a procedure specified by Ghalambaz et
    al.  Every level uses all other approved parameters unchanged. Each
    converged solution initializes the next level; the function raises rather
    than reporting a nonconverged target as a result.
    """
    if not rayleigh_levels or rayleigh_levels[-1] != parameters.ra:
        raise ValueError("rayleigh_levels must end at the requested target Ra")
    previous: NonlinearSolve | None = None
    history: list[dict[str, float | int | bool]] = []
    target_system: NonlinearSolve | None = None
    for ra_value in rayleigh_levels:
        level_parameters = replace(parameters, ra=float(ra_value))
        current = build_nonlinear_solver(
            cavity,
            parameters=level_parameters,
            energy_quadrature_degree=energy_quadrature_degree,
            snes_max_it=snes_max_it,
        )
        if previous is not None:
            current.solution.x.array[:] = previous.solution.x.array
            current.solution.x.scatter_forward()
        solve(current)
        history.append(
            {
                "Ra": float(ra_value),
                "converged": current.converged,
                "iterations": int(current.iterations),
                "residual_norm": float(current.residual_norm),
            }
        )
        if not current.converged:
            raise RuntimeError(
                f"Continuation did not converge at Ra={ra_value:g}: "
                f"reason={current.converged_reason}, residual={current.residual_norm}"
            )
        previous = current
        target_system = current
    assert target_system is not None
    target_system.continuation_history = history
    return target_system, history
