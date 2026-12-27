"""Run the default 2D NEPCM cavity simulation and export ParaView fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import ufl
from dolfinx import fem
from dolfinx.io import XDMFFile

from mesh import create_cavity_mesh
from parameters import DEFAULT_PARAMETERS
from phase_change import effective_heat_capacity_ratio
from solver import build_nonlinear_solver, solve, solve_with_continuation


def _visualization_fields(system) -> list[fem.Function]:
    """Collapse mixed fields and interpolate them to XDMF-compatible P1."""
    domain = system.spaces.mixed.mesh
    scalar_p1 = fem.functionspace(domain, ("Lagrange", 1))
    vector_p1 = fem.functionspace(domain, ("Lagrange", 1, (2,)))

    velocity = system.solution.sub(0).collapse()
    pressure = system.solution.sub(1).collapse()
    theta = system.solution.sub(2).collapse()
    velocity_p1 = fem.Function(vector_p1, name="velocity")
    pressure_p1 = fem.Function(scalar_p1, name="pressure")
    theta_p1 = fem.Function(scalar_p1, name="theta")
    speed_p1 = fem.Function(scalar_p1, name="velocity_magnitude")
    cr_p1 = fem.Function(scalar_p1, name="Cr")
    velocity_p1.interpolate(velocity)
    pressure_p1.interpolate(pressure)
    theta_p1.interpolate(theta)
    speed_expression = ufl.sqrt(ufl.dot(velocity_p1, velocity_p1))
    speed_p1.interpolate(
        fem.Expression(speed_expression, scalar_p1.element.interpolation_points)
    )
    cr_expr = effective_heat_capacity_ratio(
        theta_p1,
        phi=DEFAULT_PARAMETERS.phi,
        ste=DEFAULT_PARAMETERS.ste,
        theta_f=DEFAULT_PARAMETERS.theta_f,
        delta=DEFAULT_PARAMETERS.delta,
        lambda_=DEFAULT_PARAMETERS.lambda_,
    )
    cr_p1.interpolate(fem.Expression(cr_expr, scalar_p1.element.interpolation_points))
    for field in (velocity_p1, pressure_p1, theta_p1, speed_p1, cr_p1):
        field.x.scatter_forward()
    return [velocity_p1, pressure_p1, theta_p1, speed_p1, cr_p1]


def save_results(system, cavity, output_directory: str | Path) -> dict[str, Any]:
    """Write an XDMF/HDF5 mesh and fields plus solver/parameter JSON metadata."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    fields = _visualization_fields(system)
    xdmf_path = output / "nepcm_cavity.xdmf"
    with XDMFFile(cavity.domain.comm, str(xdmf_path), "w") as xdmf:
        xdmf.write_mesh(cavity.domain)
        for field in fields:
            xdmf.write_function(field, 0.0)

    p = DEFAULT_PARAMETERS
    metadata = {
        "model": "2D dimensionless NEPCM-water natural convection",
        "parameters": {
            "Pr": p.pr,
            "Ra": p.ra,
            "phi": p.phi,
            "Ste": p.ste,
            "theta_f": p.theta_f,
            "delta": p.delta,
            "density_ratio": p.density_ratio,
            "lambda": p.lambda_,
            "Nc": p.nc,
            "Nv": p.nv,
        },
        "mesh": {"nx": cavity.nx, "ny": cavity.ny, "cell_type": "triangle"},
        "pressure_reference": "P=0 at (X,Y)=(0,1), one P1 pressure dof",
        "solver": {
            "type": "PETSc SNES Newton line search with backtracking",
            "converged_reason": system.converged_reason,
            "converged": system.converged,
            "iterations": system.iterations,
            "final_residual_norm": system.residual_norm,
            "pressure_reference_dofs_local": system.pressure_reference_dofs.tolist(),
            "continuation_history": system.continuation_history,
            "direct_target_attempt": getattr(system, "direct_attempt", None),
        },
        "field_file": xdmf_path.name,
        "fields": [field.name for field in fields],
    }
    metadata_path = output / "solver_diagnostics.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"xdmf": xdmf_path, "metadata": metadata_path, "fields": fields}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=12)
    parser.add_argument("--ny", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    cavity = create_cavity_mesh(nx=args.nx, ny=args.ny)
    system = build_nonlinear_solver(cavity)
    solve(system)
    direct_attempt = {
        "converged": system.converged,
        "reason": system.converged_reason,
        "iterations": system.iterations,
        "residual_norm": system.residual_norm,
    }
    if not system.converged:
        print("Direct target Newton did not converge; starting Ra continuation.")
        system, _ = solve_with_continuation(cavity)
        system.direct_attempt = direct_attempt
    files = save_results(system, cavity, args.output)
    print(f"Ra={DEFAULT_PARAMETERS.ra:g}, phi={DEFAULT_PARAMETERS.phi:g}")
    print(
        f"SNES converged={system.converged}; reason={system.converged_reason}; "
        f"iterations={system.iterations}; residual={system.residual_norm:.6e}"
    )
    print(f"ParaView data: {files['xdmf']}")
    print(f"Diagnostics: {files['metadata']}")
    return 0 if system.converged else 2


if __name__ == "__main__":
    raise SystemExit(main())
