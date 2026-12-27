"""Stage 4 solver tests, with construction/Jacobian separate from convergence."""

import unittest

from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc

from mesh import create_cavity_mesh
from parameters import DEFAULT_PARAMETERS
from solver import build_nonlinear_solver, solve, solve_with_continuation


class Stage4ConstructionTests(unittest.TestCase):
    def setUp(self):
        self.cavity = create_cavity_mesh()

    def test_solver_construction_and_pressure_reference(self):
        system = build_nonlinear_solver(self.cavity)
        self.assertEqual(DEFAULT_PARAMETERS.phi, 0.03)
        self.assertEqual(DEFAULT_PARAMETERS.ra, 1.0e5)
        self.assertEqual(system.pressure_reference_owned_count, 1)
        self.assertEqual(len(system.boundary_conditions), 4)
        self.assertIsNotNone(system.problem.solver)

        # Initial state is theta=1-X and zero velocity/pressure, to tolerance.
        sub_theta = system.solution.sub(2).collapse()
        coords = system.spaces.temperature.tabulate_dof_coordinates()
        theta_values = sub_theta.x.array[:]
        self.assertEqual(len(theta_values), len(coords))
        self.assertLess(
            max(abs(theta_values[i] - (1.0 - coords[i, 0])) for i in range(len(coords))),
            1.0e-10,
        )

    def test_jacobian_assembly(self):
        system = build_nonlinear_solver(self.cavity)
        jacobian_form = fem.form(system.jacobian)
        matrix = fem_petsc.assemble_matrix(
            jacobian_form, bcs=system.boundary_conditions
        )
        matrix.assemble()
        self.assertGreater(matrix.getSize()[0], 0)
        self.assertGreater(matrix.norm(), 0.0)
        matrix.destroy()


class Stage4ConvergenceTests(unittest.TestCase):
    def test_default_target_ra_one_e5_converges(self):
        cavity = create_cavity_mesh()  # approved existing 12x12 default
        system = solve(build_nonlinear_solver(cavity))
        direct_converged = system.converged
        if not direct_converged:
            system, history = solve_with_continuation(cavity)
            self.assertEqual(history[-1]["Ra"], DEFAULT_PARAMETERS.ra)
            self.assertTrue(all(level["converged"] for level in history))
        self.assertEqual(DEFAULT_PARAMETERS.ra, 1.0e5)
        self.assertTrue(
            system.converged,
            msg=(
                f"SNES reason={system.converged_reason}, iterations={system.iterations}, "
                f"residual={system.residual_norm}"
            ),
        )
        self.assertIsNotNone(system.iterations)
        self.assertIsNotNone(system.residual_norm)
        self.assertTrue(float(system.residual_norm) < 1.0e-4)
        # Direct convergence is reported for transparency; fallback is only
        # accepted after the target value itself converges in the ladder.
        self.assertIsInstance(direct_converged, bool)


if __name__ == "__main__":
    unittest.main(verbosity=2)
