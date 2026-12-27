"""Stage 3 mixed-space, boundary-condition, and residual construction tests.

Run in the FEniCSx environment with:
``conda run -n fenicsx-env python -m unittest discover -s tests -v``
"""

import unittest

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI

from fem_spaces import (
    create_finite_element_spaces,
    create_mixed_boundary_conditions,
)
from mesh import create_cavity_mesh
from parameters import DEFAULT_PARAMETERS
from phase_change import effective_heat_capacity_ratio
from weak_forms import PRESSURE_GAUGE_STRATEGY, build_weak_forms


class Stage3FormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cavity = create_cavity_mesh(nx=4, ny=4, comm=MPI.COMM_WORLD)
        cls.spaces = create_finite_element_spaces(cls.cavity)
        cls.bcs, cls.bc_values = create_mixed_boundary_conditions(
            cls.cavity, cls.spaces
        )
        cls.residuals = build_weak_forms(cls.cavity, cls.spaces)

    def test_mixed_spaces_have_expected_element_orders_and_shapes(self):
        velocity_element = self.spaces.velocity.element.basix_element
        pressure_element = self.spaces.pressure.element.basix_element
        temperature_element = self.spaces.temperature.element.basix_element

        self.assertEqual(velocity_element.degree, 2)
        self.assertEqual(tuple(self.spaces.velocity.element.value_shape), (2,))
        self.assertEqual(pressure_element.degree, 1)
        self.assertEqual(tuple(self.spaces.pressure.element.value_shape), ())
        self.assertEqual(temperature_element.degree, 2)
        self.assertEqual(tuple(self.spaces.temperature.element.value_shape), ())
        self.assertEqual(self.spaces.mixed.num_sub_spaces, 3)

    def test_stage2_boundary_facets_attach_bcs_to_the_correct_mixed_subspaces(self):
        self.assertEqual(len(self.bcs), 3)
        self.assertEqual(
            self.bcs[0].function_space, self.spaces.velocity_subspace._cpp_object
        )
        self.assertEqual(
            self.bcs[1].function_space, self.spaces.temperature_subspace._cpp_object
        )
        self.assertEqual(
            self.bcs[2].function_space, self.spaces.temperature_subspace._cpp_object
        )

        # Verify the exact tagged facets used to constrain each mixed subspace.
        velocity_facets = np.sort(
            np.concatenate(
                [self.cavity.facet_tags.find(marker) for marker in (1, 2, 3, 4)]
            )
        )
        expected_velocity_dofs = fem.locate_dofs_topological(
            self.spaces.velocity_subspace,
            self.cavity.facet_dimension,
            velocity_facets,
        )
        np.testing.assert_array_equal(self.bcs[0].dof_indices()[0], expected_velocity_dofs)

        for bc, marker in ((self.bcs[1], 1), (self.bcs[2], 2)):
            expected_dofs = fem.locate_dofs_topological(
                (self.spaces.temperature_subspace, self.spaces.temperature),
                self.cavity.facet_dimension,
                self.cavity.facet_tags.find(marker),
            )[0]
            np.testing.assert_array_equal(bc.dof_indices()[0], expected_dofs)

    def test_temperature_bcs_have_hot_and_cold_values_only(self):
        hot_value = self.bcs[1].g.x.array
        cold_value = self.bcs[2].g.x.array
        self.assertTrue(np.all(hot_value == 1.0))
        self.assertTrue(np.all(cold_value == 0.0))

        # The returned list has no top/bottom temperature BC; their zero-flux
        # conditions remain natural in the energy weak form.
        temperature_bc_dofs = set(self.bcs[1].dof_indices()[0]) | set(
            self.bcs[2].dof_indices()[0]
        )
        insulated_facets = np.sort(
            np.concatenate(
                [self.cavity.facet_tags.find(marker) for marker in (3, 4)]
            )
        )
        insulated_dofs = fem.locate_dofs_topological(
            (self.spaces.temperature_subspace, self.spaces.temperature),
            self.cavity.facet_dimension,
            insulated_facets,
        )[0]
        vertical_wall_dofs = set(
            np.concatenate(
                [
                    fem.locate_dofs_topological(
                        (self.spaces.temperature_subspace, self.spaces.temperature),
                        self.cavity.facet_dimension,
                        self.cavity.facet_tags.find(marker),
                    )[0]
                    for marker in (1, 2)
                ]
            )
        )
        self.assertEqual(temperature_bc_dofs, vertical_wall_dofs)
        # Only the four shared corner dofs overlap the insulated-wall facets;
        # these values come from the vertical-wall Dirichlet conditions.
        self.assertEqual(len(temperature_bc_dofs.intersection(set(insulated_dofs))), 4)

    def test_pressure_gauge_is_documented_without_a_wall_pressure_bc(self):
        self.assertIn("constant nullspace", PRESSURE_GAUGE_STRATEGY)
        self.assertIn("(X, Y) = (0, 1)", PRESSURE_GAUGE_STRATEGY)
        constrained_spaces = [bc.function_space for bc in self.bcs]
        self.assertNotIn(self.spaces.pressure_subspace._cpp_object, constrained_spaces)

    def test_phase_change_capacity_is_a_ufl_expression_in_energy_residual(self):
        self.assertIsInstance(self.residuals.heat_capacity_ratio, ufl.core.expr.Expr)
        self.assertGreater(self.residuals.energy_quadrature_degree, 0)
        # The standalone existing Stage 1 function must accept a symbolic
        # temperature field too; the assembled energy residual compiles it.
        theta = ufl.split(self.residuals.solution)[2]
        cr = effective_heat_capacity_ratio(
            theta,
            phi=DEFAULT_PARAMETERS.phi,
            ste=DEFAULT_PARAMETERS.ste,
            theta_f=DEFAULT_PARAMETERS.theta_f,
            delta=DEFAULT_PARAMETERS.delta,
            lambda_=DEFAULT_PARAMETERS.lambda_,
        )
        self.assertIsInstance(cr, ufl.core.expr.Expr)

    def test_all_four_residuals_and_combined_residual_compile(self):
        self.assertIs(self.residuals.Rc, self.residuals.continuity)
        self.assertIs(self.residuals.Rx, self.residuals.horizontal_momentum)
        self.assertIs(self.residuals.Ry, self.residuals.vertical_momentum)
        self.assertIs(self.residuals.RE, self.residuals.energy)
        components = (
            self.residuals.continuity,
            self.residuals.horizontal_momentum,
            self.residuals.vertical_momentum,
            self.residuals.energy,
            self.residuals.combined,
        )
        compiled = [fem.form(component) for component in components]
        self.assertEqual(len(compiled), 5)
        self.assertTrue(all(form is not None for form in compiled))


if __name__ == "__main__":
    unittest.main()
