"""Mesh and boundary-marker checks for Stage 2.

Run in the FEniCSx environment with:
``conda run -n fenicsx-env python -m unittest discover -s tests -v``
"""

import unittest

import numpy as np
from mpi4py import MPI

from boundary_conditions import (
    INSULATED_TEMPERATURE_MARKERS,
    NO_SLIP_MARKERS,
    PAPER_PRESSURE_REFERENCE,
    TEMPERATURE_DIRICHLET_VALUES,
    boundary_facets_for_conditions,
)
from mesh import BOTTOM, LEFT, RIGHT, TOP, create_cavity_mesh


class Stage2MeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nx = 8
        cls.ny = 6
        cls.cavity = create_cavity_mesh(nx=cls.nx, ny=cls.ny, comm=MPI.COMM_WORLD)
        cls.comm = cls.cavity.domain.comm

    def _global_sum(self, value):
        return self.comm.allreduce(value, op=MPI.SUM)

    def _global_min(self, value):
        return self.comm.allreduce(value, op=MPI.MIN)

    def _global_max(self, value):
        return self.comm.allreduce(value, op=MPI.MAX)

    def test_mesh_is_created_on_unit_square(self):
        coordinates = self.cavity.domain.geometry.x
        minima = [self._global_min(float(np.min(coordinates[:, axis]))) for axis in range(2)]
        maxima = [self._global_max(float(np.max(coordinates[:, axis]))) for axis in range(2)]
        np.testing.assert_allclose(minima, [0.0, 0.0], atol=1.0e-12)
        np.testing.assert_allclose(maxima, [1.0, 1.0], atol=1.0e-12)
        self.assertEqual(self.cavity.domain.topology.dim, 2)
        self.assertEqual(self.cavity.facet_dimension, 1)

    def test_all_four_boundary_markers_are_present_and_counts_are_expected(self):
        expected = {
            LEFT: self.ny,
            RIGHT: self.ny,
            BOTTOM: self.nx,
            TOP: self.nx,
        }
        for marker, expected_global_count in expected.items():
            local_count = self.cavity.facet_tags.find(marker).size
            self.assertEqual(self._global_sum(local_count), expected_global_count)

        all_local = self.cavity.facet_tags.indices
        self.assertEqual(all_local.size, np.unique(all_local).size)
        self.assertTrue(np.all(all_local[1:] > all_local[:-1]))

    def test_boundary_condition_facets_match_their_markers(self):
        conditions = boundary_facets_for_conditions(self.cavity)
        all_boundary = np.concatenate(
            [self.cavity.facet_tags.find(marker) for marker in (LEFT, RIGHT, BOTTOM, TOP)]
        )
        expected_no_slip = np.sort(all_boundary)
        np.testing.assert_array_equal(conditions.no_slip, expected_no_slip)
        np.testing.assert_array_equal(conditions.hot_temperature, self.cavity.facet_tags.find(LEFT))
        np.testing.assert_array_equal(conditions.cold_temperature, self.cavity.facet_tags.find(RIGHT))
        expected_insulated = np.sort(
            np.concatenate([self.cavity.facet_tags.find(marker) for marker in (BOTTOM, TOP)])
        )
        np.testing.assert_array_equal(conditions.insulated_temperature, expected_insulated)
        self.assertEqual(set(NO_SLIP_MARKERS), {LEFT, RIGHT, BOTTOM, TOP})
        self.assertEqual(set(INSULATED_TEMPERATURE_MARKERS), {BOTTOM, TOP})

    def test_temperature_values_and_pressure_reference_are_documented(self):
        self.assertEqual(TEMPERATURE_DIRICHLET_VALUES, {LEFT: 1.0, RIGHT: 0.0})
        self.assertIn("top-left corner", PAPER_PRESSURE_REFERENCE)
        self.assertIn("X=0, Y=1", PAPER_PRESSURE_REFERENCE)


if __name__ == "__main__":
    unittest.main()
