"""Tests for post-processing math and the saved Stage 4 field reader."""

import unittest
from pathlib import Path

import numpy as np

from postprocess import calculate_nusselt_numbers, read_saved_fields


ROOT = Path(__file__).resolve().parents[1]


class NusseltPostprocessingTests(unittest.TestCase):
    def test_linear_conduction_has_expected_local_and_average_nusselt(self):
        points = np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float
        )
        triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        theta = 1.0 - points[:, 0]
        result = calculate_nusselt_numbers(
            points, triangles, theta, phi=0.03, nc=3.0
        )
        expected = 1.0 + 3.0 * 0.03
        self.assertAlmostEqual(result.hot.average_nusselt, expected, places=12)
        self.assertAlmostEqual(result.cold.average_nusselt, expected, places=12)
        self.assertAlmostEqual(result.average_difference, 0.0, places=12)
        np.testing.assert_allclose(result.hot.local_nusselt, [expected])
        np.testing.assert_allclose(result.cold.local_nusselt, [expected])

    def test_saved_stage4_fields_are_read_without_rerunning_solver(self):
        fields, metadata = read_saved_fields(
            ROOT / "results/nepcm_cavity.xdmf",
            ROOT / "results/solver_diagnostics.json",
        )
        self.assertEqual(fields.points.shape, (169, 2))
        self.assertEqual(fields.triangles.shape, (288, 3))
        self.assertEqual(fields.U.shape, (169,))
        self.assertEqual(fields.V.shape, (169,))
        self.assertEqual(fields.velocity_magnitude.shape, (169,))
        self.assertEqual(fields.pressure.shape, (169,))
        self.assertEqual(fields.theta.shape, (169,))
        self.assertEqual(fields.Cr.shape, (169,))
        self.assertTrue(np.isfinite(fields.theta).all())
        self.assertEqual(metadata["parameters"]["Ra"], 1.0e5)
        self.assertEqual(metadata["parameters"]["phi"], 0.03)


if __name__ == "__main__":
    unittest.main(verbosity=2)
