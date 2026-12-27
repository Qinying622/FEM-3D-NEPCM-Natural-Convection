"""Scalar checks for Stage 1 NEPCM models.

Run with ``python -m unittest discover -s tests -v``.
"""

import math
import unittest

from parameters import DEFAULT_PARAMETERS, ModelParameters
from phase_change import effective_heat_capacity_ratio, fusion_function
from properties import (
    buoyancy_expansion_ratio,
    conductivity_ratio,
    mixture_density_ratio,
    momentum_density_coefficient,
    viscosity_ratio,
)


class Stage1ModelTests(unittest.TestCase):
    def test_default_parameters_are_paper_supported_and_phi_is_configurable(self):
        self.assertAlmostEqual(DEFAULT_PARAMETERS.pr, 6.2)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.ra, 1.0e5)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.phi, 0.03)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.ste, 0.313)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.theta_f, 0.3)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.delta, 0.05)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.density_ratio, 0.9)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.lambda_, 0.4)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.nc, 3.0)
        self.assertAlmostEqual(DEFAULT_PARAMETERS.nv, 3.0)
        self.assertAlmostEqual(ModelParameters(phi=0.05).phi, 0.05)

    def test_invalid_parameter_ranges_are_rejected(self):
        invalid = (
            {"pr": 0.0}, {"ra": -1.0}, {"phi": 0.0},
            {"phi": 0.050001}, {"ste": 0.0}, {"theta_f": 1.0},
            {"delta": 0.0}, {"theta_f": 0.01, "delta": 0.1},
            {"density_ratio": 0.0}, {"lambda_": -0.1},
            {"nc": -1.0}, {"nc": 0.0}, {"nv": float("nan")},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ModelParameters(**kwargs)

    def test_dimensionless_property_models(self):
        p = DEFAULT_PARAMETERS
        self.assertAlmostEqual(mixture_density_ratio(p.phi, p.density_ratio), 0.997)
        self.assertAlmostEqual(momentum_density_coefficient(), 0.997)
        self.assertAlmostEqual(conductivity_ratio(), 1.09)
        self.assertAlmostEqual(viscosity_ratio(), 1.09)
        self.assertAlmostEqual(buoyancy_expansion_ratio(), 0.97)
        self.assertAlmostEqual(buoyancy_expansion_ratio(0.03, 2.0), 1.03)

    def test_fusion_function_zero_outside_and_continuous_at_interval_edges(self):
        p = DEFAULT_PARAMETERS
        lower = p.theta_f - p.delta / 2.0
        upper = p.theta_f + p.delta / 2.0
        self.assertEqual(fusion_function(lower - 1e-8), 0.0)
        self.assertAlmostEqual(fusion_function(lower), 0.0, delta=1e-14)
        self.assertAlmostEqual(fusion_function(upper), 0.0, delta=1e-14)
        self.assertEqual(fusion_function(upper + 1e-8), 0.0)
        self.assertAlmostEqual(fusion_function(p.theta_f), math.pi / 2.0)

    def test_effective_heat_capacity_is_positive_and_increases_in_phase_interval(self):
        p = DEFAULT_PARAMETERS
        outside = effective_heat_capacity_ratio(0.0)
        inside = effective_heat_capacity_ratio(p.theta_f)
        self.assertAlmostEqual(outside, (1.0 - p.phi) + p.phi * p.lambda_)
        self.assertGreater(outside, 0.0)
        self.assertGreater(inside, outside)
        for theta in (0.0, p.theta_f - p.delta / 2.0, p.theta_f,
                      p.theta_f + p.delta / 2.0, 1.0):
            with self.subTest(theta=theta):
                self.assertGreater(effective_heat_capacity_ratio(theta), 0.0)


if __name__ == "__main__":
    unittest.main()
