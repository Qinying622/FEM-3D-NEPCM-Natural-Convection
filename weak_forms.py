"""Coupled Galerkin residuals for the dimensionless 2D NEPCM cavity.

The strong equations follow Eqs. (18)--(20) of Ghalambaz et al. (2019),
using the simplified buoyancy coefficient ``B_beta = 1 - phi`` adopted in
the paper. Pressure and Laplacian terms are integrated by parts. The no-slip
test trace removes momentum boundary terms; prescribed wall temperature gives
zero temperature-test trace at the hot/cold walls, while insulated walls have
zero normal heat flux naturally.

Pressure is defined up to an additive constant. The paper fixes relative
pressure to zero at the top-left corner; Stage 4 should pin the single P1
pressure dof at ``(X, Y) = (0, 1)`` (or equivalently handle the constant
nullspace and normalize to that reference). No wall-wide pressure condition
is part of this formulation.

The paper reports quadrature elements for the heat equation but does not give
an integration degree. Here P2 temperature is retained and explicit UFL
quadrature metadata is applied to the energy residual. The default degree is
an implementation starting point, not a value reported by the paper.
"""

from dataclasses import dataclass

import ufl
from dolfinx import fem

from parameters import DEFAULT_PARAMETERS, ModelParameters
from phase_change import effective_heat_capacity_ratio
from properties import (
    buoyancy_expansion_ratio,
    conductivity_ratio,
    momentum_density_coefficient,
    viscosity_ratio,
)
from fem_spaces import CavitySpaces
from mesh import CavityMesh


PRESSURE_GAUGE_STRATEGY = (
    "Pressure has a constant nullspace; in Stage 4 pin the P1 pressure dof "
    "at (X, Y) = (0, 1), matching the paper's zero relative pressure reference."
)


@dataclass(frozen=True)
class WeakFormResiduals:
    """Equation-wise UFL residuals and their fully coupled sum."""

    solution: object
    continuity: object
    horizontal_momentum: object
    vertical_momentum: object
    energy: object
    combined: object
    heat_capacity_ratio: object
    energy_quadrature_degree: int

    @property
    def Rc(self):
        """Continuity contribution, using the paper's residual notation."""
        return self.continuity

    @property
    def Rx(self):
        """Horizontal momentum contribution, using the paper's notation."""
        return self.horizontal_momentum

    @property
    def Ry(self):
        """Vertical momentum contribution, using the paper's notation."""
        return self.vertical_momentum

    @property
    def RE(self):
        """Energy contribution, using the paper's residual notation."""
        return self.energy


def build_weak_forms(
    cavity: CavityMesh,
    spaces: CavitySpaces,
    parameters: ModelParameters = DEFAULT_PARAMETERS,
    *,
    solution=None,
    energy_quadrature_degree: int = 8,
) -> WeakFormResiduals:
    """Build separate equation residuals and a combined mixed residual.

    Args:
        cavity: Existing dimensionless unit-square mesh and facet tags.
        spaces: Mixed and collapsed spaces from ``fem_spaces.py``.
        parameters: Validated Stage 1 dimensionless model parameters.
        solution: Optional mixed ``fem.Function``. A named zero-initialized
            Function is made when omitted; it is only a symbolic unknown here
            and is not solved.
        energy_quadrature_degree: Explicit quadrature degree for the nonlinear
            phase-change energy integral. The default 8 is a starting
            recommendation and must be checked by quadrature sensitivity.

    Returns:
        UFL expressions for continuity ``Rc``, horizontal momentum ``Rx``,
        vertical momentum ``Ry``, energy ``RE``, and ``Rc + Rx + Ry + RE``.
    """
    if isinstance(energy_quadrature_degree, bool) or not isinstance(
        energy_quadrature_degree, int
    ) or energy_quadrature_degree < 1:
        raise ValueError("energy_quadrature_degree must be a positive integer")

    if solution is None:
        solution = fem.Function(spaces.mixed, name="solution")

    velocity, pressure, theta = ufl.split(solution)
    velocity_test, pressure_test, temperature_test = ufl.TestFunctions(spaces.mixed)
    u_test = velocity_test[0]
    v_test = velocity_test[1]

    domain = cavity.domain
    dx = ufl.Measure("dx", domain=domain)
    dx_energy = ufl.Measure(
        "dx",
        domain=domain,
        metadata={"quadrature_degree": energy_quadrature_degree},
    )

    # Existing Stage 1 property functions supply the coefficients in the
    # paper's dimensionless Eqs. (19a,b) and (20).
    a_rho = momentum_density_coefficient(parameters.phi, parameters.density_ratio)
    b_beta = buoyancy_expansion_ratio(
        parameters.phi, parameters.particle_expansion_ratio
    )
    k_r = conductivity_ratio(parameters.phi, parameters.nc)
    m_r = viscosity_ratio(parameters.phi, parameters.nv)
    cr = effective_heat_capacity_ratio(
        theta,
        phi=parameters.phi,
        ste=parameters.ste,
        theta_f=parameters.theta_f,
        delta=parameters.delta,
        lambda_=parameters.lambda_,
    )

    # (U . grad)U has components dot(grad(U_i), U).
    advection = ufl.dot(ufl.grad(velocity), velocity)
    viscous_scale = parameters.pr * m_r
    buoyancy_scale = parameters.ra * parameters.pr * b_beta

    continuity = pressure_test * ufl.div(velocity) * dx
    horizontal_momentum = (
        a_rho * advection[0] * u_test
        - pressure * u_test.dx(0)
        + viscous_scale * ufl.inner(ufl.grad(velocity[0]), ufl.grad(u_test))
    ) * dx
    vertical_momentum = (
        a_rho * advection[1] * v_test
        - pressure * v_test.dx(1)
        + viscous_scale * ufl.inner(ufl.grad(velocity[1]), ufl.grad(v_test))
        - buoyancy_scale * theta * v_test
    ) * dx
    energy = (
        cr * ufl.dot(velocity, ufl.grad(theta)) * temperature_test
        + k_r * ufl.inner(ufl.grad(theta), ufl.grad(temperature_test))
    ) * dx_energy

    combined = continuity + horizontal_momentum + vertical_momentum + energy
    return WeakFormResiduals(
        solution=solution,
        continuity=continuity,
        horizontal_momentum=horizontal_momentum,
        vertical_momentum=vertical_momentum,
        energy=energy,
        combined=combined,
        heat_capacity_ratio=cr,
        energy_quadrature_degree=energy_quadrature_degree,
    )

