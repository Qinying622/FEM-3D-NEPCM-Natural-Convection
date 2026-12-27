"""Smeared PCM phase change and effective heat capacity.

Implements the corrected Eq. (23), including its ``pi/2`` prefactor, and
Eq. (25) of Ghalambaz et al. (2019). The paper writes the temperature as
``theta`` (PDF notation); earlier drafts may use ``h``. Its ``theta_f``,
``delta`` and ``lambda`` are exposed here as ``theta_f``, ``delta`` and
``lambda_`` (Python keyword-safe spelling).
"""

import math
from numbers import Real

from parameters import DEFAULT_PARAMETERS


def fusion_function(
    theta,
    theta_f: float = DEFAULT_PARAMETERS.theta_f,
    delta: float = DEFAULT_PARAMETERS.delta,
):
    r"""Evaluate Eq. (23), supporting real scalar and UFL ``theta`` values.

    In the interval ``theta_f-delta/2 <= theta <= theta_f+delta/2``,

    ``f = (pi/2) sin((pi/delta) (theta-theta_f+delta/2))``;

    outside it, ``f=0``. The endpoint value is zero and the centre value is
    pi/2. Inclusive symbolic conditions are harmless because the sine is
    exactly zero at either endpoint.
    """
    lower = theta_f - delta / 2.0
    upper = theta_f + delta / 2.0

    if isinstance(theta, Real):
        if theta <= lower or theta >= upper:
            return 0.0
        return (math.pi / 2.0) * math.sin(
            (math.pi / delta) * (theta - theta_f + delta / 2.0)
        )

    try:
        import ufl
    except ImportError as exc:  # pragma: no cover - depends on FEniCSx environment
        raise TypeError(
            "theta must be a real scalar or a UFL expression; UFL is unavailable"
        ) from exc

    inside_value = (math.pi / 2.0) * ufl.sin(
        (math.pi / delta) * (theta - theta_f + delta / 2.0)
    )
    return ufl.conditional(
        ufl.lt(theta, lower),
        0.0,
        ufl.conditional(ufl.gt(theta, upper), 0.0, inside_value),
    )


def effective_heat_capacity_ratio(
    theta,
    phi: float = DEFAULT_PARAMETERS.phi,
    ste: float = DEFAULT_PARAMETERS.ste,
    theta_f: float = DEFAULT_PARAMETERS.theta_f,
    delta: float = DEFAULT_PARAMETERS.delta,
    lambda_: float = DEFAULT_PARAMETERS.lambda_,
):
    r"""Return ``Cr=(1-phi)+phi*lambda + phi*f/(delta*Ste)`` (Eq. (25))."""
    f = fusion_function(theta, theta_f=theta_f, delta=delta)
    return (1.0 - phi) + phi * lambda_ + (phi / (delta * ste)) * f

