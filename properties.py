"""Dimensionless effective properties for the NEPCM--water suspension.

The expressions follow Eqs. (5)--(12) and the reduced dimensionless
coefficients in Eqs. (18)--(20) of Ghalambaz et al. (2019). Functions use
dimensionless ratios, avoiding unsupported dimensional material data.
Ordinary numbers and UFL expressions both work because these models use only
basic arithmetic.
"""

from parameters import DEFAULT_PARAMETERS


def mixture_density_ratio(
    phi: float,
    particle_density_ratio: float = DEFAULT_PARAMETERS.density_ratio,
):
    """Return ``rho_b/rho_f = (1-phi) + phi*(rho_p/rho_f)`` (Eq. (5), (19))."""
    return (1.0 - phi) + phi * particle_density_ratio


def momentum_density_coefficient(
    phi: float = DEFAULT_PARAMETERS.phi,
    particle_density_ratio: float = DEFAULT_PARAMETERS.density_ratio,
):
    """Density multiplier on dimensionless inertia in Eq. (19a,b)."""
    return mixture_density_ratio(phi, particle_density_ratio)


def conductivity_ratio(
    phi: float = DEFAULT_PARAMETERS.phi,
    nc: float = DEFAULT_PARAMETERS.nc,
):
    """Return ``k_b/k_f = 1 + Nc*phi`` (Eq. (12a), used in Eq. (20))."""
    return 1.0 + nc * phi


def viscosity_ratio(
    phi: float = DEFAULT_PARAMETERS.phi,
    nv: float = DEFAULT_PARAMETERS.nv,
):
    """Return ``mu_b/mu_f = 1 + Nv*phi`` (Eq. (12b), used in Eq. (19))."""
    return 1.0 + nv * phi


def buoyancy_expansion_ratio(
    phi: float = DEFAULT_PARAMETERS.phi,
    particle_expansion_ratio: float = DEFAULT_PARAMETERS.particle_expansion_ratio,
):
    """Return ``beta_b/beta_f`` from Eq. (11), used in Eq. (19b).

    The default particle expansion ratio is zero, implementing the paper's
    stated approximation ``phi*beta_p/beta_f = 0`` for its calculations.
    """
    return (1.0 - phi) + phi * particle_expansion_ratio

