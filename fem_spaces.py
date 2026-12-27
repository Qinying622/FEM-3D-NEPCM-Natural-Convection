"""Taylor--Hood and temperature spaces for the 2D NEPCM cavity.

The paper does not specify element families or polynomial orders. This module
uses the project-approved implementation choice: continuous P2 velocity,
continuous P1 pressure (Taylor--Hood), and continuous P2 temperature on the
existing triangular cavity mesh.
"""

from dataclasses import dataclass

import numpy as np
from basix.ufl import element, mixed_element
from dolfinx import default_scalar_type, fem

from mesh import CavityMesh


@dataclass(frozen=True)
class CavitySpaces:
    """Mixed solution space and collapsed component spaces.

    The collapsed velocity and temperature spaces are provided as value spaces
    for the paired-subspace boundary-condition interface in
    :mod:`boundary_conditions`.
    """

    mixed: object
    velocity_subspace: object
    pressure_subspace: object
    temperature_subspace: object
    velocity: object
    pressure: object
    temperature: object


def create_finite_element_spaces(cavity: CavityMesh) -> CavitySpaces:
    """Construct ``[P2]^2 x P1 x P2`` on ``cavity.domain``.

    Uses the DOLFINx 0.11.0 ``fem.functionspace`` API with Basix UFL
    elements. The returned ``mixed`` space is suitable for a monolithic
    nonlinear residual; the collapsed spaces support element inspection and
    boundary values.
    """
    domain = cavity.domain
    cell = domain.basix_cell()

    velocity_element = element("Lagrange", cell, 2, shape=(2,))
    pressure_element = element("Lagrange", cell, 1)
    temperature_element = element("Lagrange", cell, 2)
    mixed = fem.functionspace(
        domain,
        mixed_element([velocity_element, pressure_element, temperature_element]),
    )

    velocity_subspace = mixed.sub(0)
    pressure_subspace = mixed.sub(1)
    temperature_subspace = mixed.sub(2)
    velocity, _ = velocity_subspace.collapse()
    pressure, _ = pressure_subspace.collapse()
    temperature, _ = temperature_subspace.collapse()

    return CavitySpaces(
        mixed=mixed,
        velocity_subspace=velocity_subspace,
        pressure_subspace=pressure_subspace,
        temperature_subspace=temperature_subspace,
        velocity=velocity,
        pressure=pressure,
        temperature=temperature,
    )


def _paired_boundary_dofs(subspace, value_space, facet_dimension: int, facets):
    """Return paired dof arrays in the representation accepted by DOLFINx.

    DOLFINx 0.11 builds may return either an ``(N, 2)`` array or a pair of
    arrays for a pair of spaces. Dirichlet BCs whose values are Functions
    accept the pair-of-arrays form.
    """
    located = fem.locate_dofs_topological(
        (subspace, value_space), facet_dimension, facets
    )
    if isinstance(located, np.ndarray):
        if located.ndim != 2 or located.shape[1] != 2:
            raise RuntimeError("Expected paired dof indices with shape (n_dofs, 2)")
        return [
            located[:, 0].astype(np.int32, copy=False),
            located[:, 1].astype(np.int32, copy=False),
        ]
    if isinstance(located, (tuple, list)) and len(located) == 2:
        return [np.asarray(dofs, dtype=np.int32) for dofs in located]
    raise RuntimeError(
        "Unexpected result from fem.locate_dofs_topological for paired spaces"
    )


def create_mixed_boundary_conditions(cavity: CavityMesh, spaces: CavitySpaces):
    """Create the wall BCs on the velocity and temperature mixed subspaces.

    This Stage 3 adapter uses the boundary facet groups from the Stage 2
    ``boundary_facets_for_conditions`` helper. It uses collapsed-space
    Functions as boundary values, which is the DOLFINx mixed-space pattern.
    No temperature BC is created for the insulated top or bottom walls.

    Returns:
        ``(bcs, values)`` where ``bcs`` contains no-slip, hot-wall and
        cold-wall conditions, and ``values`` retains the three Function
        objects referenced by those conditions.
    """
    from boundary_conditions import boundary_facets_for_conditions

    facets = boundary_facets_for_conditions(cavity)
    fdim = cavity.facet_dimension

    velocity_value = fem.Function(spaces.velocity)
    velocity_value.x.array[:] = default_scalar_type(0.0)
    velocity_value.x.scatter_forward()
    velocity_dofs = _paired_boundary_dofs(
        spaces.velocity_subspace, spaces.velocity, fdim, facets.no_slip
    )
    velocity_bc = fem.dirichletbc(
        velocity_value, velocity_dofs, spaces.velocity_subspace
    )

    temperature_values = []
    temperature_bcs = []
    for value, wall_facets in (
        (1.0, facets.hot_temperature),
        (0.0, facets.cold_temperature),
    ):
        boundary_value = fem.Function(spaces.temperature)
        boundary_value.x.array[:] = default_scalar_type(value)
        boundary_value.x.scatter_forward()
        dofs = _paired_boundary_dofs(
            spaces.temperature_subspace,
            spaces.temperature,
            fdim,
            wall_facets,
        )
        temperature_bcs.append(
            fem.dirichletbc(
                boundary_value, dofs, spaces.temperature_subspace
            )
        )
        temperature_values.append(boundary_value)

    return [velocity_bc, *temperature_bcs], [velocity_value, *temperature_values]

