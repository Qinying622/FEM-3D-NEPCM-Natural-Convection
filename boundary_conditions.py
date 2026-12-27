"""Boundary markers, condition maps, and a DOLFINx Dirichlet-BC factory.

The temperature condition on the top and bottom is intentionally natural:
this module creates no temperature Dirichlet BC there. In a later weak form,
zero normal heat flux contributes no nonzero boundary term.

The paper sets relative pressure to zero at the top-left corner. Pressure is
determined only up to an additive constant in the incompressible equations;
that gauge will be handled once the pressure space is defined. No wall-wide
pressure condition is imposed here.
"""

from dataclasses import dataclass

import numpy as np
from dolfinx import default_scalar_type, fem

from mesh import BOTTOM, LEFT, RIGHT, TOP, CavityMesh


NO_SLIP_MARKERS = (LEFT, RIGHT, BOTTOM, TOP)
INSULATED_TEMPERATURE_MARKERS = (BOTTOM, TOP)
TEMPERATURE_DIRICHLET_VALUES = {LEFT: 1.0, RIGHT: 0.0}
PAPER_PRESSURE_REFERENCE = "zero relative pressure at the top-left corner (X=0, Y=1)"


@dataclass(frozen=True)
class BoundaryFacets:
    """Facet groups associated with the prescribed conditions."""

    no_slip: np.ndarray
    hot_temperature: np.ndarray
    cold_temperature: np.ndarray
    insulated_temperature: np.ndarray


def _combined_facets(facet_tags, markers) -> np.ndarray:
    groups = [facet_tags.find(marker) for marker in markers]
    if not groups:
        return np.empty(0, dtype=np.int32)
    facets = np.concatenate(groups).astype(np.int32, copy=False)
    return np.sort(facets)


def boundary_facets_for_conditions(cavity: CavityMesh) -> BoundaryFacets:
    """Map the mesh tags to no-slip, hot, cold, and insulated wall facets."""
    tags = cavity.facet_tags
    return BoundaryFacets(
        no_slip=_combined_facets(tags, NO_SLIP_MARKERS),
        hot_temperature=tags.find(LEFT),
        cold_temperature=tags.find(RIGHT),
        insulated_temperature=_combined_facets(tags, INSULATED_TEMPERATURE_MARKERS),
    )


def _dofs(space, value_space, facet_dimension: int, facets: np.ndarray):
    """Locate dofs for a standalone space or a mixed-space subspace.

    For a future mixed space, pass its constrained subspace as ``space`` and
    the corresponding collapsed space as ``value_space``. DOLFINx then returns
    paired dof indices suitable for ``fem.dirichletbc`` on that subspace.
    """
    spaces = (space, value_space) if value_space is not None else space
    return fem.locate_dofs_topological(spaces, facet_dimension, facets)


def create_boundary_conditions(
    cavity: CavityMesh,
    velocity_space,
    temperature_space,
    *,
    velocity_value_space=None,
    temperature_value_space=None,
):
    """Create the no-slip and hot/cold temperature Dirichlet conditions.

    ``velocity_space`` and ``temperature_space`` are supplied by a later stage;
    this function does not construct any finite-element spaces. Optional
    ``*_value_space`` arguments support the paired-subspace/collapsed-space
    pattern for a future mixed function space.

    Returns:
        A list containing one all-wall no-slip BC, one hot-wall temperature
        BC, and one cold-wall temperature BC. No temperature BC is created on
        the insulated top and bottom walls.
    """
    facets = boundary_facets_for_conditions(cavity)
    zero_velocity = np.zeros(2, dtype=default_scalar_type)
    velocity_bc = fem.dirichletbc(
        zero_velocity,
        _dofs(velocity_space, velocity_value_space, cavity.facet_dimension, facets.no_slip),
        velocity_space,
    )

    temperature_bcs = []
    for marker, wall_facets in (
        (LEFT, facets.hot_temperature),
        (RIGHT, facets.cold_temperature),
    ):
        value = fem.Constant(cavity.domain, default_scalar_type(TEMPERATURE_DIRICHLET_VALUES[marker]))
        temperature_bcs.append(
            fem.dirichletbc(
                value,
                _dofs(
                    temperature_space,
                    temperature_value_space,
                    cavity.facet_dimension,
                    wall_facets,
                ),
                temperature_space,
            )
        )

    return [velocity_bc, *temperature_bcs]

