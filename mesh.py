"""Unit-square mesh and boundary facet tags for the 2D cavity.

The initial mesh is uniform and triangular. It is intended for implementation
and debugging; it does not reproduce the paper's non-uniform structured mesh.
The factory is kept separate so a graded or wall-refined mesh can replace it
later without changing boundary marker meanings.
"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from mpi4py import MPI
from dolfinx import mesh as dmesh


class Boundary(IntEnum):
    """Stable integer identifiers for the four cavity walls."""

    LEFT = 1
    RIGHT = 2
    BOTTOM = 3
    TOP = 4


LEFT = int(Boundary.LEFT)
RIGHT = int(Boundary.RIGHT)
BOTTOM = int(Boundary.BOTTOM)
TOP = int(Boundary.TOP)


@dataclass(frozen=True)
class CavityMesh:
    """A DOLFINx mesh plus its boundary facet tags and mesh metadata."""

    domain: object
    facet_tags: object
    facet_dimension: int
    nx: int
    ny: int


def _positive_divisions(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return value


def create_cavity_mesh(
    nx: int = 12,
    ny: int = 12,
    comm=MPI.COMM_WORLD,
    cell_type=dmesh.CellType.triangle,
) -> CavityMesh:
    """Create ``0 <= X,Y <= 1`` and tag all exterior facets.

    Args:
        nx: Number of mesh divisions in the X direction.
        ny: Number of mesh divisions in the Y direction.
        comm: MPI communicator passed to DOLFINx.
        cell_type: DOLFINx cell type; triangular cells are the initial default.

    Returns:
        :class:`CavityMesh` containing the domain and sorted facet tags. The
        tags can be used as ``facet_tags`` with UFL ``ds`` in later stages.
    """
    nx = _positive_divisions(nx, "nx")
    ny = _positive_divisions(ny, "ny")

    domain = dmesh.create_unit_square(
        comm,
        nx,
        ny,
        cell_type=cell_type,
    )
    facet_dimension = domain.topology.dim - 1
    tol = 1.0e-12

    boundary_markers = (
        (LEFT, lambda x: np.isclose(x[0], 0.0, atol=tol, rtol=0.0)),
        (RIGHT, lambda x: np.isclose(x[0], 1.0, atol=tol, rtol=0.0)),
        (BOTTOM, lambda x: np.isclose(x[1], 0.0, atol=tol, rtol=0.0)),
        (TOP, lambda x: np.isclose(x[1], 1.0, atol=tol, rtol=0.0)),
    )

    facet_indices = []
    marker_values = []
    for marker, predicate in boundary_markers:
        facets = dmesh.locate_entities_boundary(domain, facet_dimension, predicate)
        facet_indices.append(facets.astype(np.int32, copy=False))
        marker_values.append(np.full(facets.size, marker, dtype=np.int32))

    facets = np.concatenate(facet_indices)
    values = np.concatenate(marker_values)
    order = np.argsort(facets)
    facets = facets[order]
    values = values[order]
    if facets.size and np.any(facets[1:] == facets[:-1]):
        raise RuntimeError("A boundary facet was assigned more than one marker")

    facet_tags = dmesh.meshtags(domain, facet_dimension, facets, values)
    return CavityMesh(
        domain=domain,
        facet_tags=facet_tags,
        facet_dimension=facet_dimension,
        nx=nx,
        ny=ny,
    )

