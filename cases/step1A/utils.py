import numpy as np
from dolfinx.fem import Expression, Function, functionspace
from ufl import grad


def local_nusselt_2d(T, msh, facet_tags, boundary_tag, L, eps_factor=0.01):
    """Compute local Nusselt number along one closed 2D boundary.

    Samples the temperature gradient slightly inside the fluid domain and
    evaluates ``Nu = L * grad(T) · n``, where ``n`` is the boundary normal
    pointing outward from the fluid. With this normal convention, heat
    flowing from a hot boundary into the fluid gives positive Nu.

    Parameters
    ----------
    T
        Scalar temperature function defined on ``msh``.
    msh
        Two-dimensional DOLFINx mesh.
    facet_tags
        Boundary facet tags for ``msh``.
    boundary_tag
        Tag identifying the boundary to sample. It must identify one
        connected, closed boundary.
    L
        Reference length used to define the Nusselt number.
    eps_factor
        Offset into the fluid as a fraction of each boundary facet's length.

    Returns
    -------
    s_over_L : numpy.ndarray
        Arc-length coordinate along the boundary, normalized by ``L``.
    Nu : numpy.ndarray
        Local Nusselt number at each sampled boundary facet.

    Notes
    -----
    This implementation is for serial post-processing. Boundary normals
    and arc length are approximated from the mesh boundary edges, so refine
    the boundary mesh and check that the resulting Nu distribution is
    mesh-independent.
    """

    if msh.comm.size != 1:
        raise RuntimeError("Run this plotting post-processing in serial.")

    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, 0)
    msh.topology.create_connectivity(fdim, tdim)
    msh.topology.create_connectivity(tdim, 0)

    facet_vertices = msh.topology.connectivity(fdim, 0)
    facet_cells = msh.topology.connectivity(fdim, tdim)
    cell_vertices = msh.topology.connectivity(tdim, 0)

    facets = [int(f) for f in facet_tags.find(boundary_tag)]
    if not facets:
        raise ValueError(f"No facets found for boundary tag {boundary_tag}")

    # Order the facets around this closed boundary.
    edges = {f: tuple(map(int, facet_vertices.links(f))) for f in facets}
    vertex_facets = {}
    for f, (v0, v1) in edges.items():
        vertex_facets.setdefault(v0, []).append(f)
        vertex_facets.setdefault(v1, []).append(f)

    ordered = [facets[0]]
    v0, v1 = edges[ordered[0]]
    current_facet, current_vertex = ordered[0], v1

    while True:
        next_facets = [
            f for f in vertex_facets[current_vertex] if f != current_facet
        ]
        if not next_facets or next_facets[0] == ordered[0]:
            break

        current_facet = next_facets[0]
        ordered.append(current_facet)
        a, b = edges[current_facet]
        current_vertex = b if a == current_vertex else a

        if len(ordered) > len(facets):
            raise RuntimeError("Could not order the boundary facets.")

    # Interpolate grad(T) into a vector DG field for point evaluation.
    Vgrad = functionspace(msh, ("DG", 2, (2,)))
    gradT = Function(Vgrad)
    gradT.interpolate(Expression(grad(T), Vgrad.element.interpolation_points))
    gradT.x.scatter_forward()

    points, normals, cells, lengths, midpoints = [], [], [], [], []

    for f in ordered:
        verts = edges[f]
        p0, p1 = msh.geometry.x[list(verts), :2]
        tangent = p1 - p0
        length = np.linalg.norm(tangent)
        midpoint = 0.5 * (p0 + p1)
        midpoints.append(midpoint.copy())

        # Candidate normal, oriented out of the fluid cell.
        n = np.array([tangent[1], -tangent[0]]) / length
        cell = int(facet_cells.links(f)[0])
        center = msh.geometry.x[cell_vertices.links(cell), :2].mean(axis=0)
        if np.dot(n, midpoint - center) < 0:
            n = -n

        # Offset from the wall into the fluid.
        points.append(np.r_[midpoint - eps_factor * length * n, 0.0])
        normals.append(n)
        cells.append(cell)
        lengths.append(length)

    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals)
    cells = np.asarray(cells, dtype=np.int32)

    grad_values = gradT.eval(points, cells)
    Nu = L * np.einsum("ij,ij->i", grad_values, normals)

    s = np.cumsum(lengths) - 0.5 * np.asarray(lengths)

    return s / L, Nu, np.asarray(midpoints)
