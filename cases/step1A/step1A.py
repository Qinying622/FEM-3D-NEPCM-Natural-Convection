# Step 1A: Natural convection flow of an air-filled cavity containing two
# circular heated cylinders
# 
# Objective:
#
# Establish a verified baseline for natural convection around two internal
# heated cylinders
#
# The implementation uses Taylor-Hood Q2-Q1 element for momentum and continuity
# and Q2 for temperature.
#
# This code is run using DOLFINx v0.11.0
#
# Copyright (C) 2026 Adeeb Arif Kor

import gmsh
import numpy as np
import matplotlib.pyplot as plt
from basix.ufl import element, mixed_element
from dolfinx import default_real_type, log, geometry
from dolfinx.fem import (
    Constant,
    Expression,
    Function,
    assemble_scalar,
    dirichletbc,
    form,
    functionspace,
    locate_dofs_geometrical,
    locate_dofs_topological,
)
from dolfinx.fem.petsc import NonlinearProblem, LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.io import gmsh as gmshio
from dolfinx.mesh import CellType, GhostMode, create_rectangle, locate_entities_boundary, meshtags
from dolfinx.nls.petsc import NewtonSolver
from mpi4py import MPI
from petsc4py import PETSc
from ufl import (
    CellDiameter,
    FacetNormal,
    Measure,
    TestFunctions,
    TrialFunctions,
    derivative,
    div,
    dot,
    dx,
    grad,
    inner,
    split,
    sqrt,
)

# ---------------------- #
# Create mesh using Gmsh #
# ---------------------- #

# Geometry parameters
L = 1.0  # Length of the cavity
R = 0.1 * L  # Radius of the cylinders
d = 0.5 * L  # Distance between the centers of the cylinders

# Cylinder centers
xc1, yc1 = (L - d) / 2, L / 2
xc2, yc2 = (L + d) / 2, L / 2

# Mesh parameters
h_bulk = L / 96 # Bulk mesh size
h_cylinder = L / 384  # Mesh size around the cylinders

# Initialize Gmsh
gmsh.initialize()

comm = MPI.COMM_WORLD
model_rank = 0

if comm.rank == model_rank:
    gmsh.model.add("step1A")
    occ = gmsh.model.occ

    # Create square cavity
    cavity = occ.addRectangle(0, 0, 0, L, L)

    # Create heated cylinder
    cylinder1 = occ.addDisk(xc1, yc1, 0, R, R)
    cylinder2 = occ.addDisk(xc2, yc2, 0, R, R)

    # Substract cylinders from the cavity
    fluid, _ = occ.cut(
        [(2, cavity)],
        [(2, cylinder1), (2, cylinder2)]
    )

    # Synchronize the CAD kernel
    occ.synchronize()

    # Fluid physical group
    fluid_tags = [tag for dim, tag in fluid if dim == 2]
    gmsh.model.addPhysicalGroup(2, fluid_tags, 1)
    gmsh.model.setPhysicalName(2, 1, "Fluid")

    # Identify fluid boundary curves
    boundaries = gmsh.model.getBoundary(
        fluid, oriented=False, recursive=False
    )

    cold = []
    adiabatic = []
    heater1 = []
    heater2 = []

    tol = 1e-6 * L

    for dim, tag in boundaries:
        x, y, _ = occ.getCenterOfMass(dim, tag)

        if abs(y - L) < tol:
            cold.append(tag)  # Top wall (cold)

        elif abs(x) < tol or abs(x - L) < tol or abs(y) < tol:
            adiabatic.append(tag)  # Side walls (adiabatic)

        elif abs(x - xc1) < tol and abs(y - yc1) < tol:
            heater1.append(tag)  # Cylinder 1 (heated)

        elif abs(x - xc2) < tol and abs(y - yc2) < tol:
            heater2.append(tag)  # Cylinder 2 (heated)

    # Check that all groups have been identified
    assert len(cold) == 1, "Cold boundary not identified"
    assert len(adiabatic) == 3, "Adiabatic boundary not identified"
    assert len(heater1) >= 1, "Heater 1 boundary not identified"
    assert len(heater2) >= 1, "Heater 2 boundary not identified"

    # Boundary physical groups
    for tag, entities, name in [
        (2, cold, "Cold"),
        (3, adiabatic, "Adiabatic"),
        (4, heater1, "Heater1"),
        (5, heater2, "Heater2"),
    ]:
        gmsh.model.addPhysicalGroup(1, entities, tag)
        gmsh.model.setPhysicalName(1, tag, name)

    # Distance from cylinder surfaces
    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "CurvesList", 
                                     [heater1[0], heater2[0]])
    gmsh.model.mesh.field.setNumber(distance, "Sampling", 200)

    # Mesh size transition
    threshold = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMin", h_cylinder)
    gmsh.model.mesh.field.setNumber(threshold, "SizeMax", h_bulk)
    gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.02 * L)
    gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.15 * L)

    gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

    # # Quadrilateral meshing
    # gmsh.option.setNumber("Mesh.Algorithm", 8)
    # gmsh.option.setNumber("Mesh.RecombineAll", 1)
    # gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)

    # Generate 2D mesh
    gmsh.model.mesh.generate(2)

# Import Gmsh mesh into DOLFINx
mesh_data = gmshio.model_to_mesh(
    gmsh.model, comm, model_rank, gdim=2)

msh = mesh_data.mesh
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.facet_tags

gmsh.finalize()

num_elements = msh.topology.index_map(msh.topology.dim).size_global
print(f"Number of elements: {num_elements}")

# Create function spaces
P2 = element(
    "Lagrange", msh.basix_cell(), 2, shape=(msh.geometry.dim,), dtype=default_real_type,
)
P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
Q2 = element("Lagrange", msh.basix_cell(), 2, dtype=default_real_type)

# Create mixed element for velocity, pressure and temperature
ME = mixed_element([P2, P1, Q2])
W = functionspace(msh, ME)

# Get each boundary facets
cold_facets = facet_tags.find(2)
adiabatic_facets = facet_tags.find(3)
cylinder1_facets = facet_tags.find(4)
cylinder2_facets = facet_tags.find(5)

facets = np.hstack([cold_facets, adiabatic_facets, cylinder1_facets, cylinder2_facets])

# Apply Dirichlet boundary conditions
# Velocity
W0 = W.sub(0)
V, _ = W0.collapse()
noslip = Function(V)
noslip.x.petsc_vec.set(0.0)
bc_noslip = dirichletbc(
    noslip, locate_dofs_topological((W0, V), msh.geometry.dim-1, facets), W0
)

# Pressure (prevent singular system)
W1 = W.sub(1)
Q, _ = W1.collapse()
pressure = Function(Q)
pressure_dofs = locate_dofs_geometrical(
    (W1, Q),
    lambda x: np.logical_and(
        np.isclose(x[0], 0.0),
        np.isclose(x[1], 0.0)
    )
)

bc_p = dirichletbc(pressure, pressure_dofs, W1)

# Temperature
W2 = W.sub(2)
P, _ = W2.collapse()
T_cyl1 = Function(P)
T_cyl1.x.array[:] = 1.0
bc_cyl1 = dirichletbc(
    T_cyl1, locate_dofs_topological((W2, P), msh.geometry.dim-1, cylinder1_facets), W2
)

T_cyl2 = Function(P)
T_cyl2.x.array[:] = 1.0
bc_cyl2 = dirichletbc(
    T_cyl2, locate_dofs_topological((W2, P), msh.geometry.dim-1, cylinder2_facets), W2
)

T_cold = Function(P)
T_cold.x.array[:] = 0.0
bc_Tcold = dirichletbc(
    T_cold,
    locate_dofs_topological((W2, P), msh.geometry.dim-1, cold_facets),
    W2
)

bcs = [bc_noslip, bc_p, bc_cyl1, bc_cyl2, bc_Tcold]

# Define variational problem
(u, p, T) = TrialFunctions(W)
wk = Function(W)
uk, pk, Tk = split(wk)
(v, q, theta) = TestFunctions(W)
Pr = Constant(msh, PETSc.ScalarType(0.71))
Ra = Constant(msh, PETSc.ScalarType(1e3))
ey = Constant(msh, (PETSc.ScalarType(0.0), PETSc.ScalarType(1.0)))

# SUPG stabilisation
h = CellDiameter(msh)
u_norm = sqrt(dot(uk, uk) + 1e-12)
tau = 1 / (2*u_norm/h + 4/(h**2))

F = (
    Pr * inner(grad(uk), grad(v)) * dx
    + inner(dot(grad(uk), uk), v) * dx
    - inner(pk, div(v)) * dx
    + inner(q, div(uk)) * dx
    - Pr*Ra * inner(Tk, dot(ey, v)) * dx
    + inner(dot(uk, grad(Tk)), theta) * dx
    + inner(grad(Tk), grad(theta)) * dx
    # + tau * dot(uk, grad(theta)) * dot(uk, grad(Tk)) * dx
    # + tau * inner(grad(dot(uk, grad(theta))), grad(Tk)) * dx
)

J = derivative(F, wk)

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "bt",
    "snes_stol": 1e-10,
    "snes_atol": 1e-9,
    "snes_rtol": 1e-8,
    "snes_max_it": 200,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "snes_monitor": None,
    "snes_converged_reason": None,
}

Rayleighs = [1e3, 1e4, 3e4, 4e4, 4.5e4, 5e4, 7e4, 9e4, 1e5]
for Rayleigh in Rayleighs:
    if msh.comm.rank == 0:
        print(f"Solving for Ra = {Rayleigh}", flush=True)
    Ra.value = Rayleigh

    # Instantiate problem and solver
    problem = NonlinearProblem(F, wk, bcs=bcs, J=J, 
                               petsc_options_prefix="step0_", 
                               petsc_options=petsc_options)
    # Solve
    log.set_log_level(log.LogLevel.WARNING)
    _ = problem.solve()
    converged_reason = problem.solver.getConvergedReason()
    assert converged_reason > 0
    num_iterations = problem.solver.getIterationNumber()
    print(f"Number of interations: {num_iterations:d}")

    uh, ph, Th = wk.sub(0).collapse(), wk.sub(1).collapse(), wk.sub(2).collapse()

    uh.x.scatter_forward()
    ph.x.scatter_forward()
    Th.x.scatter_forward()

    with XDMFFile(msh.comm, f"result/velocity_{Rayleigh}.xdmf", "w") as ufile_xdmf:
        P1 = element(
            "Lagrange",
            msh.basix_cell(),
            1,
            shape=(msh.geometry.dim,),
            dtype=default_real_type,
        )
        u1 = Function(functionspace(msh, P1))
        u1.interpolate(uh)
        ufile_xdmf.write_mesh(msh)
        ufile_xdmf.write_function(u1)

    with XDMFFile(msh.comm, f"result/pressure_{Rayleigh}.xdmf", "w") as pfile_xdmf:
        Q1 = element(
            "Lagrange",
            msh.basix_cell(),
            1,
            dtype=default_real_type,
        )
        p1 = Function(functionspace(msh, Q1))
        p1.interpolate(ph)
        pfile_xdmf.write_mesh(msh)
        pfile_xdmf.write_function(p1)

    with XDMFFile(msh.comm, f"result/temperature_{Rayleigh}.xdmf", "w") as tfile_xdmf:
        Q1 = element(
            "Lagrange",
            msh.basix_cell(),
            1,
            dtype=default_real_type,
        )
        T1 = Function(functionspace(msh, Q1))
        T1.interpolate(Th)
        tfile_xdmf.write_mesh(msh)
        tfile_xdmf.write_function(T1)

    # Compute average Nusselt number on the heated cylinders
    n = FacetNormal(msh)
    ds = Measure("ds", domain=msh, subdomain_data=facet_tags)
    arc_length1 = msh.comm.allreduce(
        assemble_scalar(form(Constant(msh, PETSc.ScalarType(1.0)) * ds(4))),
        op=MPI.SUM
    )
    Q1 = msh.comm.allreduce(
        assemble_scalar(form(dot(grad(Th), n) * ds(4))),
        op=MPI.SUM
    )
    Nu_avg1 = Q1 / arc_length1

    arc_length2 = msh.comm.allreduce(
        assemble_scalar(form(Constant(msh, PETSc.ScalarType(1.0)) * ds(5))),
        op=MPI.SUM
    )
    Q2 = msh.comm.allreduce(
        assemble_scalar(form(dot(grad(Th), n) * ds(5))),
        op=MPI.SUM
    )
    Nu_avg2 = Q2 / arc_length2

    arc_length3 = msh.comm.allreduce(
        assemble_scalar(form(Constant(msh, PETSc.ScalarType(1.0)) * ds(2))),
        op=MPI.SUM
    )
    Q3 = msh.comm.allreduce(
        assemble_scalar(form(dot(grad(Th), n) * ds(2))),
        op=MPI.SUM
    )
    Nu_avg3 = Q3 / arc_length3

    imbalance = abs(Q1 + Q2 + Q3) / abs(Q1 + Q2) * 100

    if msh.comm.rank == 0:
        print(f"Heat entering through the hot cylinder 1: {Q1:.6f}", flush=True)
        print(f"Average Nusselt number on cylinder 1: {Nu_avg1:.6f}", flush=True)

        print(f"Heat entering through the hot cylinder 2: {Q2:.6f}", flush=True)
        print(f"Average Nusselt number on cylinder 2: {Nu_avg2:.6f}", flush=True)

        print(f"Heat exiting through the cold wall: {Q3:.6f}", flush=True)
        print(f"Average Nusselt number on the cold wall: {Nu_avg3:.6f}", flush=True)

        print(f"Heat balance check: {imbalance:.6f}", flush=True)