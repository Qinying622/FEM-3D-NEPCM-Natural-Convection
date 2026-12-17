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
    TestFunction,
    TrialFunction,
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
from utils import local_nusselt_2d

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
h_bulk = L / 32 # Bulk mesh size
h_cylinder = L / 1024  # Mesh size around the cylinders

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

    # Set second order mesh
    # gmsh.model.mesh.setOrder(2)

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

fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
fig_Nu, ax_Nu = plt.subplots(1, 1, figsize=(6, 6), constrained_layout=True)
Rayleighs = [1e3, 1e4, 3e4, 4e4, 4.5e4, 5e4, 7e4, 9e4, 1e5]
for Rayleigh in Rayleighs:
    if msh.comm.rank == 0:
        print(f"Solving for Ra = {Rayleigh}", flush=True)
    Ra.value = Rayleigh

    # Instantiate problem and solver
    problem = NonlinearProblem(F, wk, bcs=bcs, J=J, 
                               petsc_options_prefix="step1A_", 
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

    # Plot the Nusselt number on the heated cylinders
    s1, Nu1, xy1 = local_nusselt_2d(Th, msh, facet_tags, 4, L)
    s2, Nu2, xy2 = local_nusselt_2d(Th, msh, facet_tags, 5, L)

    theta1 = np.mod(
    np.arctan2(xy1[:, 1] - yc1, xy1[:, 0] - xc1), 2 * np.pi
    )
    theta2 = np.mod(
        np.arctan2(xy2[:, 1] - yc2, xy2[:, 0] - xc2), 2 * np.pi
    )

    # Reflect cylinder 2's angle so its symmetric points align with cylinder 1.
    theta2_reflected = np.mod(np.pi - theta2, 2 * np.pi)


    def periodic_interp(theta, values, query):
        order = np.argsort(theta)
        theta = theta[order]
        values = values[order]

        # Add a periodic endpoint so interpolation works across 0 and 2π.
        theta_ext = np.r_[theta, theta[0] + 2 * np.pi]
        values_ext = np.r_[values, values[0]]
        query_ext = np.mod(query - theta[0], 2 * np.pi) + theta[0]

        return np.interp(query_ext, theta_ext, values_ext)


    theta = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    Nu1_plot = periodic_interp(theta1, Nu1, theta)
    Nu2_plot = periodic_interp(theta2_reflected, Nu2, theta)

    ax_Nu.plot(theta, Nu1_plot, label="Cylinder 1")
    ax_Nu.plot(theta, Nu2_plot, "--", label="Cylinder 2, reflected")
    ax_Nu.set(
        xlabel=r"$\theta$ (rad), measured counter-clockwise from $+x$",
        ylabel=r"$Nu_{\mathrm{local}}$",
    )
    ax_Nu.set_xticks(
        [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi],
        ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
    )
    ax_Nu.legend()
    ax_Nu.grid(alpha=0.25)

    fig_Nu.tight_layout()
    fig_Nu.savefig(f"result/local_nusselt_hot_wall_{Rayleigh:.0e}.pdf")
    fig_Nu.savefig(f"result/local_nusselt_hot_wall_{Rayleigh:.0e}.png", dpi=300)
    ax_Nu.clear()

# ------------------------------ #
# Plot streamlines and isotherms #
# ------------------------------ #
n_sample = 401
x_sample = np.linspace(0., 1., n_sample)
y_sample = np.linspace(0., 1., n_sample)
X, Y = np.meshgrid(x_sample, y_sample)

points = np.column_stack((
    X.ravel(), Y.ravel(),
    np.zeros(X.size)
)).astype(np.float64)

# Find a containing mesh cell for each plotting point.
tree = geometry.bb_tree(msh, msh.topology.dim)
candidates = geometry.compute_collisions_points(tree, points)
collisions = geometry.compute_colliding_cells(
    msh, candidates, points
)

cells = np.full(len(points), -1, dtype=np.int32)

for i in range(len(points)):
    containing_cells = collisions.links(i)
    if len(containing_cells) > 0:
        cells[i] = containing_cells[0]

# Streamfunction space and homogeneous boundary condition.
V_psi = functionspace(msh, ("Lagrange", 2))

boundary_facets = locate_entities_boundary(
    msh,
    msh.topology.dim - 1,
    lambda x: (
        np.isclose(x[0], 0.0)
        | np.isclose(x[0], 1.0)
        | np.isclose(x[1], 0.0)
        | np.isclose(x[1], 1.0)
    ),
)

boundary_dofs = locate_dofs_topological(
    V_psi, msh.topology.dim - 1, boundary_facets
)

bc_psi = dirichletbc(
    PETSc.ScalarType(0.0), boundary_dofs, V_psi
)

psi_trial = TrialFunction(V_psi)
psi_test = TestFunction(V_psi)

vorticity = uh[1].dx(0) - uh[0].dx(1)

a_psi = inner(
    grad(psi_trial), grad(psi_test)
) * dx

L_psi = vorticity * psi_test * dx

psi_problem = LinearProblem(
    a_psi,
    L_psi,
    bcs=[bc_psi],
    petsc_options_prefix="streamfunction_",
    petsc_options={
        "ksp_type": "preonly",
        "pc_type": "lu",
    },
)

psi_h = psi_problem.solve()
psi_h.x.scatter_forward()

psi_plot = psi_h.eval(points, cells).reshape(X.shape)
theta_plot = Th.eval(points, cells).reshape(X.shape)

fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False, 
                        constrained_layout=True)

temperature_levels = np.linspace(0, 1.0, 11)

psi_min = float(psi_plot.min())
psi_max = float(psi_plot.max())
print(f"Streamfunction min: {psi_min}, max: {psi_max}")

if psi_max > psi_min:
    psi_levels = np.linspace(psi_min, psi_max, 17)
    axes[0, 0].contourf(X, Y, psi_plot, levels=psi_levels, cmap="coolwarm")
    axes[0, 0].contour(X, Y, psi_plot, levels=psi_levels[1:-1], colors="black",
                    linewidths=0.5, linestyles="solid")

psi_abs_max = np.max(np.abs(psi_plot))
axes[0, 0].set_title(
    rf"$Ra={Rayleigh:.0e}$: streamlines"
    "\n"
    rf"$\max|\psi|\approx {psi_abs_max:.3f}$"
)
axes[0, 0].set_aspect("equal")
axes[0, 0].set_xlim(0.0, 1.0)
axes[0, 0].set_ylim(0.0, 1.0)
axes[0, 0].set_xlabel("$X$")
axes[0, 0].set_ylabel("$Y$")

filled = axes[0, 1].contourf(
    X, Y, theta_plot,
    levels=temperature_levels,
    cmap="coolwarm",
    vmin=0.0,
    vmax=1.0,
)
axes[0, 1].contour(
    X, Y, theta_plot,
    levels=temperature_levels[1:-1],
    colors="black",
    linewidths=0.5,
)
axes[0, 1].set_title(rf"$Ra={Rayleigh:.0e}$: isotherms")
axes[0, 1].set_aspect("equal")
axes[0, 1].set_xlim(0.0, 1.0)
axes[0, 1].set_ylim(0.0, 1.0)
axes[0, 1].set_xlabel("$X$")
axes[0, 1].set_ylabel("$Y$")

fig.colorbar(
    filled,
    ax=axes[:, 1].tolist(),
    label=r"$\theta$",
)

plt.savefig(f"result/step1A_streamfunction_isotherms_{Rayleigh:.0e}.pdf")
plt.savefig(f"result/step1A_streamfunction_isotherms_{Rayleigh:.0e}.png", dpi=300)
plt.close(fig)
