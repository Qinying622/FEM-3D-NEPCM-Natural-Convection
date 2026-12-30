# Step 2C: Natural convection flow in a square cavity with a NEPCM-water 
# mixture, with latent heat effect.
#
# The implementation uses Taylor-Hood Q2-Q1 element for momentum and continuity
# and Q2 for temperature.
#
# This code is run using DOLFINx v0.11.0
#
# Copyright (C) 2026 Adeeb Arif Kor

import numpy as np
import matplotlib.pyplot as plt
import os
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
from dolfinx.mesh import CellType, GhostMode, create_rectangle, locate_entities_boundary, meshtags
from dolfinx.nls.petsc import NewtonSolver
from mpi4py import MPI
from petsc4py import PETSc
from ufl import (
    And,
    CellDiameter,
    FacetNormal,
    Measure,
    TestFunction,
    TrialFunction,
    TestFunctions,
    TrialFunctions,
    conditional,
    derivative,
    div,
    dot,
    dx,
    grad,
    inner,
    sin,
    split,
    sqrt,
)

# Set plotting colormap
cmap = plt.get_cmap("coolwarm")

# Create output folders before writing results.
for folder in ["result", "result/fig5/theta_f01", "result/fig5/theta_f03",
               "result/fig5/theta_f05", "result/fig6"]:
    os.makedirs(folder, exist_ok=True)

# Create mesh
msh = create_rectangle(
    MPI.COMM_WORLD, ((0, 0), (1, 1)), (256, 256), CellType.quadrilateral,
    ghost_mode=GhostMode.none
)

num_elements = msh.topology.index_map(msh.topology.dim).size_global
if msh.comm.rank == 0:
    print(f"Number of elements: {num_elements}", flush=True)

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
facets0 = locate_entities_boundary(
    msh, msh.geometry.dim - 1, lambda x: np.isclose(x[1], 0)
)
facets1 = locate_entities_boundary(
    msh, msh.geometry.dim - 1, lambda x: np.isclose(x[0], 1)
)
facets2 = locate_entities_boundary(
    msh, msh.geometry.dim - 1, lambda x: np.isclose(x[1], 1)
)
facets3 = locate_entities_boundary(
    msh, msh.geometry.dim - 1, lambda x: np.isclose(x[0], 0)
)

facets = np.hstack((facets0, facets1, facets2, facets3))

# Apply Dirichlet BC
# Velocity
W0 = W.sub(0)
V, _ = W0.collapse()
noslip = Function(V)
noslip.x.array[:] = 0.0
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
T_left = Function(P)
T_left.x.array[:] = 1.0
bc_Tl = dirichletbc(
    T_left,
    locate_dofs_topological((W2, P), msh.geometry.dim-1, facets3),
    W2
)
T_right = Function(P)
T_right.x.array[:] = 0.0
bc_Tr = dirichletbc(
    T_right,
    locate_dofs_topological((W2, P), msh.geometry.dim-1, facets1),
    W2
)

bcs = [bc_noslip, bc_p, bc_Tl, bc_Tr]

# Define variational problem
(u, p, T) = TrialFunctions(W)
wk = Function(W)
uk, pk, Tk = split(wk)
(v, q, theta) = TestFunctions(W)

Pr = Constant(msh, PETSc.ScalarType(6.2))
Ra = Constant(msh, PETSc.ScalarType(1e3))
Ste = Constant(msh, PETSc.ScalarType(0.313))
ey = Constant(msh, (PETSc.ScalarType(0.0), PETSc.ScalarType(1.0)))
phi = Constant(msh, PETSc.ScalarType(0.05))
Nv = Constant(msh, PETSc.ScalarType(3.0))
Nc = Constant(msh, PETSc.ScalarType(3.0))
lmbda = Constant(msh, PETSc.ScalarType(0.4))
rho_pf = Constant(msh, PETSc.ScalarType(0.9))
beta_pf = Constant(msh, PETSc.ScalarType(0.0))

rho_ratio = (1 - phi) + phi * rho_pf
beta_ratio = (1 - phi) + phi * beta_pf
mu_ratio = 1.0 + Nv * phi
k_ratio = 1.0 + Nc * phi

# Define the latent heat function
theta_f = Constant(msh, PETSc.ScalarType(0.3))
delta = Constant(msh, PETSc.ScalarType(0.05))

in_melting_range = And(
    Tk > theta_f - delta/2,
    Tk < theta_f + delta/2
)

f_theta = conditional(
    in_melting_range,
    0.5 * np.pi * sin(
        (np.pi / delta) * (Tk - theta_f + delta/2)
    ),
    0.0,
)

Cr = (1.0 - phi) + phi * lmbda + (phi / (delta * Ste)) * f_theta

# SUPG stabilisation
h = CellDiameter(msh)
u_norm = sqrt(dot(uk, uk) + 1e-12)
tau = 1 / (2*u_norm/h + 4/(h**2))

# Nonlinear weak form
F = (
    Pr * mu_ratio * inner(grad(uk), grad(v)) * dx  # Viscous term
    + rho_ratio * inner(dot(grad(uk), uk), v) * dx  # Convective term
    - inner(pk, div(v)) * dx  # Pressure term
    + inner(q, div(uk)) * dx  # Continuity equation
    - Pr*Ra * beta_ratio * inner(Tk, dot(ey, v)) * dx  # Buoyancy term
    + Cr * inner(dot(uk, grad(Tk)), theta) * dx  # Convective term for temperature
    + k_ratio * inner(grad(Tk), grad(theta)) * dx  # Diffusion term for temperature
    # + tau * dot(uk, grad(theta)) * dot(uk, grad(Tk)) * dx  # SUPG stabilisation for temperature
    # + tau * inner(grad(dot(uk, grad(theta))), grad(Tk)) * dx  # SUPG stabilisation for temperature
)

J = derivative(F, wk)

petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_stol": 1e-10,
    "snes_atol": 1e-10,
    "snes_rtol": 1e-8,
    "snes_max_it": 50,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
    "snes_monitor": None,
}

# Iterative solver (Experimental)
# petsc_options = {
#     # Nonlinear solver
#     "snes_type": "newtonls",
#     "snes_linesearch_type": "none",
#     "snes_stol": 1e-10,
#     "snes_atol": 1e-10,
#     "snes_rtol": 1e-8,
#     "snes_max_it": 50,
#     "snes_monitor": None,
#     "snes_converged_reason": None,

#     # Iterative linear solver
#     "ksp_type": "gmres",
#     "ksp_rtol": 1e-6,
#     "ksp_atol": 1e-12,
#     "ksp_max_it": 1000,
#     "ksp_gmres_restart": 100,
#     "ksp_converged_reason": None,

#     # Preconditioner
#     "pc_type": "asm",
#     "pc_asm_overlap": 4,
#     "sub_ksp_type": "preonly",
#     "sub_pc_type": "lu",
#     "sub_pc_factor_mat_solver_type": "mumps",
# }

serial = msh.comm.size == 1
if serial:
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

# Cases required by the Step2C report.
# Main figures use Ste=0.313. The final case reproduces the separate
# Ste=0.200 sensitivity row in Table 3 (theta_f=0.3, Ra=1e5).
run_cases = [
    (0.313, 0.1, [1e5]),
    (0.313, 0.3, [1e5, 1e6]),
    (0.313, 0.5, [1e5]),
    (0.200, 0.3, [1e5]),
]

for Ste_value, theta_f_value, Rayleighs in run_cases:
    Ste.value = Ste_value
    theta_f.value = theta_f_value
    if msh.comm.rank == 0:
        print(f"\nRunning Ste={Ste_value:.3f}, theta_f={theta_f_value:.2f}", flush=True)
    for Rayleigh in Rayleighs:
        if msh.comm.rank == 0:
            print(f"Solving for Ra = {Rayleigh}", flush=True)
        Ra.value = Rayleigh

        # Instantiate problem and solver
        problem = NonlinearProblem(F, wk, bcs=bcs, J=J, 
                                   petsc_options_prefix="step2C_",
                                   petsc_options=petsc_options)
        # Solve
        log.set_log_level(log.LogLevel.WARNING)
        _ = problem.solve()
        converged_reason = problem.solver.getConvergedReason()
        assert converged_reason > 0
        num_iterations = problem.solver.getIterationNumber()
        if msh.comm.rank == 0:
            print(f"Number of interations: {num_iterations:d}", flush=True)

        uh, ph, Th = wk.sub(0).collapse(), wk.sub(1).collapse(), wk.sub(2).collapse()

        uh.x.scatter_forward()
        ph.x.scatter_forward()
        Th.x.scatter_forward()

        with XDMFFile(msh.comm, f"result/velocity_Ste_{Ste.value:.3f}_Tf_{theta_f.value:.2f}_Ra_{Rayleigh:.0e}.xdmf", "w") as ufile_xdmf:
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

        with XDMFFile(msh.comm, f"result/pressure_Ste_{Ste.value:.3f}_Tf_{theta_f.value:.2f}_Ra_{Rayleigh:.0e}.xdmf", "w") as pfile_xdmf:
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

        with XDMFFile(msh.comm, f"result/temperature_Ste_{Ste.value:.3f}_Tf_{theta_f.value:.2f}_Ra_{Rayleigh:.0e}.xdmf", "w") as tfile_xdmf:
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

        # Define boundary measures
        n = FacetNormal(msh)

        facet_tags_h = meshtags(
            msh, msh.topology.dim-1, facets3, np.ones_like(facets3, dtype=np.int32))
        facet_tags_c = meshtags(
            msh, msh.topology.dim-1, facets1, np.ones_like(facets1, dtype=np.int32))

        ds_h = Measure("ds", domain=msh, subdomain_data=facet_tags_h)
        ds_c = Measure("ds", domain=msh, subdomain_data=facet_tags_c)

        arc_length_h = msh.comm.allreduce(
            assemble_scalar(form(Constant(msh, PETSc.ScalarType(1.0)) * ds_h(1))),
            op=MPI.SUM)
        arc_length_c = msh.comm.allreduce(
            assemble_scalar(form(Constant(msh, PETSc.ScalarType(1.0)) * ds_c(1))),
            op=MPI.SUM)

        Q_h = msh.comm.allreduce(
            assemble_scalar(form(k_ratio * dot(grad(Th), n) * ds_h(1))), op=MPI.SUM)
        Nu_h = Q_h / arc_length_h

        Q_c = msh.comm.allreduce(
            - assemble_scalar(form(k_ratio * dot(grad(Th), n) * ds_c(1))), op=MPI.SUM)
        Nu_c = Q_c / arc_length_c

        imbalance = abs(Q_h - Q_c) / abs(Q_h) * 100

        if msh.comm.rank == 0:
            print(f"Heat entering through the hot wall: {Q_h}", flush=True)
            print(f"Average Nusselt number through the hot wall: {Nu_h}", flush=True)
            print(f"Heat exiting through cold wall: {Q_c}", flush=True)
            print(f"Average Nusselt number through the cold wall: {Nu_c}", flush=True)
            print(f"Heat imbalance: {imbalance:.2e}%", flush=True)

        if serial:

            # ------------------------------ #
            # Plot streamlines and isotherms #
            # ------------------------------ #
            n_sample = 201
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

            if np.any(cells < 0):
                raise RuntimeError("Some plotting points lie outside the local mesh.")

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

            fig_flow, axes = plt.subplots(1, 3, figsize=(18, 5), squeeze=False, 
                                          constrained_layout=True)

            temperature_levels = np.linspace(0, 1.0, 11)

            psi_min = float(psi_plot.min())
            psi_max = float(psi_plot.max())
            print(f"Streamfunction min: {psi_min}, max: {psi_max}")

            if psi_max > psi_min:
                psi_levels = np.linspace(psi_min, psi_max, 17)
                axes[0, 0].contourf(X, Y, psi_plot, levels=psi_levels, cmap=cmap)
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
                cmap=cmap,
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

            fig_flow.colorbar(
                filled,
                ax=axes[:, 1].tolist(),
                label=r"$\theta$",
            )

            theta_min = theta_f.value - delta.value / 2
            theta_max = theta_f.value + delta.value / 2

            axes[0, 2].contourf(
                X, Y, theta_plot,
                levels=[0, theta_min, theta_max, 1.0],
                colors=[cmap(0.1), cmap(0.9), cmap(0.1)],
                extend="both",
            )
            axes[0, 2].set_title(rf"$Ra={Rayleigh:.0e}$: heat capacity ratio")
            axes[0, 2].set_aspect("equal")
            axes[0, 2].set_xlim(0.0, 1.0)
            axes[0, 2].set_ylim(0.0, 1.0)
            axes[0, 2].set_xlabel("$X$")
            axes[0, 2].set_ylabel("$Y$")

            # Save only the three flow-field figures required for the report.
            if (
                np.isclose(Ste.value, 0.313)
                and (
                    (np.isclose(theta_f.value, 0.3)
                     and (np.isclose(Rayleigh, 1e5) or np.isclose(Rayleigh, 1e6)))
                    or
                    (np.isclose(theta_f.value, 0.5)
                     and np.isclose(Rayleigh, 1e5))
                )
            ):
                filename = (
                    f"result/step2C_flow_Ste_{Ste.value:.3f}"
                    f"_Tf_{theta_f.value:.2f}_Ra_{Rayleigh:.0e}"
                )

                fig_flow.savefig(filename + ".png", dpi=300)
                fig_flow.savefig(filename + ".pdf")

            plt.close(fig_flow)

            # -------------- #
            # Plot over line #
            # -------------- #

            # Get the maximum horizontal velocity at x = 0.5
            bb_tree = geometry.bb_tree(msh, msh.topology.dim)

            tol = 0.001  #
            n_sample = 201
            y_sample = np.linspace(0. + tol, 1 - tol, n_sample)
            points = np.zeros((3, n_sample))
            points[0] = 0.5
            points[1] = y_sample

            cells = []
            points_on_proc = []
            # Find cells whose bounding-box collide with the the points
            cell_candidates = geometry.compute_collisions_points(bb_tree, points.T)
            # Choose one of the cells that contains the point
            colliding_cells = geometry.compute_colliding_cells(msh, cell_candidates, points.T)
            for i, point in enumerate(points.T):
                if len(colliding_cells.links(i)) > 0:
                    points_on_proc.append(point)
                    cells.append(colliding_cells.links(i)[0])
            points_on_proc = np.array(points_on_proc, dtype=np.float64)
            u_values = uh.eval(points_on_proc, cells)

            print(f"u_max at x = 0.5: {u_values[:, 0].max()}")

            ax[0].plot(y_sample, u_values[:, 0], label=f"Ra={Rayleigh:.0e}")
            ax[0].set_xlabel("y")
            ax[0].set_ylabel("u")
            ax[0].set_title("Horizontal velocity at x = 0.5")
            ax[0].legend()

            # Get the maximum vertical velocity at y = 0.5
            x_sample = np.linspace(0. + tol, 1 - tol, n_sample)
            points = np.zeros((3, n_sample))
            points[0] = x_sample
            points[1] = 0.5

            cells = []
            points_on_proc = []
            # Find cells whose bounding-box collide with the the points
            cell_candidates = geometry.compute_collisions_points(bb_tree, points.T)
            # Choose one of the cells that contains the point
            colliding_cells = geometry.compute_colliding_cells(msh, cell_candidates, points.T)
            for i, point in enumerate(points.T):
                if len(colliding_cells.links(i)) > 0:
                    points_on_proc.append(point)
                    cells.append(colliding_cells.links(i)[0])
            points_on_proc = np.array(points_on_proc, dtype=np.float64)
            u_values = uh.eval(points_on_proc, cells)

            print(f"v_max at y = 0.5: {u_values[:, 1].max()}")

            ax[1].plot(x_sample, u_values[:, 1], label=f"Ra={Rayleigh:.0e}")
            ax[1].set_xlabel("x")
            ax[1].set_ylabel("v")
            ax[1].set_title("Vertical velocity at y = 0.5")
            ax[1].legend()

            # ------------------------- #
            # Plot local Nusselt number #
            # ------------------------- #
            V_flux = functionspace(msh, ("DG", 2))
            Nu_local = Function(V_flux)

            expr = Expression(-k_ratio * Th.dx(0), V_flux.element.interpolation_points)
            Nu_local.interpolate(expr)
            Nu_local.x.scatter_forward()

            y = np.linspace(1e-5, 1.0 - 1e-10, 501)

            # Along hot wall
            points = np.column_stack((
                np.full_like(y, 0.0), 
                y, 
                np.zeros_like(y))).astype(np.float64)

            candidates = geometry.compute_collisions_points(bb_tree, points)
            hits = geometry.compute_colliding_cells(msh, candidates, points)

            if any(len(hits.links(i)) == 0 for i in range(len(points))):
                raise RuntimeError("Some sampling points could not be located.")

            cells = np.array(
                [hits.links(i)[0] for i in range(len(points))],
                dtype=np.int32,
            )

            Nu_hot = Nu_local.eval(points, cells).real.ravel()

            # Along cold wall
            points = np.column_stack((
                np.full_like(y, 1.0), 
                y, 
                np.zeros_like(y))).astype(np.float64)

            candidates = geometry.compute_collisions_points(bb_tree, points)
            hits = geometry.compute_colliding_cells(msh, candidates, points)

            if any(len(hits.links(i)) == 0 for i in range(len(points))):
                raise RuntimeError("Some sampling points could not be located.")

            cells = np.array(
                [hits.links(i)[0] for i in range(len(points))],
                dtype=np.int32,
            )

            Nu_cold = Nu_local.eval(points, cells).real.ravel()

            np.savez(
                f"result/step2C_Nu_local_Ste_{Ste.value:.3f}_Ra_{Rayleigh:.0e}_Tf_{theta_f.value:.2f}.npz",
                Y=y,
                Nu_hot=Nu_hot,
                Nu_cold=Nu_cold,
            )

if serial:
    fig.savefig(f"result/step2C_velocity_profiles.png", dpi=300)
    fig.savefig(f"result/step2C_velocity_profiles.pdf")

    plt.close(fig)

    # Combined local Nusselt profiles required by Figure 3 in the report.
    fig_nu, axes_nu = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for tf in (0.1, 0.3, 0.5):
        data = np.load(
            f"result/step2C_Nu_local_Ste_0.313_Ra_1e+05_Tf_{tf:.2f}.npz"
        )
        axes_nu[0].plot(data["Y"], data["Nu_hot"], label=rf"$\theta_f={tf:.1f}$")
        axes_nu[1].plot(data["Y"], data["Nu_cold"], label=rf"$\theta_f={tf:.1f}$")

    axes_nu[0].set_xlabel("$Y$")
    axes_nu[0].set_ylabel(r"$Nu_{local}$")
    axes_nu[0].set_title("Hot wall")
    axes_nu[0].legend()
    axes_nu[1].set_xlabel("$Y$")
    axes_nu[1].set_ylabel(r"$Nu_{local}$")
    axes_nu[1].set_title("Cold wall")
    axes_nu[1].legend()
    fig_nu.savefig("result/fig6/step2C_local_nusselt_profiles.png", dpi=300)
    fig_nu.savefig("result/fig6/step2C_local_nusselt_profiles.pdf")
    plt.close(fig_nu)