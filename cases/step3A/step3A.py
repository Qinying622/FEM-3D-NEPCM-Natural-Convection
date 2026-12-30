# Step3A: Natural convection of pure water in a square cavity
# containing two heated circular cylinders.
#
# Adapted from the supplied Step1A script.
# DOLFINx 0.11.0 | Taylor-Hood Q2-Q1 velocity-pressure | Q2 temperature
#
# Keep utils.py (containing local_nusselt_2d) in the same directory.
# Run in serial: python step3A.py
#
# IMPORTANT:
# - The four mesh settings below are copied from the Step3A report.
# - Mesh convergence is evaluated at Ra=1e5.
# - The finest mesh is then used for Ra=1e3, 1e4, 1e5 and 1e6.
# - This script has not been executed in your WSL/FEniCSx environment.
#   Verify convergence and heat balance before using numerical results.

import os
import csv
import gmsh
import numpy as np
import matplotlib.pyplot as plt

from basix.ufl import element, mixed_element
from dolfinx import default_real_type, log, geometry
from dolfinx.fem import (
    Constant, Function, assemble_scalar, dirichletbc, form,
    functionspace, locate_dofs_geometrical, locate_dofs_topological,
)
from dolfinx.fem.petsc import NonlinearProblem, LinearProblem
from dolfinx.io import XDMFFile
from dolfinx.io import gmsh as gmshio
from dolfinx.mesh import locate_entities_boundary
from mpi4py import MPI
from petsc4py import PETSc
from ufl import (
    FacetNormal, Measure, TestFunction, TrialFunction, TestFunctions,
    TrialFunctions, derivative, div, dot, dx, grad, inner, split,
)
from utils import local_nusselt_2d


# ============================================================
# 1. Problem definition and output folders
# ============================================================

L = 1.0
R = 0.10 * L
d = 0.50 * L
xc1, yc1 = (L - d) / 2.0, L / 2.0
xc2, yc2 = (L + d) / 2.0, L / 2.0

# Pure-water reference properties (Step2A / Step3A model)
Pr_value = 6.2
Rayleighs = [1e3, 1e4, 1e5, 1e6]

# Step3A report: target mesh sizes
mesh_settings = [
    ("mesh1", L / 32.0,  L / 128.0),
    ("mesh2", L / 64.0,  L / 256.0),
    ("mesh3", L / 96.0,  L / 384.0),
    ("mesh4", L / 128.0, L / 512.0),
]

RESULT_DIR = "result"
MESH_DIR = os.path.join(RESULT_DIR, "mesh_convergence")
FLOW_DIR = os.path.join(RESULT_DIR, "flow_fields")
NU_DIR = os.path.join(RESULT_DIR, "local_nusselt")
DATA_DIR = os.path.join(RESULT_DIR, "data")

for folder in (RESULT_DIR, MESH_DIR, FLOW_DIR, NU_DIR, DATA_DIR):
    os.makedirs(folder, exist_ok=True)

comm = MPI.COMM_WORLD
if comm.size != 1:
    raise RuntimeError(
        "Run this script with one MPI process. "
        "The supplied local_nusselt_2d utility is serial-only."
    )


# ============================================================
# 2. Gmsh mesh generation
# ============================================================

def create_mesh(mesh_name, h_bulk, h_cylinder):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)

    if comm.rank == 0:
        gmsh.model.add(mesh_name)
        occ = gmsh.model.occ

        cavity = occ.addRectangle(0, 0, 0, L, L) #create geometry(square cavity and 2 cylinders)
        cylinder1 = occ.addDisk(xc1, yc1, 0, R, R)
        cylinder2 = occ.addDisk(xc2, yc2, 0, R, R)

        fluid, _ = occ.cut( #remove two circular cylinder regions from the square cavity
            [(2, cavity)],
            [(2, cylinder1), (2, cylinder2)],
            removeObject=True,
            removeTool=True,
        )
        occ.synchronize()

        fluid_tags = [tag for dim, tag in fluid if dim == 2]
        gmsh.model.addPhysicalGroup(2, fluid_tags, 1)
        gmsh.model.setPhysicalName(2, 1, "Fluid")

        boundaries = gmsh.model.getBoundary(
            fluid, oriented=False, recursive=False
        )

        cold, adiabatic, heater1, heater2 = [], [], [], []
        tol = 1e-6 * L

        for dim, tag in boundaries:
            x, y, _ = occ.getCenterOfMass(dim, tag)

            if abs(y - L) < tol:
                cold.append(tag)
            elif abs(x) < tol or abs(x - L) < tol or abs(y) < tol:
                adiabatic.append(tag)
            elif abs(x - xc1) < tol and abs(y - yc1) < tol:
                heater1.append(tag)
            elif abs(x - xc2) < tol and abs(y - yc2) < tol:
                heater2.append(tag)

        assert len(cold) == 1, "Top cold wall was not identified."
        assert len(adiabatic) == 3, "Adiabatic walls were not identified."
        assert heater1 and heater2, "One or both cylinders were not identified."

        for tag, entities, name in (  #assign tags to boundaries
            (2, cold, "Cold"),
            (3, adiabatic, "Adiabatic"),
            (4, heater1, "Heater1"),
            (5, heater2, "Heater2"),
        ):
            gmsh.model.addPhysicalGroup(1, entities, tag)
            gmsh.model.setPhysicalName(1, tag, name)

        # Local mesh refinement near both cylinder boundaries
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(
            distance, "CurvesList", heater1 + heater2
        )
        gmsh.model.mesh.field.setNumber(distance, "Sampling", 200)

        threshold = gmsh.model.mesh.field.add("Threshold")   #creates a distance-based mesh refinement field around the cylinders
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", h_cylinder)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", h_bulk)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.02 * L)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.15 * L)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

        gmsh.model.mesh.generate(2)

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=2)
    msh = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    gmsh.finalize()
    return msh, facet_tags


# ============================================================
# 3. Solver and post-processing for one Ra on one mesh
# ============================================================

def solve_case(msh, facet_tags, rayleigh, label, make_plots):
    P2v = element(  #Define the finite element spaces using Taylor–Hood velocity-pressure element pair (P2-P1)
        "Lagrange", msh.basix_cell(), 2,
        shape=(msh.geometry.dim,), dtype=default_real_type
    )
    P1 = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)
    P2T = element("Lagrange", msh.basix_cell(), 2, dtype=default_real_type)
    W = functionspace(msh, mixed_element([P2v, P1, P2T]))   #the combined function space is created

    cold_facets = facet_tags.find(2)  #Apply boundary conditions
    adiabatic_facets = facet_tags.find(3)
    cyl1_facets = facet_tags.find(4)
    cyl2_facets = facet_tags.find(5)
    wall_facets = np.hstack(
        [cold_facets, adiabatic_facets, cyl1_facets, cyl2_facets]
    )

    # apply No-slip on every solid wall
    W0 = W.sub(0)
    V, _ = W0.collapse()
    zero_velocity = Function(V)
    zero_velocity.x.array[:] = 0.0
    bc_u = dirichletbc(
        zero_velocity,
        locate_dofs_topological(
            (W0, V), msh.topology.dim - 1, wall_facets
        ),
        W0,
    )

    
    # Pressure reference to remove the constant-pressure nullspace
    W1 = W.sub(1)
    Q, _ = W1.collapse()

    pressure_dofs = locate_dofs_geometrical(
        (W1, Q),
        lambda x: np.logical_and(
            np.isclose(x[0], 0.0),
            np.isclose(x[1], 0.0)
        ),
    )

    zero_pressure = Function(Q)
    zero_pressure.x.array[:] = 0.0

    bc_p = dirichletbc(
        zero_pressure,
        pressure_dofs,
        W1
    )


    # Dimensionless temperature: cylinders theta=1, top wall theta=0
    W2 = W.sub(2)
    VT, _ = W2.collapse()

    hot = Function(VT)
    hot.x.array[:] = 1.0

    bc_T1 = dirichletbc(
        hot,
        locate_dofs_topological(
            (W2, VT), msh.topology.dim - 1, cyl1_facets
        ),
        W2,
    )

    bc_T2 = dirichletbc(
        hot,
        locate_dofs_topological(
            (W2, VT), msh.topology.dim - 1, cyl2_facets
        ),
        W2,
    )

    cold = Function(VT)
    cold.x.array[:] = 0.0

    bc_Tc = dirichletbc(
        cold,
        locate_dofs_topological(
            (W2, VT), msh.topology.dim - 1, cold_facets
        ),
        W2,
    )

    bcs = [bc_u, bc_p, bc_T1, bc_T2, bc_Tc]


    # Pure water: r_rho = r_mu = r_beta = r_k = Cr = 1.
    # Dimensionless equations:
    # div(u)=0
    # (u.grad)u = -grad(p) + Pr*laplacian(u) + Ra*Pr*theta*ey
    # u.grad(theta) = laplacian(theta)
    wk = Function(W) # Define the unknown variables and test functions
    u, p, T = split(wk)
    v, q, w = TestFunctions(W)

    Pr = Constant(msh, PETSc.ScalarType(Pr_value)) #Define the dimensionless parameters (Pr,Ra,ey)
    Ra = Constant(msh, PETSc.ScalarType(rayleigh))
    ey = Constant(msh, (PETSc.ScalarType(0.0), PETSc.ScalarType(1.0)))

    F = (
        Pr * inner(grad(u), grad(v)) * dx #Governing equations in weak form
        + inner(dot(grad(u), u), v) * dx
        - inner(p, div(v)) * dx
        + inner(q, div(u)) * dx
        - Pr * Ra * inner(T, dot(ey, v)) * dx
        + inner(dot(u, grad(T)), w) * dx
        + inner(grad(T), grad(w)) * dx
    )
    J = derivative(F, wk) # define the jacobian

    petsc_options = { #non linear solver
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

    print(f"\n[{label}] Solving Ra={rayleigh:.0e}", flush=True)
    problem = NonlinearProblem(
        F, wk, bcs=bcs, J=J,
        petsc_options_prefix=f"{label.replace('-', '_')}_{rayleigh:.0e}_",
        petsc_options=petsc_options,
    )
    log.set_log_level(log.LogLevel.WARNING)
    problem.solve()

    reason = problem.solver.getConvergedReason()   #checks whether the solver converged, If the solver does not converge, the script raises an error rather than treating the result as valid.
    iterations = problem.solver.getIterationNumber()
    if reason <= 0:
        raise RuntimeError(
            f"SNES did not converge: Ra={rayleigh:.0e}, reason={reason}"
        )
    print(f"Newton iterations: {iterations}", flush=True)

    uh = wk.sub(0).collapse()
    ph = wk.sub(1).collapse()
    Th = wk.sub(2).collapse()
    uh.x.scatter_forward()
    ph.x.scatter_forward()
    Th.x.scatter_forward()

    # Heat rates: n points out of the fluid.
    # Cylinder integrals are positive heat entering the fluid.
    # The top-wall integral is negative, so reverse its sign for Qc.
    n = FacetNormal(msh)
    ds = Measure("ds", domain=msh, subdomain_data=facet_tags)

    def integral(expr):
        return msh.comm.allreduce(assemble_scalar(form(expr)), op=MPI.SUM)

    Q1 = integral(dot(grad(Th), n) * ds(4))
    Q2 = integral(dot(grad(Th), n) * ds(5))
    Qc = -integral(dot(grad(Th), n) * ds(2))
    Qh = Q1 + Q2
    imbalance = 100.0 * abs(Qh - Qc) / abs(Qh)

    P1 = integral(Constant(msh, PETSc.ScalarType(1.0)) * ds(4))
    P2 = integral(Constant(msh, PETSc.ScalarType(1.0)) * ds(5))
    Nu1 = Q1 / P1
    Nu2 = Q2 / P2
    Nu_combined = Qh / (P1 + P2)

    print(f"Q1 = {Q1:.8f}; mean Nu1 = {Nu1:.8f}")
    print(f"Q2 = {Q2:.8f}; mean Nu2 = {Nu2:.8f}")
    print(f"Qh = {Qh:.8f}; Qc = {Qc:.8f}")
    print(f"Heat imbalance = {imbalance:.6f}%")
    print(f"Combined mean Nu = {Nu_combined:.8f}")

    result = {
        "label": label,
        "Ra": rayleigh,
        "elements": msh.topology.index_map(msh.topology.dim).size_global,
        "iterations": iterations,
        "Q1": Q1, "Q2": Q2, "Qh": Qh, "Qc": Qc,
        "imbalance_percent": imbalance,
        "Nu1": Nu1, "Nu2": Nu2, "Nu_combined": Nu_combined,
    }

    if make_plots:
        save_xdmf(msh, uh, ph, Th, label, rayleigh)
        save_local_nusselt(Th, msh, facet_tags, label, rayleigh)
        save_flow_temperature(msh, uh, Th, label, rayleigh)

    return result


# ============================================================
# 4. Save fields for ParaView
# ============================================================

def save_xdmf(msh, uh, ph, Th, label, rayleigh): #saves the numerical solutions into XDMF files
    vector_el = element(
        "Lagrange", msh.basix_cell(), 1,
        shape=(msh.geometry.dim,), dtype=default_real_type
    )
    scalar_el = element("Lagrange", msh.basix_cell(), 1, dtype=default_real_type)

    u1 = Function(functionspace(msh, vector_el))
    p1 = Function(functionspace(msh, scalar_el))
    T1 = Function(functionspace(msh, scalar_el))
    u1.interpolate(uh)
    p1.interpolate(ph)
    T1.interpolate(Th)

    for field_name, field in (
        ("velocity", u1), ("pressure", p1), ("temperature", T1)
    ):
        filename = os.path.join(
            DATA_DIR, f"step3A_{field_name}_{label}_Ra_{rayleigh:.0e}.xdmf"
        )
        with XDMFFile(msh.comm, filename, "w") as xdmf:
            xdmf.write_mesh(msh)
            xdmf.write_function(field)


# ============================================================
# 5. Local Nusselt profiles and reflected symmetry comparison (This section calculates the local Nusselt number distribution along both heated cylinders.)
# ============================================================

def periodic_interp(angle, values, query):
    order = np.argsort(angle)
    angle = angle[order]
    values = values[order]
    angle_ext = np.r_[angle, angle[0] + 2.0 * np.pi]
    values_ext = np.r_[values, values[0]]
    query_ext = np.mod(query - angle[0], 2.0 * np.pi) + angle[0]
    return np.interp(query_ext, angle_ext, values_ext)


def save_local_nusselt(T, msh, facet_tags, label, rayleigh):
    s1, Nu1, xy1 = local_nusselt_2d(T, msh, facet_tags, 4, L)  #calls the utility function from your utils.py
    s2, Nu2, xy2 = local_nusselt_2d(T, msh, facet_tags, 5, L)  #The utility function calculates the local Nusselt number by evaluating the temperature gradient near the cylinder surfaces.
                                                               #The local Nusselt number indicates how heat transfer varies from one position to another along a cylinder.
    angle1 = np.mod(   #calculates the angular position around each cylinder
        np.arctan2(xy1[:, 1] - yc1, xy1[:, 0] - xc1), 2.0 * np.pi
    )
    angle2 = np.mod(
        np.arctan2(xy2[:, 1] - yc2, xy2[:, 0] - xc2), 2.0 * np.pi
    )
    angle2_reflected = np.mod(np.pi - angle2, 2.0 * np.pi)   #reflects the angular coordinate of cylinder 2
                                                             #this allows the two cylinders' Nusselt distributions to be compared at corresponding mirrored positions.
    angle = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    Nu1_plot = periodic_interp(angle1, Nu1, angle)
    Nu2_plot = periodic_interp(angle2_reflected, Nu2, angle)

    filename = os.path.join(
        NU_DIR, f"step3A_local_Nu_{label}_Ra_{rayleigh:.0e}"
    )
    np.savez(
        filename + ".npz",
        angle=angle, Nu1=Nu1_plot, Nu2_reflected=Nu2_plot,
        angle1=angle1, Nu1_raw=Nu1,
        angle2_reflected=angle2_reflected, Nu2_raw=Nu2,
    )

    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.plot(angle, Nu1_plot, label="Cylinder 1")
    ax.plot(angle, Nu2_plot, "--", label="Cylinder 2 (reflected)")
    ax.set_xlabel(r"$\theta$ (rad), measured counter-clockwise from $+x$")
    ax.set_ylabel(r"$Nu_{\mathrm{local}}$")
    ax.set_xticks(
        [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
        ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(filename + ".png", dpi=300)
    fig.savefig(filename + ".pdf")
    plt.close(fig)


# ============================================================
# 6. Streamfunction and isotherm plots
# ============================================================

def save_flow_temperature(msh, uh, Th, label, rayleigh):
    ns = 301
    xs = np.linspace(0.0, L, ns)
    ys = np.linspace(0.0, L, ns)
    X, Y = np.meshgrid(xs, ys)
    points = np.column_stack(
        [X.ravel(), Y.ravel(), np.zeros(X.size)]
    ).astype(np.float64)

    tree = geometry.bb_tree(msh, msh.topology.dim)
    candidates = geometry.compute_collisions_points(tree, points)
    collisions = geometry.compute_colliding_cells(msh, candidates, points)

    cells = np.full(len(points), -1, dtype=np.int32)
    for i in range(len(points)):
        links = collisions.links(i)
        if len(links):
            cells[i] = links[0]

    valid = cells >= 0
    Tplot = np.full(len(points), np.nan)
    Tplot[valid] = Th.eval(points[valid], cells[valid]).reshape(-1) #samples the temperature solution across the cavity
    Tplot = Tplot.reshape(X.shape)

    # As in the supplied Step1A post-processing, solve a Poisson problem
    # for the streamfunction using the outer cavity walls as psi=0.
    Vpsi = functionspace(msh, ("Lagrange", 2))
    outer_facets = locate_entities_boundary(
        msh, msh.topology.dim - 1,
        lambda x: (
            np.isclose(x[0], 0.0) | np.isclose(x[0], L)
            | np.isclose(x[1], 0.0) | np.isclose(x[1], L)
        ),
    )
    dofs = locate_dofs_topological(
        Vpsi, msh.topology.dim - 1, outer_facets
    )
    bcpsi = dirichletbc(PETSc.ScalarType(0.0), dofs, Vpsi)

    psi_trial = TrialFunction(Vpsi)
    psi_test = TestFunction(Vpsi)
    vorticity = uh[1].dx(0) - uh[0].dx(1)   #calculates the vorticity, then solves a Poisson equation for the streamfunction

    psi_problem = LinearProblem(
        inner(grad(psi_trial), grad(psi_test)) * dx,
        vorticity * psi_test * dx,
        bcs=[bcpsi],
        petsc_options_prefix=f"step3A_psi_{label}_{rayleigh:.0e}_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps"},
    )
    psi = psi_problem.solve()

    psiplot = np.full(len(points), np.nan)
    psiplot[valid] = psi.eval(points[valid], cells[valid]).reshape(-1)
    psiplot = psiplot.reshape(X.shape)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    psi_levels = np.linspace(np.nanmin(psiplot), np.nanmax(psiplot), 21)
    ax[0].contourf(X, Y, psiplot, levels=psi_levels, cmap="coolwarm")
    ax[0].contour(
        X, Y, psiplot, levels=psi_levels[1:-1],
        colors="black", linewidths=0.45
    )
    ax[0].set_title(
        rf"$Ra={rayleigh:.0e}$: streamlines; "
        rf"$\max|\psi|={np.nanmax(np.abs(psiplot)):.4g}$"
    )
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("$X$")
    ax[0].set_ylabel("$Y$")

    filled = ax[1].contourf(   #plots the temperature contours
        X, Y, Tplot, levels=np.linspace(0, 1, 11),
        cmap="coolwarm", vmin=0, vmax=1
    )
    ax[1].contour(
        X, Y, Tplot, levels=np.linspace(0.1, 0.9, 9),
        colors="black", linewidths=0.45
    )
    ax[1].set_title(rf"$Ra={rayleigh:.0e}$: isotherms")
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("$X$")
    ax[1].set_ylabel("$Y$")
    fig.colorbar(filled, ax=ax[1], label=r"$\theta$")

    stem = os.path.join(
        FLOW_DIR, f"step3A_flow_{label}_Ra_{rayleigh:.0e}"
    )
    fig.savefig(stem + ".png", dpi=300)
    fig.savefig(stem + ".pdf")
    plt.close(fig)


# ============================================================
# 7. CSV helper
# ============================================================

def save_csv(filename, rows, columns):
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 8. Main workflow (controls the entire simulation)
# ============================================================
# You do not need to manually call every individual function. The main() function organises and executes the simulations
def main():
    # ---- Study 1: mesh convergence at Ra=1e5 ----
    print("\n========== STEP3A: MESH CONVERGENCE, Ra=1e5 ==========")
    mesh_results = []

    for mesh_name, h_bulk, h_cylinder in mesh_settings:
        print(
            f"\nCreating {mesh_name}: h_bulk/L={h_bulk/L:g}, "
            f"h_cylinder/L={h_cylinder/L:g}"
        )
        msh, facet_tags = create_mesh(mesh_name, h_bulk, h_cylinder)
        result = solve_case(
            msh, facet_tags, 1e5, mesh_name, make_plots=False
        )
        result["h_bulk_over_L"] = h_bulk / L
        result["h_cylinder_over_L"] = h_cylinder / L
        mesh_results.append(result)

    mesh_rows = []
    for i, r in enumerate(mesh_results):
        if i == 0:
            change1 = ""
            change2 = ""
        else:
            previous_finer = mesh_results[i - 1]
            # r is the current (finer) mesh; use the finer-mesh Nu
            # in the denominator, as specified in the Step3A report.
            change1 = (
                100.0 * abs(r["Nu1"] - previous_finer["Nu1"])
                / abs(r["Nu1"])
            )
            change2 = (
                100.0 * abs(r["Nu2"] - previous_finer["Nu2"])
                / abs(r["Nu2"])
            )

        mesh_rows.append({
            "mesh": r["label"],
            "h_bulk_over_L": r["h_bulk_over_L"],
            "h_cylinder_over_L": r["h_cylinder_over_L"],
            "elements": r["elements"],
            "Nu1": r["Nu1"],
            "change1_percent": change1,
            "Nu2": r["Nu2"],
            "change2_percent": change2,
        })

    save_csv(
        os.path.join(MESH_DIR, "step3A_mesh_convergence.csv"),
        mesh_rows,
        ["mesh", "h_bulk_over_L", "h_cylinder_over_L", "elements",
         "Nu1", "change1_percent", "Nu2", "change2_percent"],
    )

    print("\nMesh convergence results:")
    for row in mesh_rows:
        print(row)

    # ---- Study 2: Rayleigh-number sweep on the finest report mesh ----
    print("\n========== STEP3A: RAYLEIGH-NUMBER STUDY ==========")
    selected_name, selected_h_bulk, selected_h_cylinder = mesh_settings[-1]
    msh, facet_tags = create_mesh(
        "step3A_finest_mesh", selected_h_bulk, selected_h_cylinder
    )

    rayleigh_results = []
    for Ra_value in Rayleighs:
        try:
            result = solve_case(
                msh, facet_tags, Ra_value, selected_name, make_plots=True
            )
            rayleigh_results.append(result)
        except Exception as exc:
            print(
                f"\nUNRESOLVED: Ra={Ra_value:.0e}: "
                f"{type(exc).__name__}: {exc}"
            )
            rayleigh_results.append({
                "label": selected_name,
                "Ra": Ra_value,
                "elements": msh.topology.index_map(msh.topology.dim).size_global,
                "iterations": "UNRESOLVED",
                "Q1": "", "Q2": "", "Qh": "", "Qc": "",
                "imbalance_percent": "", "Nu1": "", "Nu2": "",
                "Nu_combined": "",
            })

    save_csv(
        os.path.join(DATA_DIR, "step3A_heat_balance_and_nusselt.csv"),
        rayleigh_results,
        ["label", "Ra", "elements", "iterations", "Q1", "Q2", "Qh",
         "Qc", "imbalance_percent", "Nu1", "Nu2", "Nu_combined"],
    )

    print("\nStep3A run finished. Check the CSV files and solver output.")
    print("Do not use unresolved cases or results failing the heat-balance target.")


if __name__ == "__main__":
    main()
