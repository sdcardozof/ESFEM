"""
ESFEM Simulation - Schnakenberg Model on an Evolving Cell Surface
=================================================================
Author  : Sergio Daniel Cardozo
Date    : March 11, 2025
Version : 8.0

Description
-----------
Performs an Evolving Surface Finite Element Method (ESFEM) simulation of the
Schnakenberg reaction-diffusion model on a 2-D cell domain whose geometry
evolves over time.  Mesh motion is driven primarily by mean curvature together
with a Lagrange-multiplier constraint that enforces area conservation.

Outputs
-------
* XDMF files readable in ParaView  (u1, u2, mean curvature H)
* PNG plots of area, curvature and lambda vs. time
* simulation_log.txt with run metadata

Usage
-----
    python3 SchnakenbergFx2D_SingleCell.py
Requires Python ≥ 3.9, FEniCSx, gmsh, mpi4py, petsc4py.
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import os
import time
from datetime import datetime

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np # type: ignore
from mpi4py import MPI          # type: ignore
from petsc4py import PETSc      # type: ignore

# Matplotlib – use non-interactive backend for HPC / headless runs
import matplotlib as mpl        # type: ignore
mpl.use('Agg')
import matplotlib.pyplot as plt  # type: ignore

# ---------------------------------------------------------------------------
# FEniCSx / UFL
# ---------------------------------------------------------------------------
import dolfinx                  # type: ignore
import basix.ufl                # type: ignore
import ufl                      # type: ignore

from basix.ufl import element, mixed_element  # type: ignore
from dolfinx import mesh, log, default_real_type  # type: ignore
from dolfinx.fem import (       # type: ignore
    Function, functionspace, Expression, form, Constant, assemble_scalar, extract_function_spaces
)
from dolfinx.fem.petsc import (  # type: ignore
    NonlinearProblem, assemble_matrix, assemble_vector, create_vector,
)
from dolfinx.nls.petsc import NewtonSolver   # type: ignore
from dolfinx.io import XDMFFile, VTKFile, gmsh as gmshio      # type: ignore
from ufl import dx, grad, inner, div, dot    # type: ignore

import importlib
import sys
from pathlib import Path


def load_params_module():
    """Load parameters from the default module or a user-selected file/module."""
    param_source = os.environ.get("MEINHARDT_PARAMS", "params")
    if param_source.endswith(".py"):
        param_source = Path(param_source).stem
    return importlib.import_module(param_source)


params = load_params_module()
R = params.R
area_max = params.area_max
area_min = params.area_min
beta1 = params.beta1
beta2 = params.beta2
ci_steps = params.ci_steps
d1 = params.d1
d2 = params.d2
dt = params.dt
gamma = params.gamma
h = params.h
impresion = params.impresion
k1 = params.k1
k2 = params.k2
kb = params.kb
kp_values = params.kp_values
ks = params.ks
max_steps = params.max_steps
norm_stop = params.norm_stop
output_dir = params.output_dir
tol = params.tol

# ---------------------------------------------------------------------------
# gmsh
# ---------------------------------------------------------------------------
try:
    import gmsh  # type: ignore
except ImportError:
    import sys
    print("This program requires gmsh to be installed.")
    sys.exit(0)


# ===========================================================================
# Helper functions
# ===========================================================================

def order_dofs(dof: np.ndarray) -> np.ndarray:
    """Return the DOF connectivity array sorted into a consistent loop order.

    Parameters
    ----------
    dof:
        Array of shape ``(n_elements, n_local_dofs)`` as returned by
        ``mesh.geometry.dofmap``.

    Returns
    -------
    dof_ordered:
        Same shape as *dof*, rows reordered so that consecutive entries share
        a node (useful for the shoelace area formula).
    """
    n, _ = dof.shape
    dof_ordered = np.empty_like(dof)
    dof_ordered[0, :] = dof[0, :]

    for i in range(n):
        pos = 0
        for j in range(n):
            if dof[j, 0] == dof_ordered[i, 1]:
                pos = j
                break
        if pos != 0:
            dof_ordered[i + 1, :] = dof[pos, :]

    return dof_ordered


def area(dofs: np.ndarray, coordinates: np.ndarray) -> float:
    """Compute the signed area of a 2-D polygon via the shoelace formula.

    Parameters
    ----------
    dofs:
        Ordered element connectivity, shape ``(n_elements, n_local_dofs)``.
    coordinates:
        Node coordinate array, shape ``(n_nodes, 2)`` (x, y columns).

    Returns
    -------
    float
        Absolute area of the polygon.
    """
    num_ele, _ = dofs.shape
    _area = 0.0
    for i in range(num_ele):
        x1, x3, x2 = dofs[i, 0], dofs[i, 2], dofs[i, 1]
        _area += (coordinates[x1, 0] * coordinates[x2, 1]
                  - coordinates[x1, 1] * coordinates[x2, 0])
        _area += (coordinates[x2, 0] * coordinates[x3, 1]
                  - coordinates[x2, 1] * coordinates[x3, 0])
    return 0.5 * abs(_area)


def lambda_cont(
    A_init: float,
    A: float,
    A_n: float,
    lambda_n: float,
    lambda_0: float,
) -> tuple:
    """Advance the Lagrange multiplier one step with forward Euler.

    The ODE reads:
        dλ/dt = (β₁ λ (A − Aᴛ)) / (Aᴛ (λ + λ₀))  −  β₂ λ

    Parameters
    ----------
    A_init  : Initial (reference) area  (unused directly; kept for logging).
    A       : Current area.
    A_n     : Area at previous time step.
    lambda_n: Lagrange multiplier at previous time step.
    lambda_0: Scaling constant (β₁ in the denominator).

    Returns
    -------
    (lambda_new, term1, term2, num, den)
    """
    dA = A - A_n   # area increment (forward finite difference)

    num   = beta1 * lambda_n * (A - A_T + dA / dt)
    den   = A_T * (lambda_n + lambda_0)
    term1 = (beta1 * lambda_n * (A - A_T)) / (A_T * (lambda_n + lambda_0))
    term2 = beta2 * lambda_n

    lambda_new = dt * (term1 - term2) + lambda_n
    return lambda_new, term1, term2, num, den


def domain_average(msh, v):
    """Return the mean value of UFL expression *v* over the domain."""
    from dolfinx import fem #type: ignore
    vol = msh.comm.allreduce(
        fem.assemble_scalar(
            fem.form(fem.Constant(msh, default_real_type(1.0)) * dx)
        ),
        op=MPI.SUM,
    )
    return (1.0 / vol) * msh.comm.allreduce(
        fem.assemble_scalar(fem.form(v * dx)), op=MPI.SUM
    )


def compute_root(f, Df, x0: float, y0: float,
                 tol: float = 1e-6, max_iter: int = 100):
    """Newton's method for a 2-D system  F(x, y) = 0.

    Parameters
    ----------
    f       : callable – returns the 2-vector F(x, y).
    Df      : callable – returns the 2×2 Jacobian DF(x, y).
    x0, y0  : initial guess.
    tol     : convergence tolerance (L² norm of residual / increment).
    max_iter: maximum number of Newton iterations.

    Returns
    -------
    (x, y) : approximate root, or ``None`` if the Jacobian is singular.
    """
    x, y = x0, y0
    for _ in range(max_iter):
        F = np.array(f(x, y))
        J = np.array(Df(x, y))
        if np.linalg.norm(F, ord=2) < tol:
            break
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            print("Jacobian is singular – Newton's method failed.")
            return None
        x += delta[0]
        y += delta[1]
        if np.linalg.norm(delta, ord=2) < tol:
            break
    return x, y


def write_simulation_log(
    save_path: str,
    stop_criteria: str,
    final_area: float,
    final_lambda: float,
    simulation_time: float,
) -> None:
    """Write a plain-text simulation log to *save_path/simulation_log.txt*.

    Parameters
    ----------
    save_path       : Directory where the log will be saved.
    stop_criteria   : Human-readable description of why the run ended.
    final_area      : Last computed area value.
    final_lambda    : Last computed Lagrange multiplier value.
    simulation_time : Wall-clock duration of the run in seconds.
    """
    log_file_path = os.path.join(save_path, 'simulation_log.txt')
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    log_content = (
        "\nSimulation Log\n"
        "==============\n"
        f"Timestamp              : {timestamp}\n"
        f"Time of Simulation (s) : {simulation_time:.2f}\n"
        f"Stop Criteria          : {stop_criteria}\n"
        f"Final Area             : {final_area:.4f}\n"
        f"Final Lambda           : {final_lambda:.4f}\n"
        "==============================\n"
    )

    with open(log_file_path, 'w') as fh:
        fh.write(log_content)
    print(f"Log file written to: {log_file_path}")


def mpi_print(s: str) -> None:
    """Print a message prefixed with the MPI rank."""
    print(f"Rank {MPI.COMM_WORLD.rank}: {s}")


# ===========================================================================
# Mesh generation  (gmsh → DOLFINx)
# ===========================================================================

start = time.perf_counter()
gmsh.initialize()

# ------------------------------------------------------------------
# Global numerical parameters are imported from params.py
# ------------------------------------------------------------------

gmsh_model_rank = 0
mesh_comm       = MPI.COMM_WORLD
rank            = MPI.COMM_WORLD.rank

if mesh_comm.rank == gmsh_model_rank:
    # Create a disc of radius R centred at the origin
    membrane = gmsh.model.occ.addDisk(0, 0, 0, R, R)
    gmsh.model.occ.synchronize()

    gdim = 1  # curve / 1-D boundary entities
    gmsh.model.addPhysicalGroup(gdim, [membrane], 0)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
    gmsh.model.mesh.generate(gdim)
    gmsh.model.mesh.setOrder(2)

mesh_data = gmshio.model_to_mesh(
    gmsh.model, mesh_comm, gmsh_model_rank, gdim=2
)
mesh.name = "initial_mesh"

assert mesh_data.cell_tags is not None
cell_markers = mesh_data.cell_tags
mesh = mesh_data.mesh

# Save the initial mesh for inspection
with XDMFFile(MPI.COMM_WORLD, "circle.xdmf", "w") as xdmf:
    xdmf.write_mesh(mesh)
    xdmf.write_meshtags(cell_markers, mesh.geometry)

mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
gmsh.finalize()


# ===========================================================================
# Function spaces
# ===========================================================================

# Scalar quadratic element
P1 = element("Lagrange", mesh.basix_cell(), 2)
# Vector quadratic element  (mesh displacement / velocity)
P2 = element("Lagrange", mesh.basix_cell(), 2,
              shape=(mesh.geometry.dim,))

# Mixed space for Schnakenberg species  (u1, u2)
ME  = functionspace(mesh, mixed_element([P1, P1]))
# Mixed space for geometry problem  (X, H)
MEx = functionspace(mesh, mixed_element([P2, P1]))

# Individual scalar / vector spaces
V = functionspace(mesh, P2)
Q = functionspace(mesh, P1)

# Test / trial functions for the geometry problem
(Xh, Hh) = ufl.TrialFunctions(MEx)
(Xi, phi) = ufl.TestFunctions(MEx)


# ===========================================================================
# Initial geometry
# ===========================================================================

coordinates  = mesh.geometry.x[:, :2]
dof_ordered  = order_dofs(mesh.geometry.dofmap)
area_init    = area(dof_ordered, mesh.geometry.x[:, :2])

# Column traversal order used elsewhere
column_order = [0, 2, 1]
ordered_rows = [
    row[col] - 1          # convert to 0-based index
    for row in dof_ordered
    for col in column_order
]

print(f"Initial area: {area_init:.6f}")


# ===========================================================================
# Species (reaction-diffusion) functions
# ===========================================================================

q, v   = ufl.TestFunctions(ME)
u      = Function(ME)   # current solution
u0     = Function(ME)   # solution from previous time step

Xh0 = Function(V)
Xn  = Function(V)
Hh0 = Function(Q)
Hn  = Function(Q)

u1, u2   = ufl.split(u)
u10, u20 = ufl.split(u0)

# ------------------------------------------------------------------
# Schnakenberg steady-state initial conditions
# ------------------------------------------------------------------
ui = k1 + k2
vi = k2 / ui**2

u.sub(0).x.array[:] = ui
u.sub(1).interpolate(lambda x: vi + np.maximum(1e-4 * x[0], 0))
u.x.scatter_forward()


# ===========================================================================
# Geometry: normals, curvature, coordinate expression
# ===========================================================================

n    = ufl.CellNormal(mesh)
xc   = ufl.SpatialCoordinate(mesh)
r    = xc / ufl.sqrt(ufl.dot(xc, xc))          # radial unit vector
sign = ufl.sign(ufl.dot(n, r))                  # orientation correction

n_oriented = sign * n
t_oriented  = ufl.as_vector((-n_oriented[1], n_oriented[0]))


def x_exp(x):
    """Expression for interpolating the current coordinate field."""
    return np.vstack((x[0], x[1]))


# Interpolate mean curvature  H = div(n̂)
H_expr = Expression(div(sign * n), Q.element.interpolation_points)
Hh0.interpolate(H_expr)

# Geometric function space & coordinate function
V_geom  = functionspace(mesh, P2)
X_geom  = Function(V_geom)

# Surface / curve measures
ds_curve = ufl.Measure("ds", domain=mesh)
mem_size = assemble_scalar(form(Constant(mesh, 1.0) * dx))

# Tangential projection operator
sp = ufl.as_vector([5, 5])


def Tan(X, nu):
    """Return the tangential component of  X / dt."""
    return (X) / dt - nu * inner((X) / dt, nu)


# Initialise geometry functions
Xh0.interpolate(x_exp)
X_geom.interpolate(Xh0)


# ===========================================================================
# Simulation parameters
# ===========================================================================

# Reaction parameters (Schnakenberg)
k = dt  # time-step alias used in weak form
a, b = k1, k2

# Lagrange-multiplier / area-constraint parameters
A_T = area_init   # target area
lambda_n = beta1  # initial multiplier value

# Reaction driving vector
kp = ufl.as_vector(kp_values)

# Lagrange multiplier as a FEniCSx Constant (updated each step)
lamb = Constant(mesh, PETSc.ScalarType(lambda_n))


# ===========================================================================
# Variational formulation – Schnakenberg system
# ===========================================================================

F = (
    # -- species u1 --
      ((u1 - u10) / k) * q * dx
    + d1 * inner(grad(u1), grad(q)) * dx
    - (gamma * (u1**2 * u2 - u1 + a)) * q * dx
    # -- species u2 --
    + ((u2 - u20) / k) * v * dx
    + d2 * inner(grad(u2), grad(v)) * dx
    - (gamma * (-u1**2 * u2 + b)) * v * dx
)

use_superlu = PETSc.IntType == np.int64  # or PETSc.ScalarType == np.complex64
sys = PETSc.Sys()  # type: ignore
if sys.hasExternalPackage("mumps") and not use_superlu:
    linear_solver = "mumps"
elif sys.hasExternalPackage("superlu_dist"):
    linear_solver = "superlu_dist"
else:
    linear_solver = "petsc"
petsc_options = {
    "snes_type": "newtonls",
    "snes_linesearch_type": "none",
    "snes_stol": np.sqrt(np.finfo(default_real_type).eps) * 1e-2,
    "snes_atol": 0,
    "snes_rtol": 0,
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": linear_solver,
    "snes_monitor": None,
}

# Nonlinear problem + Newton solver
problem = NonlinearProblem(
    F, u, petsc_options_prefix="demo_cahn-hilliard_", petsc_options=petsc_options
)

# ===========================================================================
# Time-stepping setup
# ===========================================================================

t = 0.0

# Shorten run when executed in CI
T = (
    ci_steps * dt
    if ("CI" in os.environ or "GITHUB_ACTIONS" in os.environ)
    else max_steps * dt
)

# Output directory
save_path = output_dir
os.makedirs(save_path, exist_ok=True)

# Collapse sub-spaces for I/O
V0, dofs = ME.sub(0).collapse()
V1, dofs1 = ME.sub(1).collapse()
u1_out = Function(V0, name="u1")
u2_out = Function(V1, name="u2")
H_out = Function(Q, name="H")


def sync_output_functions() -> None:
    """Copy mixed/state fields into standalone functions for ParaView output."""
    u1_out.x.array[:] = u.x.array[dofs]
    u2_out.x.array[:] = u.x.array[dofs1]
    H_out.x.array[:] = Hh0.x.array
    u1_out.x.scatter_forward()
    u2_out.x.scatter_forward()
    H_out.x.scatter_forward()

# Re-initialise geometry functions
V_geom  = functionspace(mesh, P2)
X_geom  = Function(V_geom)
np.testing.assert_allclose(
    mesh.geometry.x, V_geom.tabulate_dof_coordinates(), atol=1e-13
)
X_geom.interpolate(Xh0)
mesh.geometry.x[:, :2] = X_geom.x.array.reshape(-1, mesh.geometry.dim)


# ===========================================================================
# Output files
# ===========================================================================

vtk = VTKFile(MPI.COMM_WORLD, os.path.join(save_path, "fields.pvd"), "w")
sync_output_functions()
vtk.write_mesh(mesh, t)
vtk.write_function([u1_out, u2_out, H_out], t)

fileA    = open(os.path.join(save_path, 'Area.dat'),  'w')
filelamb = open(os.path.join(save_path, 'Lamb.dat'),  'w')
fileL2   = open('L2.dat', 'w')


# ===========================================================================
# Initialise data arrays
# ===========================================================================

z, inc = 0, 0

u0.x.array[:] = u.x.array
A_init         = area(dof_ordered, mesh.geometry.x[:, :2])
A_n            = area_init

X = Function(MEx)   # geometry solution vector

t_array    = [t]
A_array    = [A_n]
lamb_array = [lambda_n]
H_array    = [float(np.max(Hh0.x.array))]
L2_array   = []
term1_, term2_, num_, den_ = [], [], [], []

fileA.write(f"{t}\t{A_n}\n")
filelamb.write(f"{t}\t{lambda_n}\n")

stop_criteria = "successful simulation"


# ===========================================================================
# Time-stepping loop
# ===========================================================================

while t < T:
    t += dt

    lamb = Constant(mesh, PETSc.ScalarType(lambda_n))

    # ------------------------------------------------------------------
    # Geometry problem  (X, H) – bilinear / linear forms
    # ------------------------------------------------------------------
    ax1 = (
          inner(Xh / k, phi * n_oriented) * dx
        + ks * inner(Hh, phi) * dx
        + kb * inner(grad(Hh), grad(phi)) * dx
        - 0.5 * kb * Hh0**2 * Hh * phi * dx
    )
    ax2 = (
          inner(Hh * n_oriented, Xi) * dx
        - inner(grad(Xh), grad(Xi)) * dx
    )
    Lx1 = (
          dot(Xh0 / k, phi * n_oriented) * dx
        + inner(dot(kp, ufl.as_vector([u10, u20])), phi) * dx
        - lamb * phi * dx
    )

    ax = ax1 + ax2
    Lx = Lx1

    # Assemble and solve the geometry linear system
    bilinear_form = form(ax)
    linear_form   = form(Lx)

    Ax = assemble_matrix(bilinear_form)
    Ax.assemble()
    b = create_vector(extract_function_spaces(linear_form))
    assemble_vector(b, linear_form)

    solverx = PETSc.KSP().create(mesh.comm)   # type: ignore
    solverx.setOperators(Ax)
    solverx.setType(PETSc.KSP.Type.PREONLY)
    solverx.getPC().setType(PETSc.PC.Type.LU)
    solverx.solve(b, X.x.petsc_vec)

    Xn, Hn = X.sub(0).collapse(), X.sub(1).collapse()

    np.testing.assert_allclose(
        mesh.geometry.x, V_geom.tabulate_dof_coordinates(), atol=1e-13
    )
    X_geom.interpolate(X.sub(0))
    Hh0.interpolate(X.sub(1))
    mesh.geometry.x[:, :2] = X_geom.x.array.reshape(-1, mesh.geometry.dim)
    Xh0.x.array[:]         = X_geom.x.array[:]

    # ------------------------------------------------------------------
    # Update area and Lagrange multiplier
    # ------------------------------------------------------------------
    A = area(dof_ordered, mesh.geometry.x[:, :2])
    lang_mult, term1, term2, num, den = lambda_cont(
        A_init, A, A_n, lambda_n, beta1
    )

    # ------------------------------------------------------------------
    # Solve the Schnakenberg system
    # ------------------------------------------------------------------
    try:
        _ = problem.solve()
        converged_reason = problem.solver.getConvergedReason()
        assert converged_reason > 0
        num_iterations = problem.solver.getIterationNumber()
    except Exception as e:
        print("=" * 50)
        print("🔴  Solver error caught:")
        print(f"  {type(e).__name__}: {e}")
        print(f"  Step : {int(t / dt)}  (dt = {dt})")
        print(f"  Area : {A:.6f}")
        print(f"  λ    : {lang_mult:.6f}")
        print("=" * 50)
        stop_criteria = f"{type(e).__name__}: {e}"
        break

    inc += 1
    l2_norm = np.linalg.norm(u.x.array[dofs] - u0.x.array[dofs]) / dt
    L2_array.append(l2_norm)

    # ------------------------------------------------------------------
    # Update state
    # ------------------------------------------------------------------

    u0.x.array[:] = u.x.array
    lambda_n      = lang_mult
    A_n           = A

    num_.append(num)
    den_.append(den)
    term1_.append(term1)
    term2_.append(term2)
    t_array.append(t)
    A_array.append(A_n)
    lamb_array.append(lambda_n)
    H_array.append(float(np.max(Hh0.x.array)))

    fileL2.write(f"{t}\t{l2_norm}\n")
    fileA.write(f"{t}\t{A_n}\n")
    filelamb.write(f"{t}\t{lambda_n}\n")

    # ------------------------------------------------------------------
    # Check for degenerate areas
    # ------------------------------------------------------------------
    if A_n < area_min or A_n > area_max:
        label = f"< {area_min}" if A_n < area_min else f"> {area_max}"
        print("=" * 50)
        print(f"🔴  Breaking loop: A_n ({A_n:.6f}) {label}")
        print(f"  Step : {int(t / dt)},  Iterations : {num_iterations}")
        print(f"  Area : {A:.6f}")
        print(f"  λ    : {lang_mult:.6f}")
        print("=" * 50)
        stop_criteria = f"A_n ({A_n}) {label}"
        break

    # ------------------------------------------------------------------
    # Periodic output
    # ------------------------------------------------------------------
    if int(inc / impresion - 1) == z:
        sync_output_functions()
        vtk.write_mesh(mesh, t)
        vtk.write_function([u1_out, u2_out, H_out], t)
        z += 1

    print("=" * 40)
    print(f"{'Step':<20} {int(t / dt)},  Iterations: {num_iterations}")
    print(f"{'Area:':<20} {A:.6f}")
    print(f"{'Lambda:':<20} {lang_mult:.6f}")
    print("=" * 40)


# ===========================================================================
# Close files
# ===========================================================================

vtk.close()
fileL2.close()
fileA.close()
filelamb.close()

print(f"Final L2 norm: {l2_norm:.6e}")


# ===========================================================================
# Post-processing plots
# ===========================================================================

plt.rc('text', usetex=False)
plt.rc('font', family='serif')

# -- Area vs Time --
plt.figure()
plt.plot(t_array, A_array, linewidth=2.5, label='$A$')
plt.axhline(y=A_T, color='red',   linestyle='--', linewidth=2, label='$A_T$')
plt.axhline(y=0,   color='black', linestyle='-',  linewidth=1)
plt.axvline(x=0,   color='black', linestyle='-',  linewidth=1)
plt.xlabel('$t$', fontsize=20)
plt.ylabel('$A$', fontsize=20)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend()
plt.savefig(os.path.join(save_path, f'M2Area{kp}.png'))
plt.close()

# -- Lambda vs Time --
plt.figure()
plt.plot(t_array, lamb_array, linewidth=2.5, color='orange')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\lambda$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, f'M2lambda{kp}.png'))
plt.close()

# -- Maximum H vs Time --
plt.figure()
plt.plot(t_array, H_array, linewidth=2.5, color='orange')
plt.xlabel('$t$', fontsize=16)
plt.ylabel('$H$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, f'M2H_max{kp}.png'))
plt.close()

# -- L2 norm vs Time --
plt.figure()
plt.plot(t_array[1:], L2_array, linewidth=2.5, color='steelblue')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\|u\|_{L^2}$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, 'L2_norm.png'))
plt.close()

# ===========================================================================
# Write simulation log
# ===========================================================================

simulation_time = time.perf_counter() - start
write_simulation_log(
    save_path,
    stop_criteria,
    final_area   = A_array[-1],
    final_lambda = lamb_array[-1],
    simulation_time = simulation_time,
)