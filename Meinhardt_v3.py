"""
ESFEM Simulation - Meinhardt 3-Variable Model on an Evolving Cell Surface
=========================================================================
Author  : Sergio Daniel Cardozo
Date    : April 5, 2026
Version : 3.1  (two-RHS Newton area conservation)

Description
-----------
Performs an Evolving Surface Finite Element Method (ESFEM) simulation of the
three-variable Meinhardt reaction-diffusion model on a 2-D cell domain whose
geometry evolves over time.

Meinhardt kinetics (Hernández-Aristizábal 2021, §3, Eqs. 3.8–3.10):

  a1 — autocatalytic activator (surface PDE, slow diffusion d1):
    ∂•a1 + a1 ∇_Γ·v − d1 Δ_Γ a1 = γ [ se·(a1²/a2 + k1)/((s3+a3)(1+s1·a1²)) − r1·a1 ]

  a2 — global inhibitor (scalar ODE, space-independent):
    da2/dt = γ·r2·(â1 − a2),   â1 = mean of a1 over Γ(t)
    Forward-Euler update: a2^{m+1} = (a2^m + γ·τ·r2·â1^m) / (1 + γ·τ·r2)

  a3 — local inhibitor (surface PDE, fast diffusion d3):
    ∂•a3 + a3 ∇_Γ·v − d3 Δ_Γ a3 = γ [ k2·a1 − r3·a3 ]

Signalling parameter (Eq. 3.10):
  se(x) = r1 · (1 + ηs·|Γ(t)|/Hx(x)²) · (1 + ηn·RND)
  For spontaneous migration: ηs = 0, ηn = 0  →  se = r1 everywhere.

Mixed FEM space holds (a1, a3); a2 is a scalar Constant updated each step.

Mesh motion uses mean curvature + Lagrange-multiplier area conservation.

Outputs
-------
* VTK/PVD files readable in ParaView  (a1=activator, a3=local_inhibitor, H)
* PNG plots of area, curvature, lambda and a2 vs. time
* simulation_log.txt with run metadata

Usage
-----
    python3 Meinhardt_v3.py
    MEINHARDT_PARAMS=params_meinhardt python3 Meinhardt_v3.py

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
import numpy as np  # type: ignore
from mpi4py import MPI           # type: ignore
from petsc4py import PETSc       # type: ignore

# Matplotlib – use non-interactive backend for HPC / headless runs
import matplotlib as mpl         # type: ignore
mpl.use('Agg')
import matplotlib.pyplot as plt  # type: ignore

# ---------------------------------------------------------------------------
# FEniCSx / UFL
# ---------------------------------------------------------------------------
import dolfinx                   # type: ignore
import basix.ufl                 # type: ignore
import ufl                       # type: ignore

from basix.ufl import element, mixed_element  # type: ignore
from dolfinx import mesh, log, default_real_type  # type: ignore
from dolfinx.fem import (        # type: ignore
    Function, functionspace, Expression, form, Constant, assemble_scalar,
    extract_function_spaces,
)
from dolfinx.fem.petsc import (  # type: ignore
    NonlinearProblem, assemble_matrix, assemble_vector, create_vector,
)
from dolfinx.nls.petsc import NewtonSolver    # type: ignore
from dolfinx.io import XDMFFile, VTKFile, gmsh as gmshio  # type: ignore
from ufl import dx, grad, inner, div, dot     # type: ignore

import importlib
import sys
from pathlib import Path


def load_params_module():
    """Load parameters from the default module or a user-selected file/module."""
    param_source = os.environ.get("MEINHARDT_PARAMS", "params_meinhardt")
    if param_source.endswith(".py"):
        param_source = Path(param_source).stem
    return importlib.import_module(param_source)


params = load_params_module()
R              = params.R
area_max       = params.area_max
area_min       = params.area_min
lamb_0         = params.lamb_0
beta1          = params.beta1
beta2          = params.beta2
ci_steps       = params.ci_steps
d1             = params.d1
d3             = params.d3
dt             = params.dt
gamma          = params.gamma
h              = params.h
impresion      = params.impresion
k1             = params.k1
k2             = params.k2
s1             = params.s1
s3             = params.s3
r1             = params.r1
r2             = params.r2
r3             = params.r3
eta_s          = params.eta_s
eta_n          = params.eta_n
signal_source  = params.signal_source
a1_0           = params.a1_0
a2_0           = params.a2_0
a3_0           = params.a3_0
ic_amplitude   = params.ic_amplitude
ic_seed        = params.ic_seed
kp_val         = params.kp
ks             = params.ks
kb             = params.kb
max_steps      = params.max_steps
norm_stop      = params.norm_stop
output_dir     = params.output_dir
tol            = params.tol

# ---------------------------------------------------------------------------
# gmsh
# ---------------------------------------------------------------------------
try:
    import gmsh  # type: ignore
except ImportError:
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
    # relative to the mean node: translation-invariant (roundoff far from the origin)
    coordinates = coordinates - coordinates.mean(axis=0)
    for i in range(num_ele):
        # P2 interval geometry dofmap is [v0, v1, midpoint]: walk v0 → mid → v1
        x1, x2, x3 = dofs[i, 0], dofs[i, 2], dofs[i, 1]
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
    from dolfinx import fem  # type: ignore
    vol = msh.comm.allreduce(
        fem.assemble_scalar(
            fem.form(fem.Constant(msh, default_real_type(1.0)) * dx)
        ),
        op=MPI.SUM,
    )
    return (1.0 / vol) * msh.comm.allreduce(
        fem.assemble_scalar(fem.form(v * dx)), op=MPI.SUM
    )


def write_simulation_log(
    save_path: str,
    stop_criteria: str,
    final_area: float,
    final_lambda: float,
    final_a2: float,
    simulation_time: float,
) -> None:
    """Write a plain-text simulation log to *save_path/simulation_log.txt*."""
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
        f"Final a2 (global inh.) : {final_a2:.6f}\n"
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
os.makedirs(output_dir, exist_ok=True)
with XDMFFile(MPI.COMM_WORLD, os.path.join(output_dir, "circle.xdmf"), "w") as xdmf:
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

# Mixed space for Meinhardt species  (a1=activator, a3=local inhibitor)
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

print(f"Initial area: {area_init:.6f}")


# ===========================================================================
# Species (reaction-diffusion) functions
# ===========================================================================

q, v   = ufl.TestFunctions(ME)
u      = Function(ME)   # current solution  (a1, a3)
u0     = Function(ME)   # solution from previous time step

Xh0 = Function(V)
Xn  = Function(V)
Hh0 = Function(Q)
Hn  = Function(Q)

u1, u2   = ufl.split(u)    # u1 = a1 (activator), u2 = a3 (local inhibitor)
u10, u20 = ufl.split(u0)

# ------------------------------------------------------------------
# a2 — global (space-independent) inhibitor kept as a scalar Constant.
# Updated each step via: a2^{m+1} = (a2^m + γ·τ·r2·â1) / (1 + γ·τ·r2)
# ------------------------------------------------------------------
a2_scalar = float(a2_0)
a2_const  = Constant(mesh, PETSc.ScalarType(a2_scalar))

# ------------------------------------------------------------------
# se — signalling parameter (Eq. 3.10).
# For spontaneous migration (eta_s=eta_n=0): se = r1 everywhere.
# For chemotactic case: se is position-dependent, updated each step.
# Represented as a Function(Q) so it works in the UFL weak form.
# ------------------------------------------------------------------
se_func = Function(Q, name="se")

def update_se(membrane_length: float, rng: np.random.Generator) -> None:
    """Interpolate se at all DOF coordinates and store in se_func."""
    if eta_s == 0.0 and eta_n == 0.0:
        se_func.x.array[:] = r1
    else:
        coords = Q.tabulate_dof_coordinates()  # shape (n_dofs, 3)
        sx, sy = signal_source
        dx_s = coords[:, 0] - sx
        dy_s = coords[:, 1] - sy
        Hx2  = dx_s**2 + dy_s**2 + 1e-14
        chemotactic = 1.0 + eta_s * membrane_length / Hx2
        if eta_n != 0.0:
            noise = 1.0 + eta_n * rng.uniform(-1.0, 1.0, size=Hx2.shape)
        else:
            noise = 1.0
        se_func.x.array[:] = r1 * chemotactic * noise
    se_func.x.scatter_forward()

# ------------------------------------------------------------------
# Initial conditions:  a1_0, a3_0 with small random perturbation.
# ------------------------------------------------------------------
rng_ic = np.random.default_rng(ic_seed)
n_dofs_a1 = ME.sub(0).collapse()[0].dofmap.index_map.size_local * ME.sub(0).collapse()[0].dofmap.index_map_bs

V0, dofs  = ME.sub(0).collapse()
V1, dofs1 = ME.sub(1).collapse()

u.x.array[dofs]  = a1_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs)))
u.x.array[dofs1] = a3_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs1)))
u.x.scatter_forward()


# ===========================================================================
# Geometry: normals, curvature, coordinate expression
# ===========================================================================

n    = ufl.CellNormal(mesh)
xc   = ufl.SpatialCoordinate(mesh)
r    = xc / ufl.sqrt(ufl.dot(xc, xc))          # radial unit vector

# Orientation correction: one GLOBAL sign fixed at t=0, when the initial
# circle is centred at the origin and n·r = ±1 on every element.  A per-element
# ufl.sign(dot(n, r)) breaks once the migrating cell's boundary passes the
# origin (normals flip locally → H changes sign → geometric blow-up).
_len0      = assemble_scalar(form(Constant(mesh, 1.0) * dx))
_sign_int  = assemble_scalar(form(ufl.sign(ufl.dot(n, r)) * dx))
assert abs(abs(_sign_int) - _len0) < 1e-8 * _len0, \
    "Cell normals are not consistently oriented along the curve"
sign = Constant(mesh, PETSc.ScalarType(np.sign(_sign_int)))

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

# Initialise se_func (uses mem_size which is now defined)
_rng_global = np.random.default_rng(ic_seed + 1)
update_se(mem_size, _rng_global)


# ===========================================================================
# Simulation parameters
# ===========================================================================

k = dt   # time-step alias used in weak form

# Lagrange-multiplier / area-constraint parameters
A_T      = area_init   # target area
lambda_n = lamb_0       # initial multiplier value



# ===========================================================================
# Variational formulation – Meinhardt 3-variable system
#
# PDE on Γ(t) for (a1, a3) — a2 enters as the scalar Constant a2_const:
#
#  ∂•a1 + a1∇_Γ·V − d1 ΔΓ a1 = γ [ se·(a1²/a2+k1)/((s3+a3)(1+s1·a1²)) − r1·a1 ]
#  ∂•a3 + a3∇_Γ·V − d3 ΔΓ a3 = γ [ k2·a1 − r3·a3 ]
#
# Implicit Euler in time, standard Galerkin in space.
# ===========================================================================

F = (
    # ── activator a1 (u1) ────────────────────────────────────────────────
      ((u1 - u10) / k) * q * dx
    + d1 * inner(grad(u1), grad(q)) * dx
    - gamma * (
          se_func * (u1**2 / (a2_const + 1e-14) + k1)
          / ((s3 + u2) * (1.0 + s1 * u1**2))
          - r1 * u1
      ) * q * dx
    # ── local inhibitor a3 (u2) ──────────────────────────────────────────
    + ((u2 - u20) / k) * v * dx
    + d3 * inner(grad(u2), grad(v)) * dx
    - gamma * (k2 * u1 - r3 * u2) * v * dx
)

use_superlu = PETSc.IntType == np.int64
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
    #"snes_monitor": None,
}

# Nonlinear problem + Newton solver
problem = NonlinearProblem(
    F, u, petsc_options_prefix="demo_meinhardt_", petsc_options=petsc_options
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
u1_out = Function(V0, name="a1_activator")
u3_out = Function(V1, name="a3_local_inhibitor")
H_out  = Function(Q,  name="H")


def sync_output_functions() -> None:
    """Copy mixed/state fields into standalone functions for ParaView output."""
    u1_out.x.array[:] = u.x.array[dofs]
    u3_out.x.array[:] = u.x.array[dofs1]
    H_out.x.array[:]  = Hh0.x.array
    u1_out.x.scatter_forward()
    u3_out.x.scatter_forward()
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
vtk.write_function([u1_out, u3_out, H_out], t)

fileA    = open(os.path.join(save_path, 'Area.dat'),  'w')
filelamb = open(os.path.join(save_path, 'Lamb.dat'),  'w')
filea2   = open(os.path.join(save_path, 'a2.dat'),    'w')
fileL2   = open(os.path.join(save_path, 'L2.dat'),    'w')
fileMesh = open(os.path.join(save_path, 'Mesh.dat'),  'w')   # t  h_min  h_max  max|H|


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
a2_array   = [a2_scalar]
H_array    = [float(np.max(Hh0.x.array))]
L2_array   = []

fileA.write(f"{t}\t{A_n}\n")
filelamb.write(f"{t}\t{lambda_n}\n")
filea2.write(f"{t}\t{a2_scalar}\n")


def element_lengths(xy: np.ndarray) -> np.ndarray:
    """Length of each P2 element as the polyline v0 → mid → v1 (dofmap is [v0, v1, mid])."""
    d = mesh.geometry.dofmap
    return (np.linalg.norm(xy[d[:, 2]] - xy[d[:, 0]], axis=1)
            + np.linalg.norm(xy[d[:, 1]] - xy[d[:, 2]], axis=1))


_h = element_lengths(mesh.geometry.x[:, :2])
fileMesh.write(f"{t}\t{_h.min()}\t{_h.max()}\t{np.max(np.abs(Hh0.x.array))}\n")

stop_criteria = "successful simulation"


# ---------------------------------------------------------------------------
# Geometry-problem forms, matrix, solver and work vectors — built ONCE.
# The forms reference mesh geometry and coefficient Functions (Hh0, Xh0, u0)
# that are updated in place each step, so re-assembly picks up new values.
# Creating them inside the loop leaked ~0.8 MB/step (PETSc objects and
# compiled forms were never freed), exhausting RAM after ~10k steps.
# ---------------------------------------------------------------------------

# Bilinear form — lambda-free
ax = (
      inner(Xh / k, phi * n_oriented) * dx
    + ks * inner(Hh, phi) * dx
    + kb * inner(grad(Hh), grad(phi)) * dx
    - 0.5 * kb * Hh0**2 * Hh * phi * dx
    + inner(Hh * n_oriented, Xi) * dx
    - inner(grad(Xh), grad(Xi)) * dx
)

# f_h: protrusion + time term (no lambda)
Lx_f = (
      dot(Xh0 / k, phi * n_oriented) * dx
    + kp_val * u10 * phi * dx
)
# b_h: the coefficient vector for lambda (integral of scalar test fn)
Lx_b = phi * dx

bilinear_form = form(ax)
linear_form_f = form(Lx_f)
linear_form_b = form(Lx_b)

Ax = assemble_matrix(bilinear_form)
Ax.assemble()
solverx = PETSc.KSP().create(mesh.comm)   # type: ignore
solverx.setOperators(Ax)
solverx.setType(PETSc.KSP.Type.PREONLY)
solverx.getPC().setType(PETSc.PC.Type.LU)

X_f = Function(MEx)
X_b = Function(MEx)
b_f = create_vector(extract_function_spaces(linear_form_f))
b_b = create_vector(extract_function_spaces(linear_form_b))
X_f_geom_tmp = Function(V_geom)
X_b_geom_tmp = Function(V_geom)

length_form  = form(Constant(mesh, 1.0) * dx)   # membrane length |Γ(t)|
a1_int_form  = form(u1 * dx)                    # ∫ a1 over Γ(t)




# ===========================================================================
# Time-stepping loop
# ===========================================================================

while t < T:
    t += dt

    # ------------------------------------------------------------------
    # Update membrane length and se field for this step
    # ------------------------------------------------------------------
    mem_size = assemble_scalar(length_form)
    update_se(mem_size, _rng_global)

    # ------------------------------------------------------------------
    # Geometry problem  (X, H) — two-RHS Newton for exact area conservation
    # Bonito, Nochetto, Sebastian Pauletti (2010), J. Comput. Phys. 229:3171-3188
    #
    # Strategy:
    #   1. Assemble the matrix Ax ONCE (lambda does NOT enter the bilinear form).
    #   2. Factorise ONCE with LU.
    #   3. Solve twice:
    #        X_f  ← Ax⁻¹ f_h   (protrusion + time term)
    #        X_b  ← Ax⁻¹ b_h   (lambda coefficient: just φ dx)
    #   4. Newton on lambda:  F(λ) = Area(X_f + λ·X_b) − A_T = 0
    #   5. Reconstruct X = X_f + λ·X_b.
    # ------------------------------------------------------------------

    # Re-assemble the matrix in place; PETSc re-factorises because the
    # matrix state changed.
    Ax.zeroEntries()
    assemble_matrix(Ax, bilinear_form)
    Ax.assemble()
    solverx.setOperators(Ax)

    # Solve twice with the same factorisation
    with b_f.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b_f, linear_form_f)
    solverx.solve(b_f, X_f.x.petsc_vec)

    with b_b.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b_b, linear_form_b)
    solverx.solve(b_b, X_b.x.petsc_vec)

    # Extract position arrays for Newton trial-area computation (no mesh update yet)
    X_f_geom_tmp.interpolate(X_f.sub(0))
    X_b_geom_tmp.interpolate(X_b.sub(0))
    _Xf_arr = X_f_geom_tmp.x.array.copy()
    _Xb_arr = X_b_geom_tmp.x.array.copy()

    def _area_trial(lam: float) -> float:
        """Shoelace area of X_f + lam·X_b without touching the mesh."""
        trial_xy = (_Xf_arr + lam * _Xb_arr).reshape(-1, 2)
        return area(dof_ordered, trial_xy)

    # print("norm X_b position:", np.linalg.norm(X_b.sub(0).collapse().x.array))
    # print("norm X_b curvature:", np.linalg.norm(X_b.sub(1).collapse().x.array))
    # print("A_init:", A_init)
    # print("area(X_f only):", _area_trial(0.0))

    # Newton iteration: F(lam) = Area(X_f + lam·X_b) − A_T = 0
    # Lambda enters linearly, so area is smooth and 2-3 iterations suffice.
    lam = lambda_n   # warm-start from previous step
    for _nit in range(20):
        F0   = _area_trial(lam) - A_T
        # A(λ) is exactly quadratic in λ: a central difference is exact for any step
        # (the old 1e-7 forward step drowned in shoelace roundoff far from the origin)
        _d   = 1e-2 * (1.0 + abs(lam))
        dF   = (_area_trial(lam + _d) - _area_trial(lam - _d)) / (2.0 * _d)
        dlam = -F0 / dF
        lam += dlam
        # print(f"  Newton iter {_nit}: lam={lam:.6f}, F={F0:.6e}, dF={dF:.6e}, dlam={dlam:.6e}")
        if abs(dlam) < 1e-12 * (1.0 + abs(lam)):
            break

    lambda_n = lam
    # print(f"t={t:.4f}  lambda={lambda_n:.6f}  "
    #       f"A_trial={_area_trial(lambda_n):.8f}  "
    #       f"A_T={A_T:.8f}  |err|={abs(_area_trial(lambda_n) - A_T):.2e}")

    # Reconstruct full solution: X = X_f + lambda·X_b
    X.x.array[:] = X_f.x.array + lambda_n * X_b.x.array

    # Update mesh geometry
    np.testing.assert_allclose(
        mesh.geometry.x, V_geom.tabulate_dof_coordinates(), atol=1e-13
    )
    X_geom.interpolate(X.sub(0))
    Hh0.interpolate(X.sub(1))
    mesh.geometry.x[:, :2] = X_geom.x.array.reshape(-1, mesh.geometry.dim)
    Xh0.x.array[:]         = X_geom.x.array[:]

    # Enclosed area after mesh update (diagnostics / break check)
    A = area(dof_ordered, mesh.geometry.x[:, :2])

    # ------------------------------------------------------------------
    # Solve the Meinhardt system  (a1, a3)
    # ------------------------------------------------------------------
    try:
        _ = problem.solve()
        converged_reason = problem.solver.getConvergedReason()
        assert converged_reason > 0
        num_iterations = problem.solver.getIterationNumber()
    except Exception as e:
        print("=" * 50)
        print("Solver error caught:")
        print(f"  {type(e).__name__}: {e}")
        print(f"  Step : {int(t / dt)}  (dt = {dt})")
        print(f"  Area : {A:.6f}")
        print(f"  lambda : {lambda_n:.6f}")
        print("=" * 50)
        stop_criteria = f"{type(e).__name__}: {e}"
        break

    # ------------------------------------------------------------------
    # Update a2 (global inhibitor ODE) — Forward Euler with new â1
    # a2^{m+1} = (a2^m + γ·τ·r2·â1^{m+1}) / (1 + γ·τ·r2)
    # ------------------------------------------------------------------
    a1_mean   = assemble_scalar(a1_int_form) / assemble_scalar(length_form)
    coeff     = gamma * dt * r2
    a2_scalar = (a2_scalar + coeff * a1_mean) / (1.0 + coeff)
    a2_const.value = np.array(a2_scalar, dtype=PETSc.ScalarType)

    # ------------------------------------------------------------------
    # Record diagnostics
    # ------------------------------------------------------------------
    inc += 1
    l2_norm = np.linalg.norm(u.x.array[dofs] - u0.x.array[dofs]) / dt
    L2_array.append(l2_norm)

    # ------------------------------------------------------------------
    # Update state
    # ------------------------------------------------------------------
    u0.x.array[:] = u.x.array
    A_n           = A

    t_array.append(t)
    A_array.append(A_n)
    lamb_array.append(lambda_n)
    a2_array.append(a2_scalar)
    H_array.append(float(np.max(Hh0.x.array)))

    fileL2.write(f"{t}\t{l2_norm}\n")
    fileA.write(f"{t}\t{A_n}\n")
    filelamb.write(f"{t}\t{lambda_n}\n")
    filea2.write(f"{t}\t{a2_scalar}\n")
    _h = element_lengths(mesh.geometry.x[:, :2])
    fileMesh.write(f"{t}\t{_h.min()}\t{_h.max()}\t{np.max(np.abs(Hh0.x.array))}\n")

    # ------------------------------------------------------------------
    # Check for degenerate areas
    # ------------------------------------------------------------------
    if A_n < area_min or A_n > area_max:
        label = f"< {area_min}" if A_n < area_min else f"> {area_max}"
        print("=" * 50)
        print(f"Breaking loop: A_n ({A_n:.6f}) {label}")
        print(f"  Step : {int(t / dt)},  Iterations : {num_iterations}")
        print(f"  Area : {A:.6f}")
        print(f"  lambda : {lambda_n:.6f}")
        print("=" * 50)
        stop_criteria = f"A_n ({A_n}) {label}"
        break

    # ------------------------------------------------------------------
    # Periodic output
    # ------------------------------------------------------------------
    if int(inc / impresion - 1) == z:
        sync_output_functions()
        vtk.write_mesh(mesh, t)
        vtk.write_function([u1_out, u3_out, H_out], t)
        z += 1

        print("=" * 40)
        print(f"{'Step':<20} {int(t / dt)},  Iterations: {num_iterations}")
        print(f"{'Area:':<20} {A:.6f}")
        print(f"{'Lambda:':<20} {lambda_n:.6f}")
        print(f"{'a2 (global inh.):':<20} {a2_scalar:.6f}")
        print(f"{'a1_mean:':<20} {a1_mean:.6f}")
        print("=" * 40)


# ===========================================================================
# Close files
# ===========================================================================

vtk.close()
fileL2.close()
fileA.close()
filelamb.close()
filea2.close()
fileMesh.close()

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
plt.savefig(os.path.join(save_path, f'M3Area_kp{kp_val}.png'))
plt.close()

# -- Lambda vs Time --
plt.figure()
plt.plot(t_array, lamb_array, linewidth=2.5, color='orange')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\lambda$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, f'M3lambda_kp{kp_val}.png'))
plt.close()

# -- a2 (global inhibitor) vs Time --
plt.figure()
plt.plot(t_array, a2_array, linewidth=2.5, color='steelblue')
plt.xlabel('$t$', fontsize=16)
plt.ylabel('$a_2$ (global inhibitor)', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, 'M3a2_global.png'))
plt.close()

# -- Maximum H vs Time --
plt.figure()
plt.plot(t_array, H_array, linewidth=2.5, color='green')
plt.xlabel('$t$', fontsize=16)
plt.ylabel('$H_{\\max}$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, f'M3H_max_kp{kp_val}.png'))
plt.close()

# -- L2 norm vs Time --
plt.figure()
plt.plot(t_array[1:], L2_array, linewidth=2.5, color='purple')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\|a_1\|_{L^2}$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, 'M3L2_norm.png'))
plt.close()


# ===========================================================================
# Write simulation log
# ===========================================================================

simulation_time = time.perf_counter() - start
write_simulation_log(
    save_path,
    stop_criteria,
    final_area      = A_array[-1],
    final_lambda    = lamb_array[-1],
    final_a2        = a2_array[-1],
    simulation_time = simulation_time,
)
