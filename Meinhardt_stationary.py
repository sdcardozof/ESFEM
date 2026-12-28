"""
ESFEM Simulation - Meinhardt 3-Variable Model on a FIXED (Stationary) Domain
=============================================================================
Author  : Sergio Daniel Cardozo
Date    : April 2026
Version : 1.0

Description
-----------
Stripped-down version of Meinhardt_v2.py with the mesh held stationary.
Used to isolate and validate the reaction-diffusion kinetics before coupling
to the geometry evolution.

Meinhardt kinetics (Hernández-Aristizábal 2021, §3, Eqs. 3.8–3.10):

  a1 — autocatalytic activator (surface PDE, slow diffusion d1):
    ∂a1/∂t − d1 Δa1 = γ [ se·(a1²/a2 + k1)/((s3+a3)(1+s1·a1²)) − r1·a1 ]

  a2 — global inhibitor (scalar ODE, space-independent):
    da2/dt = γ·r2·(â1 − a2),   â1 = mean of a1 over Ω
    Forward-Euler update: a2^{m+1} = (a2^m + γ·τ·r2·â1^m) / (1 + γ·τ·r2)

  a3 — local inhibitor (surface PDE, fast diffusion d3):
    ∂a3/∂t − d3 Δa3 = γ [ k2·a1 − r3·a3 ]

No mesh motion, no Lagrange multiplier, no area constraint.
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
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# FEniCSx / UFL
# ---------------------------------------------------------------------------
import dolfinx
import basix.ufl
import ufl

from basix.ufl import element, mixed_element
from dolfinx import mesh, default_real_type
from dolfinx.fem import (
    Function, functionspace, Expression, form, Constant, assemble_scalar,
)
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.io import XDMFFile, VTKFile, gmsh as gmshio
from ufl import dx, grad, inner

import importlib
import sys
from pathlib import Path


def load_params_module():
    param_source = os.environ.get("MEINHARDT_PARAMS", "params_meinhardt")
    if param_source.endswith(".py"):
        param_source = Path(param_source).stem
    return importlib.import_module(param_source)


params = load_params_module()
R             = params.R
ci_steps      = params.ci_steps
d1            = params.d1
d3            = params.d3
dt            = params.dt
gamma         = params.gamma
h             = params.h
impresion     = params.impresion
k1            = params.k1
k2            = params.k2
s1            = params.s1
s3            = params.s3
r1            = params.r1
r2            = params.r2
r3            = params.r3
eta_s         = params.eta_s
eta_n         = params.eta_n
signal_source = params.signal_source
a1_0          = params.a1_0
a2_0          = params.a2_0
a3_0          = params.a3_0
ic_amplitude  = params.ic_amplitude
ic_seed       = params.ic_seed
max_steps     = params.max_steps
norm_stop     = params.norm_stop
output_dir    = params.output_dir + "_stationary"
tol           = params.tol

try:
    import gmsh
except ImportError:
    print("This program requires gmsh to be installed.")
    sys.exit(0)


# ===========================================================================
# Helper functions
# ===========================================================================

def domain_average(msh, v):
    """Return the mean value of UFL expression *v* over the domain."""
    from dolfinx import fem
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
    final_a2: float,
    simulation_time: float,
) -> None:
    log_file_path = os.path.join(save_path, 'simulation_log.txt')
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_content = (
        "\nSimulation Log (stationary mesh)\n"
        "=================================\n"
        f"Timestamp              : {timestamp}\n"
        f"Time of Simulation (s) : {simulation_time:.2f}\n"
        f"Stop Criteria          : {stop_criteria}\n"
        f"Final a2 (global inh.) : {final_a2:.6f}\n"
        "=================================\n"
    )
    with open(log_file_path, 'w') as fh:
        fh.write(log_content)
    print(f"Log file written to: {log_file_path}")


# ===========================================================================
# Mesh generation  (gmsh → DOLFINx)
# ===========================================================================

start = time.perf_counter()
gmsh.initialize()

gmsh_model_rank = 0
mesh_comm       = MPI.COMM_WORLD
rank            = MPI.COMM_WORLD.rank

if mesh_comm.rank == gmsh_model_rank:
    membrane = gmsh.model.occ.addDisk(0, 0, 0, R, R)
    gmsh.model.occ.synchronize()

    gdim = 1  # 2-D filled disc
    gmsh.model.addPhysicalGroup(gdim, [membrane], 1)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
    gmsh.model.mesh.generate(gdim)
    gmsh.model.mesh.setOrder(2)

mesh_data = gmshio.model_to_mesh(
    gmsh.model, mesh_comm, gmsh_model_rank, gdim=2
)
msh = mesh_data.mesh
msh.name = "stationary_disc"

with XDMFFile(MPI.COMM_WORLD, "circle_stationary.xdmf", "w") as xdmf:
    xdmf.write_mesh(msh)

msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
gmsh.finalize()

print(f"Mesh: {msh.topology.index_map(msh.topology.dim).size_global} cells")


# ===========================================================================
# Function spaces
# ===========================================================================

P1 = element("Lagrange", msh.basix_cell(), 2)

# Mixed space for Meinhardt species  (a1=activator, a3=local inhibitor)
ME = functionspace(msh, mixed_element([P1, P1]))

# Scalar space for output / se
Q = functionspace(msh, P1)


# ===========================================================================
# Species functions
# ===========================================================================

q, v   = ufl.TestFunctions(ME)
u      = Function(ME)   # current  (a1, a3)
u0     = Function(ME)   # previous (a1, a3)

u1, u2   = ufl.split(u)    # u1=a1, u2=a3
u10, u20 = ufl.split(u0)

# a2 — global inhibitor (scalar Constant, updated each step)
a2_scalar = float(a2_0)
a2_const  = Constant(msh, PETSc.ScalarType(a2_scalar))

# se — signalling field  (Function so it works in UFL)
se_func = Function(Q, name="se")

_rng_global = np.random.default_rng(ic_seed + 1)

def update_se(domain_area: float) -> None:
    """Evaluate se at all DOF coordinates and store in se_func."""
    if eta_s == 0.0 and eta_n == 0.0:
        se_func.x.array[:] = r1
    else:
        coords = Q.tabulate_dof_coordinates()
        sx, sy = signal_source
        dx_s = coords[:, 0] - sx
        dy_s = coords[:, 1] - sy
        Hx2  = dx_s**2 + dy_s**2 + 1e-14
        chemotactic = 1.0 + eta_s * domain_area / Hx2
        if eta_n != 0.0:
            noise = 1.0 + eta_n * _rng_global.uniform(-1.0, 1.0, size=Hx2.shape)
        else:
            noise = 1.0
        se_func.x.array[:] = r1 * chemotactic * noise
    se_func.x.scatter_forward()


# ------------------------------------------------------------------
# Initial conditions
# ------------------------------------------------------------------
rng_ic = np.random.default_rng(ic_seed)
V0, dofs  = ME.sub(0).collapse()
V1, dofs1 = ME.sub(1).collapse()

u.x.array[dofs]  = a1_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs)))
u.x.array[dofs1] = a3_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs1)))
u.x.scatter_forward()

# Domain area (constant for stationary mesh)
domain_area = msh.comm.allreduce(
    assemble_scalar(form(Constant(msh, default_real_type(1.0)) * dx)),
    op=MPI.SUM,
)
print(f"Domain area: {domain_area:.6f}")

update_se(domain_area)


# ===========================================================================
# Variational formulation — Meinhardt 3-variable (stationary mesh)
#
#  ∂a1/∂t − d1 Δa1 = γ [ se·(a1²/a2 + k1)/((s3+a3)(1+s1·a1²)) − r1·a1 ]
#  ∂a3/∂t − d3 Δa3 = γ [ k2·a1 − r3·a3 ]
#
# Implicit Euler in time, standard Galerkin.
# ===========================================================================

k = dt

F = (
    # ── activator a1 ──────────────────────────────────────────────────────
      ((u1 - u10) / k) * q * dx
    + d1 * inner(grad(u1), grad(q)) * dx
    - gamma * (
          se_func * (u1**2 / (a2_const + 1e-14) + k1)
          / ((s3 + u2) * (1.0 + s1 * u1**2))
          - r1 * u1
      ) * q * dx
    # ── local inhibitor a3 ────────────────────────────────────────────────
    + ((u2 - u20) / k) * v * dx
    + d3 * inner(grad(u2), grad(v)) * dx
    - gamma * (k2 * u1 - r3 * u2) * v * dx
)

use_superlu = PETSc.IntType == np.int64
sys_petsc = PETSc.Sys()
if sys_petsc.hasExternalPackage("mumps") and not use_superlu:
    linear_solver = "mumps"
elif sys_petsc.hasExternalPackage("superlu_dist"):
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

problem = NonlinearProblem(
    F, u, petsc_options_prefix="demo_meinhardt_stat_", petsc_options=petsc_options
)


# ===========================================================================
# Time-stepping setup
# ===========================================================================

t = 0.0
T = (
    ci_steps * dt
    if ("CI" in os.environ or "GITHUB_ACTIONS" in os.environ)
    else max_steps * dt
)

save_path = output_dir
os.makedirs(save_path, exist_ok=True)

# Output functions
u1_out = Function(V0, name="a1_activator")
u3_out = Function(V1, name="a3_local_inhibitor")

def sync_output_functions() -> None:
    u1_out.x.array[:] = u.x.array[dofs]
    u3_out.x.array[:] = u.x.array[dofs1]
    u1_out.x.scatter_forward()
    u3_out.x.scatter_forward()

vtk = VTKFile(MPI.COMM_WORLD, os.path.join(save_path, "fields.pvd"), "w")
sync_output_functions()
vtk.write_mesh(msh, t)
vtk.write_function([u1_out, u3_out], t)

filea2 = open(os.path.join(save_path, 'a2.dat'),   'w')
fileL2 = open(os.path.join(save_path, 'L2.dat'),   'w')
filea1 = open(os.path.join(save_path, 'a1_mean.dat'), 'w')


# ===========================================================================
# Initialise state
# ===========================================================================

z, inc = 0, 0

u0.x.array[:] = u.x.array

t_array   = [t]
a2_array  = [a2_scalar]
a1m_array = [float(domain_average(msh, u1))]
L2_array  = []

filea2.write(f"{t}\t{a2_scalar}\n")
filea1.write(f"{t}\t{a1m_array[0]}\n")

stop_criteria = "successful simulation"


# ===========================================================================
# Time-stepping loop
# ===========================================================================

while t < T:
    t += dt

    # ------------------------------------------------------------------
    # Update se (stationary mesh: domain_area is fixed, but noise varies)
    # ------------------------------------------------------------------
    update_se(domain_area)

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
        print("=" * 50)
        stop_criteria = f"{type(e).__name__}: {e}"
        break

    # ------------------------------------------------------------------
    # Update a2 (global inhibitor ODE) — Forward Euler with new â1
    # a2^{m+1} = (a2^m + γ·τ·r2·â1^{m+1}) / (1 + γ·τ·r2)
    # ------------------------------------------------------------------
    a1_mean   = domain_average(msh, u1)
    coeff     = gamma * dt * r2
    a2_scalar = (a2_scalar + coeff * a1_mean) / (1.0 + coeff)
    a2_const.value = np.array(a2_scalar, dtype=PETSc.ScalarType)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    inc += 1
    l2_norm = np.linalg.norm(u.x.array[dofs] - u0.x.array[dofs]) / dt
    L2_array.append(l2_norm)

    # ------------------------------------------------------------------
    # Update state
    # ------------------------------------------------------------------
    u0.x.array[:] = u.x.array

    t_array.append(t)
    a2_array.append(a2_scalar)
    a1m_array.append(a1_mean)

    fileL2.write(f"{t}\t{l2_norm}\n")
    filea2.write(f"{t}\t{a2_scalar}\n")
    filea1.write(f"{t}\t{a1_mean}\n")

    # ------------------------------------------------------------------
    # Check L2 convergence (optional early stop)
    # ------------------------------------------------------------------
    if l2_norm < norm_stop:
        print(f"L2 norm {l2_norm:.2e} < norm_stop {norm_stop:.2e} — stopping early.")
        stop_criteria = f"L2 norm converged: {l2_norm:.2e}"
        break

    # ------------------------------------------------------------------
    # Periodic VTK output
    # ------------------------------------------------------------------
    if int(inc / impresion - 1) == z:
        sync_output_functions()
        vtk.write_mesh(msh, t)
        vtk.write_function([u1_out, u3_out], t)
        z += 1

        print("=" * 40)
        print(f"{'Step':<20} {int(t / dt)},  Iterations: {num_iterations}")
        print(f"{'a1_mean:':<20} {a1_mean:.6f}")
        print(f"{'a2 (global inh.):':<20} {a2_scalar:.6f}")
        print(f"{'L2 norm:':<20} {l2_norm:.4e}")
        print("=" * 40)


# ===========================================================================
# Close files
# ===========================================================================

vtk.close()
fileL2.close()
filea2.close()
filea1.close()

print(f"Final L2 norm: {l2_norm:.6e}")


# ===========================================================================
# Post-processing plots
# ===========================================================================

plt.rc('text', usetex=False)
plt.rc('font', family='serif')

# -- a2 (global inhibitor) vs Time --
plt.figure()
plt.plot(t_array, a2_array, linewidth=2.5, color='steelblue')
plt.xlabel('$t$', fontsize=16)
plt.ylabel('$a_2$ (global inhibitor)', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, 'a2_global.png'))
plt.close()

# -- a1 mean vs Time --
plt.figure()
plt.plot(t_array, a1m_array, linewidth=2.5, color='darkorange')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\langle a_1 \rangle$', fontsize=16)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.savefig(os.path.join(save_path, 'a1_mean.png'))
plt.close()

# -- L2 norm vs Time --
plt.figure()
plt.plot(t_array[1:], L2_array, linewidth=2.5, color='purple')
plt.xlabel('$t$', fontsize=16)
plt.ylabel(r'$\|\partial_t a_1\|_{L^2}$ (approx)', fontsize=16)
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
    final_a2=a2_array[-1],
    simulation_time=simulation_time,
)
