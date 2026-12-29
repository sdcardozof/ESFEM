"""
ESFEM Simulation — Meinhardt 3-Variable Cell with an Elastic Nucleus
=====================================================================
Author  : Sergio Cardozo
Date    : December 29, 2026
Version : 1.0  (membrane + nucleus coupled by linear springs)

Extends Meinhardt_v3.py (same membrane, RDS and area constraint) with a nucleus:
a second, smaller closed curve Γ_N(t) inside the membrane Γ(t), connected to it
by linear (Hookean) springs. See docs/math/nucleus_model.md for the derivation.

Geometry and springs
--------------------
The nucleus mesh is a copy of the membrane mesh scaled by r_N, so membrane node i
and nucleus node i start on the same ray from the centre. Each such pair is joined
by a spring ("spoke") of rest length L0 = R − r_N:

    d_i = X_i − Y_i,   ℓ_i = |d_i|,   e_i = d_i / ℓ_i,   s_i = ℓ_i − L0  (stretch)

    membrane force density   f_M(X_i) = −k_c s_i e_i
    nucleus force density    f_N(Y_i) = +k_c s_i e_i · w_M,i / w_N,i

w_M,i, w_N,i are the lumped arclength weights ∫φ_i ds of node i on each curve, so
the total force on the nucleus is exactly minus the total force on the membrane
(action–reaction), although the nucleus is shorter.

Laws of motion (BGN parametric scheme, as in Meinhardt_v3.py)
-------------------------------------------------------------
    membrane :        V   = kp·a1 − ks H   + kb(Δ_Γ H − ½H³)       + λ   + f_M·ν
    nucleus  :  ω_N · V_N =      − ks_N H_N + kb_N(Δ_Γ H_N − ½H_N³) + λ_N + f_N·ν_N

λ and λ_N enforce |Ω(t)| = |Ω(0)| and |Ω_N(t)| = |Ω_N(0)| exactly (Newton, two-RHS
trick). Spring forces are explicit (evaluated at step m); stable for
τ·k_c ≲ 1 and τ·k_c / (ω_N r_N) ≲ 1. Only the normal components of the spring
forces move the curves; tangential components are not represented (the BGN scheme
has no tangential force), so the springs cannot transmit torque.

RDS (a1, a2, a3) lives on the membrane only and is identical to Meinhardt_v3.py.
With k_c = 0 the membrane reproduces Meinhardt_v3.py exactly.

Outputs (in output_dir)
-----------------------
* fields.pvd          membrane: a1, a3, H, spring stretch      (ParaView)
* nucleus.pvd         nucleus : H_N                            (ParaView)
* snapshots/*.npz     exact node positions + a1 for both curves (for animation)
* Area.dat, Lamb.dat, a2.dat, Mesh.dat   as Meinhardt_v3.py
* Nucleus.dat         t, A_N, λ_N, membrane centroid (x,y), nucleus centroid (x,y),
                      stretch mean/min/max, min gap, nucleus h_max/h_min, max|H_N|
* simulation_log.txt

Usage
-----
    MEINHARDT_PARAMS=params_nucleus python3 Meinhardt_nucleus.py
"""

import importlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np  # type: ignore
from mpi4py import MPI  # type: ignore
from petsc4py import PETSc  # type: ignore

import basix.ufl  # type: ignore
import ufl  # type: ignore
from basix.ufl import element, mixed_element  # type: ignore
from dolfinx import default_real_type  # type: ignore
from dolfinx import mesh as dmesh  # type: ignore
from dolfinx.fem import (  # type: ignore
    Constant, Expression, Function, assemble_scalar, extract_function_spaces,
    form, functionspace,
)
from dolfinx.fem.petsc import (  # type: ignore
    NonlinearProblem, assemble_matrix, assemble_vector, create_vector,
)
from dolfinx.io import VTKFile, gmsh as gmshio  # type: ignore
from matplotlib.path import Path as MplPath  # type: ignore
from scipy.spatial import cKDTree  # type: ignore
from ufl import div, dot, grad, inner  # type: ignore

import gmsh  # type: ignore


# ===========================================================================
# Parameters
# ===========================================================================

def load_params_module():
    """Load parameters from the module named by $MEINHARDT_PARAMS."""
    src = os.environ.get("MEINHARDT_PARAMS", "params_nucleus")
    if src.endswith(".py"):
        src = Path(src).stem
    return importlib.import_module(src)


P = load_params_module()
dt, max_steps, impresion = P.dt, P.max_steps, P.impresion
R, h = P.R, P.h
gamma, k1, k2, s1, s3, r1, r2, r3 = P.gamma, P.k1, P.k2, P.s1, P.s3, P.r1, P.r2, P.r3
d1, d3 = P.d1, P.d3
eta_s, eta_n, signal_source = P.eta_s, P.eta_n, P.signal_source
a1_0, a2_0, a3_0 = P.a1_0, P.a2_0, P.a3_0
ic_amplitude, ic_seed = P.ic_amplitude, P.ic_seed
kp, ks, kb, lamb_0 = P.kp, P.ks, P.kb, P.lamb_0
area_min, area_max = P.area_min, P.area_max
output_dir = P.output_dir

# Nucleus / spring parameters
r_N       = P.r_N          # nucleus radius
k_c       = P.k_c          # spring stiffness (force per membrane length per unit stretch)
ks_N      = P.ks_N         # nucleus tension
kb_N      = P.kb_N         # nucleus bending
omega_N   = P.omega_N      # nucleus drag relative to membrane (ω = 1)
L0        = R - r_N        # spring rest length
stop_on_contact = getattr(P, "stop_on_contact", True)
# Stop when the membrane centroid gets this close to the signal source (only if eta_s > 0):
# se ∝ 1/Hx² is singular at the source.
source_reach = getattr(P, "source_reach", 1.5)
# Signal source mode:
#   "fixed"    — source at the fixed point signal_source (default)
#   "relative" — source at distance signal_distance from the membrane centroid in direction
#                signal_angle (degrees); at t >= switch_time the direction becomes
#                switch_angle. Keeps the stimulus strength constant while the cell travels
#                far (re-orientation experiments).
signal_mode     = getattr(P, "signal_mode", "fixed")
signal_distance = getattr(P, "signal_distance", 6.0)
signal_angle    = getattr(P, "signal_angle", 0.0)
switch_time     = getattr(P, "switch_time", None)
switch_angle    = getattr(P, "switch_angle", None)

os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "snapshots"), exist_ok=True)


# ===========================================================================
# Helpers
# ===========================================================================

def order_elements(dof: np.ndarray) -> np.ndarray:
    """Rows of the geometry dofmap ([v0, v1, mid]) reordered to follow the loop."""
    nxt = {row[0]: k for k, row in enumerate(dof)}
    order = [0]
    for _ in range(len(dof) - 1):
        order.append(nxt[dof[order[-1], 1]])
    return dof[order]


def shoelace(dofs_ordered: np.ndarray, xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Signed-area magnitude and centroid of the polygon v0 → mid → v1 → …"""
    loop = dofs_ordered[:, [0, 2]].ravel()       # v0, mid of each element in loop order
    # relative to a reference point: translation-invariant, no roundoff far from the origin
    ref = xy[loop].mean(axis=0)
    p = xy[loop] - ref
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    a = 0.5 * cross.sum()
    c = ref + ((p + q) * cross[:, None]).sum(axis=0) / (6.0 * a)
    return abs(a), c


def element_lengths(dofmap: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Length of each P2 element as the polyline v0 → mid → v1."""
    return (np.linalg.norm(xy[dofmap[:, 2]] - xy[dofmap[:, 0]], axis=1)
            + np.linalg.norm(xy[dofmap[:, 1]] - xy[dofmap[:, 2]], axis=1))


class Curve:
    """A closed evolving curve with the BGN geometry problem and exact area constraint.

    Solves for (X^{m+1}, H^{m+1}):
        ω (X^{m+1} − X^m)/τ · ν φ + ks H φ + kb ∇H·∇φ − ½ kb (H^m)² H φ
            = source φ + (f · ν) φ + λ φ
        H ν · ξ − ∇X : ∇ξ = 0
    with λ chosen by Newton so that the enclosed area equals its initial value.
    """

    def __init__(self, msh: dmesh.Mesh, ks_: float, kb_: float, omega: float,
                 source=None, label: str = "curve") -> None:
        self.mesh, self.label = msh, label
        P2s = element("Lagrange", msh.basix_cell(), 2)
        P2v = element("Lagrange", msh.basix_cell(), 2, shape=(msh.geometry.dim,))
        self.V = functionspace(msh, P2v)
        self.Q = functionspace(msh, P2s)
        self.MEx = functionspace(msh, mixed_element([P2v, P2s]))
        x = msh.geometry.x
        assert np.allclose(x, self.V.tabulate_dof_coordinates(), atol=1e-13)
        assert np.allclose(x, self.Q.tabulate_dof_coordinates(), atol=1e-13)

        # Orientation: one global sign fixed at t = 0 (curve centred at the origin)
        n = ufl.CellNormal(msh)
        xc = ufl.SpatialCoordinate(msh)
        dxm = ufl.Measure("dx", domain=msh)
        self.dx = dxm
        L = assemble_scalar(form(Constant(msh, 1.0) * dxm))
        S = assemble_scalar(form(ufl.sign(ufl.dot(n, xc / ufl.sqrt(dot(xc, xc)))) * dxm))
        assert abs(abs(S) - L) < 1e-8 * L, f"{label}: normals not consistently oriented"
        self.nu = Constant(msh, PETSc.ScalarType(np.sign(S))) * n

        self.X0 = Function(self.V)        # positions at step m
        self.X0.interpolate(lambda p: np.vstack((p[0], p[1])))
        self.H0 = Function(self.Q)        # curvature at step m
        self.H0.interpolate(Expression(div(self.nu), self.Q.element.interpolation_points))
        self.f = Function(self.V)         # external (spring) force density

        Xh, Hh = ufl.TrialFunctions(self.MEx)
        Xi, phi = ufl.TestFunctions(self.MEx)
        k = dt
        a = (omega * inner(Xh / k, phi * self.nu) * dxm
             + ks_ * inner(Hh, phi) * dxm
             + kb_ * inner(grad(Hh), grad(phi)) * dxm
             - 0.5 * kb_ * self.H0**2 * Hh * phi * dxm
             + inner(Hh * self.nu, Xi) * dxm
             - inner(grad(Xh), grad(Xi)) * dxm)
        Lf = (omega * dot(self.X0 / k, phi * self.nu) * dxm
              + dot(self.f, self.nu) * phi * dxm)
        if source is not None:
            Lf = Lf + source * phi * dxm
        self.a, self.Lf, self.Lb = form(a), form(Lf), form(phi * dxm)

        self.A = assemble_matrix(self.a)
        self.A.assemble()
        self.ksp = PETSc.KSP().create(msh.comm)
        self.ksp.setOperators(self.A)
        self.ksp.setType(PETSc.KSP.Type.PREONLY)
        self.ksp.getPC().setType(PETSc.PC.Type.LU)
        self.bf = create_vector(extract_function_spaces(self.Lf))
        self.bb = create_vector(extract_function_spaces(self.Lb))
        self.Xf, self.Xb, self.X = Function(self.MEx), Function(self.MEx), Function(self.MEx)
        self.tmp_f, self.tmp_b = Function(self.V), Function(self.V)

        self.dofs_ordered = order_elements(msh.geometry.dofmap)
        self.A_T, _ = shoelace(self.dofs_ordered, x[:, :2])
        self.weights_form = form(ufl.TestFunction(self.Q) * dxm)
        # Pre-allocated: petsc assemble_vector(form) without a target allocates a new PETSc
        # Vec on every call that is never freed (~10 KB/call -> OOM in long runs).
        self.bw = create_vector(extract_function_spaces(self.weights_form))
        self.length_form = form(Constant(msh, 1.0) * dxm)

    # -- geometry queries ---------------------------------------------------
    @property
    def xy(self) -> np.ndarray:
        return self.mesh.geometry.x[:, :2]

    def area_centroid(self) -> tuple[float, np.ndarray]:
        return shoelace(self.dofs_ordered, self.xy)

    def lumped_weights(self) -> np.ndarray:
        """∫ φ_i ds for every node i (node order = geometry order)."""
        with self.bw.localForm() as loc:
            loc.set(0.0)
        assemble_vector(self.bw, self.weights_form)
        return self.bw.array.copy()

    def loop_nodes(self) -> np.ndarray:
        return self.dofs_ordered[:, [0, 2]].ravel()

    # -- one time step ------------------------------------------------------
    def step(self, lam0: float) -> float:
        """Advance the curve one step; return the area multiplier λ."""
        self.A.zeroEntries()
        assemble_matrix(self.A, self.a)
        self.A.assemble()
        self.ksp.setOperators(self.A)
        for b, L, X in ((self.bf, self.Lf, self.Xf), (self.bb, self.Lb, self.Xb)):
            with b.localForm() as loc:
                loc.set(0.0)
            assemble_vector(b, L)
            self.ksp.solve(b, X.x.petsc_vec)
        self.tmp_f.interpolate(self.Xf.sub(0))
        self.tmp_b.interpolate(self.Xb.sub(0))
        xf, xb = self.tmp_f.x.array.copy(), self.tmp_b.x.array.copy()

        def area_of(lam: float) -> float:
            return shoelace(self.dofs_ordered, (xf + lam * xb).reshape(-1, 2))[0]

        lam = lam0
        for _ in range(20):
            F0 = area_of(lam) - self.A_T
            # A(λ) is exactly quadratic in λ: a central difference is exact for any step
            d = 1e-2 * (1.0 + abs(lam))
            dF = (area_of(lam + d) - area_of(lam - d)) / (2.0 * d)
            dlam = -F0 / dF
            lam += dlam
            if abs(dlam) < 1e-12 * (1.0 + abs(lam)):
                break

        self.X.x.array[:] = self.Xf.x.array + lam * self.Xb.x.array
        self.tmp_f.interpolate(self.X.sub(0))
        self.H0.interpolate(self.X.sub(1))
        self.mesh.geometry.x[:, :2] = self.tmp_f.x.array.reshape(-1, 2)
        self.X0.x.array[:] = self.tmp_f.x.array
        return lam


# ===========================================================================
# Meshes: membrane from gmsh, nucleus = scaled copy (1:1 node pairing)
# ===========================================================================

start = time.perf_counter()
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
disk = gmsh.model.occ.addDisk(0, 0, 0, R, R)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(1, [disk], 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
gmsh.model.mesh.generate(1)
gmsh.model.mesh.setOrder(2)
mem_mesh = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh
gmsh.finalize()

# The nucleus needs its OWN ufl.Mesh domain: sharing the membrane's would make
# membrane forms silently integrate over the nucleus.
nuc_mesh = dmesh.create_mesh(
    MPI.COMM_WORLD, mem_mesh.geometry.dofmap.astype(np.int64),
    ufl.Mesh(basix.ufl.element("Lagrange", "interval", 2, shape=(2,))),
    mem_mesh.geometry.x[:, :2] * (r_N / R))
pair = np.asarray(nuc_mesh.geometry.input_global_indices)   # nucleus node i ↔ membrane node pair[i]
assert np.allclose(nuc_mesh.geometry.x[:, :2], (r_N / R) * mem_mesh.geometry.x[pair, :2])
inv_pair = np.empty_like(pair)
inv_pair[pair] = np.arange(len(pair))                       # membrane node j ↔ nucleus node inv_pair[j]


# ===========================================================================
# Reaction–diffusion on the membrane (identical to Meinhardt_v3.py)
# ===========================================================================

P2s = element("Lagrange", mem_mesh.basix_cell(), 2)
ME = functionspace(mem_mesh, mixed_element([P2s, P2s]))
q, v = ufl.TestFunctions(ME)
u, u0 = Function(ME), Function(ME)
u1, u2 = ufl.split(u)
u10, u20 = ufl.split(u0)
V0, dofs = ME.sub(0).collapse()
V1, dofs1 = ME.sub(1).collapse()
rng_ic = np.random.default_rng(ic_seed)
u.x.array[dofs] = a1_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs)))
u.x.array[dofs1] = a3_0 * (1.0 + rng_ic.uniform(-ic_amplitude, ic_amplitude, len(dofs1)))
u.x.scatter_forward()
u0.x.array[:] = u.x.array

a2_scalar = float(a2_0)
a2_const = Constant(mem_mesh, PETSc.ScalarType(a2_scalar))

membrane = Curve(mem_mesh, ks, kb, 1.0, source=kp * u10, label="membrane")
nucleus = Curve(nuc_mesh, ks_N, kb_N, omega_N, source=None, label="nucleus")
dxM = membrane.dx

se_func = Function(membrane.Q, name="se")
_rng_global = np.random.default_rng(ic_seed + 1)


current_source = np.asarray(signal_source, dtype=float)


def signal_direction(t: float) -> float:
    """Direction of the signal (degrees) in "relative" mode at time t."""
    if switch_time is not None and switch_angle is not None and t >= switch_time:
        return float(switch_angle)
    return float(signal_angle)


def update_source(t: float) -> None:
    """Position the signal source for time t (moves with the cell in "relative" mode)."""
    global current_source
    if signal_mode == "relative":
        th = np.radians(signal_direction(t))
        c = membrane.area_centroid()[1]
        current_source = c + signal_distance * np.array([np.cos(th), np.sin(th)])
    else:
        current_source = np.asarray(signal_source, dtype=float)


def update_se(membrane_length: float) -> None:
    """Signalling parameter se (Eq. 3.10); se = r1 for spontaneous migration."""
    if eta_s == 0.0 and eta_n == 0.0:
        se_func.x.array[:] = r1
    else:
        c = membrane.Q.tabulate_dof_coordinates()
        Hx2 = (c[:, 0] - current_source[0])**2 + (c[:, 1] - current_source[1])**2 + 1e-14
        noise = 1.0 + eta_n * _rng_global.uniform(-1.0, 1.0, size=Hx2.shape) if eta_n else 1.0
        se_func.x.array[:] = r1 * (1.0 + eta_s * membrane_length / Hx2) * noise
    se_func.x.scatter_forward()


update_source(0.0)
update_se(assemble_scalar(membrane.length_form))

F = (((u1 - u10) / dt) * q * dxM
     + d1 * inner(grad(u1), grad(q)) * dxM
     - gamma * (se_func * (u1**2 / (a2_const + 1e-14) + k1)
                / ((s3 + u2) * (1.0 + s1 * u1**2)) - r1 * u1) * q * dxM
     + ((u2 - u20) / dt) * v * dxM
     + d3 * inner(grad(u2), grad(v)) * dxM
     - gamma * (k2 * u1 - r3 * u2) * v * dxM)
sys_ = PETSc.Sys()
solver_type = ("mumps" if sys_.hasExternalPackage("mumps") and PETSc.IntType != np.int64
               else "superlu_dist" if sys_.hasExternalPackage("superlu_dist") else "petsc")
problem = NonlinearProblem(F, u, petsc_options_prefix="meinhardt_nuc_", petsc_options={
    "snes_type": "newtonls", "snes_linesearch_type": "none",
    "snes_stol": np.sqrt(np.finfo(default_real_type).eps) * 1e-2,
    "snes_atol": 0, "snes_rtol": 0, "ksp_type": "preonly", "pc_type": "lu",
    "pc_factor_mat_solver_type": solver_type})
a1_int_form = form(u1 * dxM)


# ===========================================================================
# Springs
# ===========================================================================

def spring_forces() -> np.ndarray:
    """Set membrane.f and nucleus.f from current positions; return stretch s_i (membrane order)."""
    X = membrane.xy
    Y = nucleus.xy[inv_pair]                 # nucleus partner of each membrane node
    d = X - Y
    ell = np.linalg.norm(d, axis=1)
    e = d / ell[:, None]
    s = ell - L0
    fM = -k_c * s[:, None] * e               # on membrane node j
    wM = membrane.lumped_weights()
    wN = nucleus.lumped_weights()
    fN = np.empty_like(fM)
    fN[inv_pair] = -fM * (wM / wN[inv_pair])[:, None]   # equal & opposite total force
    membrane.f.x.array[:] = fM.ravel()
    nucleus.f.x.array[:] = fN.ravel()
    return s


def contact_check() -> tuple[float, bool]:
    """Minimum membrane–nucleus gap, and whether the nucleus is fully inside."""
    loop = membrane.loop_nodes()
    poly = MplPath(membrane.xy[loop])
    inside = bool(poly.contains_points(nucleus.xy).all())
    gap = float(cKDTree(membrane.xy).query(nucleus.xy)[0].min())
    return gap, inside


# ===========================================================================
# Output
# ===========================================================================

a1_out = Function(V0, name="a1_activator")
a3_out = Function(V1, name="a3_local_inhibitor")
H_out = Function(membrane.Q, name="H")
s_out = Function(membrane.Q, name="spring_stretch")
HN_out = Function(nucleus.Q, name="H_nucleus")
a1_nodes = Function(membrane.Q)

vtk_m = VTKFile(MPI.COMM_WORLD, os.path.join(output_dir, "fields.pvd"), "w")
vtk_n = VTKFile(MPI.COMM_WORLD, os.path.join(output_dir, "nucleus.pvd"), "w")
files = {k: open(os.path.join(output_dir, f"{k}.dat"), "w")
         for k in ("Area", "Lamb", "a2", "Mesh", "Nucleus", "Signal")}
files["Signal"].write("# t source_x source_y direction_deg\n")
files["Nucleus"].write("# t A_N lambda_N xM yM xN yN stretch_mean stretch_min "
                       "stretch_max gap_min hN_ratio maxH_N\n")
snap_id = 0


def write_output(t: float, s: np.ndarray) -> None:
    global snap_id
    a1_out.x.array[:] = u.x.array[dofs]
    a3_out.x.array[:] = u.x.array[dofs1]
    H_out.x.array[:] = membrane.H0.x.array
    s_out.x.array[:] = s
    HN_out.x.array[:] = nucleus.H0.x.array
    vtk_m.write_mesh(mem_mesh, t)
    vtk_m.write_function([a1_out, a3_out, H_out, s_out], t)
    vtk_n.write_mesh(nuc_mesh, t)
    vtk_n.write_function([HN_out], t)
    a1_nodes.interpolate(u.sub(0))
    np.savez(os.path.join(output_dir, "snapshots", f"snap_{snap_id:05d}.npz"),
             t=t, X=membrane.xy, Y=nucleus.xy, a1=a1_nodes.x.array, stretch=s,
             loop_M=membrane.loop_nodes(), loop_N=nucleus.loop_nodes(), pair=pair,
             source=current_source, eta_s=eta_s)
    snap_id += 1


def write_diagnostics(t: float, lam: float, lam_N: float, s: np.ndarray, gap: float) -> None:
    A, cM = membrane.area_centroid()
    A_N, cN = nucleus.area_centroid()
    hM = element_lengths(mem_mesh.geometry.dofmap, membrane.xy)
    hN = element_lengths(nuc_mesh.geometry.dofmap, nucleus.xy)
    files["Area"].write(f"{t}\t{A}\n")
    files["Lamb"].write(f"{t}\t{lam}\n")
    files["a2"].write(f"{t}\t{a2_scalar}\n")
    files["Mesh"].write(f"{t}\t{hM.min()}\t{hM.max()}\t{np.abs(membrane.H0.x.array).max()}\n")
    files["Nucleus"].write(
        f"{t}\t{A_N}\t{lam_N}\t{cM[0]}\t{cM[1]}\t{cN[0]}\t{cN[1]}\t{s.mean()}\t{s.min()}"
        f"\t{s.max()}\t{gap}\t{hN.max() / hN.min()}\t{np.abs(nucleus.H0.x.array).max()}\n")


# ===========================================================================
# Time loop
#   1. spring forces from step-m positions   2. membrane geometry (λ)
#   3. nucleus geometry (λ_N)                4. Meinhardt RDS on new membrane
#   5. a2 ODE                                6. checks + output
# ===========================================================================

t = 0.0
lam = float(lamb_0)
lam_N = ks_N / r_N            # warm start: tension balance of a circle of radius r_N
s = spring_forces()
gap, _ = contact_check()
write_diagnostics(t, lam, lam_N, s, gap)
write_output(t, s)
stop = "successful simulation"
print(f"membrane A0 = {membrane.A_T:.6f}, nucleus A0 = {nucleus.A_T:.6f}, "
      f"L0 = {L0}, k_c = {k_c}", flush=True)

for step in range(1, max_steps + 1):
    t = step * dt
    update_source(t)
    update_se(assemble_scalar(membrane.length_form))
    s = spring_forces()
    lam = membrane.step(lam)
    lam_N = nucleus.step(lam_N)

    try:
        problem.solve()
        assert problem.solver.getConvergedReason() > 0
    except Exception as exc:
        stop = f"RDS solver failed at t={t:.4f}: {type(exc).__name__}: {exc}"
        break
    a1_mean = assemble_scalar(a1_int_form) / assemble_scalar(membrane.length_form)
    c = gamma * dt * r2
    a2_scalar = (a2_scalar + c * a1_mean) / (1.0 + c)
    a2_const.value = np.array(a2_scalar, dtype=PETSc.ScalarType)
    u0.x.array[:] = u.x.array

    gap, inside = contact_check()
    write_diagnostics(t, lam, lam_N, s, gap)
    A = membrane.area_centroid()[0]
    if not (area_min < A < area_max):
        stop = f"membrane area {A:.3e} out of bounds at t={t:.4f}"
        break
    files["Signal"].write(f"{t}\t{current_source[0]}\t{current_source[1]}\t{signal_direction(t)}\n")
    if (eta_s > 0 and signal_mode == "fixed"
            and np.hypot(*(membrane.area_centroid()[1] - current_source)) < source_reach):
        stop = f"reached the signal source at t={t:.4f}"
        break
    if stop_on_contact and not inside:
        stop = f"nucleus left the membrane at t={t:.4f}"
        break
    if step % impresion == 0:
        write_output(t, s)
        print(f"t={t:7.3f}  A={A:.6f}  lam={lam:8.4f}  A_N={nucleus.area_centroid()[0]:.6f}"
              f"  lam_N={lam_N:8.4f}  stretch=[{s.min():+.3f},{s.max():+.3f}]  gap={gap:.3f}",
              flush=True)

if stop != "successful simulation":
    write_output(t, s)
    print(stop, flush=True)

vtk_m.close()
vtk_n.close()
for fh in files.values():
    fh.close()

with open(os.path.join(output_dir, "simulation_log.txt"), "w") as fh:
    fh.write(
        "\nSimulation Log (membrane + nucleus)\n"
        "===================================\n"
        f"Timestamp              : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"Time of Simulation (s) : {time.perf_counter() - start:.2f}\n"
        f"Stop Criteria          : {stop}\n"
        f"Final time             : {t:.4f}\n"
        f"Final Area             : {membrane.area_centroid()[0]:.6f}\n"
        f"Final Lambda           : {lam:.4f}\n"
        f"Final nucleus area     : {nucleus.area_centroid()[0]:.6f}\n"
        f"Final Lambda_N         : {lam_N:.4f}\n"
        f"Final a2 (global inh.) : {a2_scalar:.6f}\n"
        f"r_N, k_c, ks_N, kb_N, omega_N : {r_N}, {k_c}, {ks_N}, {kb_N}, {omega_N}\n"
        "===================================\n")
print("done:", stop, flush=True)
