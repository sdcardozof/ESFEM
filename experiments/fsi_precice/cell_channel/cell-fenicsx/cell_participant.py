"""Cell participant for preCICE: evolving membrane curve (FEniCSx) in an OpenFOAM flow.

Membrane (BGN scheme with exact area constraint, as in Meinhardt_v3.py / Meinhardt_nucleus.py):

    ω (X^{m+1} − X^m)/τ · ν φ + ks H φ + kb ∇H·∇φ − ½ kb (H^m)² H φ
        = kp a1 φ + (f · ν) φ + λ φ
    H ν · ξ − ∇X : ∇ξ = 0

f = σ_fluid · n is the traction of the fluid on the membrane, received from OpenFOAM through
preCICE ("Stress", on the fluid face centres, mapped consistently to the cell nodes).
Only its normal component moves the curve (the BGN scheme has no tangential mechanics);
a uniform pressure offset is absorbed by λ (area constraint).

Optionally ("active = True") the Meinhardt 3-variable RDS (Hernández-Aristizábal 2021,
Eqs. 3.8–3.10) runs on the membrane and drives protrusion through kp a1.

Sent to the fluid: "Displacement" = X(t) − X(0) at the cell nodes.

Usage (from this directory, with the fluid running in ../fluid-openfoam):
    CELL_PARAMS=params_cell python3 cell_participant.py
"""

import importlib
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np  # type: ignore
from mpi4py import MPI  # type: ignore
from petsc4py import PETSc  # type: ignore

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
from ufl import div, dot, grad, inner  # type: ignore

import gmsh  # type: ignore
import precice  # type: ignore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [cell] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("cell")

P = importlib.import_module(os.environ.get("CELL_PARAMS", "params_cell"))
R, h, dt = P.R, P.h, P.dt
omega, ks, kb = P.omega, P.ks, P.kb
active = P.active
kp = P.kp if active else 0.0
fluid_scale = getattr(P, "fluid_scale", 1.0)
# Co-moving frame: the fluid window follows the cell centroid. The cell sends only its
# deformation (displacement relative to the centroid motion) and the far-field velocity
# U_inf(t) - v_c(t) for the inlet/top/bottom patches. The frame is accelerating (a = dv_c/dt):
# the fictitious body force -rho a corresponds to a pressure p' = -rho a·(x - c), which OpenFOAM
# does not see (traction rho (a·(x - c)) ν, net force rho A a). It is neglected by default
# (include_fk = False) and its magnitude is logged.
comoving = getattr(P, "comoving", False)
U0 = getattr(P, "U0", 1.0)                        # free-stream speed (lab frame)
t_ramp = getattr(P, "t_ramp", 1.0)                # free stream ramps 0 -> U0 over [0, t_ramp]
gust = getattr(P, "gust", None)                   # (Uy, t0, t1): transverse gust to break symmetry
domain = getattr(P, "domain", (-6.0, 14.0, 4.0))  # xmin, xmax, H of the fluid window
rho_f = getattr(P, "rho", 1.0)
tau_v = getattr(P, "tau_v", 0.05)                 # smoothing time of the centroid velocity
# Explicit Froude–Krylov correction: UNSTABLE in practice (acts like a negative mass that
# OpenFOAM only compensates one window later) — keep off; its size is logged (column FK).
include_fk = getattr(P, "include_fk", False)
area_min, area_max = P.area_min, P.area_max
impresion = P.impresion
output_dir = P.output_dir
precice_config = getattr(P, "precice_config", "../precice-config.xml")
os.makedirs(os.path.join(output_dir, "snapshots"), exist_ok=True)


# ===========================================================================
# Geometry helpers (same as Meinhardt_nucleus.py)
# ===========================================================================

def order_elements(dof: np.ndarray) -> np.ndarray:
    """Rows of the geometry dofmap ([v0, v1, mid]) reordered to follow the loop."""
    nxt = {row[0]: k for k, row in enumerate(dof)}
    order = [0]
    for _ in range(len(dof) - 1):
        order.append(nxt[dof[order[-1], 1]])
    return dof[order]


def shoelace(dofs_ordered: np.ndarray, xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Area and centroid of the polygon v0 → mid → v1 → … (P2 node order)."""
    loop = dofs_ordered[:, [0, 2]].ravel()
    # relative to a reference point: translation-invariant, no roundoff far from the origin
    ref = xy[loop].mean(axis=0)
    p = xy[loop] - ref
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    a = 0.5 * cross.sum()
    c = ref + ((p + q) * cross[:, None]).sum(axis=0) / (6.0 * a)
    return abs(a), c


def element_lengths(dofmap: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(xy[dofmap[:, 2]] - xy[dofmap[:, 0]], axis=1)
            + np.linalg.norm(xy[dofmap[:, 1]] - xy[dofmap[:, 2]], axis=1))


# ===========================================================================
# Membrane curve
# ===========================================================================

class Curve:
    """Closed evolving curve: BGN geometry problem + exact area constraint (Newton on λ)."""

    def __init__(self, msh: dmesh.Mesh, ks_: float, kb_: float, omega_: float,
                 tau: Constant, source=None) -> None:
        self.mesh = msh
        P2s = element("Lagrange", msh.basix_cell(), 2)
        P2v = element("Lagrange", msh.basix_cell(), 2, shape=(msh.geometry.dim,))
        self.V = functionspace(msh, P2v)
        self.Q = functionspace(msh, P2s)
        self.MEx = functionspace(msh, mixed_element([P2v, P2s]))
        x = msh.geometry.x
        assert np.allclose(x, self.V.tabulate_dof_coordinates(), atol=1e-13)

        n = ufl.CellNormal(msh)
        xc = ufl.SpatialCoordinate(msh)
        dxm = ufl.Measure("dx", domain=msh)
        self.dx = dxm
        L = assemble_scalar(form(Constant(msh, 1.0) * dxm))
        S = assemble_scalar(form(ufl.sign(ufl.dot(n, xc / ufl.sqrt(dot(xc, xc)))) * dxm))
        assert abs(abs(S) - L) < 1e-8 * L, "normals not consistently oriented"
        self.nu = Constant(msh, PETSc.ScalarType(np.sign(S))) * n     # outward normal

        self.X0 = Function(self.V)
        self.X0.interpolate(lambda p: np.vstack((p[0], p[1])))
        self.H0 = Function(self.Q)
        self.H0.interpolate(Expression(div(self.nu), self.Q.element.interpolation_points))
        self.f = Function(self.V)          # external force density (fluid traction)

        Xh, Hh = ufl.TrialFunctions(self.MEx)
        Xi, phi = ufl.TestFunctions(self.MEx)
        a = (omega_ * inner(Xh / tau, phi * self.nu) * dxm
             + ks_ * inner(Hh, phi) * dxm
             + kb_ * inner(grad(Hh), grad(phi)) * dxm
             - 0.5 * kb_ * self.H0**2 * Hh * phi * dxm
             + inner(Hh * self.nu, Xi) * dxm
             - inner(grad(Xh), grad(Xi)) * dxm)
        Lf = (omega_ * dot(self.X0 / tau, phi * self.nu) * dxm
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
        self.bw = create_vector(extract_function_spaces(self.weights_form))
        self.length_form = form(Constant(msh, 1.0) * dxm)

    @property
    def xy(self) -> np.ndarray:
        return self.mesh.geometry.x[:, :2]

    def area_centroid(self) -> tuple[float, np.ndarray]:
        return shoelace(self.dofs_ordered, self.xy)

    def lumped_weights(self) -> np.ndarray:
        with self.bw.localForm() as loc:
            loc.set(0.0)
        assemble_vector(self.bw, self.weights_form)
        return self.bw.array.copy()

    def loop_nodes(self) -> np.ndarray:
        return self.dofs_ordered[:, [0, 2]].ravel()

    def step(self, lam0: float) -> float:
        """Advance one step; return the area multiplier λ."""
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
# Mesh
# ===========================================================================

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
disk = gmsh.model.occ.addDisk(0, 0, 0, R, R)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(1, [disk], 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
gmsh.model.mesh.generate(1)
gmsh.model.mesh.setOrder(2)
msh = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh
gmsh.finalize()

tau = Constant(msh, PETSc.ScalarType(dt))

# ===========================================================================
# Optional Meinhardt RDS (Eqs. 3.8–3.10, spontaneous migration: se = r1)
# ===========================================================================

if active:
    P2s = element("Lagrange", msh.basix_cell(), 2)
    ME = functionspace(msh, mixed_element([P2s, P2s]))
    q, v = ufl.TestFunctions(ME)
    u, u0 = Function(ME), Function(ME)
    u1, u2 = ufl.split(u)
    u10, u20 = ufl.split(u0)
    V0, dofs1 = ME.sub(0).collapse()
    V1, dofs3 = ME.sub(1).collapse()
    rng = np.random.default_rng(P.ic_seed)
    u.x.array[dofs1] = P.a1_0 * (1.0 + rng.uniform(-P.ic_amplitude, P.ic_amplitude, len(dofs1)))
    u.x.array[dofs3] = P.a3_0 * (1.0 + rng.uniform(-P.ic_amplitude, P.ic_amplitude, len(dofs3)))
    u.x.scatter_forward()
    u0.x.array[:] = u.x.array
    a2_scalar = float(P.a2_0)
    a2_const = Constant(msh, PETSc.ScalarType(a2_scalar))
    membrane = Curve(msh, ks, kb, omega, tau, source=kp * u10)
    dxM = membrane.dx
    g, r1 = P.gamma, P.r1
    F = (((u1 - u10) / tau) * q * dxM
         + P.d1 * inner(grad(u1), grad(q)) * dxM
         - g * (r1 * (u1**2 / (a2_const + 1e-14) + P.k1)
                / ((P.s3 + u2) * (1.0 + P.s1 * u1**2)) - r1 * u1) * q * dxM
         + ((u2 - u20) / tau) * v * dxM
         + P.d3 * inner(grad(u2), grad(v)) * dxM
         - g * (P.k2 * u1 - P.r3 * u2) * v * dxM)
    problem = NonlinearProblem(F, u, petsc_options_prefix="cell_rds_", petsc_options={
        "snes_type": "newtonls", "snes_linesearch_type": "none",
        "snes_stol": np.sqrt(np.finfo(default_real_type).eps) * 1e-2,
        "snes_atol": 0, "snes_rtol": 0, "ksp_type": "preonly", "pc_type": "lu"})
    a1_int_form = form(u1 * dxM)
    a1_nodes = Function(membrane.Q)
else:
    membrane = Curve(msh, ks, kb, omega, tau, source=None)

lam = P.lamb_0


# ===========================================================================
# preCICE
# ===========================================================================

participant = precice.Participant("Cell", precice_config, 0, 1)
xy0 = membrane.xy.copy()
vertex_ids = participant.set_mesh_vertices("Cell-Mesh", xy0)
c0 = shoelace(order_elements(msh.geometry.dofmap), xy0)[1]
if comoving:
    xmin, xmax, Hh = domain
    sx = np.linspace(xmin, xmax, int((xmax - xmin) / 0.1) + 1)
    sy = np.linspace(-Hh, Hh, int(2 * Hh / 0.1) + 1)
    ff_xy = np.vstack([np.column_stack((np.full_like(sy, xmin), sy)),
                       np.column_stack((sx, np.full_like(sx, Hh))),
                       np.column_stack((sx, np.full_like(sx, -Hh)))])
    ff_ids = participant.set_mesh_vertices("Farfield-Mesh", ff_xy)


def free_stream(time: float) -> np.ndarray:
    """Lab-frame free-stream velocity: ramp to U0, plus an optional transverse gust."""
    u_inf = np.array([U0 * min(1.0, time / t_ramp) if t_ramp > 0 else U0, 0.0])
    if gust is not None and gust[1] <= time <= gust[2]:
        u_inf[1] = gust[0] * np.sin(np.pi * (time - gust[1]) / (gust[2] - gust[1]))**2
    return u_inf


if participant.requires_initial_data():
    participant.write_data("Cell-Mesh", "Displacement", vertex_ids, np.zeros_like(xy0))
    if comoving:
        participant.write_data("Farfield-Mesh", "Velocity", ff_ids,
                               np.tile(free_stream(0.0), (len(ff_xy), 1)))
participant.initialize()
log.info("Cell-Mesh: %d nodes, A0 = %.6f, active = %s, ω = %g, ks = %g, kb = %g, comoving = %s",
         len(xy0), membrane.A_T, active, omega, ks, kb, comoving)


# ===========================================================================
# Output
# ===========================================================================

H_out = Function(membrane.Q, name="H")
fn_out = Function(membrane.Q, name="fluid_normal_traction")
vtk = VTKFile(MPI.COMM_WORLD, os.path.join(output_dir, "cell.pvd"), "w")
dat = open(os.path.join(output_dir, "Cell.dat"), "w")
dat.write("# t area lambda xc yc Fx Fy maxH h_ratio a2 vcx vcy Uinf_x Uinf_y FK\n")
snap_id = 0


def normals_at_nodes() -> np.ndarray:
    """Outward unit normal at every node from the loop polygon (central differences)."""
    loop = membrane.loop_nodes()
    p = membrane.xy[loop]
    t_ = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    nrm = np.column_stack((t_[:, 1], -t_[:, 0]))
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    c = membrane.area_centroid()[1]
    if np.mean(np.sum((p - c) * nrm, axis=1)) < 0:
        nrm = -nrm
    out = np.empty_like(membrane.xy)
    out[loop] = nrm
    return out


def write_output(t: float, stress: np.ndarray) -> None:
    global snap_id
    fn = np.sum(stress * normals_at_nodes(), axis=1)
    H_out.x.array[:] = membrane.H0.x.array
    fn_out.x.array[:] = fn
    vtk.write_mesh(msh, t)
    vtk.write_function([H_out, fn_out], t)
    extra = {}
    if active:
        a1_nodes.interpolate(u.sub(0))
        extra["a1"] = a1_nodes.x.array.copy()
    np.savez(os.path.join(output_dir, "snapshots", f"snap_{snap_id:05d}.npz"),
             t=t, X=membrane.xy, loop=membrane.loop_nodes(), stress=stress, fn=fn, **extra)
    snap_id += 1


# ===========================================================================
# Time loop (driven by preCICE)
# ===========================================================================

t, step = 0.0, 0
start = time.perf_counter()
stop = "successful simulation"
stress = np.zeros_like(xy0)
write_output(t, stress)

def save_state() -> dict:
    st = dict(x=msh.geometry.x.copy(), X0=membrane.X0.x.array.copy(),
              H0=membrane.H0.x.array.copy(), lam=lam, t=t, step=step,
              v_c=v_c.copy(), c_prev=c_prev.copy(), a_frame=a_frame.copy())
    if active:
        st.update(u=u.x.array.copy(), u0=u0.x.array.copy(), a2=a2_scalar)
    return st


def load_state(st: dict) -> None:
    global lam, t, step, a2_scalar, v_c, c_prev, a_frame
    v_c, c_prev, a_frame = st["v_c"].copy(), st["c_prev"].copy(), st["a_frame"].copy()
    msh.geometry.x[:] = st["x"]
    membrane.X0.x.array[:] = st["X0"]
    membrane.H0.x.array[:] = st["H0"]
    lam, t, step = st["lam"], st["t"], st["step"]
    if active:
        u.x.array[:] = st["u"]
        u0.x.array[:] = st["u0"]
        a2_scalar = st["a2"]
        a2_const.value = np.array(a2_scalar, dtype=PETSc.ScalarType)


checkpoint = None
n_iter, n_windows = 0, 0
v_c = np.zeros(2)            # smoothed centroid velocity
a_frame = np.zeros(2)        # frame acceleration (explicit, from the previous sub-step)
c_prev = c0.copy()
FK_max = 0.0
while participant.is_coupling_ongoing():
    if participant.requires_writing_checkpoint():      # start of a time window (implicit coupling)
        checkpoint = save_state()
    dt_step = min(dt, participant.get_max_time_step_size())
    tau.value = dt_step
    stress = participant.read_data("Cell-Mesh", "Stress", vertex_ids, dt_step)
    f_tot = fluid_scale * stress
    if comoving and include_fk:
        c_cur = membrane.area_centroid()[1]
        f_tot = f_tot + rho_f * ((membrane.xy - c_cur) @ a_frame)[:, None] * normals_at_nodes()
    membrane.f.x.array[:] = f_tot.ravel()

    lam = membrane.step(lam)
    if active:
        try:
            problem.solve()
            assert problem.solver.getConvergedReason() > 0
        except Exception as exc:
            stop = f"RDS solver failed at t={t:.4f}: {exc}"
            break
        a1_mean = assemble_scalar(a1_int_form) / assemble_scalar(membrane.length_form)
        c = P.gamma * dt_step * P.r2
        a2_scalar = (a2_scalar + c * a1_mean) / (1.0 + c)
        a2_const.value = np.array(a2_scalar, dtype=PETSc.ScalarType)
        u0.x.array[:] = u.x.array

    c_now = membrane.area_centroid()[1]
    v_old = v_c.copy()
    v_c = v_c + (dt_step / max(tau_v, dt_step)) * ((c_now - c_prev) / dt_step - v_c)
    c_prev = c_now
    a_frame = (v_c - v_old) / dt_step
    if comoving:
        participant.write_data("Cell-Mesh", "Displacement", vertex_ids,
                               membrane.xy - xy0 - (c_now - c0))
        u_ff = free_stream(t + dt_step) - v_c
        participant.write_data("Farfield-Mesh", "Velocity", ff_ids, np.tile(u_ff, (len(ff_xy), 1)))
    else:
        participant.write_data("Cell-Mesh", "Displacement", vertex_ids, membrane.xy - xy0)
        u_ff = free_stream(t + dt_step)
    participant.advance(dt_step)
    t += dt_step
    step += 1
    if participant.requires_reading_checkpoint():      # window not converged: iterate again
        load_state(checkpoint)
        n_iter += 1
        continue
    if participant.is_time_window_complete():
        n_windows += 1

    A, cxy = membrane.area_centroid()
    w = membrane.lumped_weights()
    Ftot = (fluid_scale * stress * w[:, None]).sum(axis=0)
    hl = element_lengths(msh.geometry.dofmap, membrane.xy)
    dat.write(f"{t}\t{A}\t{lam}\t{cxy[0]}\t{cxy[1]}\t{Ftot[0]}\t{Ftot[1]}"
              f"\t{np.abs(membrane.H0.x.array).max()}\t{hl.max() / hl.min()}"
              f"\t{a2_scalar if active else 0.0}\t{v_c[0]}\t{v_c[1]}\t{u_ff[0]}\t{u_ff[1]}"
              f"\t{rho_f * A * np.linalg.norm(a_frame)}\n")
    if not (area_min < A < area_max):
        stop = f"area {A:.3e} out of bounds at t={t:.4f}"
        break
    if step % impresion == 0:
        write_output(t, stress)
        dat.flush()
        log.info("t=%7.3f  A=%.6f  lam=%8.4f  centroid=(%+.3f,%+.3f)  F=(%+.3f,%+.3f)  max|H|=%.3f"
                 "  coupling iters/window=%.1f",
                 t, A, lam, cxy[0], cxy[1], Ftot[0], Ftot[1], np.abs(membrane.H0.x.array).max(),
                 1.0 + n_iter / max(n_windows, 1))

if stop != "successful simulation":
    write_output(t, stress)
participant.finalize()
vtk.close()
dat.close()
with open(os.path.join(output_dir, "simulation_log.txt"), "w") as fh:
    fh.write(f"Timestamp      : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
             f"Wall time (s)  : {time.perf_counter() - start:.1f}\n"
             f"Stop criterion : {stop}\nFinal time     : {t:.4f}\n"
             f"active={active} omega={omega} ks={ks} kb={kb} kp={kp} fluid_scale={fluid_scale}\n")
log.info("done: %s (t = %.3f)", stop, t)
