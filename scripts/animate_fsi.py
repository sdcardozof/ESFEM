"""Animate the preCICE FSI case: fluid vorticity (OpenFOAM) + deforming cell (FEniCSx).

Steps:
  1. OpenFOAM: postProcess -func vorticity, foamToVTK (internal field only), for all written times
  2. For every fluid time: vorticity_z on the cell centres (z-midplane), plotted with
     tricontourf; cell outline from the nearest cell snapshot; force history below.

Writes <case>/animation.gif and <case>/forces.png.

Usage:
    python3 scripts/animate_fsi.py experiments/fsi_precice/cell_channel [--fps 10] [--skip-foam]
"""

import argparse
import glob
import logging
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

import pyvista as pv  # type: ignore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)
FOAM_ENV = "set +e; . /usr/lib/openfoam/openfoam2512/etc/bashrc > /dev/null 2>&1; set -e; "


def foam(cmd: str, case: str) -> None:
    subprocess.run(["bash", "-c", FOAM_ENV + cmd], cwd=case, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_cell(out: str) -> tuple[list[dict], np.ndarray]:
    snaps = []
    for f in sorted(glob.glob(os.path.join(out, "snapshots", "snap_*.npz"))):
        d = np.load(f)
        loop = d["loop"]
        lp = np.append(loop, loop[0])
        snaps.append(dict(t=float(d["t"]), xy=d["X"][lp],
                          a1=d["a1"][lp] if "a1" in d.files else None))
    C = np.loadtxt(os.path.join(out, "Cell.dat"), comments="#", ndmin=2)
    return snaps, C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case")
    ap.add_argument("--cell-out", default=None,
                    help="cell output folder (default: cell/output or cell-fenicsx/output/passive)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--skip-foam", action="store_true", help="reuse existing VTK output")
    ap.add_argument("--wmax", type=float, default=3.0, help="vorticity colour range ±wmax")
    a = ap.parse_args()
    case = os.path.abspath(a.case)
    fluid = os.path.join(case, "fluid-openfoam")
    if not a.skip_foam:
        log.info("OpenFOAM post-processing (vorticity, foamToVTK) ...")
        foam("postProcess -func vorticity -noZero", fluid)
        foam("rm -rf VTK && foamToVTK -noZero -no-boundary -fields '(U p vorticity)'", fluid)
    # foamToVTK names folders by time index; the times are in the .vtm.series file
    import json
    series = json.load(open(glob.glob(os.path.join(fluid, "VTK", "*.vtm.series"))[0]))
    files, times = [], []
    for e in series["files"]:
        f = os.path.join(fluid, "VTK", e["name"].replace(".vtm", ""), "internal.vtu")
        # the adapter also leaves near-duplicate time folders without fields (e.g. 0.195)
        if os.path.exists(f) and "vorticity" in pv.read(f).cell_data:
            files.append(f)
            times.append(float(e["time"]))
    order = np.argsort(times)
    files, times = [files[i] for i in order], [times[i] for i in order]
    log.info("%d fluid frames, t = %.2f … %.2f", len(files), times[0], times[-1])

    cell_out = a.cell_out or next(d for d in ("cell/output", "cell-fenicsx/output/passive")
                                  if os.path.isdir(os.path.join(case, d)))
    snaps, C = load_cell(os.path.join(case, cell_out))
    st = np.array([s["t"] for s in snaps])
    # co-moving frame: the fluid window follows the centroid; draw the cell in window coordinates
    comoving = "Farfield-Mesh" in open(os.path.join(case, "precice-config.xml")).read()
    c0 = C[0, 3:5] if comoving else np.zeros(2)
    active = snaps[0]["a1"] is not None
    if active:
        amax = max(np.nanmax(s_["a1"]) for s_ in snaps)
    from matplotlib.collections import LineCollection

    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.3, 1], width_ratios=[2.2, 1])
    ax, axf, axt = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    axt.plot(C[:, 3], C[:, 4], color="0.75", lw=0.8)
    (trail,) = axt.plot([], [], color="k", lw=1.2)
    (dot,) = axt.plot([], [], "o", color="tab:orange", ms=5)
    axt.set_aspect("equal", adjustable="datalim")
    axt.set_title("cell path (lab frame)", fontsize=9)
    axt.annotate("", xy=(0.95, 0.08), xytext=(0.7, 0.08), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="->", color="tab:blue"))
    axt.text(0.72, 0.12, "flow", transform=axt.transAxes, color="tab:blue", fontsize=8)
    levels = np.linspace(-a.wmax, a.wmax, 41)

    axf.plot(C[:, 0], C[:, 5], color="tab:blue", lw=1, label="drag $F_x$")
    axf.plot(C[:, 0], C[:, 6], color="tab:red", lw=1, label="lift $F_y$")
    axf2 = axf.twinx()
    axf2.plot(C[:, 0], C[:, 7], color="0.4", lw=1, ls="--", label="max$|H|$")
    axf2.set_ylabel("max$|H|$", color="0.4")
    axf.set_xlabel("$t$")
    axf.set_ylabel("force on the cell")
    lo, hi = np.percentile(C[C[:, 0] > 1.2, 5:7], [0.5, 99.5]) if (C[:, 0] > 1.2).any() else (-1.5, 4)
    axf.set_ylim(min(lo, -0.5) - 0.3, max(hi, 1.0) + 0.3)
    axf.legend(loc="upper right", fontsize=8)
    marker = axf.axvline(0, color="k", lw=0.8)
    cbar_done = [False]

    def draw(i: int):
        ax.clear()
        m = pv.read(files[i])
        cc = m.cell_centers().points
        w = np.asarray(m.cell_data["vorticity"])[:, 2]
        keep = np.abs(cc[:, 2] - cc[:, 2].mean()) < 1e-6 + np.ptp(cc[:, 2])  # single layer
        x, y, w = cc[keep, 0], cc[keep, 1], w[keep]
        k = int(np.argmin(np.abs(st - times[i])))
        ci = np.interp(snaps[k]["t"], C[:, 0], C[:, 3]), np.interp(snaps[k]["t"], C[:, 0], C[:, 4])
        shift = (np.array(ci) - c0) if comoving else np.zeros(2)
        outline = snaps[k]["xy"] - shift
        tri = mtri.Triangulation(x, y)
        cen = np.column_stack((x[tri.triangles].mean(1), y[tri.triangles].mean(1)))
        tri.set_mask(MplPath(outline).contains_points(cen))
        cs = ax.tricontourf(tri, np.clip(w, -a.wmax, a.wmax), levels=levels, cmap="RdBu_r", extend="both")
        ax.fill(outline[:, 0], outline[:, 1], color="0.85", ec="k", lw=1.2, zorder=3)
        if active:
            seg = np.stack([outline[:-1], outline[1:]], axis=1)
            lc = LineCollection(seg, cmap="viridis", norm=plt.Normalize(0, amax), lw=4, zorder=4)
            lc.set_array(0.5 * (snaps[k]["a1"][:-1] + snaps[k]["a1"][1:]))
            ax.add_collection(lc)
        sel = C[:, 0] <= times[i]
        trail.set_data(C[sel, 3], C[sel, 4])
        dot.set_data([ci[0]], [ci[1]])
        ax.set_aspect("equal")
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_title(f"vorticity $\\omega_z$ and cell — Re = 100, t = {times[i]:.1f}"
                     + ("  (window moves with the cell" + (", membrane colour = activator $a_1$)" if active else ")")
                        if comoving else ""))
        if not cbar_done[0]:
            fig.colorbar(cs, ax=ax, fraction=0.025, pad=0.01, label="$\\omega_z$")
            cbar_done[0] = True
        marker.set_xdata([times[i], times[i]])
        return []

    fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=len(files), blit=False)
    out = os.path.join(case, "animation.gif")
    anim.save(out, writer=PillowWriter(fps=a.fps), dpi=80)
    log.info("wrote %s (%.1f MB)", out, os.path.getsize(out) / 1e6)

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    ax2.plot(C[:, 0], C[:, 5], label="drag $F_x$")
    ax2.plot(C[:, 0], C[:, 6], label="lift $F_y$")
    ax2.plot(C[:, 0], C[:, 3] - C[0, 3], label="cell drift $x_c - x_c(0)$")
    ax2.plot(C[:, 0], C[:, 7], label="max$|H|$")
    ax2.set_xlabel("$t$")
    ax2.legend()
    ax2.set_ylim(-1.5, 4.0)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(case, "forces.png"), dpi=130)
    log.info("wrote forces.png")


if __name__ == "__main__":
    main()
