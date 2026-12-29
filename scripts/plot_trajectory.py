"""Plot membrane snapshots coloured by the activator, plus the centroid path.

Reads the fields.pvd written by Meinhardt_v3.py and writes, into the same
directory, membrane_trajectory.png and centroid.dat (columns: t, x_c, y_c).

Usage:
    python3 scripts/plot_trajectory.py Meinhardt3V/exp17 [--every 10]
"""

import argparse
import logging
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def load_snapshots(run_dir: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Return (t, closed outline points, activator values) for each saved frame.

    Points are sorted by angle about the centroid, which is valid while the
    cell stays star-shaped with respect to its centroid.
    """
    pvd = open(os.path.join(run_dir, "fields.pvd")).read()
    entries = re.findall(r'timestep="([^"]*)"[^>]*file="([^"]*)"', pvd)
    snaps = []
    for t, fname in entries:
        m = pv.read(os.path.join(run_dir, fname))
        keys = [k for k in m.point_data if "a1" in k]
        if not keys:
            continue  # mesh-only file
        p = m.points[:, :2]
        a = np.asarray(m.point_data[keys[0]])
        c0 = p.mean(axis=0)
        order = np.argsort(np.arctan2(p[:, 1] - c0[1], p[:, 0] - c0[0]))
        p, a = p[order], a[order]
        snaps.append((float(t), np.vstack([p, p[:1]]), np.append(a, a[0])))
    return snaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--every", type=int, default=10,
                        help="draw every N-th saved frame (default 10)")
    args = parser.parse_args()

    snaps = load_snapshots(args.run_dir)
    log.info("%d frames with fields", len(snaps))
    cen = np.array([[t, *p[:-1].mean(axis=0)] for t, p, _ in snaps])
    np.savetxt(os.path.join(args.run_dir, "centroid.dat"), cen,
               header="t  x_c  y_c")

    vmin = min(a.min() for _, _, a in snaps)
    vmax = max(a.max() for _, _, a in snaps)
    fig, ax = plt.subplots(figsize=(8, 7))
    shown = snaps[::args.every]
    if shown[-1] is not snaps[-1]:
        shown.append(snaps[-1])
    for t, p, a in shown:
        lc = LineCollection(np.stack([p[:-1], p[1:]], axis=1),
                            array=0.5 * (a[:-1] + a[1:]), cmap="viridis",
                            linewidths=3)
        lc.set_clim(vmin, vmax)
        ax.add_collection(lc)
        ax.text(*p[:-1].mean(axis=0), f"t={t:g}", ha="center", va="center",
                fontsize=8, color="0.35")
    ax.plot(cen[:, 1], cen[:, 2], "--", color="0.55", lw=1,
            label="centroid path")
    fig.colorbar(lc, ax=ax, label="activator $a_1$")
    ax.set_aspect("equal")
    ax.autoscale()
    ax.legend(loc="best")
    ax.set_title(os.path.basename(os.path.normpath(args.run_dir)))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    out = os.path.join(args.run_dir, "membrane_trajectory.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
