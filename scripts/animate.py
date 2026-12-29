"""Animate a Meinhardt_v3.py run: membrane coloured by a field, plus centroid trail.

Left panel: fixed view of the whole domain (like ParaView), with the path so far.
Right panel: close-up that follows the cell.

Writes <run_dir>/animation.gif.

Usage:
    python3 scripts/animate.py Meinhardt3V/exp17_T50 [--field a1] [--fps 15]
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
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

FIELD_KEYS = {"a1": "a1", "a3": "a3", "H": "H"}
FIELD_LABELS = {"a1": "activator $a_1$", "a3": "local inhibitor $a_3$",
                "H": "curvature $H$"}


def load_frames(run_dir: str, field: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Return (t, closed outline points, field values) for each saved frame.

    Points are sorted by angle about the centroid, which is valid while the
    cell stays star-shaped with respect to its centroid.
    """
    pvd = open(os.path.join(run_dir, "fields.pvd")).read()
    entries = re.findall(r'timestep="([^"]*)"[^>]*file="([^"]*)"', pvd)
    frames = []
    for t, fname in entries:
        m = pv.read(os.path.join(run_dir, fname))
        keys = [k for k in m.point_data
                if k.startswith(FIELD_KEYS[field]) or k == FIELD_KEYS[field]]
        if not keys:
            continue  # mesh-only file
        p = m.points[:, :2]
        a = np.asarray(m.point_data[keys[0]])
        c0 = p.mean(axis=0)
        order = np.argsort(np.arctan2(p[:, 1] - c0[1], p[:, 0] - c0[0]))
        p, a = p[order], a[order]
        frames.append((float(t), np.vstack([p, p[:1]]), np.append(a, a[0])))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--field", choices=FIELD_KEYS, default="a1")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()

    frames = load_frames(args.run_dir, args.field)
    log.info("%d frames", len(frames))
    cen = np.array([p[:-1].mean(axis=0) for _, p, _ in frames])
    vmin = min(a.min() for _, _, a in frames)
    vmax = max(a.max() for _, _, a in frames)
    allp = np.vstack([p for _, p, _ in frames])
    pad = 1.5
    xlim = (allp[:, 0].min() - pad, allp[:, 0].max() + pad)
    ylim = (allp[:, 1].min() - pad, allp[:, 1].max() + pad)
    zoom = 1.8  # half-width of the close-up window

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(11, 5), layout="constrained",
        gridspec_kw={"width_ratios": [1.35, 1]})
    for ax in (ax_full, ax_zoom):
        ax.set_aspect("equal")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
    ax_full.set_xlim(*xlim)
    ax_full.set_ylim(*ylim)
    ax_full.set_title("whole domain")
    ax_zoom.set_title("following the cell")

    def segments(p: np.ndarray) -> np.ndarray:
        return np.stack([p[:-1], p[1:]], axis=1)

    _, p0, a0 = frames[0]
    lc_full = LineCollection(segments(p0), cmap="viridis", linewidths=2.5)
    lc_zoom = LineCollection(segments(p0), cmap="viridis", linewidths=6)
    for lc in (lc_full, lc_zoom):
        lc.set_clim(vmin, vmax)
        lc.set_array(0.5 * (a0[:-1] + a0[1:]))
    ax_full.add_collection(lc_full)
    ax_zoom.add_collection(lc_zoom)
    (trail,) = ax_full.plot([], [], "-", color="0.6", lw=1)
    (trail_zoom,) = ax_zoom.plot([], [], "-", color="0.6", lw=1)
    (dot,) = ax_zoom.plot([], [], "+", color="0.4", ms=10)
    fig.colorbar(lc_zoom, ax=[ax_full, ax_zoom], label=FIELD_LABELS[args.field],
                 shrink=0.85)
    title = fig.suptitle("")

    def update(i: int):
        t, p, a = frames[i]
        vals = 0.5 * (a[:-1] + a[1:])
        for lc in (lc_full, lc_zoom):
            lc.set_segments(segments(p))
            lc.set_array(vals)
        trail.set_data(cen[: i + 1, 0], cen[: i + 1, 1])
        trail_zoom.set_data(cen[: i + 1, 0], cen[: i + 1, 1])
        dot.set_data([cen[i, 0]], [cen[i, 1]])
        ax_zoom.set_xlim(cen[i, 0] - zoom, cen[i, 0] + zoom)
        ax_zoom.set_ylim(cen[i, 1] - zoom, cen[i, 1] + zoom)
        title.set_text(f"{os.path.basename(os.path.normpath(args.run_dir))}"
                       f"   t = {t:5.2f}")
        return lc_full, lc_zoom, trail, trail_zoom, dot, title

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    out = os.path.join(args.run_dir, "animation.gif")
    anim.save(out, writer=PillowWriter(fps=args.fps), dpi=90)
    log.info("wrote %s (%.1f MB)", out, os.path.getsize(out) / 1e6)


if __name__ == "__main__":
    main()
