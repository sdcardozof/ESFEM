"""Animate all runs of a parameter study side by side, synchronised in time.

Each panel shows one run: membrane coloured by a1 (shared colour scale) and the
centroid trail so far, with the view fitted to that run's whole path.
Writes <study_dir>/animation_all.gif.

Usage:
    python3 scripts/animate_study.py experiments/parameter_studies/ks_kb_sweep/config.yaml
"""

import argparse
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from animate import load_frames  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()
    cfg_path = os.path.abspath(args.config)
    study_dir = os.path.dirname(cfg_path)
    cfg = yaml.safe_load(open(cfg_path))

    runs = []
    for run, vals in cfg["runs"].items():
        frames = load_frames(os.path.join(study_dir, run), "a1")
        if frames:
            runs.append((vals, frames))
    n_frames = min(len(fr) for _, fr in runs)
    vmin = min(a.min() for _, fr in runs for _, _, a in fr)
    vmax = max(a.max() for _, fr in runs for _, _, a in fr)
    log.info("%d runs, %d frames", len(runs), n_frames)

    ncol = 4
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.4 * nrow),
                             layout="constrained")
    artists = []
    for ax, (vals, fr) in zip(axes.flat, runs):
        allp = np.vstack([p for _, p, _ in fr])
        cx = 0.5 * (allp[:, 0].min() + allp[:, 0].max())
        cy = 0.5 * (allp[:, 1].min() + allp[:, 1].max())
        half = 0.5 * max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1])) + 1.0
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"ks={vals['ks']:g}, kb={vals['kb']:g}", fontsize=10)
        lc = LineCollection([], cmap="viridis", linewidths=2)
        lc.set_clim(vmin, vmax)
        ax.add_collection(lc)
        (trail,) = ax.plot([], [], "-", color="0.6", lw=0.9)
        cen = np.array([p[:-1].mean(axis=0) for _, p, _ in fr])
        artists.append((lc, trail, cen, fr))
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.colorbar(artists[0][0], ax=axes, label="activator $a_1$", shrink=0.6)
    title = fig.suptitle("")

    def update(i: int):
        for lc, trail, cen, fr in artists:
            _, p, a = fr[i]
            lc.set_segments(np.stack([p[:-1], p[1:]], axis=1))
            lc.set_array(0.5 * (a[:-1] + a[1:]))
            trail.set_data(cen[: i + 1, 0], cen[: i + 1, 1])
        title.set_text(f"{cfg['study_name']}   t = {runs[0][1][i][0]:5.2f}")
        return [a[0] for a in artists] + [a[1] for a in artists] + [title]

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    out = os.path.join(study_dir, "animation_all.gif")
    anim.save(out, writer=PillowWriter(fps=args.fps), dpi=75)
    log.info("wrote %s (%.1f MB)", out, os.path.getsize(out) / 1e6)


if __name__ == "__main__":
    main()
