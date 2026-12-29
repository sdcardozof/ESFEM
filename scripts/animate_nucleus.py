"""Animate a Meinhardt_nucleus.py run (or a whole study of them).

Draws the membrane coloured by a1, the nucleus (filled), a subset of the springs
coloured by stretch (red = stretched, blue = compressed), and the centroid trails.
Reads the exact node positions from <run_dir>/snapshots/*.npz.

Single run (two panels: whole domain + view following the cell):
    python3 scripts/animate_nucleus.py Nucleus/kc10
Study (one panel per run, synchronised):
    python3 scripts/animate_nucleus.py --study experiments/nucleus/kc_sweep/config.yaml
"""

import argparse
import glob
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)
SPOKE_EVERY = 21   # draw one spring in every N (630 nodes → 30 springs)


def load_snaps(run_dir: str) -> list[dict]:
    snaps = []
    for f in sorted(glob.glob(os.path.join(run_dir, "snapshots", "snap_*.npz"))):
        d = np.load(f)
        inv = np.empty_like(d["pair"])
        inv[d["pair"]] = np.arange(len(d["pair"]))
        lm, ln = d["loop_M"], d["loop_N"]
        snaps.append(dict(
            t=float(d["t"]),
            mem=np.vstack([d["X"][lm], d["X"][lm[:1]]]),
            a1=np.append(d["a1"][lm], d["a1"][lm[0]]),
            nuc=d["Y"][ln],
            spokes=np.stack([d["X"][::SPOKE_EVERY], d["Y"][inv][::SPOKE_EVERY]], axis=1),
            stretch=d["stretch"][::SPOKE_EVERY],
            cM=d["X"][lm].mean(axis=0), cN=d["Y"][ln].mean(axis=0),
            source=d["source"] if "source" in d and float(d["eta_s"]) > 0 else None))
    return snaps


class Panel:
    """Artists for one run in one axes."""

    def __init__(self, ax, snaps: list[dict], a1_lim: tuple, s_lim: float,
                 follow: float | None = None, lw: float = 2.0) -> None:
        self.ax, self.snaps, self.follow = ax, snaps, follow
        self.mem = LineCollection([], cmap="viridis", linewidths=lw)
        self.mem.set_clim(*a1_lim)
        self.spk = LineCollection([], cmap="coolwarm", linewidths=0.8,
                                  norm=TwoSlopeNorm(0.0, -s_lim, s_lim))
        self.nuc = Polygon(np.zeros((3, 2)), closed=True, fc="0.8", ec="0.35", lw=1)
        ax.add_collection(self.spk)
        ax.add_patch(self.nuc)
        ax.add_collection(self.mem)
        (self.trM,) = ax.plot([], [], "-", color="0.55", lw=0.9)
        (self.trN,) = ax.plot([], [], ":", color="0.3", lw=0.9)
        self.cM = np.array([s["cM"] for s in snaps])
        self.cN = np.array([s["cN"] for s in snaps])
        ax.set_aspect("equal")
        src = snaps[0]["source"]
        self.star = None
        if src is not None:
            (self.star,) = ax.plot(*src, marker="*", ms=14, color="gold", mec="k", zorder=5)
        if follow is None:
            srcs = [s["source"][None, :] for s in snaps if s["source"] is not None]
            allp = np.vstack([s["mem"] for s in snaps] + srcs)
            c = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
            half = 0.5 * np.ptp(allp, axis=0).max() + 1.0
            ax.set_xlim(c[0] - half, c[0] + half)
            ax.set_ylim(c[1] - half, c[1] + half)

    def update(self, i: int) -> None:
        i = min(i, len(self.snaps) - 1)
        s = self.snaps[i]
        self.mem.set_segments(np.stack([s["mem"][:-1], s["mem"][1:]], axis=1))
        self.mem.set_array(0.5 * (s["a1"][:-1] + s["a1"][1:]))
        self.spk.set_segments(s["spokes"])
        self.spk.set_array(s["stretch"])
        self.nuc.set_xy(s["nuc"])
        self.trM.set_data(self.cM[: i + 1, 0], self.cM[: i + 1, 1])
        self.trN.set_data(self.cN[: i + 1, 0], self.cN[: i + 1, 1])
        if self.star is not None and s["source"] is not None:
            self.star.set_data([s["source"][0]], [s["source"][1]])
        if self.follow is not None:
            c = self.cM[i]
            self.ax.set_xlim(c[0] - self.follow, c[0] + self.follow)
            self.ax.set_ylim(c[1] - self.follow, c[1] + self.follow)


def limits(all_snaps: list[list[dict]]) -> tuple[tuple, float]:
    a = np.concatenate([s["a1"] for snaps in all_snaps for s in snaps])
    st = np.concatenate([s["stretch"] for snaps in all_snaps for s in snaps])
    return (a.min(), a.max()), max(0.05, float(np.percentile(np.abs(st), 99)))


def save(fig, update, n: int, out: str, fps: int, dpi: int) -> None:
    anim = FuncAnimation(fig, update, frames=n, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    log.info("wrote %s (%.1f MB)", out, os.path.getsize(out) / 1e6)


def animate_run(run_dir: str, fps: int) -> None:
    snaps = load_snaps(run_dir)
    a1_lim, s_lim = limits([snaps])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.35, 1]})
    p1 = Panel(ax1, snaps, a1_lim, s_lim, lw=2.0)
    p2 = Panel(ax2, snaps, a1_lim, s_lim, follow=1.6, lw=5.0)
    ax1.set_title("whole domain")
    ax2.set_title("following the cell")
    fig.colorbar(p2.mem, ax=[ax1, ax2], label="activator $a_1$", shrink=0.8)
    fig.colorbar(p2.spk, ax=[ax1, ax2], label="spring stretch", shrink=0.8)
    title = fig.suptitle("")
    name = os.path.basename(os.path.normpath(run_dir))

    def update(i: int):
        p1.update(i)
        p2.update(i)
        title.set_text(f"{name}   t = {snaps[i]['t']:5.2f}")

    save(fig, update, len(snaps), os.path.join(run_dir, "animation.gif"), fps, 90)


def animate_study(config: str, fps: int) -> None:
    cfg_path = os.path.abspath(config)
    study_dir = os.path.dirname(cfg_path)
    cfg = yaml.safe_load(open(cfg_path))
    runs = [(r, v, load_snaps(os.path.join(study_dir, r))) for r, v in cfg["runs"].items()]
    runs = [x for x in runs if x[2]]
    a1_lim, s_lim = limits([x[2] for x in runs])
    ncol = 4
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow), layout="constrained")
    panels = []
    for ax, (run, vals, snaps) in zip(axes.flat, runs):
        panels.append(Panel(ax, snaps, a1_lim, s_lim, lw=1.6))
        ax.set_title(run + ": " + ", ".join(f"{k}={v:g}" for k, v in vals.items()), fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(runs):]:
        ax.axis("off")
    fig.colorbar(panels[0].mem, ax=axes, label="activator $a_1$", shrink=0.5)
    fig.colorbar(panels[0].spk, ax=axes, label="spring stretch", shrink=0.5)
    title = fig.suptitle("")
    longest = max(runs, key=lambda x: len(x[2]))[2]

    def update(i: int):
        for p in panels:
            p.update(i)
        title.set_text(f"{cfg['study_name']}   t = {longest[i]['t']:5.2f}")

    save(fig, update, len(longest), os.path.join(study_dir, "animation_all.gif"), fps, 75)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="run directory, or study config with --study")
    parser.add_argument("--study", action="store_true")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()
    if args.study:
        animate_study(args.target, args.fps)
    else:
        animate_run(args.target, args.fps)


if __name__ == "__main__":
    main()
