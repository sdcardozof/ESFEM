"""Compare migration of the active Meinhardt cell with and without flow (seed ensembles).

Flow runs  : experiments/fsi_precice/runs/<name>/cell/output/Cell.dat   (FSI, Re = 100, U0 = 1 along +x)
No-flow    : experiments/fsi_precice/noflow/seed<N>/centroid.dat       (Meinhardt_v3, same cell)

Metrics over t in [t0, T] (default t0 = 2, after polarisation and the inflow ramp):
    speed        path length / time
    persistence  net displacement / path length
    vx_mean      mean velocity along the flow (negative = upstream)
    upstream     fraction of time moving against the flow (vx < 0)
    cos_flow     cosine of the angle between net displacement and the flow direction

Writes experiments/fsi_precice/ensemble.md and ensemble_trajectories.png.

Usage: python3 scripts/analyze_flow_ensemble.py [--t0 2] [--T 15]
"""

import argparse
import glob
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "fsi_precice")


def metrics(t: np.ndarray, xy: np.ndarray, t0: float, T: float, dt_s: float = 0.25) -> dict:
    # resample both ensembles at the same interval (no-flow centroids come from VTK frames every
    # 0.25), so that path lengths and speeds are comparable
    ts = np.arange(t0, min(T, t[-1]) + 1e-9, dt_s)
    t, xy = ts, np.column_stack((np.interp(ts, t, xy[:, 0]), np.interp(ts, t, xy[:, 1])))
    d = np.diff(xy, axis=0)
    dt = np.diff(t)
    path = np.linalg.norm(d, axis=1).sum()
    net = xy[-1] - xy[0]
    v = d / dt[:, None]
    return dict(T=float(t[-1]), speed=path / (t[-1] - t[0]), persistence=np.linalg.norm(net) / path,
                vx_mean=float(np.average(v[:, 0], weights=dt)),
                upstream=float(np.sum(dt[v[:, 0] < 0]) / np.sum(dt)),
                cos_flow=float(net[0] / max(np.linalg.norm(net), 1e-12)),
                net=float(np.linalg.norm(net)))


def load_flow(d: str) -> tuple[np.ndarray, np.ndarray]:
    C = np.loadtxt(os.path.join(d, "cell", "output", "Cell.dat"), comments="#", ndmin=2)
    # rows are written at every coupling iteration; checkpoint restores make t non-monotone.
    # Keep only the last (converged) row of each time window.
    _, idx = np.unique(np.round(C[::-1, 0], 9), return_index=True)
    C = C[::-1][idx]
    return C[:, 0], C[:, 3:5]


def load_noflow(d: str) -> tuple[np.ndarray, np.ndarray]:
    C = np.loadtxt(os.path.join(d, "centroid.dat"), comments="#", ndmin=2)
    return C[:, 0], C[:, 1:3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--t0", type=float, default=2.0)
    ap.add_argument("--T", type=float, default=15.0)
    a = ap.parse_args()

    flow = {"seed42": os.path.join(ROOT, "runs", "active_long")}
    flow.update({f"seed{n}": os.path.join(ROOT, "runs", f"flow_seed{n}") for n in range(1, 6)})
    noflow = {os.path.basename(d): d for d in sorted(glob.glob(os.path.join(ROOT, "noflow", "seed*")))}

    rows, tracks = [], {"flow": {}, "no flow": {}}
    for label, runs, loader in (("flow", flow, load_flow), ("no flow", noflow, load_noflow)):
        for name, d in runs.items():
            try:
                t, xy = loader(d)
            except (OSError, ValueError, IndexError):
                log.info("skip %s/%s (no data)", label, name)
                continue
            if t[-1] < a.t0 + 1:
                continue
            r = metrics(t, xy, a.t0, a.T)
            r.update(case=label, seed=name)
            rows.append(r)
            sel = t <= a.T
            tracks[label][name] = xy[sel] - xy[0]

    def mean_sd(case: str, key: str) -> str:
        v = np.array([r[key] for r in rows if r["case"] == case])
        return f"{v.mean():+.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}" if len(v) else "–"

    keys = ["speed", "persistence", "vx_mean", "upstream", "cos_flow"]
    lines = ["# Active cell with and without flow (seed ensemble)", "",
             f"Window t = {a.t0:g} … {a.T:g}. Flow: Re = 100, U0 = 1 along +x (co-moving FSI, frame force "
             "in OpenFOAM). No flow: Meinhardt_v3, same cell (h = 0.03).", "",
             "| case | seed | T | speed | persistence | net disp. | mean v_x | upstream fraction | cos(angle to flow) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["case"], r["seed"])):
        lines.append(f"| {r['case']} | {r['seed']} | {r['T']:.1f} | {r['speed']:.2f} | {r['persistence']:.2f} "
                     f"| {r['net']:.1f} | {r['vx_mean']:+.2f} | {r['upstream']:.2f} | {r['cos_flow']:+.2f} |")
    lines += ["", "**Ensemble mean ± s.d.**", "",
              "| case | n | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for case in ("flow", "no flow"):
        n = sum(r["case"] == case for r in rows)
        lines.append(f"| {case} | {n} | " + " | ".join(mean_sd(case, k) for k in keys) + " |")
    out = os.path.join(ROOT, "ensemble.md")
    open(out, "w").write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    seeds = sorted({n for c in tracks.values() for n in c}, key=lambda k: int(k.replace("seed", "")))
    colors = {n: plt.cm.tab10(i) for i, n in enumerate(seeds)}
    for ax, case in zip(axes, ("no flow", "flow")):
        for name in sorted(tracks[case], key=lambda k: int(k.replace("seed", ""))):
            xy = tracks[case][name]
            col = colors[name]
            ax.plot(xy[:, 0], xy[:, 1], lw=1.2, label=name, color=col)
            ax.plot(*xy[-1], "o", ms=4, color=col)
        ax.plot(0, 0, "k+", ms=10)
        ax.set_aspect("equal")
        ax.set_title(f"{case} (t ≤ {a.T:g})")
        ax.grid(alpha=0.3)
        if case == "flow":
            ax.annotate("flow", xy=(0.95, 0.05), xytext=(0.72, 0.05), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.5), color="tab:blue")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "ensemble_trajectories.png"), dpi=130)
    log.info("wrote %s and ensemble_trajectories.png (%d runs)", out, len(rows))


if __name__ == "__main__":
    main()
