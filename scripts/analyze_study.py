"""Summarize a parameter study run by run_study.py: table + comparison plots.

Writes into the study directory:
    summary.md          — table (thesis Tables 4.2–4.3 style) + per-run metrics
    summary.csv
    compare_lambda.png  — λ(t) overlay
    compare_H.png       — max|H|(t) overlay
    compare_mesh.png    — h_max/h_min(t) overlay
    compare_area.png    — |A − A0|/A0 (log) overlay
    trajectories.png    — centroid paths side by side, final cell coloured by a1

Usage:
    python3 scripts/analyze_study.py experiments/parameter_studies/ks_kb_sweep/config.yaml
"""

import argparse
import csv
import logging
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
import yaml  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def load_dat(path: str) -> np.ndarray:
    """Load a whitespace .dat file, tolerating a truncated last line."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split()
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                break
    width = max(len(r) for r in rows)
    return np.array([r for r in rows if len(r) == width])


def load_frames(run_dir: str) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(t, closed outline sorted by angle about centroid, a1) for each VTK frame."""
    pvd = os.path.join(run_dir, "fields.pvd")
    if not os.path.exists(pvd):
        return []
    entries = re.findall(r'timestep="([^"]*)"[^>]*file="([^"]*)"', open(pvd).read())
    frames = []
    for t, fname in entries:
        path = os.path.join(run_dir, fname)
        if not os.path.exists(path):
            continue
        m = pv.read(path)
        keys = [k for k in m.point_data if k.startswith("a1")]
        if not keys:
            continue
        p = m.points[:, :2]
        a = np.asarray(m.point_data[keys[0]])
        c0 = p.mean(axis=0)
        order = np.argsort(np.arctan2(p[:, 1] - c0[1], p[:, 0] - c0[0]))
        p, a = p[order], a[order]
        frames.append((float(t), np.vstack([p, p[:1]]), np.append(a, a[0])))
    return frames


def count_peaks(a: np.ndarray) -> int:
    """Number of activator peaks on the closed membrane.

    A peak is a maximal arc where a1 exceeds the midpoint between its min and max.
    """
    a = a[:-1]
    thr = 0.5 * (a.min() + a.max())
    above = a > thr
    if above.all() or not above.any():
        return 0
    # count rising edges around the loop
    return int(np.sum(above & ~np.roll(above, 1)))


def turn_events(t: np.ndarray, h: np.ndarray, t_skip: float = 1.0) -> np.ndarray:
    """Times of turns, detected as the deep drops of max|H|(t).

    Each turn shows up as a sharp minimum of max|H| (the old front flattens before
    the new one forms). Minima must be ≥ 2 time units apart and drop at least half
    way from the median level to the lowest level.
    """
    from scipy.signal import find_peaks
    m = t > t_skip
    tt, hh = t[m], h[m]
    if len(tt) < 100:
        return np.array([])
    depth = np.median(hh) - hh.min()
    dt = np.median(np.diff(tt))
    # absolute floor: ignore curvature wiggles (e.g. from noise) on a cell that does not turn
    idx, _ = find_peaks(-hh, distance=int(2.0 / dt), prominence=max(0.5 * depth, 0.01))
    return tt[idx]


def turn_angles(cen: np.ndarray, turns: np.ndarray, margin: float = 0.5) -> np.ndarray:
    """Signed heading change (degrees, + = counter-clockwise) at each turn.

    The heading of each straight run between turns is the direction of the centroid
    displacement over that run, trimmed by *margin* at both ends.
    """
    if len(cen) < 3 or len(turns) < 1:
        return np.array([])
    bounds = np.concatenate([[cen[0, 0]], turns, [cen[-1, 0]]])
    heads = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sel = (cen[:, 0] >= a + margin) & (cen[:, 0] <= b - margin)
        if sel.sum() < 2:
            heads.append(np.nan)
            continue
        d = cen[sel][-1, 1:] - cen[sel][0, 1:]
        heads.append(np.degrees(np.arctan2(d[1], d[0])))
    heads = np.array(heads)
    return (np.diff(heads) + 180.0) % 360.0 - 180.0


def turn_stats(t: np.ndarray, h: np.ndarray, cen: np.ndarray) -> dict:
    turns = turn_events(t, h)
    ang = turn_angles(cen, turns)
    ang = ang[np.isfinite(ang)]
    sgn = np.sign(ang)
    return dict(
        n_turns=len(turns),
        period=float(np.mean(np.diff(turns))) if len(turns) > 1 else float("nan"),
        turn_angle=float(np.mean(np.abs(ang))) if len(ang) else float("nan"),
        zigzag=float(np.mean(sgn[1:] != sgn[:-1])) if len(ang) > 1 else float("nan"),
        angles=" ".join(f"{a:+.0f}" for a in ang),
    )


def analyze_run(run: str, run_dir: str, T: float) -> dict:
    A = load_dat(os.path.join(run_dir, "Area.dat"))
    L = load_dat(os.path.join(run_dir, "Lamb.dat"))
    M = load_dat(os.path.join(run_dir, "Mesh.dat"))
    a2 = load_dat(os.path.join(run_dir, "a2.dat"))
    logf = os.path.join(run_dir, "simulation_log.txt")
    stop = "no log (crashed or killed)"
    if os.path.exists(logf):
        for line in open(logf):
            if line.startswith("Stop Criteria"):
                stop = line.split(":", 1)[1].strip()
    t_end = float(A[-1, 0])
    completed = stop == "successful simulation" and t_end >= T - 1e-6
    frames = load_frames(run_dir)
    cen = np.array([[t, *p[:-1].mean(axis=0)] for t, p, _ in frames])
    if len(cen) > 1:
        seg = np.linalg.norm(np.diff(cen[:, 1:], axis=0), axis=1)
        path_len = float(seg.sum())
        net = float(np.linalg.norm(cen[-1, 1:] - cen[0, 1:]))
        speed = path_len / (cen[-1, 0] - cen[0, 0])
    else:
        path_len = net = speed = float("nan")
    ratio = M[:, 2] / M[:, 1]
    return dict(
        run=run, completed=completed, stop=stop, t_end=t_end,
        area_err=float(np.max(np.abs(A[:, 1] - A[0, 1])) / A[0, 1]),
        lam_f=float(L[-1, 1]), lam_mean=float(L[len(L) // 10:, 1].mean()),
        a2_f=float(a2[-1, 1]),
        H_max=float(M[:, 3].max()), ratio_max=float(ratio.max()),
        ratio_f=float(ratio[-1]),
        n_peaks=count_peaks(frames[-1][2]) if frames else -1,
        a1_min=float(frames[-1][2].min()) if frames else float("nan"),
        a1_max=float(frames[-1][2].max()) if frames else float("nan"),
        speed=speed, path=path_len, net=net,
        persistence=net / path_len if path_len > 0 else float("nan"),
        **turn_stats(M[:, 0], M[:, 3], cen),
        _A=A, _L=L, _M=M, _cen=cen, _last=frames[-1] if frames else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    args = parser.parse_args()
    cfg_path = os.path.abspath(args.config)
    study_dir = os.path.dirname(cfg_path)
    cfg = yaml.safe_load(open(cfg_path))
    T = cfg["overrides"]["max_steps"] * 1e-3

    res = []
    for run, vals in cfg["runs"].items():
        d = os.path.join(study_dir, run)
        if not os.path.exists(os.path.join(d, "Area.dat")):
            log.info("skip %s (no output)", run)
            continue
        r = analyze_run(run, d, T)
        r.update(ks=vals["ks"], kb=vals["kb"])
        res.append(r)
        log.info("%-12s %s t_end=%.2f", run, "OK " if r["completed"] else "FAIL", r["t_end"])

    # ---- table -------------------------------------------------------------
    cols = ["run", "ks", "kb", "completed", "t_end", "area_err", "lam_mean", "lam_f",
            "H_max", "ratio_max", "n_peaks", "a1_max", "speed", "net", "path",
            "persistence", "n_turns", "period", "turn_angle", "zigzag", "angles", "stop"]
    with open(os.path.join(study_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in res:
            w.writerow([r[c] for c in cols])

    def f(x: float, fmt: str) -> str:
        return "–" if x != x else format(x, fmt)

    lines = [f"# {cfg['study_name']}: summary", "",
             f"Base: `{cfg['base_params']}`, T = {T:g}. All values at final time unless noted.", "",
             "| Run | ks | kb | Result | A_f err | λ_f | max\\|H\\| | h_max/h_min (max) "
             "| n_peaks | speed | net disp. | persistence | turns | turn period | mean \\|turn\\| | zigzag | turn angles (°) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        result = "completed" if r["completed"] else f"stopped t={r['t_end']:.2f}"
        lines.append(
            f"| {r['run']} | {r['ks']:g} | {r['kb']:g} | {result} | {r['area_err']:.1e} "
            f"| {r['lam_f']:.2f} | {r['H_max']:.2f} | {r['ratio_max']:.2f} | {r['n_peaks']} "
            f"| {f(r['speed'], '.2f')} | {f(r['net'], '.1f')} | {f(r['persistence'], '.2f')} "
            f"| {r['n_turns']} | {f(r['period'], '.2f')} | {f(r['turn_angle'], '.0f')}° "
            f"| {f(r['zigzag'], '.2f')} | {r['angles']} |")
    lines += ["", "Definitions: speed = centroid path length / time; persistence = net "
              "displacement / path length (1 = straight line); turns = deep drops of max|H|(t); "
              "turn period = mean time between turns; zigzag = fraction of consecutive turns "
              "that switch direction (1 = zigzag, 0 = always the same way, i.e. circling); n_peaks = activator arcs above "
              "(min+max)/2 on the final membrane.", ""]
    fails = [r for r in res if not r["completed"]]
    if fails:
        lines += ["## Stopped runs", ""] + [f"- **{r['run']}**: {r['stop']}" for r in fails]
    open(os.path.join(study_dir, "summary.md"), "w").write("\n".join(lines) + "\n")

    # ---- overlays ----------------------------------------------------------
    def style(r: dict) -> dict:
        if r["kb"] == 3 and r["ks"] != 20:
            cmap, v = plt.cm.Blues, np.log(r["ks"] / 5) / np.log(16)
            return dict(color=cmap(0.35 + 0.65 * v), ls="-")
        if r["ks"] == 20 and r["kb"] != 3:
            cmap, v = plt.cm.Oranges, np.log(r["kb"] / 0.3) / np.log(100)
            return dict(color=cmap(0.35 + 0.65 * v), ls="-")
        if r["ks"] == 20 and r["kb"] == 3:
            return dict(color="k", ls="-", lw=2)
        return dict(color="tab:green" if r["ks"] < 20 else "tab:red", ls="--")

    def overlay(key: str, ycol, ylabel: str, fname: str, logy: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(9, 5))
        for r in res:
            data = r[key]
            y = ycol(data)
            ax.plot(data[:, 0], y, label=f"ks={r['ks']:g}, kb={r['kb']:g}",
                    lw=style(r).pop("lw", 1.2), **{k: v for k, v in style(r).items() if k != "lw"})
        ax.set_xlabel("$t$")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(study_dir, fname), dpi=130)
        plt.close(fig)

    overlay("_L", lambda d: d[:, 1], r"$\lambda$", "compare_lambda.png")
    overlay("_M", lambda d: d[:, 3], r"$\max|H|$", "compare_H.png")
    overlay("_M", lambda d: d[:, 2] / d[:, 1], r"$h_{max}/h_{min}$", "compare_mesh.png")
    overlay("_A", lambda d: np.abs(d[:, 1] - d[0, 1]) / d[0, 1] + 1e-17,
            r"$|A-A_0|/A_0$", "compare_area.png", logy=True)

    # ---- trajectories side by side ----------------------------------------
    n = len(res)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    vmax = max(r["a1_max"] for r in res if r["_last"] is not None)
    for ax, r in zip(axes.flat, res):
        cen = r["_cen"]
        if len(cen):
            ax.plot(cen[:, 1], cen[:, 2], "-", color="0.55", lw=1)
        if r["_last"] is not None:
            _, p, a = r["_last"]
            lc = LineCollection(np.stack([p[:-1], p[1:]], axis=1), cmap="viridis",
                                array=0.5 * (a[:-1] + a[1:]), linewidths=2)
            lc.set_clim(0, vmax)
            ax.add_collection(lc)
        ax.plot(0, 0, "k+")
        ax.set_aspect("equal")
        ax.autoscale()
        tag = "" if r["completed"] else f"  [stopped t={r['t_end']:.1f}]"
        ax.set_title(f"ks={r['ks']:g}, kb={r['kb']:g}{tag}", fontsize=10,
                     color="k" if r["completed"] else "tab:red")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"{cfg['study_name']}: centroid paths (t = 0 → {T:g}), final cell coloured by $a_1$")
    fig.tight_layout()
    fig.savefig(os.path.join(study_dir, "trajectories.png"), dpi=110)
    plt.close(fig)
    log.info("wrote summary.md and plots to %s", study_dir)


if __name__ == "__main__":
    main()
