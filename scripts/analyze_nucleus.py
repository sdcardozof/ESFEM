"""Summarize a Meinhardt_nucleus.py study: table + comparison plots.

Writes into the study directory: summary.md, summary.csv, trajectories.png,
compare_offset.png (nucleus lag behind the membrane centroid), compare_stretch.png,
compare_gap.png, compare_speed.png.

Usage:
    python3 scripts/analyze_nucleus.py experiments/nucleus/kc_sweep/config.yaml
"""

import argparse
import csv
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_study import load_dat, turn_angles, turn_events  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def smooth_velocity(t: np.ndarray, c: np.ndarray, window: float = 0.5) -> np.ndarray:
    """Centroid velocity by central differences over ±window/2."""
    dt = np.median(np.diff(t))
    k = max(1, int(round(0.5 * window / dt)))
    v = np.full_like(c, np.nan)
    v[k:-k] = (c[2 * k:] - c[:-2 * k]) / (t[2 * k:] - t[:-2 * k])[:, None]
    return v


def analyze_run(run: str, d: str, T: float, source=None) -> dict:
    N = load_dat(os.path.join(d, "Nucleus.dat"))
    A = load_dat(os.path.join(d, "Area.dat"))
    M = load_dat(os.path.join(d, "Mesh.dat"))
    stop = "no log (crashed or killed)"
    logf = os.path.join(d, "simulation_log.txt")
    if os.path.exists(logf):
        for line in open(logf):
            if line.startswith("Stop Criteria"):
                stop = line.split(":", 1)[1].strip()
    t = N[:, 0]
    cM, cN = N[:, 3:5], N[:, 5:7]
    v = smooth_velocity(t, cM)
    speed = np.linalg.norm(v, axis=1)
    off = cN - cM
    # lag: component of the nucleus offset along −(direction of motion); > 0 = behind
    ok = np.isfinite(speed) & (speed > 1e-6)
    lag = np.full_like(t, np.nan)
    lag[ok] = -np.sum(off[ok] * v[ok], axis=1) / speed[ok]
    late = t > 2.0
    path = float(np.sum(np.linalg.norm(np.diff(cM, axis=0), axis=1)))
    net = float(np.linalg.norm(cM[-1] - cM[0]))
    if source is not None:
        sdir = np.asarray(source, float) / np.linalg.norm(source)
        ci = float((cM[-1] - cM[0]) @ sdir / path) if path > 0 else float("nan")
    else:
        ci = float("nan")
    turns = turn_events(M[:, 0], M[:, 3])
    cen = np.column_stack([t, cM])[:: max(1, len(t) // 400)]
    ang = turn_angles(cen, turns)
    ang = ang[np.isfinite(ang)]
    sgn = np.sign(ang)
    return dict(
        run=run, completed=stop == "successful simulation" and t[-1] >= T - 1e-6,
        stop=stop, t_end=float(t[-1]),
        area_err=float(np.max(np.abs(A[:, 1] - A[0, 1])) / A[0, 1]),
        areaN_err=float(np.max(np.abs(N[:, 1] - N[0, 1])) / N[0, 1]),
        speed=float(np.nanmean(speed[late])) if late.any() else float("nan"),
        net=net, path=path, ci=ci, persistence=net / path if path > 0 else float("nan"),
        offset=float(np.mean(np.linalg.norm(off[late], axis=1))) if late.any() else float("nan"),
        lag=float(np.nanmean(lag[late])) if late.any() else float("nan"),
        stretch_max=float(N[:, 9].max()), stretch_min=float(N[:, 8].min()),
        gap_min=float(N[:, 10].min()), HN_max=float(N[:, 12].max()),
        hN_ratio=float(N[:, 11].max()), H_max=float(M[:, 3].max()),
        n_turns=len(turns),
        period=float(np.mean(np.diff(turns))) if len(turns) > 1 else float("nan"),
        turn_angle=float(np.mean(np.abs(ang))) if len(ang) else float("nan"),
        zigzag=float(np.mean(sgn[1:] != sgn[:-1])) if len(ang) > 1 else float("nan"),
        _t=t, _cM=cM, _cN=cN, _speed=speed, _lag=lag, _N=N)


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
        if not os.path.exists(os.path.join(d, "Nucleus.dat")):
            log.info("skip %s (no output)", run)
            continue
        merged = {**cfg.get("overrides", {}), **vals}
        r = analyze_run(run, d, T, merged.get("signal_source") if merged.get("eta_s", 0) > 0 else None)
        r["label"] = ", ".join(f"{k}={v:g}" for k, v in vals.items())
        res.append(r)
        log.info("%-11s %s t_end=%.2f", run, "OK  " if r["completed"] else "STOP", r["t_end"])

    cols = ["run", "label", "completed", "t_end", "area_err", "areaN_err", "speed", "net",
            "path", "persistence", "ci", "offset", "lag", "stretch_min", "stretch_max", "gap_min",
            "H_max", "HN_max", "hN_ratio", "n_turns", "period", "turn_angle", "zigzag", "stop"]
    with open(os.path.join(study_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in res:
            w.writerow([r[c] for c in cols])

    def f(x: float, fmt: str) -> str:
        return "–" if x != x else format(x, fmt)

    lines = [f"# {cfg['study_name']}: summary", "",
             f"Script `{cfg['script']}`, base `{cfg['base_params']}`, T = {T:g}.", "",
             "| Run | params | Result | A err | A_N err | speed | net disp. | persistence | chemotactic index "
             "| nucleus lag | stretch [min, max] | min gap | max\\|H\\| | turns | period | mean \\|turn\\| | zigzag |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        res_s = "completed" if r["completed"] else f"stopped t={r['t_end']:.2f}"
        lines.append(
            f"| {r['run']} | {r['label']} | {res_s} | {r['area_err']:.0e} | {r['areaN_err']:.0e} "
            f"| {f(r['speed'], '.2f')} | {r['net']:.1f} | {f(r['persistence'], '.2f')} | {f(r['ci'], '+.2f')} "
            f"| {f(r['lag'], '.3f')} | [{r['stretch_min']:+.2f}, {r['stretch_max']:+.2f}] "
            f"| {r['gap_min']:.3f} | {r['H_max']:.2f} | {r['n_turns']} | {f(r['period'], '.2f')} "
            f"| {f(r['turn_angle'], '.0f')}° | {f(r['zigzag'], '.2f')} |")
    lines += ["", "speed = mean membrane-centroid speed for t > 2; nucleus lag = mean distance "
              "of the nucleus centroid behind the membrane centroid along the direction of "
              "motion (t > 2); chemotactic index = displacement toward the source / path length "
              "(+1 = straight to the source, only for runs with a signal); stretch = spring length − rest length; min gap = smallest "
              "membrane–nucleus node distance; turns/period/zigzag as in the ks/kb study.", ""]
    stopped = [r for r in res if not r["completed"]]
    if stopped:
        lines += ["## Stopped runs", ""] + [f"- **{r['run']}**: {r['stop']}" for r in stopped]
    open(os.path.join(study_dir, "summary.md"), "w").write("\n".join(lines) + "\n")

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(res)))

    def overlay(get, ylabel: str, fname: str, logy: bool = False) -> None:
        fig, ax = plt.subplots(figsize=(9, 5))
        for r, c in zip(res, colors):
            x, y = get(r)
            ax.plot(x, y, color=c, lw=1.2, label=f"{r['run']} ({r['label']})")
        ax.set_xlabel("$t$")
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(study_dir, fname), dpi=130)
        plt.close(fig)

    overlay(lambda r: (r["_t"], r["_lag"]), "nucleus lag behind membrane centroid",
            "compare_offset.png")
    overlay(lambda r: (r["_t"], r["_N"][:, 9]), "max spring stretch", "compare_stretch.png")
    overlay(lambda r: (r["_t"], r["_N"][:, 10]), "min membrane–nucleus gap", "compare_gap.png")
    overlay(lambda r: (r["_t"], r["_speed"]), "membrane centroid speed", "compare_speed.png")

    ncol = 4
    nrow = int(np.ceil(len(res) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    for ax, r in zip(axes.flat, res):
        ax.plot(r["_cM"][:, 0], r["_cM"][:, 1], "-", color="tab:blue", lw=1, label="membrane")
        ax.plot(r["_cN"][:, 0], r["_cN"][:, 1], ":", color="tab:red", lw=1, label="nucleus")
        ax.plot(0, 0, "k+")
        ax.set_aspect("equal")
        tag = "" if r["completed"] else f" [stopped t={r['t_end']:.2f}]"
        ax.set_title(f"{r['run']}{tag}", fontsize=10, color="k" if r["completed"] else "tab:red")
    axes.flat[0].legend(fontsize=7)
    for ax in list(axes.flat)[len(res):]:
        ax.axis("off")
    fig.suptitle(f"{cfg['study_name']}: centroid paths, t = 0 → {T:g}")
    fig.tight_layout()
    fig.savefig(os.path.join(study_dir, "trajectories.png"), dpi=110)
    plt.close(fig)
    log.info("wrote summary and plots to %s", study_dir)


if __name__ == "__main__":
    main()
