"""Re-orientation analysis for signal-switch experiments (Meinhardt_nucleus.py, relative source).

For each run: heading θ(t) of the membrane centroid (velocity smoothed over 1 t.u.),
signal direction θ_s(t) from Signal.dat, misalignment Δ = wrap(θ − θ_s) in (−180°, 180°].

Metrics
    align_before  mean |Δ| over the 5 t.u. before the switch (how well it followed signal 1)
    t_half        first time after the switch with |Δ| < 90°
    t_reorient    time after the switch from which |Δ| < 30° for the rest of the run
                  (NaN if never)
    turn_sense    sign of the heading change in the first 10 t.u. after the switch
                  (+ = counter-clockwise)
    final_dev     mean |Δ| over the last 10 t.u.

Writes reorientation.md, compare_misalignment.png, compare_heading.png and
reorientation_paths.png into the study directory.

Usage:
    python3 scripts/analyze_reorientation.py experiments/nucleus/exp8_reorientation/config.yaml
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_study import load_dat  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)
ALIGNED = 30.0   # degrees


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def heading(t: np.ndarray, c: np.ndarray, window: float = 1.0) -> np.ndarray:
    dt = np.median(np.diff(t))
    k = max(1, int(round(0.5 * window / dt)))
    th = np.full(len(t), np.nan)
    d = c[2 * k:] - c[:-2 * k]
    th[k:-k] = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return th


def analyze(run: str, d: str, switch: float | None) -> dict:
    N = load_dat(os.path.join(d, "Nucleus.dat"))
    G = load_dat(os.path.join(d, "Signal.dat"))
    n = min(len(N), len(G) + 1)
    t, c = N[:n, 0], N[:n, 3:5]
    th_s = np.concatenate([[G[0, 3]], G[: n - 1, 3]])
    th = heading(t, c)
    dev = wrap(th - th_s)
    ad = np.abs(dev)
    out = dict(run=run, t=t, c=c, th=th, th_s=th_s, dev=dev, t_end=float(t[-1]))
    ref = switch if switch is not None else 15.0
    pre = (t > ref - 5) & (t < ref)
    out["align_before"] = float(np.nanmean(ad[pre]))
    out["final_dev"] = float(np.nanmean(ad[t > t[-1] - 10]))
    if switch is None:
        out.update(t_half=np.nan, t_reorient=np.nan, turn_sense="")
        return out
    after = t >= switch
    ta, aa = t[after], ad[after]
    ok = np.isfinite(aa)
    half = np.where(ok & (aa < 90))[0]
    out["t_half"] = float(ta[half[0]] - switch) if len(half) else np.nan
    bad = np.where(ok & (aa >= ALIGNED))[0]
    if len(bad) == 0:
        out["t_reorient"] = 0.0
    elif bad[-1] + 1 < len(ta) - 10:
        out["t_reorient"] = float(ta[bad[-1] + 1] - switch)
    else:
        out["t_reorient"] = np.nan
    early = (t >= switch) & (t <= switch + 10) & np.isfinite(th)
    dth = np.nansum(wrap(np.diff(th[early])))
    out["turn_sense"] = "CCW" if dth > 0 else "CW"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    args = parser.parse_args()
    cfg_path = os.path.abspath(args.config)
    study_dir = os.path.dirname(cfg_path)
    cfg = yaml.safe_load(open(cfg_path))

    res = []
    for run, vals in cfg["runs"].items():
        d = os.path.join(study_dir, run)
        if not os.path.exists(os.path.join(d, "Signal.dat")):
            continue
        p = {**cfg.get("overrides", {}), **vals}
        r = analyze(run, d, p.get("switch_time"))
        r["label"] = (f"ηs={p.get('eta_s', 0):g}, " +
                      (f"{p.get('signal_angle', 0):g}° → {p['switch_angle']:g}° at t={p['switch_time']:g}"
                       if p.get("switch_time") is not None else "no switch"))
        r["switch"] = p.get("switch_time")
        res.append(r)

    def f(x: float, fmt: str) -> str:
        return "never" if x != x else format(x, fmt)

    lines = [f"# {cfg['study_name']}: re-orientation", "",
             "| Run | signal | t_end | \\|Δ\\| before switch | t to \\|Δ\\|<90° "
             f"| re-orientation time (\\|Δ\\|<{ALIGNED:g}° for good) | turn sense | \\|Δ\\| last 10 t.u. |",
             "|---|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['run']} | {r['label']} | {r['t_end']:.1f} | {r['align_before']:.0f}° "
                     f"| {f(r['t_half'], '.1f') if r['switch'] is not None else '–'} "
                     f"| {f(r['t_reorient'], '.1f') if r['switch'] is not None else '–'} "
                     f"| {r['turn_sense'] or '–'} | {r['final_dev']:.0f}° |")
    lines += ["", "Δ = heading of the membrane centroid (smoothed over 1 t.u.) minus signal "
              "direction. Times are measured from the switch.", ""]
    open(os.path.join(study_dir, "reorientation.md"), "w").write("\n".join(lines) + "\n")

    colors = plt.cm.viridis(np.linspace(0, 0.85, len(res)))
    for key, ylabel, fname in (("dev", "misalignment Δ (deg)", "compare_misalignment.png"),
                               ("th", "heading θ (deg)", "compare_heading.png")):
        fig, ax = plt.subplots(figsize=(10, 5))
        for r, col in zip(res, colors):
            ax.plot(r["t"], r[key], color=col, lw=1.2, label=f"{r['run']} ({r['label']})")
            if key == "th":
                ax.plot(r["t"], wrap(r["th_s"]), "--", color=col, lw=0.8)
        if key == "dev":
            for y in (-ALIGNED, ALIGNED):
                ax.axhline(y, color="0.6", ls=":", lw=1)
        ax.axvline(15, color="k", ls="--", lw=0.8)
        ax.set_xlabel("$t$")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-185, 185)
        ax.set_yticks(range(-180, 181, 45))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(study_dir, fname), dpi=130)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(res), figsize=(4.5 * len(res), 4.5))
    for ax, r in zip(np.atleast_1d(axes), res):
        c = r["c"]
        sw = r["switch"]
        m1 = r["t"] < (sw if sw is not None else np.inf)
        ax.plot(c[m1, 0], c[m1, 1], color="tab:blue", lw=1.2, label="before switch")
        ax.plot(c[~m1, 0], c[~m1, 1], color="tab:red", lw=1.2, label="after switch")
        ax.plot(0, 0, "k+")
        ax.set_aspect("equal")
        ax.set_title(f"{r['run']}\n{r['label']}", fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(study_dir, "reorientation_paths.png"), dpi=110)
    plt.close(fig)
    log.info("wrote reorientation.md and plots to %s", study_dir)


if __name__ == "__main__":
    main()
