"""Parametric study examples of the docs: loudspeaker placement, absorber thickness."""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.study import StudyResults, Vary  # noqa: E402

FIG_DIR = os.path.join(ROOT, "docs", "figures", "parametric")
BANDS = ("125", "250", "500", "1k", "2k", "4k", "8k")
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894", "#c98500", "#d55181", "#7a5cd6", "#4a4f55"]


def placement_study():
    """A 5.0 x 4.0 x 2.7 m listening room. The loudspeaker moves away from the front wall,
    on the axis of the left stereo position; three listening seats."""
    room = auralis.Room.shoebox((5.0, 4.0, 2.7), split_walls=True, materials={
        "floor": "carpet_thin", "ceiling": "acoustic_tile", "wall_x0": "plaster",
        "wall_x1": "curtain_heavy", "wall_y0": "plaster", "wall_y1": "plaster"})
    speaker = auralis.Source((0.4, 1.4, 1.2), name="speaker", directivity="speaker_2way",
                             azimuth_deg=0)
    seats = [auralis.Receiver((3.0, 2.0, 1.2), name="front seat", azimuth_deg=180),
             auralis.Receiver((3.6, 2.0, 1.2), name="middle seat", azimuth_deg=180),
             auralis.Receiver((4.2, 2.0, 1.2), name="back seat", azimuth_deg=180)]
    sim = auralis.Simulation(room, [speaker], seats, mode="survey")
    return sim, [Vary.source_position("speaker", x=list(np.round(np.linspace(0.3, 1.5, 7), 2)))]


def absorber_study():
    """An 8.0 x 5.0 x 3.0 m meeting room with a porous ceiling: thickness x flow resistivity."""
    room = auralis.Room.shoebox((8.0, 5.0, 3.0), materials={
        "floor": "carpet_thin", "walls": "plaster",
        "ceiling": auralis.Material.porous(sigma=10000, thickness_mm=25, name="ceiling wool")})
    talker = auralis.Source((1.5, 2.5, 1.2), name="talker", directivity="voice")
    seats = [auralis.Receiver((x, y, 1.2), name="seat %d" % (k + 1))
             for k, (x, y) in enumerate([(3.5, 1.6), (5.0, 3.4), (6.5, 2.5)])]
    sim = auralis.Simulation(room, [talker], seats, mode="survey")
    return sim, [Vary.thickness("ceiling", [12.5, 25, 50, 100, 200]),
                 Vary.flow_resistivity("ceiling", [5000, 15000, 40000])]


CASES = {"placement": placement_study, "absorber": absorber_study}


def compute(out):
    summary = {}
    for name, build in CASES.items():
        sim, vary = build()
        res = sim.sweep(vary, progress=True, name=name)
        res.save(os.path.join(out, name))
        summary[name] = {"duration_s": res.duration_s, "reuse": res.reuse_summary()}
        print("%s: %.1f s, %s" % (name, res.duration_s, res.reuse_summary()), flush=True)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 10.5, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 6, "savefig.dpi": 150})
    return plt


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path)
    print("figure: %s" % os.path.relpath(path, ROOT), flush=True)


def plot(out):
    plt = style()
    res = StudyResults.load(os.path.join(out, "placement"))
    x = res.vary[0].axis_values()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    c50 = res.values("C50", receiver="middle seat")
    for b, col in zip((1, 2, 3, 4, 5), SERIES):
        axes[0].plot(x, c50[:, b], marker="o", color=col, label="%s Hz" % BANDS[b])
    axes[0].set_xlabel("loudspeaker distance from the front wall (m)")
    axes[0].set_ylabel("C50 at the middle seat (dB)")
    axes[0].legend(fontsize="small", ncol=2)
    for k, seat in enumerate(("front seat", "middle seat", "back seat")):
        g = res.values("G_db", receiver=seat)
        axes[1].plot(x, g[:, 3], marker="o", color=SERIES[k], label=seat)
    axes[1].set_xlabel("loudspeaker distance from the front wall (m)")
    axes[1].set_ylabel("G at 1 kHz (dB)")
    axes[1].legend(fontsize="small")
    save(fig, "placement.png")

    res = StudyResults.load(os.path.join(out, "absorber"))
    th = np.asarray(res.vary[0].values)
    n0, n1 = len(res.vary[0].values), len(res.vary[1].values)
    t30 = res.values("T30").reshape(n0, n1, 7)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    j = res.vary[1].values.index(15000)
    for b, col in zip(range(6), SERIES):
        axes[0].plot(th, t30[:, j, b], marker="o", color=col, label="%s Hz" % BANDS[b])
    axes[0].set_xscale("log")
    axes[0].set_xticks(th)
    axes[0].set_xticklabels(["%g" % t for t in th])
    axes[0].set_xlabel("ceiling absorber thickness (mm), 15 000 Pa s/m2")
    axes[0].set_ylabel("T30, mean of the seats (s)")
    axes[0].legend(fontsize="small", ncol=2)
    for k, sigma in enumerate(res.vary[1].values):
        axes[1].plot(th, t30[:, k, 1], marker="o", color=SERIES[k],
                     label="%g Pa s/m2" % sigma)
    axes[1].set_xscale("log")
    axes[1].set_xticks(th)
    axes[1].set_xticklabels(["%g" % t for t in th])
    axes[1].set_xlabel("ceiling absorber thickness (mm)")
    axes[1].set_ylabel("T30 at 250 Hz, mean of the seats (s)")
    axes[1].legend(fontsize="small", title="flow resistivity")
    save(fig, "absorber.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="parametric_out", help="results folder")
    ap.add_argument("--plot-only", action="store_true", help="draw the figures from --out")
    ap.add_argument("--no-plot", action="store_true", help="compute only (no matplotlib)")
    a = ap.parse_args()
    if not a.plot_only:
        compute(a.out)
    if not a.no_plot:
        plot(a.out)


if __name__ == "__main__":
    main()
