"""Tables and figures of the transition frequency page, from saved BRAS bench runs."""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "BRAS"))

from bras_jnd import JND  # noqa: E402
from bras_treble_metrics import errors, read_report, summary  # noqa: E402

DETAILS = """\
RUNS is a folder of bench runs (bras_variant.py, bras_refuse.py, bras_joint.py):
  sweep/{cr1,cr2}_fc{250,0,710,1000}/   report.csv and timing.json (fc 0 = automatic)
  waveonly/cr2_wo2000/                  the wave solver alone up to 2 kHz (timing.json)
  joint/cr2_joint.csv                   bras_joint.py on the CR2 runs and the wave-only run
  refuse/cr1_fc710_at352_no/            the 710 Hz wave band joined at 352 Hz
  refuse/{cr1,cr2}_fc0_at0_air/         the automatic runs with air in the wave band
  refuse/cr1_fc1000_at0_air/            the 1 kHz run with air in the wave band
  q2/cr1_fc352_ppw18/                   352 Hz on a grid twice as fine (fdtd_ppw 18)
It prints the tables of the page and writes sweep_cr1_cr2.png, joint_cr2.png and
cr1_variants.png into OUT. A figure whose runs are missing is skipped with a warning.
"""

ROOMS = (("cr1", "CR1 (door at 30.4°)"), ("cr2", "CR2"))
SWEEP_FC = (250, 0, 710, 1000)
OCT = ("125", "250", "500", "1k")
OCT_TICKS = ("125 Hz", "250 Hz", "500 Hz", "1 kHz")
HYBRIDS = (("hybrid_250", "hybrid, 250 Hz"), ("hybrid_447", "hybrid, 447 Hz (auto)"),
           ("hybrid_710", "hybrid, 710 Hz"), ("hybrid_1000", "hybrid, 1 kHz"))
WAVE_ONLY = "wave_only_2000"
WAVE_ONLY_FC = 2000.0
CR1_VARIANTS = (("automatic, 352 Hz", "sweep/cr1_fc0"),
                ("352 Hz, grid twice as fine", "q2/cr1_fc352_ppw18"),
                ("352 Hz, joined from the 710 Hz grid", "refuse/cr1_fc710_at352_no"),
                ("710 Hz", "sweep/cr1_fc710"),
                ("1 kHz, air in the wave band", "refuse/cr1_fc1000_at0_air"))
AIR_RUNS = (("CR1, automatic, air in the wave band", "refuse/cr1_fc0_at0_air"),
            ("CR2, automatic, air in the wave band", "refuse/cr2_fc0_at0_air"))
RAYS_RUN = "sweep/cr2_fc0"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
COL = ("#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#191919")
C_HYB = {"hybrid_250": COL[2], "hybrid_447": COL[0], "hybrid_710": COL[1],
         "hybrid_1000": COL[3]}
C_WAVE, C_MEAS = COL[4], COL[5]


def warn(msg):
    print("[transition_figures] WARNING: %s" % msg)


def jnd(path):
    """(mean |d|/JND, share within 1 JND in %) of a report.csv, as bras_jnd.py prints them."""
    vals = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            for key, j, rel in JND:
                if r[key] in ("", None):
                    continue
                vals.append(abs(float(r[key])) / (j * float(r[rel]) if rel else j))
    v = np.asarray(vals)
    return float(v.mean()), float(100.0 * (v <= 1.0).mean())


def timing(run_dir):
    """Transition (Hz), air cells, grid step (m), wave solver time (s, all sources) and total
    time (s) of a bras_variant run."""
    t = json.load(open(os.path.join(run_dir, "timing.json")))
    st = next(v for k, v in t.items() if k.startswith("stats_"))
    return (float(st["fdtd_fc"]), int(st["fdtd_cells"]), float(st["fdtd_dx"]),
            float(sum(t["low_bands_s"])), float(t["total_s"]))


def sweep_table(runs):
    """{room: [row per transition]} of the sweep, printed as the page's tables."""
    out = {}
    for room, title in ROOMS:
        rows = []
        for fc in SWEEP_FC:
            d = os.path.join(runs, "sweep", "%s_fc%d" % (room, fc))
            rep = os.path.join(d, "report.csv")
            if not os.path.exists(rep):
                warn("%s missing, skipped" % rep)
                continue
            m, share = jnd(rep)
            tre = summary(errors(read_report(rep)))
            fc_run, cells, dx, t_wave, t_all = timing(d)
            rows.append(dict(fc=fc_run, auto=fc == 0, jnd=m, share=share, cells=cells, dx=dx,
                             t_wave=t_wave, t_all=t_all, **tre))
        out[room] = rows
        print("\n%s" % title)
        print("%-12s %6s %6s | %6s %6s %6s %7s | %10s %7s %8s %7s" % (
            "transition", "JND", "<=1", "T30 %", "EDT %", "Ts %", "C80 dB", "air cells",
            "dx cm", "wave s", "total s"))
        for r in rows:
            name = "%.0f Hz%s" % (r["fc"], " auto" if r["auto"] else "")
            print("%-12s %6.2f %5.0f%% | %6.1f %6.1f %6.1f %+7.2f | %10d %7.2f %8.1f %7.0f" % (
                name, r["jnd"], r["share"], r["T30"], r["EDT"], r["Ts"], r["C80"], r["cells"],
                100 * r["dx"], r["t_wave"], r["t_all"]))
    wo = os.path.join(runs, "waveonly", "cr2_wo2000")
    if os.path.exists(os.path.join(wo, "timing.json")):
        fc_run, cells, dx, t_wave, t_all = timing(wo)
        print("\nCR2, wave solver alone to %.0f Hz: %d air cells, dx %.2f cm, wave %.0f s, total "
              "%.0f s" % (fc_run, cells, 100 * dx, t_wave, t_all))
    return out


def report_line(runs, rel, label):
    """One printed line (JND and the errors of the microphone mean) of a run outside the sweep."""
    rep = os.path.join(runs, rel, "report.csv")
    if not os.path.exists(rep):
        warn("%s missing, skipped" % rep)
        return
    m, share = jnd(rep)
    tre = summary(errors(read_report(rep)))
    print("%-40s %5.2f JND %4.0f %%  T30 %5.1f %%  EDT %5.1f %%  Ts %5.1f %%" % (
        label, m, share, tre["T30"], tre["EDT"], tre["Ts"]))


def read_joint(path):
    """{(run, kind, band): {"level": [dB per pair], "T30": [...], "EDT": [...]}}."""
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cell = out.setdefault((r["run"], r["kind"], r["band"]),
                                  {"level": [], "T30": [], "EDT": []})
            cell["level"].append(float(r["level_db"]))
            for key in ("T30", "EDT"):
                if r[key] not in ("", "None", None):
                    cell[key].append(float(r[key]))
    return out


def energy_mean_db(levels):
    """Level of the mean energy over the pairs (dB)."""
    return 10.0 * np.log10(np.mean(10.0 ** (np.asarray(levels) / 10.0)))


def level_diff(joint, run, kind, band):
    """Level of a run minus the wave-only run, energy mean over the pairs (dB)."""
    return (energy_mean_db(joint[(run, kind, band)]["level"])
            - energy_mean_db(joint[(WAVE_ONLY, kind, band)]["level"]))


def thirds_below(joint, f_top):
    """Third-octave centres (Hz) of the joint CSV whose upper edge stays below f_top."""
    bands = sorted({float(b) for (_r, kind, b) in joint if kind == "third"})
    return [f for f in bands if f * 2 ** (1 / 6) <= f_top]


def rays_alone(runs, key):
    """Mean over the pairs of a parameter of the geometrical part alone (parts.csv), per
    octave of OCT, or None when the file is missing."""
    path = os.path.join(runs, RAYS_RUN, "parts.csv")
    if not os.path.exists(path):
        warn("%s missing: no rays-alone row" % path)
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["part"] == "geo"]
    return [np.mean([float(r[key]) for r in rows if r["band"] == b and r[key]]) for b in OCT]


def joint_table(joint, rays=None):
    """Prints the octave level differences and the mean T30 and EDT of the CR2 runs.
    rays: {key: values per octave} of the geometrical part alone."""
    print("\nCR2 joint: octave level minus the wave-only run (dB, energy mean of the pairs)")
    print("%-24s" % "" + "".join("%8s" % b for b in OCT))
    for run, label in HYBRIDS:
        print("%-24s" % label + "".join("%+8.2f" % level_diff(joint, run, "octave", b)
                                        for b in OCT))
    for key in ("T30", "EDT"):
        print("\nCR2 joint: %s per octave (s, mean of the pairs)" % key)
        print("%-24s" % "" + "".join("%8s" % b for b in OCT))
        for run, label in ((WAVE_ONLY, "wave solver only"),) + HYBRIDS + (("measured",
                                                                          "measured"),):
            print("%-24s" % label + "".join("%8.2f" % np.mean(joint[(run, "octave", b)][key])
                                            for b in OCT))
        if rays and rays.get(key) is not None:
            print("%-24s" % "rays alone" + "".join("%8.2f" % v for v in rays[key]))


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def fig_sweep(plt, sweep, out):
    """JND (top) and error of the microphone mean (bottom) of the sweep, CR1 left, CR2 right."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    ticks = [250, 352, 447, 710, 1000]
    for col, (room, title) in enumerate(ROOMS):
        rows = sweep.get(room, [])
        if not rows:
            continue
        fc = [r["fc"] for r in rows]
        ax = axes[0, col]
        y = [r["jnd"] for r in rows]
        ax.plot(fc, y, "-o", color=COL[0], lw=2, ms=8)
        for x, v in zip(fc, y):
            ax.annotate("%.2f" % v, (x, v), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=9, color=INK)
        lo, hi = min(y), max(y)
        ax.set_ylim(lo - 0.08 * (hi - lo) - 0.01, hi + 0.18 * (hi - lo) + 0.01)
        ax.set_title("%s: our metric (T30, C50, Ts, level)" % title, loc="left", color=INK,
                     fontsize=11)
        ax.set_ylabel("mean |error| in JND", color=INK2)
        ax = axes[1, col]
        for k, key in enumerate(("T30", "EDT", "Ts")):
            ax.plot(fc, [r[key] for r in rows], "-o", color=COL[k], lw=2, ms=8, label=key)
        ax.set_title("%s: error of the 2-mic mean per octave" % title, loc="left",
                     color=INK, fontsize=11)
        ax.set_ylabel("mean |error| (%)", color=INK2)
        ax.legend(frameon=False, fontsize=9)
        for ax in axes[:, col]:
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlabel("transition frequency (Hz)", color=INK2)
            style(ax)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("-> %s" % out)


def fig_joint(plt, joint, out):
    """Hybrid runs of CR2 against the wave solver alone: octave level, T30, EDT and
    third-octave level around the transition."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    x = np.arange(len(OCT))
    ax = axes[0, 0]
    w = 0.2
    for k, (run, label) in enumerate(HYBRIDS):
        ax.bar(x + (k - 1.5) * w, [level_diff(joint, run, "octave", b) for b in OCT], w * 0.9,
               color=C_HYB[run], label=label)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, OCT_TICKS)
    ax.set_ylabel("level, hybrid minus wave only (dB)", color=INK2)
    ax.set_title("Octave level against the wave-only run", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    shown = ((WAVE_ONLY, "wave solver only (to 2 kHz)", C_WAVE, "-"),
             ("hybrid_447", "hybrid, 447 Hz (auto)", C_HYB["hybrid_447"], "-"),
             ("hybrid_710", "hybrid, 710 Hz", C_HYB["hybrid_710"], "-"),
             ("measured", "measured", C_MEAS, "--"))
    for ax, key in ((axes[0, 1], "T30"), (axes[1, 0], "EDT")):
        for run, label, color, ls in shown:
            ax.plot(x, [np.mean(joint[(run, "octave", b)][key]) for b in OCT], ls, marker="o",
                    color=color, lw=2, ms=8, label=label)
        ax.set_xticks(x, OCT_TICKS)
        ax.set_ylabel("%s (s), mean of 10 pairs" % key, color=INK2)
        ax.set_title("%s per octave" % key, loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    ax = axes[1, 1]
    thirds = thirds_below(joint, WAVE_ONLY_FC)
    for run, label in HYBRIDS[1:3]:
        ax.semilogx(thirds, [level_diff(joint, run, "third", "%.0f" % f) for f in thirds], "-o",
                    color=C_HYB[run], lw=2, ms=6, label=label)
        ax.axvline(float(run.split("_")[1]), color=C_HYB[run], lw=1, ls=":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([63, 125, 250, 500, 1000], ["63", "125", "250", "500", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("third-octave band (Hz); dotted: transition", color=INK2)
    ax.set_ylabel("level, hybrid minus wave only (dB)", color=INK2)
    ax.set_title("Third-octave level around the transition", loc="left", color=INK,
                 fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.suptitle("CR2: is the hybrid joint seamless? (wave solver alone up to 2 kHz)",
                 color=INK, fontsize=12)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("-> %s" % out)


def fig_cr1_variants(plt, runs, out):
    """CR1: signed error of the 2-mic mean per octave and source, for several variants."""
    found = [(label, os.path.join(runs, rel, "report.csv")) for label, rel in CR1_VARIANTS]
    missing = [p for _l, p in found if not os.path.exists(p)]
    if missing:
        warn("cr1_variants.png skipped, missing: %s" % ", ".join(missing))
        return
    bands = ("125", "250", "500", "1k", "2k", "4k")
    ticks = ("125 Hz", "250 Hz", "500 Hz", "1 kHz", "2 kHz", "4 kHz")
    err = [(label, errors(read_report(p), bands)) for label, p in found]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True, sharex=True)
    x = np.arange(len(bands))
    for row, key in enumerate(("T30", "EDT")):
        for col, (src, where) in enumerate((("LS1", "chamber"), ("LS2", "laboratory"))):
            ax = axes[row, col]
            for k, (label, e) in enumerate(err):
                ax.plot(x, e[key][src], "-o", color=COL[k], lw=2, ms=7, label=label)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(x, ticks)
            ax.set_title("%s, source %s (in the %s)" % (key, src, where), loc="left",
                         color=INK, fontsize=11)
            ax.set_ylabel("error of the 2-mic mean (%)", color=INK2)
            style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("CR1, door at 30.4°: where the reverberation is too long", color=INK,
                 fontsize=12)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("-> %s" % out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=DETAILS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", help="folder of the saved bench runs (layout below)")
    ap.add_argument("out", help="folder for the figures")
    ap.add_argument("--no-figures", action="store_true", help="print the tables only")
    a = ap.parse_args(argv)
    sweep = sweep_table(a.runs)
    print("\nCR1: the effect of the grid at the automatic transition")
    for label, rel in CR1_VARIANTS:
        report_line(a.runs, rel, label)
    print("\nAir in the wave band")
    for label, rel in AIR_RUNS:
        report_line(a.runs, rel, label)
    jpath = os.path.join(a.runs, "joint", "cr2_joint.csv")
    joint = None
    if os.path.exists(jpath):
        joint = read_joint(jpath)
        joint_table(joint, {k: rays_alone(a.runs, k) for k in ("T30", "EDT")})
    else:
        warn("%s missing: no joint table or figure" % jpath)
    if a.no_figures:
        return 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    if any(sweep.values()):
        fig_sweep(plt, sweep, os.path.join(a.out, "sweep_cr1_cr2.png"))
    if joint is not None:
        fig_joint(plt, joint, os.path.join(a.out, "joint_cr2.png"))
    fig_cr1_variants(plt, a.runs, os.path.join(a.out, "cr1_variants.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
