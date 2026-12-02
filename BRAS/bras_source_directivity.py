#!/usr/bin/env python3
"""BRAS loudspeakers rebuilt from their makers' geometry: computed directivity against the measured one."""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
sys.path.insert(0, os.path.join(_HERE, "..", "tools"))
from auralis.engine import radiator  # noqa: E402
from auralis.engine.bands import CENTERS  # noqa: E402
from bras_directivity import parse_complex  # noqa: E402
from loudspeaker_directivity import compare, summary  # noqa: E402

DATA = os.path.join(_HERE, "..", "data_bras", "2 Source and receiver descriptions")

# Genelec 8020: data sheet of the 8020D operating manual (same 242 x 151 x 142 mm enclosure,
# 105 mm cone, 19 mm dome and 3.0 kHz crossover as the 8020C of BRAS); positions and sizes read
# off its line drawing (scale checked on the 242 and 151 mm dimensions): woofer centre 141.3 mm
# and tweeter centre 53.1 mm below the top, centred across. Effective piston = moving part up to
# the middle of its surround: cone 71 mm, surround out to 106 mm -> 88 mm; dome ring 28 mm ->
# 23.5 mm. The drawing's edges are rounded by 8 to 19 mm (15 mm kept); the DCW waveguide around
# the tweeter and the rear port are not modelled.
GENELEC = dict(
    name="Genelec 8020 (computed)", width=0.151, height=0.230, depth=0.142, edge_radius=0.015,
    drivers=[radiator.Driver("woofer", 0.088, 0.0, 0.115 - 0.1413, (None, 3000.0)),
             radiator.Driver("tweeter", 0.0235, 0.0, 0.115 - 0.0531, (3000.0, None))],
    measured=os.path.join(_HERE, "RS5", "genelec8020_directivity.json"),
    csv=None, valid_hz=2000.0,
    notes=["Genelec 8020: box 151 x 230 x 142 mm, edges rounded 15 mm, flat pistons 88 mm "
           "(woofer) and 23.5 mm (tweeter), LR4 crossover at 3 kHz, from the maker's data "
           "sheet and line drawing",
           "the tweeter's waveguide is not modelled: the 4 and 8 kHz octaves are a flat "
           "piston in a flat baffle"])

# QSC K8: data sheet (450 x 280 x 269 mm HWD, trapezoidal, 8-inch cone, 1.75-inch compression
# driver on a 105 degree conical horn). QSC publishes neither driver positions nor the crossover:
# the woofer is centred across with equal side and bottom margins, its piston the typical
# Sd of an 8-inch cone (220 cm2 -> 167 mm). The box is rectangular (the sides taper to ~230 mm
# at the back). Woofer only: the horn decides above the crossover.
QSC = dict(
    name="QSC K8 woofer (computed)", width=0.280, height=0.450, depth=0.269, edge_radius=0.0,
    drivers=[radiator.Driver("woofer", 0.167, 0.0, -0.225 + 0.140)],
    measured=os.path.join(_HERE, "CR2", "qsc_k8_directivity.json"),
    csv=os.path.join(DATA, "QSC K8", "QSCK8_1x1_64442_MPS_front_pole.csv"), valid_hz=1000.0,
    notes=["QSC K8: box 280 x 450 x 269 mm, woofer only (167 mm piston, assumed position); "
           "the horn is not modelled: valid up to the 1 kHz octave"])

PRESETS = {"genelec": GENELEC, "qsc": QSC}


def measured_spread(csv):
    """Max - min (dB) over each ring of the measured MPS data, per octave: (N_BANDS, 181)."""
    lines = open(csv, encoding="utf-8-sig").read().splitlines()
    freqs = np.array([float(x) for x in lines[0].split(",")[1:] if x.strip()])
    sel = [(freqs >= fc / np.sqrt(2)) & (freqs < fc * np.sqrt(2)) for fc in CENTERS]
    lo = np.full((len(CENTERS), 181), np.inf)
    hi = np.full((len(CENTERS), 181), -np.inf)
    for ln in lines[1:]:
        p = ln.split(",")
        lab = p[0].strip()
        if not lab.startswith("P") or "T" not in lab:
            continue
        T = int(lab[lab.index("T") + 1:])
        v = np.array([parse_complex(x) for x in p[1:1 + len(freqs)]])
        e = np.nan_to_num(np.abs(v) ** 2, nan=0.0)
        for b, m in enumerate(sel):
            d = 10.0 * np.log10(max(float(e[m].mean()), 1e-30))
            lo[b, T], hi[b, T] = min(lo[b, T], d), max(hi[b, T], d)
    return hi - lo


def run(key, dx, edge_radius=None, out=None, conformal="off"):
    """Compute one preset, print it and its error against the measured table."""
    p = PRESETS[key]
    er = p["edge_radius"] if edge_radius is None else edge_radius
    _, rec, ff = radiator.cabinet_directivity(
        p["width"], p["height"], p["depth"], p["drivers"], dx, name=p["name"],
        notes=p["notes"], edge_radius=er, conformal=conformal)
    table = np.asarray(rec["table"])
    valid = np.array([f in rec["valid_octaves_hz"] for f in CENTERS])
    print("\n=== %s, dx %.1f mm, edge radius %.0f mm, %s (%.0f s)"
          % (key, 1e3 * dx, 1e3 * er, conformal, ff.info["runtime_s"]))
    summary(table, valid, label="computed")
    print("ring spread of the computed pattern, max over angles (dB): %s"
          % rec["asymmetry_db_per_octave"])
    _, spread, _ = radiator.octave_table(radiator.crossover_sum(ff, p["drivers"]), ff)
    print("  same, angles up to 90 deg: %s" % [round(float(np.max(s[:91])), 2) for s in spread])
    meas = np.asarray(json.load(open(p["measured"]))["table"], float)
    summary(meas, label="measured (BRAS)")
    errs = compare(table, meas, valid, label="computed - measured")
    print("model valid up to the %.0f Hz octave" % p["valid_hz"])
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        print("wrote %s" % out)
    return errs, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("preset", choices=sorted(PRESETS))
    ap.add_argument("--dx", type=float, default=0.002, help="cell size (m)")
    ap.add_argument("--edge-radius", type=float, default=None, help="override (m)")
    ap.add_argument("--conformal", default="off", choices=("off", "aniso", "default"))
    ap.add_argument("--out", help="directivity JSON (the app's import format)")
    ap.add_argument("--measured-spread", action="store_true",
                    help="also the ring spread of the measured MPS data (when on disk)")
    a = ap.parse_args()
    run(a.preset, a.dx, a.edge_radius, a.out, a.conformal)
    csv = PRESETS[a.preset]["csv"]
    if a.measured_spread:
        if csv and os.path.exists(csv):
            sp = measured_spread(csv)
            print("ring spread of the MEASURED data, max over angles (dB): %s"
                  % [round(float(np.max(s)), 1) for s in sp])
            print("  same, angles up to 90 deg: %s" % [round(float(np.max(s[:91])), 1) for s in sp])
        else:
            print("WARNING: measured MPS data not on disk (%s): no measured ring spread" % csv)


if __name__ == "__main__":
    main()
