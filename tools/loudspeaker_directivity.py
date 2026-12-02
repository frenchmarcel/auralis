#!/usr/bin/env python3
"""Loudspeaker directivity from geometry: a box cabinet with pistons, or the check against a vibrating cap on a sphere."""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from auralis.engine import radiator  # noqa: E402
from auralis.engine.bands import CENTERS  # noqa: E402
from auralis.engine.directivity import Directivity  # noqa: E402

ANGLES = (0, 30, 60, 90, 120, 150, 180)


def db(t):
    return 10.0 * np.log10(np.maximum(np.asarray(t, float), 1e-12))


def summary(table, valid=None, spread=None, label="pattern"):
    """Print the table in dB at a few angles, its directivity index and its ring spread."""
    di = Directivity(np.asarray(table, float)).directivity_index_db()
    th = np.linspace(0.0, 180.0, table.shape[1])
    print("%s (dB re on-axis)" % label)
    print("  octave " + "".join("%7d" % a for a in ANGLES) + "    DI  spread")
    for b, fc in enumerate(CENTERS):
        row = [np.interp(a, th, db(table[b])) for a in ANGLES]
        sp = "" if spread is None else "%7.1f" % float(np.max(spread[b]))
        flag = "" if valid is None or valid[b] else "  (beyond the grid)"
        print("  %6.0f " % fc + "".join("%7.1f" % v for v in row) + "%7.1f" % di[b] + sp + flag)


def compare(table, ref, valid, floor_db=-20.0, label="error"):
    """dB difference table - ref per octave and angle, its solid-angle RMS and its maximum
    where ref is above floor_db (nulls excluded). Returns {octave: (rms, max, dDI)}."""
    th = np.linspace(0.0, 180.0, table.shape[1])
    w = np.sin(np.radians(th))
    di = Directivity(np.asarray(table, float)).directivity_index_db()
    di_r = Directivity(np.asarray(ref, float)).directivity_index_db()
    out = {}
    print("%s (dB, computed - reference)" % label)
    print("  octave " + "".join("%7d" % a for a in ANGLES) + "    RMS    max   dDI")
    for b, fc in enumerate(CENTERS):
        if not valid[b]:
            continue
        d = db(table[b]) - db(ref[b])
        ok = db(ref[b]) > floor_db
        rms = float(np.sqrt(np.sum(w * d * d) / np.sum(w)))
        mx = float(np.max(np.abs(d[ok])))
        out[float(fc)] = (rms, mx, float(di[b] - di_r[b]))
        print("  %6.0f " % fc + "".join("%7.2f" % np.interp(a, th, d) for a in ANGLES)
              + "%7.2f%7.2f%7.2f" % (rms, mx, di[b] - di_r[b]))
    return out


def sphere_check(a):
    """Vibrating cap on a rigid sphere against the Legendre series."""
    scene = radiator.sphere_scene(a.radius, a.cap, a.subdiv)
    ff = radiator.far_field(scene, {"cap": radiator.layer_source(scene, 1)}, a.dx,
                            f_max=a.f_max, conformal=a.conformal, engine=a.engine,
                            dispersion=not a.no_dispersion)
    table, spread, valid = radiator.octave_table(ff.H["cap"], ff)
    ka = 2.0 * np.pi * ff.freqs * a.radius / 343.0
    ct = np.cos(np.radians(ff.theta_deg))
    Ha = np.stack([radiator.sphere_cap_far_field(k, a.cap, ct) for k in ka])[:, :, None]
    ref, _, _ = radiator.octave_table(Ha, ff)
    print("sphere radius %.3f m, cap %.0f deg, dx %.2f mm, conformal %s, %s wavenumber"
          % (a.radius, a.cap, 1e3 * a.dx, a.conformal,
             "continuous" if a.no_dispersion else "grid"))
    summary(ref, valid, label="closed form")
    summary(table, valid, spread, label="wave solver + Kirchhoff")
    res = compare(table, ref, valid)
    if a.out:
        json.dump({"radius": a.radius, "cap_deg": a.cap, "dx": a.dx, "conformal": a.conformal,
                   "errors": {str(k): v for k, v in res.items()},
                   "spread_db": [float(np.max(s)) for s in spread], "info": {
                       k: (v if not isinstance(v, tuple) else list(v))
                       for k, v in ff.info.items()}}, open(a.out, "w"), indent=1)


def parse_driver(s):
    """name:diameter:y:z[:low_crossover:high_crossover] (m, Hz; '-' for none)."""
    p = s.split(":")
    if len(p) not in (4, 6):
        raise argparse.ArgumentTypeError("driver: name:diameter:y:z[:low:high]")
    xo = [None, None] if len(p) == 4 else [None if v in ("-", "") else float(v) for v in p[4:]]
    return radiator.Driver(p[0], float(p[1]), float(p[2]), float(p[3]), tuple(xo))


def box(a):
    """Box cabinet with flat pistons: writes the JSON the app imports."""
    _, rec, ff = radiator.cabinet_directivity(
        a.width, a.height, a.depth, a.driver, a.dx, f_max=a.f_max, name=a.name,
        notes=a.note or [], conformal=a.conformal, engine=a.engine, edge_radius=a.edge_radius,
        dispersion=not a.no_dispersion)
    table = np.asarray(rec["table"])
    valid = np.array([f in rec["valid_octaves_hz"] for f in CENTERS])
    summary(table, valid, label=a.name)
    print("ring spread per octave (dB): %s" % rec["asymmetry_db_per_octave"])
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    print("wrote %s" % a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sphere-check", help="vibrating cap on a rigid sphere vs closed form")
    s.add_argument("--radius", type=float, default=0.1, help="sphere radius (m)")
    s.add_argument("--cap", type=float, default=30.0, help="cap half-angle (deg); 180 = pulsating")
    s.add_argument("--subdiv", type=int, default=6, help="icosphere subdivisions")
    s.add_argument("--out", help="JSON file of the errors")
    b = sub.add_parser("box", help="box cabinet with flat pistons -> directivity JSON")
    b.add_argument("--width", type=float, required=True, help="outer width (m)")
    b.add_argument("--height", type=float, required=True, help="outer height (m)")
    b.add_argument("--depth", type=float, required=True, help="outer depth (m)")
    b.add_argument("--edge-radius", type=float, default=0.0, help="rounded edges (m)")
    b.add_argument("--driver", type=parse_driver, action="append", required=True,
                   help="name:diameter:y:z[:low:high]: effective piston diameter, centre from "
                        "the baffle centre (m, z up), crossover frequencies (Hz, '-' none)")
    b.add_argument("--name", default="loudspeaker")
    b.add_argument("--note", action="append", help="note stored in the file (repeatable)")
    b.add_argument("--out", required=True, help="output JSON (the app's import format)")
    for p in (s, b):
        p.add_argument("--dx", type=float, default=0.003, help="cell size (m)")
        p.add_argument("--f-max", type=float, default=None,
                       help="highest frequency kept (default: 10 cells per wavelength)")
        p.add_argument("--conformal", default="off", choices=("off", "aniso", "default"))
        p.add_argument("--engine", default="auto")
        p.add_argument("--no-dispersion", action="store_true",
                       help="transform with 2 pi f / c instead of the grid's wavenumber")
    a = ap.parse_args()
    sphere_check(a) if a.cmd == "sphere-check" else box(a)


if __name__ == "__main__":
    main()
