#!/usr/bin/env python3
"""Wave-band absorption that reproduces the Eyring calibration of the BRAS fitted materials."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from bras_eyring import obj_areas_volume                         # noqa: E402
from bras_variant import _parse_value, apply_overrides          # noqa: E402
from auralis.engine import rirmetrics as rm                     # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m, config_speed_of_sound  # noqa: E402
from auralis.engine.pipeline import (ReceiverDef, SourceDef,    # noqa: E402
                                     precompute_low_bands)
from auralis.engine.project import build_config, build_scene    # noqa: E402

OCT = np.array([63.0, 125.0, 250.0, 500.0, 1000.0])



DETAILS = """\
BRAS fitted each room's absorption so that EYRING's formula gives the measured reverberation
time of that room (Documentation.pdf 3.2.1; for CR1, each room separately on its own closed
model). A wave solver given the same alphas decays more slowly in a field that is not diffuse
(modes that graze the walls). This tool repeats BRAS's procedure with the wave solver in place
of Eyring, on the same closed room model and without any measured response: it runs the wave
band of the closed room, compares its octave T30 with Eyring for the same alphas, and scales
the room's tabulated alphas of the wave band (absorption_full) by T_wave / T_Eyring per
octave. The geometrical solver keeps the fitted alphas, which reproduce Eyring already.
It is a calibration on a model, a labelled exception: use it only for alphas that come from an
Eyring room calibration, never for library materials.
Usage: bras_wave_alpha.py BASE_MANIFEST -o OUT_MANIFEST --room CLOSED_MANIFEST [--room ...]
       [--fc HZ] [--iterations N] [--set KEY=VALUE ...]
"""

def octave_alpha(mat):
    """Octave alphas (63 Hz-1 kHz) of a manifest material: mean of the three third octaves."""
    f = np.asarray(mat["absorption_full"]["f"], float)
    a = np.asarray(mat["absorption_full"]["alpha"], float)
    out = []
    for fo in OCT:
        sel = (f > fo / 2 ** (1 / 2) * 1.01) & (f < fo * 2 ** (1 / 2) / 1.01)
        out.append(a[sel].mean())
    return np.array(out)


def eyring(man, base_dir, cfg):
    """Eyring T (63 Hz-1 kHz) of a closed-room manifest. Air (ISO 9613-1) only when the wave
    band has it too (BakeConfig.wave_air): the comparison must hold the same losses."""
    area, V = obj_areas_volume(os.path.join(base_dir, man["geometry"]["obj"]))
    S = sum(area.values())
    A = sum(area[k] * octave_alpha(man["materials"][k]) for k in area if k in man["materials"])
    m = 0.0
    if getattr(cfg, "wave_air", False):
        m = np.asarray(air_attenuation_db_per_m(OCT, cfg.temperature_c, cfg.humidity_percent,
                                                cfg.pressure_kpa)) / (10 * np.log10(np.e))
    c = config_speed_of_sound(cfg)
    return 24 * np.log(10) * V / c / (-S * np.log(1 - A / S) + 4 * m * V)


def wave_t30(man, base_dir, cfg):
    """Octave T30 (63 Hz-1 kHz) of the wave band, mean over the manifest's pairs (one grid)."""
    scene = build_scene(man, base_dir)
    cfg.output_layout = "stereo"                 # one probe per receiver: the pressure
    src = SourceDef(name="src", position=np.asarray(man["pairs"][0]["source"], float))
    rcvs = [ReceiverDef(name=p["label"], position=np.asarray(p["receiver"], float))
            for p in man["pairs"]]
    low = precompute_low_bands(scene, src, rcvs, cfg)
    if len(low) != len(rcvs):
        raise RuntimeError("the wave band did not run for every receiver")
    t = []
    for r in rcvs:
        ir = np.asarray(low[r.name][0], dtype=np.float64)
        m = rm.band_metrics_at(ir, cfg.fs, list(OCT))
        t.append([np.nan if v is None else v for v in m["T30"]])
    return np.nanmean(np.array(t), axis=0), low[rcvs[0].name][2]


def scale_full(mat, f_oct, k):
    """Copy of a material with absorption_full multiplied by k(f) (log-frequency interpolation,
    held flat outside the octaves)."""
    out = json.loads(json.dumps(mat))
    f = np.asarray(out["absorption_full"]["f"], float)
    kf = np.interp(np.log(f), np.log(f_oct), k)
    a = np.clip(np.asarray(out["absorption_full"]["alpha"], float) * kf, 0.0, 0.99)
    out["absorption_full"]["alpha"] = [round(float(x), 5) for x in a]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=DETAILS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", help="the bench manifest to derive from")
    ap.add_argument("-o", "--out", required=True, help="new manifest (same folder as the base)")
    ap.add_argument("--room", action="append", required=True,
                    help="closed-room manifest: its materials are calibrated on it")
    ap.add_argument("--fc", type=float, default=0.0,
                    help="crossover of the calibration runs (0: the base manifest's setting)")
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, _, val = item.partition("=")
        overrides[key.strip()] = _parse_value(val.strip())
    base = json.load(open(args.manifest))
    new = json.loads(json.dumps(base))
    notes = {}
    for room_path in args.room:
        room = json.load(open(room_path))
        rdir = os.path.dirname(os.path.abspath(room_path))
        cfg0 = apply_overrides(build_config(room), overrides)
        if args.fc > 0:
            cfg0.fdtd_fcross = args.fc
        elif float(base["engine"].get("fdtd_fcross", 0)) > 0:
            cfg0.fdtd_fcross = float(base["engine"]["fdtd_fcross"])
        cfg0.fdtd = True
        t_eyr = eyring(room, rdir, cfg0)
        k = np.ones(len(OCT))
        hist = []
        for it in range(args.iterations + 1):
            cur = json.loads(json.dumps(room))
            for name in cur["materials"]:
                cur["materials"][name] = scale_full(room["materials"][name], OCT, k)
            cfg = apply_overrides(build_config(cur), overrides)
            cfg.fdtd, cfg.fdtd_fcross = True, cfg0.fdtd_fcross
            t_w, fc = wave_t30(cur, rdir, cfg)
            ok = OCT * 2 ** 0.5 <= 1.5 * fc
            print("[wave_alpha] %s iteration %d (fc %.0f Hz): T30 wave %s, Eyring %s, k %s"
                  % (room["name"], it, fc, np.round(t_w, 2).tolist(),
                     np.round(t_eyr, 2).tolist(), np.round(k, 3).tolist()))
            hist.append({"k": k.tolist(), "T30_wave": t_w.tolist()})
            if it == args.iterations:
                break
            # 63 Hz is calibrated with 125 Hz: a few sparse modes there do not follow the
            # absorption (the T30 of the closed laboratory stays put when its alpha halves)
            upd = np.where(ok & np.isfinite(t_w), t_w / t_eyr, 1.0)
            k = k * upd
            k[0] = k[1]
            last = int(np.nonzero(ok)[0][-1])
            k[last + 1:] = k[last]
        notes[room["name"]] = {"fc": fc, "octaves": OCT.tolist(), "T_eyring":
                               t_eyr.tolist(), "iterations": hist}
        for name in room["materials"]:
            if name not in new["materials"]:
                raise ValueError("material %s of %s is not in the base manifest"
                                 % (name, room_path))
            new["materials"][name] = scale_full(base["materials"][name], OCT, k)
            new["materials"][name]["_note_wave_alpha"] = (
                "absorption_full (wave band) scaled per octave by %s so that the wave band of "
                "the closed room %s decays as Eyring with the fitted alphas; absorption (rays) "
                "unchanged" % (np.round(k, 3).tolist(), room["name"]))
    new["name"] = os.path.splitext(os.path.basename(args.out))[0]
    new["_note_wave_alpha"] = notes
    with open(args.out, "w") as fh:
        json.dump(new, fh, indent=1)
    print("[wave_alpha] -> %s" % args.out)


if __name__ == "__main__":
    main()
