# -*- coding: utf-8 -*-
"""Command-line helpers for models: `convert` (any supported format to OBJ) and `check`."""
from __future__ import annotations

import argparse
import json
import sys

from .model import FORMATS, load_model

FORMAT_LIST = ", ".join(FORMATS)


def _model_options(ap):
    ap.add_argument("--unit", default="m", choices=("m", "cm", "mm"),
                    help="unit of the file's coordinates (default m; IFC and SketchUp are "
                         "always metres)")
    ap.add_argument("--up", default="z", choices=("z", "y"), dest="up_axis",
                    help="up axis of the file (default z); a Y-up model is turned Z-up")
    ap.add_argument("--ifc-space", default=None, metavar="GLOBALID",
                    help="IFC only: use this IfcSpace's closed shell as the room")
    ap.add_argument("--ifc-exclude", default=None, metavar="CLASSES",
                    help="IFC only: comma-separated classes to leave out (default: spaces, "
                         "openings, annotations, grids, sites, proxies)")


def _load(a):
    exclude = None if a.ifc_exclude is None else [c for c in a.ifc_exclude.split(",") if c]
    return load_model(a.model, unit=a.unit, up_axis=a.up_axis, ifc_space=a.ifc_space,
                      ifc_exclude=exclude)


def convert(argv=None):
    """Convert a model to OBJ, one `usemtl` per layer. Returns the exit code."""
    ap = argparse.ArgumentParser(
        prog="auralis convert",
        description="Convert a room model to Wavefront OBJ in metres with Z up, keeping its "
                    "layers as usemtl names. Reads %s." % FORMAT_LIST)
    ap.add_argument("model", help="input model file")
    ap.add_argument("output", help="output .obj file")
    _model_options(ap)
    a = ap.parse_args(argv)
    if not a.output.lower().endswith(".obj"):
        ap.error("the output must be an .obj file")
    m = _load(a)
    m.to_obj(a.output)
    for note in m.notes:
        print("note: %s" % note)
    print("%s: %d triangles on %d layers -> %s"
          % (a.model, len(m.faces), len(m.layer_names), a.output))
    return 0


def _print_report(m, s):
    c = s["check"]
    lo, hi = s["bbox"]["min"], s["bbox"]["max"]
    print("%s: %d triangles, %d layers" % (m.path, s["n_triangles"], len(s["layers"])))
    for note in m.notes:
        print("  note: %s" % note)
    print("  bounding box: %s .. %s m" % (lo, hi))
    print("  closed: %s (%s)" % ("yes" if c["watertight"] else "no", c["closure"]["method"]))
    print("  volume: %s" % ("%.3f m3" % s["volume_m3"] if s["volume_m3"] is not None
                            else "none (not closed)"))
    print("  surface: %.2f m2" % s["surface_m2"])
    print("  layers (area m2, triangles):")
    for layer in s["layers"]:
        print("    %-32s %10.2f %8d" % (layer["name"], layer["area_m2"], layer["n_triangles"]))
    d = c["detail"]
    print("  detail threshold: %.3f m (%s)" % (d["threshold_m"], d["source"]))
    print("  counts: " + ", ".join("%s %d" % (k.replace("_", " "), v)
                                   for k, v in c["counts"].items()))
    shown = [f for f in c["findings"] if f["severity"] != "info"]
    if shown:
        print("  warnings and errors (%d listed):" % len(shown))
        for f in shown:
            print("    [%s] %s" % (f["severity"], f["message"]))
    for b in c["blocking"]:
        print("  BLOCKING: %s" % b)
    for note in c["notes"]:
        print("  check note: %s" % note)


def check(argv=None):
    """Print the geometry check report of a model. Returns 0 when the model is closed, 1 when
    it is not (the wave solver then needs an open scene)."""
    ap = argparse.ArgumentParser(
        prog="auralis check",
        description="Check a room model: closure, enclosed volume, layer areas, open edges, "
                    "overlapping faces, small gaps. Reads %s. Exit code 0 when the model is "
                    "closed, 1 when it is not." % FORMAT_LIST)
    ap.add_argument("model", help="model file")
    _model_options(ap)
    ap.add_argument("--transition-hz", type=float, default=None,
                    help="judge short edges and small gaps against a quarter wavelength at "
                         "this wave-band transition frequency (default: fixed 2 cm)")
    ap.add_argument("--json", action="store_true",
                    help="print the full report as JSON instead of a summary")
    a = ap.parse_args(argv)
    m = _load(a)
    s = m.check(transition_hz=a.transition_hz)
    if a.json:
        json.dump(dict(s, import_notes=m.notes), sys.stdout, indent=1)
        print()
    else:
        _print_report(m, s)
    return 0 if s["check"]["watertight"] else 1


if __name__ == "__main__":
    cmds = {"convert": convert, "check": check}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python -m auralis.io.cli {convert,check} ...")
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
