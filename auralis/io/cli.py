# -*- coding: utf-8 -*-
"""Command-line helpers for models: `convert` (any supported format to OBJ), `check` and `generate`."""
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
    ap.add_argument("--ifc-space", default=None, metavar="GLOBALID[,GLOBALID...]",
                    help="IFC only: use this IfcSpace's closed shell as the room; several "
                         "comma-separated spaces are joined into one room, open where they "
                         "touch and through the openings between them")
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


def _points(text):
    """'0,0 8,0 10,5' (or ';' between points) -> [(0, 0), (8, 0), (10, 5)]."""
    out = []
    for item in text.replace(";", " ").split():
        xy = item.split(",")
        if len(xy) != 2:
            raise argparse.ArgumentTypeError("points are x,y pairs separated by spaces, "
                                             "for example '0,0 8,0 10,5 0,6' (got %r)" % item)
        try:
            out.append((float(xy[0]), float(xy[1])))
        except ValueError:
            raise argparse.ArgumentTypeError("not a number in point %r" % item)
    return out


def generate(argv=None):
    """Generate a parametric room and write it as OBJ. Returns the exit code."""
    from . import roomgen
    ap = argparse.ArgumentParser(
        prog="auralis generate",
        description="Generate a closed room (metres, Z up, normals into the room) and write "
                    "it as Wavefront OBJ with one usemtl per layer. The floor corner is at "
                    "the origin unless --origin moves it.")
    sub = ap.add_subparsers(dest="shape", metavar="SHAPE", required=True)

    def common(s):
        s.add_argument("-o", "--output", required=True, help="output .obj file")
        s.add_argument("--layers", default="surfaces", choices=roomgen.LAYER_MODES,
                       help="surfaces: floor, ceiling, walls (default); single: one layer "
                            "'room'; each_wall: floor, ceiling and one layer per wall")
        s.add_argument("--origin", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                       metavar=("X", "Y", "Z"), help="position of the floor corner (default 0 0 0)")
        return s

    def dims(s):
        s.add_argument("lx", type=float, help="length along x, m")
        s.add_argument("ly", type=float, help="width along y, m")
        s.add_argument("lz", type=float, help="height along z, m")
        return s

    common(dims(sub.add_parser("box", help="rectangular room: LX LY LZ")))
    s = common(dims(sub.add_parser("inclined", help="box with leaning walls: LX LY LZ "
                                   "(floor size and height) --tilt DEG")))
    s.add_argument("--tilt", type=float, nargs="+", default=[10.0], metavar="DEG",
                   help="tilt of the walls from the vertical in degrees: one angle, or four "
                        "(wall_x0 wall_x1 wall_y0 wall_y1); positive leans out (default 10)")
    plans = {"l": "L plan: the LX x LY rectangle without its corner at (LX, LY) of CUT_X x CUT_Y",
             "t": "T plan: the LX x LY rectangle without its two corners at y = 0, each "
                  "CUT_X x CUT_Y (bar at y = LY, centred stem)",
             "u": "U plan: the LX x LY rectangle without a centred notch CUT_X wide and CUT_Y "
                  "deep at y = LY"}
    for name, text in plans.items():
        s = common(dims(sub.add_parser(name, help=text, description=text)))
        s.add_argument("--cut", type=float, nargs=2, required=True, metavar=("CUT_X", "CUT_Y"),
                       help="size of the cut, m")
    s = common(sub.add_parser("polygon", help="any simple plan extruded: --points '0,0 8,0 "
                              "10,5 0,6' --height LZ"))
    s.add_argument("--points", type=_points, required=True,
                   help="the plan as x,y pairs in metres separated by spaces, either "
                        "direction, quoted: '0,0 8,0 10,5 5,8 0,6'")
    s.add_argument("--height", type=float, required=True, help="height along z, m")
    a = ap.parse_args(argv)
    if not a.output.lower().endswith(".obj"):
        ap.error("the output must be an .obj file")
    params = {}
    if a.shape == "polygon":
        params = {"points": a.points, "height": a.height}
    else:
        params = {"lx": a.lx, "ly": a.ly, "lz": a.lz}
        if a.shape == "inclined":
            params["tilt_deg"] = a.tilt[0] if len(a.tilt) == 1 else a.tilt
            if len(a.tilt) not in (1, 4):
                ap.error("--tilt takes one angle or four")
        elif a.shape in plans:
            params["cut_x"], params["cut_y"] = a.cut
    try:
        m = roomgen.generate(a.shape, layers=a.layers, origin=tuple(a.origin), **params)
    except ValueError as exc:
        ap.error(str(exc))
    m.to_obj(a.output, header="Auralis generated room: %s; metres, Z up, one usemtl per "
                              "layer" % m.notes[0])
    rep = m.check()
    closed = rep["check"]["watertight"]
    print("%s: %d triangles on %d layers (%s), %s, volume %s, surface %.2f m2 -> %s"
          % (m.notes[0], len(m.faces), len(m.layer_names), ", ".join(m.layer_names),
             "closed" if closed else "NOT closed",
             "%.3f m3" % rep["volume_m3"] if rep["volume_m3"] is not None else "none",
             rep["surface_m2"], a.output))
    return 0 if closed else 1


if __name__ == "__main__":
    cmds = {"convert": convert, "check": check, "generate": generate}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit("usage: python -m auralis.io.cli {convert,check,generate} ...")
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
