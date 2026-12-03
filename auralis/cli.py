# -*- coding: utf-8 -*-
"""The auralis command: run manifests, measure and auralize responses, start the app."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys


def _cmd_info(args):
    from ._info import format_info, info
    d = info()
    print(json.dumps(d, indent=1) if args.json else format_info(d))
    return 0


def _cmd_run(args):
    from .simulation import Simulation
    sim = Simulation.from_manifest(args.manifest, mode=args.mode)
    res = sim.run(progress=not args.quiet)
    out = args.output or (os.path.splitext(os.path.basename(args.manifest))[0] + "_results")
    res.save(out, wav=not args.no_wav)
    if not args.quiet:
        from .results import format_rows
        rows = res.table(["T30", "EDT", "C80", "D50", "G_db"])
        print(format_rows(rows if isinstance(rows, list) else rows.to_dict("records")))
    print("results: %s (results.json, parameters.csv%s)"
          % (out, "" if args.no_wav else ", WAV files"))
    return 0


def _cmd_estimate(args):
    from .simulation import Simulation
    sim = Simulation.from_manifest(args.manifest, mode=args.mode)
    print(json.dumps(sim.estimate(gpu=None if args.gpu is None else args.gpu == "yes"),
                     indent=1))
    return 0


def _cmd_params(args):
    from .engine.parameters import OCTAVE_LABELS, UNITS
    from .results import format_rows, parameters, write_csv
    p = parameters(args.ir, channel=args.channel)
    rows = [dict({"parameter": k, "unit": UNITS.get(k)}, **dict(zip(OCTAVE_LABELS, v)))
            for k, v in p.items()]
    if args.csv:
        write_csv(args.csv, rows)
        print("written: %s" % args.csv)
    elif args.json:
        print(json.dumps(p, indent=1))
    else:
        print(format_rows(rows))
    return 0


def _cmd_auralize(args):
    from .results import auralize
    auralize(args.ir, args.dry, path=args.output, normalize=not args.no_normalize)
    print("written: %s" % args.output)
    return 0


def _cmd_materials(args):
    try:
        from . import materials as lib
    except ImportError:
        lib = None
    rows = []
    if lib is not None and hasattr(lib, "search"):
        from .room import _field
        for m in lib.search(args.query or ""):
            rows.append({"id": _field(m, "id"), "name": _field(m, "name"),
                         "library": _field(m, "library"),
                         "absorption": " ".join("%.2f" % x for x in _field(m, "absorption")),
                         "scattering": _field(m, "scattering")})
    else:
        print("[Auralis] auralis.materials is not available: the engine presets only.",
              file=sys.stderr)
        from .room import preset_material
        from .engine.materials import PRESET_NAMES
        q = (args.query or "").casefold()
        for n in PRESET_NAMES:
            if q in n.casefold():
                m = preset_material(n)
                rows.append({"id": "auralis:" + n, "name": n, "library": "auralis",
                             "absorption": " ".join("%.2f" % x for x in m.absorption),
                             "scattering": m.scattering})
    if args.json:
        print(json.dumps(rows, indent=1, default=str))
    else:
        from .results import format_rows
        print(format_rows(rows) if rows else "no material matches '%s'" % args.query)
        print("absorption: 125 Hz to 8 kHz octaves", file=sys.stderr)
    return 0


def _cmd_app(args, rest):
    try:
        applaunch = importlib.import_module("auralis.applaunch")
    except ImportError:
        print("auralis app: the web app launcher (auralis.applaunch) is not installed in this "
              "copy of Auralis.", file=sys.stderr)
        return 2
    return applaunch.main(rest)


def _cmd_model(name, rest):
    try:
        io_cli = importlib.import_module("auralis.io.cli")
    except ImportError:
        print("auralis %s: the model readers (auralis.io) are not installed in this copy of "
              "Auralis." % name, file=sys.stderr)
        return 2
    try:
        return getattr(io_cli, name)(rest)
    except ImportError as exc:             # an optional reader (ezdxf, rhino3dm, ...) is missing
        print("auralis %s: %s" % (name, exc), file=sys.stderr)
        return 2


def _parser():
    p = argparse.ArgumentParser(
        prog="auralis", description="Auralis: hybrid wave and ray room acoustics.")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    modes = ("survey", "default", "advanced")

    s = sub.add_parser("info", help="version, native libraries and GPUs")
    s.add_argument("--json", action="store_true", help="print JSON")

    s = sub.add_parser("run", help="run every pair of a manifest")
    s.add_argument("manifest", help="manifest JSON file")
    s.add_argument("-o", "--output", help="results folder (default: MANIFEST_results)")
    s.add_argument("--mode", choices=modes,
                   help="the app's mode (default: the manifest's own engine settings)")
    s.add_argument("--no-wav", action="store_true", help="parameters only, no WAV files")
    s.add_argument("-q", "--quiet", action="store_true", help="no progress or table")

    s = sub.add_parser("estimate", help="rough run time and wave-solver size of a manifest")
    s.add_argument("manifest", help="manifest JSON file")
    s.add_argument("--mode", choices=modes, help="the app's mode (default: the manifest's)")
    s.add_argument("--gpu", choices=("yes", "no"), help="estimate for a GPU or the CPU "
                   "(default: this machine)")

    s = sub.add_parser("params", help="ISO 3382 parameters of an impulse response (WAV)")
    s.add_argument("ir", help="impulse response WAV file")
    s.add_argument("--channel", type=int, help="channel to measure (default: W of an "
                   "ambisonic file, the mean of a stereo one)")
    s.add_argument("--csv", metavar="FILE", help="write a CSV file")
    s.add_argument("--json", action="store_true", help="print JSON")

    s = sub.add_parser("auralize", help="convolve a dry recording with an impulse response")
    s.add_argument("ir", help="impulse response WAV file")
    s.add_argument("dry", help="dry mono recording WAV file")
    s.add_argument("-o", "--output", required=True, help="output WAV file")
    s.add_argument("--no-normalize", action="store_true", help="keep the level (no peak 0.9)")

    s = sub.add_parser("materials", help="search the material library")
    s.add_argument("query", nargs="?", default="", help="text in the name (default: all)")
    s.add_argument("--json", action="store_true", help="print JSON")

    s = sub.add_parser("app", help="start the local web app", add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER, help="options of the app (--port, "
                   "--no-browser ...)")

    sub.add_parser("convert", help="convert a model file to OBJ (auralis convert -h)",
                   add_help=False)
    sub.add_parser("check", help="check a model file: closure, volume, layers "
                   "(auralis check -h)", add_help=False)
    return p


def main(argv=None):
    """Entry point of the auralis command. Returns the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "app":
        return _cmd_app(None, argv[1:])
    if argv and argv[0] in ("convert", "check"):
        return _cmd_model(argv[0], argv[1:])
    p = _parser()
    args = p.parse_args(argv)
    if args.version:
        from . import __version__
        print("auralis %s" % __version__)
        return 0
    if not args.command:
        p.print_help()
        return 1
    cmd = {"info": _cmd_info, "run": _cmd_run, "estimate": _cmd_estimate,
           "params": _cmd_params, "auralize": _cmd_auralize,
           "materials": _cmd_materials}[args.command]
    try:
        return cmd(args)
    except (ValueError, FileNotFoundError, ImportError, KeyError) as exc:
        print("auralis %s: %s" % (args.command, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
