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


def _gpu_spec(text):
    """--gpus: 'auto', or a comma list of GPU numbers (CUDA order, as nvidia-smi lists them)."""
    text = (text or "").strip()
    if text == "auto":
        return text
    try:
        devs = [int(x) for x in text.split(",") if x.strip() != ""]
    except ValueError:
        devs = []
    if not devs or len(set(devs)) != len(devs) or min(devs) < 0:
        raise argparse.ArgumentTypeError("'auto' or GPU numbers such as 0,1")
    return devs


def _machine_has_gpu():
    """True when the GPU is not disabled and nvidia-smi lists one (no CUDA context opened)."""
    from .engine.memory import visible_gpus
    return os.environ.get("AURALIS_GPU", "1") != "0" and bool(visible_gpus())


def _use_gpus(spec, est=None):
    """Put the wave runs on the GPUs of `spec` (the plan of `est` for 'auto'), before this
    process opens a CUDA context."""
    from .engine.gpuplan import apply_env, gpu_env
    from .engine.memory import visible_gpus
    if spec == "auto":
        plan = ((est or {}).get("memory") or {}).get("gpu_plan") or {}
        if plan.get("devices") and not plan.get("fixed_by"):
            apply_env(gpu_env(plan["devices"]), os.environ)
            print("[Auralis] wave solver on %d GPU(s): %s." % (plan["n_gpus"], plan["reason"]),
                  file=sys.stderr)
        return
    gpus = visible_gpus()
    if not gpus:
        print("[Auralis] WARNING: nvidia-smi lists no GPU: AURALIS_FDTD_GPUS=%s set as given."
              % ",".join(str(d) for d in spec), file=sys.stderr)
        os.environ["AURALIS_FDTD_GPUS"] = ",".join(str(d) for d in spec)
        return
    bad = [d for d in spec if d >= len(gpus)]
    if bad:
        raise ValueError("--gpus: no GPU %s (this machine shows %d)"
                         % (",".join(str(d) for d in bad), len(gpus)))
    apply_env(gpu_env([gpus[d] for d in sorted(spec)]), os.environ)


def _memory_line(est):
    """One line on the wave solver's memory and GPUs, from an estimate."""
    mem = est.get("memory")
    if not mem:
        return "wave solver: not used"
    parts = ["wave solver memory:"]
    if mem.get("gpu_gb") is not None:
        parts.append("GPU %.1f GB on each of %d GPU(s)%s," % (
            mem["gpu_gb"], mem["n_gpus"], "" if mem.get("gpu_usable_gb") is None
            else " (%.1f GB usable)" % mem["gpu_usable_gb"]))
    parts.append("host %.1f GB%s, %.1f M cells" % (
        mem["host_gb"], "" if mem.get("host_usable_gb") is None
        else " (%.1f GB usable)" % mem["host_usable_gb"], mem["cells"] / 1e6))
    if mem.get("refusal"):
        parts.append("- DOES NOT FIT: %s%s" % (
            mem["refusal"], "" if not mem.get("fc_fit_hz")
            else "; a transition of about %.0f Hz fits" % mem["fc_fit_hz"]))
    return " ".join(parts)


def _cmd_run(args):
    from .simulation import Simulation
    sim = Simulation.from_manifest(args.manifest, mode=args.mode)
    if isinstance(args.gpus, list):
        _use_gpus(args.gpus)
    if sim.config.fdtd:
        gpu = _machine_has_gpu()
        # without --gpus the run keeps one GPU (or AURALIS_FDTD_GPUS)
        try:
            est = sim.estimate(gpu=gpu, gpus="auto" if args.gpus else 1)
        except (ValueError, KeyError, OSError) as exc:
            est = None
            print("[Auralis] WARNING: no memory estimate (%s): the run starts on %s."
                  % (exc, "the GPUs given" if isinstance(args.gpus, list) else "one GPU"),
                  file=sys.stderr)
        if est is not None and not args.quiet:
            print("[Auralis] " + _memory_line(est), file=sys.stderr)
        if est is not None and args.gpus == "auto" and gpu:
            _use_gpus("auto", est)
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


STUDY_PARAMS = ("T30", "EDT", "C80", "D50", "G_db", "STI")


def _study_spec(args):
    """(manifest, base dir, vary entries, options) from a study file or a manifest + --vary."""
    from .room import _load_manifest
    doc, base = _load_manifest(args.file)
    if "vary" in doc:
        if args.vary:
            print("auralis study: %s is a study file: its vary list is used, --vary is "
                  "ignored." % args.file, file=sys.stderr)
        man = doc.get("manifest")
        if not man:
            raise ValueError("a study file needs \"manifest\" (a manifest path or object)")
        if isinstance(man, str):
            man = os.path.join(base, man)
        return man, base, doc["vary"], doc
    if not args.vary:
        raise ValueError("give at least one --vary (or a study file with a \"vary\" list)")
    return args.file, base, args.vary, {}


def _cmd_study(args):
    from .results import format_rows
    from .simulation import Simulation
    from .study import Study, Vary
    man, base, entries, opts = _study_spec(args)
    vary = [Vary.from_dict(e) for e in (entries if isinstance(entries, list) else [entries])]
    mode = args.mode or opts.get("mode")
    sim = Simulation.from_manifest(man, mode=mode, base_dir=base if isinstance(man, dict)
                                   else None)
    batch = opts.get("batch_positions", True) and not args.no_batch
    study = Study(sim, vary, name=opts.get("name"), batch_positions=batch)
    if args.dry_run:
        for k, idx in enumerate(study.variants):
            print("%3d  %s" % (k + 1, "  ".join("%s = %s" % kv for kv in
                                                study.variant_labels(idx).items())))
        print("%d variants" % len(study.variants))
        return 0
    res = study.run(progress=not args.quiet)
    out = (args.output or opts.get("output")
           or os.path.splitext(os.path.basename(args.file))[0] + "_study")
    res.save(out, wav=args.wav)
    params = args.param or opts.get("parameters") or list(STUDY_PARAMS)
    if not args.quiet:
        rows = res.table(params, receivers="mean")
        print(format_rows(rows if isinstance(rows, list) else rows.to_dict("records")))
    if args.plot:
        ax = res.plot(params[0])
        ax.figure.tight_layout()
        ax.figure.savefig(args.plot, dpi=130)
        print("written: %s" % args.plot)
    print("study: %s (study.json, study.csv, variant_NN/%s)"
          % (out, " with WAV files" if args.wav else ""))
    return 0


def _cmd_estimate(args):
    from .simulation import Simulation
    sim = Simulation.from_manifest(args.manifest, mode=args.mode)
    if isinstance(args.gpus, list):
        _use_gpus(args.gpus)                 # the estimate then counts exactly those GPUs
    est = sim.estimate(gpu=None if args.gpu is None else args.gpu == "yes")
    print("[Auralis] " + _memory_line(est), file=sys.stderr)
    print(json.dumps(est, indent=1))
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


def _cmd_mcp(rest):
    from .mcp.server import main as mcp_main
    return mcp_main(rest)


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
        prog="auralis", description="Auralis: hybrid wave and ray acoustics of rooms and outdoor scenes.")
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
    s.add_argument("--gpus", type=_gpu_spec, metavar="auto|0,1,...",
                   help="GPUs of the wave solver: 'auto' (the fewest that hold the run, then "
                   "more while they pay) or GPU numbers such as 0,1 (default: one GPU, or "
                   "AURALIS_FDTD_GPUS)")

    s = sub.add_parser(
        "study", help="parametric study: run a manifest once per value of one or two parameters",
        description="Run a manifest once per value of one or two parameters (two --vary make a "
        "grid). VARY forms: layer=NAME:material=a,b,c  layer=NAME:thickness=25,50,100 (mm)  "
        "layer=NAME:sigma=5000,20000  layer=NAME:scattering=0.1,0.5  source=NAME:x=1,1.5,2 "
        "(or y, z)  receiver=NAME:positions=1,2,1.2;3,2,1.2  transition=250,500,1000. A number "
        "list may be START..STOP/N. FILE is a manifest, or a study file: JSON with \"manifest\", "
        "\"vary\" (a list of VARY strings or objects) and optional \"mode\", \"parameters\", "
        "\"output\", \"name\" and \"batch_positions\".")
    s.add_argument("file", help="manifest JSON file, or a study JSON file")
    s.add_argument("--vary", action="append", metavar="VARY",
                   help="a varied parameter (repeat once for a grid of two)")
    s.add_argument("-o", "--output", help="results folder (default: FILE_study)")
    s.add_argument("--mode", choices=modes,
                   help="the app's mode (default: the file's own engine settings)")
    s.add_argument("--param", action="append", metavar="NAME",
                   help="parameter of the printed table (repeat; default %s)"
                   % ", ".join(STUDY_PARAMS))
    s.add_argument("--plot", metavar="PNG", help="plot the first parameter against the varied "
                   "value (needs matplotlib)")
    s.add_argument("--wav", action="store_true", help="also write each variant's WAV files")
    s.add_argument("--no-batch", action="store_true", help="run each position variant on its "
                   "own (default: one run holds every position)")
    s.add_argument("--dry-run", action="store_true", help="list the variants and stop")
    s.add_argument("-q", "--quiet", action="store_true", help="no progress or table")

    s = sub.add_parser("estimate", help="rough run time and wave-solver size of a manifest")
    s.add_argument("manifest", help="manifest JSON file")
    s.add_argument("--mode", choices=modes, help="the app's mode (default: the manifest's)")
    s.add_argument("--gpu", choices=("yes", "no"), help="estimate for a GPU or the CPU "
                   "(default: this machine)")
    s.add_argument("--gpus", type=_gpu_spec, metavar="auto|0,1,...",
                   help="GPUs of the wave solver: 'auto' (default) or GPU numbers such as 0,1")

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

    s = sub.add_parser("mcp", help="serve Auralis to an AI assistant over MCP (auralis mcp -h)",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER, help="options of the server (--root ...)")

    sub.add_parser("convert", help="convert a model file to OBJ (auralis convert -h)",
                   add_help=False)
    sub.add_parser("check", help="check a model file: closure, volume, layers "
                   "(auralis check -h)", add_help=False)
    sub.add_parser("generate", help="generate a parametric room as OBJ: box, inclined, l, "
                   "t, u, polygon (auralis generate -h)", add_help=False)
    return p


def main(argv=None):
    """Entry point of the auralis command. Returns the exit status."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "app":
        return _cmd_app(None, argv[1:])
    if argv and argv[0] == "mcp":
        return _cmd_mcp(argv[1:])
    if argv and argv[0] in ("convert", "check", "generate"):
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
    cmd = {"info": _cmd_info, "run": _cmd_run, "study": _cmd_study, "estimate": _cmd_estimate,
           "params": _cmd_params, "auralize": _cmd_auralize,
           "materials": _cmd_materials}[args.command]
    try:
        return cmd(args)
    except (ValueError, FileNotFoundError, ImportError, KeyError) as exc:
        print("auralis %s: %s" % (args.command, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
