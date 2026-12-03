# -*- coding: utf-8 -*-
"""What this installation of Auralis can run: version, native libraries, GPUs."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys


def _lib_version(path):
    if not path:
        return None
    try:
        from .engine import native
        return native.load_library(path).aur_version().decode()
    except Exception as exc:                       # a broken build is worth showing, not hiding
        return "unloadable (%s)" % exc


def _gpus():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def _module_present(name):
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def info():
    """What this installation can run, as a dict: version, Python, NumPy, the native CPU
    library (path, version with its ABI), the CUDA library, whether a GPU answers, the GPUs
    nvidia-smi lists, and which optional parts are installed (auralis.io: model readers,
    auralis.materials: material library, webapp: the web app, matplotlib, pandas, scipy)."""
    import numpy as np

    from . import __version__
    from .engine import native
    cpu = native.find_library()
    gpu = native.find_gpu_library()
    return {"version": __version__,
            "python": sys.version.split()[0],
            "platform": "%s %s" % (platform.system(), platform.machine()),
            "numpy": np.__version__,
            "native": {"path": cpu, "version": _lib_version(cpu),
                       "available": native.is_available()},
            "cuda": {"path": gpu, "version": _lib_version(gpu),
                     "gpu_available": native.gpu_available(),
                     "disabled": os.environ.get("AURALIS_GPU", "") == "0",
                     "gpus": _gpus()},
            "build": native.build_report(),
            "webapp": _checkout(),
            "optional": {name: _module_present(mod) for name, mod in (
                ("auralis.io", "auralis.io"), ("auralis.materials", "auralis.materials"),
                ("matplotlib", "matplotlib"), ("pandas", "pandas"), ("scipy", "scipy"))}}


def _checkout():
    """Root of the source checkout that holds the web app, or None."""
    from .applaunch import LaunchError, find_checkout
    try:
        return find_checkout()
    except LaunchError:
        return None


def format_info(d):
    """info() as text for a terminal."""
    lines = ["Auralis %s (Python %s, %s, NumPy %s)" % (d["version"], d["python"], d["platform"],
                                                      d["numpy"])]
    n = d["native"]
    lines.append("native CPU library : %s" % (("%s  [%s]" % (n["version"], n["path"]))
                                              if n["path"] else
                                              "not built (pure Python fallback: slow; "
                                              "run native/build.sh)"))
    c = d["cuda"]
    lines.append("CUDA library       : %s" % (("%s  [%s]" % (c["version"], c["path"]))
                                              if c["path"] else "not built"))
    lines.append("GPU                : %s" % ("disabled (AURALIS_GPU=0)" if c["disabled"] else
                                              "available" if c["gpu_available"] else
                                              "not available"))
    for g in c["gpus"] or []:
        lines.append("  - %s" % g)
    # pip hides the build log unless -v: this is where a skipped or failed build shows
    for name, lib in ((d.get("build") or {}).get("libraries") or {}).items():
        if lib.get("status") != "built":
            lines.append("pip build          : %s %s (%s)" % (name, lib.get("status"),
                                                            lib.get("detail")))
    lines.append("%-19s: %s" % ("web app", d.get("webapp") or
                                "no (needs a source checkout, see auralis app --help)"))
    for k, v in d["optional"].items():
        lines.append("%-19s: %s" % (k, "yes" if v else "no"))
    return "\n".join(lines)
