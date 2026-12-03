# -*- coding: utf-8 -*-
"""Lazy import of the optional third-party readers, with an error that says what to install."""
from __future__ import annotations

import importlib
import importlib.util

# module -> (pip package, auralis extra, what it reads)
OPTIONAL = {
    "ezdxf": ("ezdxf", "dxf", "AutoCAD .dxf files"),
    "rhino3dm": ("rhino3dm", "rhino", "Rhino .3dm files"),
    "ifcopenshell": ("ifcopenshell", "ifc", "IFC files"),
    "openskp": ("openskp", "skp", "SketchUp .skp files"),
}


def missing_message(module):
    """The install hint for an optional reader."""
    pkg, extra, what = OPTIONAL[module.split(".")[0]]
    return ("reading %s needs the optional package '%s', which is not installed: "
            "pip install 'auralis[%s]' (or pip install %s)" % (what, pkg, extra, pkg))


def require(module):
    """Import `module` (e.g. 'ifcopenshell.geom'), or raise ImportError naming the package."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        top = module.split(".")[0]
        if getattr(exc, "name", None) not in (top, module):
            raise           # the package is there but broken: show the real error
        raise ImportError(missing_message(module), name=top) from exc


def available(module):
    """True when the optional package is installed (found, not imported)."""
    return importlib.util.find_spec(module.split(".")[0]) is not None
