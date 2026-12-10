# -*- coding: utf-8 -*-
"""Auralis: hybrid wave and ray room acoustics (API loaded on first use, engine: auralis.engine)."""

__version__ = "0.1.0.dev0"

_LAZY = {
    "Material": "room", "Room": "room",
    "Source": "simulation", "Receiver": "simulation", "Simulation": "simulation",
    "PairResult": "results", "Results": "results", "parameters": "results",
    "auralize": "results",
    "info": "_info",
    "Study": "study", "StudyResults": "study", "Vary": "study",
}

__all__ = ["__version__"] + sorted(_LAZY)


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError("module 'auralis' has no attribute '%s'" % name)
    import importlib
    value = getattr(importlib.import_module("." + mod, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
