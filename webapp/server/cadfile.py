# -*- coding: utf-8 -*-
"""DXF and Rhino 3DM readers for the app: the implementation is auralis.io.cad."""
from auralis.io import cad as _impl
from auralis.io.cad import DXF_UNITS, read_3dm, read_dxf  # noqa: F401


def __getattr__(name):
    return getattr(_impl, name)
