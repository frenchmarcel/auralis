# -*- coding: utf-8 -*-
"""IFC reader for the app: the implementation is auralis.io.ifc."""
from auralis.io import ifc as _impl
from auralis.io.ifc import DEFAULT_EXCLUDE, inventory, read_ifc  # noqa: F401


def __getattr__(name):
    return getattr(_impl, name)
