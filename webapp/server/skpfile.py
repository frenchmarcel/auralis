# -*- coding: utf-8 -*-
"""SketchUp converter for the app: the implementation is auralis.io.skp."""
from auralis.io import skp as _impl
from auralis.io.skp import DEFAULT_PY, TIMEOUT_S, available, python, to_obj  # noqa: F401


def __getattr__(name):
    return getattr(_impl, name)
