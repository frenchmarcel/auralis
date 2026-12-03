# -*- coding: utf-8 -*-
"""Geometry import and checks for the app: the implementation is auralis.io (meshcheck, model)."""
from auralis.io import meshcheck as _impl
from auralis.io.meshcheck import *  # noqa: F401,F403
from auralis.io.meshcheck import DEFAULT_LAYER, MAX_EXCLUSIONS, UNIT_SCALE  # noqa: F401
from auralis.io.model import read_model as import_model  # noqa: F401
from auralis.io.obj import import_obj  # noqa: F401


def __getattr__(name):
    return getattr(_impl, name)
