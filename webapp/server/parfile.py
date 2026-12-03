# -*- coding: utf-8 -*-
"""Odeon .Par / .Mat reader for the app: the implementation is auralis.io.par."""
from auralis.io import par as _impl
from auralis.io.par import read_mat, read_par  # noqa: F401


def __getattr__(name):
    return getattr(_impl, name)
