# -*- coding: utf-8 -*-
"""The automatic IR length: at least 1 s, and the transition hint keeps its own formula."""
import numpy as np

from auralis.engine import make_shoebox
from auralis.engine.pipeline import estimate_max_time, eyring_time_hint


def test_small_absorbing_room_gets_one_second():
    sc = make_shoebox((4.0, 3.0, 2.5), wall_material="acoustic_tile",
                      floor_material="carpet", ceiling_material="acoustic_tile")
    assert eyring_time_hint(sc, 343.0) < 1.0
    assert estimate_max_time(sc, 343.0) == 1.0


def test_reverberant_room_keeps_the_eyring_rule():
    sc = make_shoebox((20.0, 15.0, 8.0), wall_material="concrete",
                      floor_material="concrete", ceiling_material="concrete")
    hint = eyring_time_hint(sc, 343.0)
    assert hint > 1.0
    assert estimate_max_time(sc, 343.0) == hint


def test_hint_is_the_mid_band_eyring_formula():
    sc = make_shoebox((7.0, 5.0, 3.0), wall_material="plaster",
                      floor_material="parquet", ceiling_material="acoustic_tile")
    lo, hi = sc.bbox()
    V = float(np.prod(hi - lo))
    areas = sc.triangle_areas()
    a = sc.absorption[:, 2:4].mean(axis=1)[sc.tri_mat]
    abar = float((areas * a).sum() / areas.sum())
    t = 0.161 * V / (-areas.sum() * np.log(1.0 - abar))
    want = float(np.clip(1.5 * t + np.linalg.norm(hi - lo) / 343.0, 0.5, 8.0))
    assert abs(eyring_time_hint(sc, 343.0) - want) < 1e-8 * want
