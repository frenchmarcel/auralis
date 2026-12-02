# -*- coding: utf-8 -*-
"""Wave band of an ensemble by reciprocity: a source at each receiver probe, the instruments
recorded with their first-order patterns, against one or two runs per source."""

import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auralis.engine.directivity import Directivity, get_directivity  # noqa: E402
from auralis.engine.fdtd import design_crossover  # noqa: E402
from auralis.engine.geometry import add_box, make_shoebox  # noqa: E402
from auralis.engine.pipeline import (BakeConfig, ReceiverDef, SourceDef,  # noqa: E402
                                     ensemble_low_bands, source_low_bands, wave_plan)

FS, FC = 8000, 140.0


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


def _scene():
    sc = make_shoebox((4.6, 3.8, 3.0), wall_material="plaster", floor_material="carpet_thin")
    return add_box(sc, (0.5, 0.6, 0.9), (2.2, 0.3, 0.0), "wood_panel")


def _ensemble():
    """Every point at least 6 cells from the walls: the direct runs and the reciprocal ones
    then share one domain box, so they differ only by the scheme's reciprocity."""
    spec = Directivity(get_directivity("omni").table
                       * np.array([1.6, 1.3, 1.1, 1.0, 0.9, 0.8, 0.7])[:, None], "spec")
    srcs = [SourceDef("card", np.array([1.3, 1.3, 1.4]), directivity="cardioid",
                      forward=np.array([1.0, 0.3, 0.1])),
            SourceDef("spec", np.array([1.5, 2.5, 1.2]), directivity=spec, gain_db=-3.0),
            SourceDef("omni", np.array([1.2, 2.0, 1.7]))]
    rcvs = [ReceiverDef("r", np.array([3.3, 1.9, 1.3]), forward=np.array([-1.0, 0.0, 0.0]))]
    return srcs, rcvs


def _cfg(**kw):
    base = dict(fs=FS, n_rays=1000, fdtd=True, fdtd_fcross=FC, max_time=0.3, normalize=False,
                engine="native", ambisonic_order=2, n_threads=2)
    return BakeConfig(**dict(base, **kw))


def _both(sc, srcs, rcvs, cfg):
    d = ensemble_low_bands(sc, srcs, rcvs, dataclasses.replace(cfg, wave_reciprocal=False))
    r = ensemble_low_bands(sc, srcs, rcvs, dataclasses.replace(cfg, wave_reciprocal=True))
    return d, r


def _low(x):
    lp, _hp, dl = design_crossover(FC, FS)
    return np.stack([np.convolve(x[:, k], lp)[dl:dl + len(x)] for k in range(x.shape[1])], 1)


def _third_octaves_db(x):
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    E = np.abs(np.fft.rfft(x, n, axis=0)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / FS)
    cs = [c for c in 1000.0 * 2.0 ** (np.arange(-14, -4) / 3.0) if c * 2 ** (1 / 6) <= FC]
    return np.array([10 * np.log10(E[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum(0))
                     for c in cs])


def test_plan_counts_runs_both_ways_and_takes_the_cheaper_path():
    sc = _scene()
    srcs, rcvs = _ensemble()
    p = wave_plan(sc, srcs, rcvs, _cfg())
    # direct: the cardioid twice, the omni sources (spectrum table included) once
    # reciprocal: the two ears and the ambisonic centre of the one listener
    assert (p["direct"], p["reciprocal"], p["path"]) == (4, 3, "reciprocal")
    assert wave_plan(sc, srcs[:2], rcvs, _cfg())["path"] == "direct"          # a tie: direct
    assert wave_plan(sc, srcs, rcvs, _cfg(wave_reciprocal=False))["path"] == "direct"
    assert wave_plan(sc, srcs[:1], rcvs, _cfg(wave_reciprocal=True))["path"] == "reciprocal"
    assert wave_plan(sc, srcs, rcvs, _cfg(ambisonic_order=0))["reciprocal"] == 2
    # a bench of two loudspeakers and five microphones keeps one or two runs per source
    many = [ReceiverDef("m%d" % k, np.array([3.0, 1.2 + 0.3 * k, 1.3])) for k in range(5)]
    assert wave_plan(sc, srcs[:2], many, _cfg())["path"] == "direct"


def test_second_order_scheme_is_reciprocal_to_float_precision():
    """At order 2 everywhere the scheme is symmetric: the reciprocal path, patterns, spectrum
    gains and head columns included, retrieves the direct one to float32 precision."""
    sc = _scene()
    srcs, rcvs = _ensemble()
    d, r = _both(sc, srcs, rcvs, _cfg(fdtd_order=2))
    for s in srcs:
        a, b = r[s.name][0]["r"][0], d[s.name][0]["r"][0]
        assert a.shape == b.shape == (b.shape[0], 3)
        err = np.sqrt(np.sum((a - b) ** 2, axis=0) / np.sum(b ** 2, axis=0))
        assert err.max() < 1e-4, (s.name, err)


@pytest.mark.parametrize("mode", [{}, dict(fdtd_conformal_aniso=True),
                                  dict(fdtd_conformal=False)],
                         ids=["default", "anisotropic", "staircase"])
def test_fourth_order_scheme_stays_within_its_measured_reciprocity_error(mode):
    """Order 4 is not exactly reciprocal where order 2 and order 4 cells meet. On this room the
    reciprocal wave band below the crossover was measured within 0.23 % of the direct one
    (third octaves 0.05 dB) with the anisotropic correction and the staircase. The default
    correction leaves no order 4 cell in a room this small, so it is exact here; on a larger
    room it reaches 5-9 % and 0.9 dB (tools/wave_reciprocity_check.py)."""
    sc = _scene()
    srcs, rcvs = _ensemble()
    d, r = _both(sc, srcs, rcvs, _cfg(**mode))
    for s in srcs:
        a, b = _low(r[s.name][0]["r"][0]), _low(d[s.name][0]["r"][0])
        err = np.sqrt(np.sum((a - b) ** 2, axis=0) / np.sum(b ** 2, axis=0))
        db = np.abs(_third_octaves_db(a) - _third_octaves_db(b))
        assert err.max() < 0.01 and db.max() < 0.2, (s.name, err, db)


def test_open_domain_is_reciprocal_at_second_order():
    """Open domain: the scattered field (minus the empty-box pass) and the closed-form direct
    sound with the pattern seen from the source, both reversed, retrieve the direct path."""
    sc = _scene()
    keep = np.asarray(sc.tri_mat) != 1                       # no ceiling
    sc = dataclasses.replace(sc, tri_verts=np.asarray(sc.tri_verts)[keep],
                             tri_mat=np.asarray(sc.tri_mat)[keep])
    srcs, rcvs = _ensemble()
    d, r = _both(sc, srcs[:2], rcvs, _cfg(fdtd_order=2, max_time=0.12))
    for s in srcs[:2]:
        a, b = r[s.name][0]["r"], d[s.name][0]["r"]
        assert a[1].is_open and b[1].is_open
        err = np.sqrt(np.sum((a[0] - b[0]) ** 2, axis=0) / np.sum(b[0] ** 2, axis=0))
        assert err.max() < 1e-3, (s.name, err)


def test_direct_path_is_the_per_source_loop_bit_for_bit():
    sc = _scene()
    srcs, rcvs = _ensemble()
    cfg = _cfg(max_time=0.15)
    ens = ensemble_low_bands(sc, srcs, rcvs, dataclasses.replace(cfg, wave_reciprocal=False))
    for s in srcs:
        low, err = source_low_bands(sc, s, rcvs, cfg)
        assert err is None and ens[s.name][1] is None
        assert np.array_equal(ens[s.name][0]["r"][0], low["r"][0])


def test_directional_source_against_a_wall_is_omni_in_both_paths(capsys):
    """A source whose dipole points leave the air is omni below the crossover in both paths
    (with a warning), so they still agree. Not to float precision: in a cell next to a wall,
    the kernels add the source after dividing the update by its wall-loss term, which is not
    quite the transpose of reading the pressure there (0.35 % on this room)."""
    sc = _scene()
    s = SourceDef("wall", np.array([0.25, 1.9, 1.5]), directivity="cardioid",
                  forward=np.array([1.0, 0.0, 0.0]))
    _srcs, rcvs = _ensemble()
    d, r = _both(sc, [s], rcvs, _cfg(fdtd_order=2, max_time=0.15))
    out = capsys.readouterr().out
    assert "directional source impossible in the wave band" in out
    assert "dipole probes outside the air): OMNI" in out
    a, b = r["wall"][0]["r"][0], d["wall"][0]["r"][0]
    err = np.sqrt(np.sum((a - b) ** 2, axis=0) / np.sum(b ** 2, axis=0))
    assert err.max() < 0.01, err


def test_vibrating_surface_keeps_the_direct_path():
    sc = _scene()
    srcs, rcvs = _ensemble()
    surf = SourceDef("panel", np.array([2.4, 1.9, 1.5]), surface="walls")
    p = wave_plan(sc, srcs + [surf], rcvs, _cfg(wave_only=True))
    assert (p["direct"], p["reciprocal"], p["path"]) == (5, 4, "reciprocal")
