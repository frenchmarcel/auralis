# -*- coding: utf-8 -*-
"""GPU ray tracer: fixed-point sums, so two calls give the same echogram bit for bit."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import native as N  # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m  # noqa: E402
from auralis.engine.directivity import get_directivity  # noqa: E402
from auralis.engine.geometry import make_shoebox, surface_dims  # noqa: E402
from auralis.engine.pipeline import (BakeConfig, ReceiverDef, SourceDef,  # noqa: E402
                                     bake)

SRC = np.array([2.0, 2.0, 1.5])
RCV = np.array([6.0, 4.0, 1.6])


def _scene():
    return make_shoebox((8.0, 6.0, 3.0), wall_material="brick", floor_material="parquet",
                        ceiling_material="acoustic_tile")


def _lib(kind):
    """Path of the CUDA library ("gpu", None without a GPU) or of its CPU emulation."""
    if kind == "gpu":
        return N.find_gpu_library() if N.gpu_available() else None
    path = os.environ.get("AURALIS_CUDA_EMU_LIB") or os.path.join(
        ROOT, "auralis", "lib", N.platform_tag(), "libauralis_cuda_emu.so")
    return path if os.path.isfile(path) else None


def _engine(kind, sc):
    path = _lib(kind)
    if path is None:
        pytest.skip("no %s library" % ("GPU" if kind == "gpu" else "emulation"))
    return N.NativeEngine(sc, lib_path=path)


def _trace(eng, sc, n_rays, seed=11, directional=True):
    """A trace with every option of the kernel: size-dependent scattering and a directivity."""
    kw = {}
    if directional:
        kw = dict(src_forward=(RCV - SRC) / np.linalg.norm(RCV - SRC),
                  dir_table=get_directivity("speaker_2way").table)
    return eng.trace(SRC, RCV, n_rays, 400, 1.0, 0.001, 1000, 343.0,
                     air_attenuation_db_per_m(), spec_exclude_order=2, energy_cap=1e-6,
                     seed=seed, rcv_radius=0.3, rbs=surface_dims(sc), **kw)


def test_gpu_tracer_is_bit_identical_run_to_run():
    sc = _scene()
    eng = _engine("gpu", sc)
    # 200 k rays: with float atomics two such calls would differ by ~1e-7 relative
    runs = [_trace(eng, sc, 200_000) for _ in range(3)]
    h0, d0, s0 = runs[0]
    assert h0.max() > 0 and np.isfinite(h0).all() and np.isfinite(d0).all()
    for h, d, s in runs[1:]:
        assert np.array_equal(h, h0) and np.array_equal(d, d0), \
            "%s: max diff %.2e relative" % (eng.version, np.abs(h - h0).max() / h0.max())
        assert s == s0
    eng.close()


@pytest.mark.parametrize("kind", ["emu", "gpu"])
def test_chunked_trace_is_bit_identical(kind, monkeypatch):
    """Long traces are cut into launches with the carries folded in between: the sums are
    integers, so the cut does not change a bit."""
    sc = _scene()
    eng = _engine(kind, sc)
    n = 60_000 if kind == "gpu" else 6_000
    h0, d0, s0 = _trace(eng, sc, n)
    monkeypatch.setenv("AURALIS_TRACE_FOLD_RAYS", "1000")
    h1, d1, s1 = _trace(eng, sc, n)
    eng.close()
    assert h0.max() > 0
    assert np.array_equal(h1, h0) and np.array_equal(d1, d0) and s1 == s0


@pytest.mark.parametrize("kind", ["emu", "gpu"])
def test_non_physical_inputs_are_refused_loudly(kind):
    """Energy that grows at each reflection overflows any bound: an error, not a wrong sum."""
    sc = _scene()
    sc.absorption = np.full_like(sc.absorption, -4.0)
    eng = _engine(kind, sc)
    with pytest.raises(RuntimeError, match="ret=30"):
        _trace(eng, sc, 2_000, directional=False)
    eng.close()


def test_gpu_bake_is_bit_identical():
    """Everything derived from the echogram: the IR and the levels."""
    if _lib("gpu") is None:
        pytest.skip("no GPU library")
    sc = _scene()
    src = SourceDef("S", SRC)
    rcv = ReceiverDef("R", RCV)
    cfg = BakeConfig(n_rays=20_000, seed=5, max_time=0.8, normalize=False, engine="gpu",
                     fdtd=False)
    r0 = bake(sc, src, rcv, cfg)
    r1 = bake(sc, src, rcv, cfg)
    assert r0.engine_used == "cuda"
    assert np.array_equal(r0.ir, r1.ir)
    assert r0.stats["g_mid"] == r1.stats["g_mid"]
