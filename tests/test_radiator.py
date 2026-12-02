# -*- coding: utf-8 -*-
"""Directivity computed from geometry: closed-form checks and the app's import format."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from auralis.engine import fdtd, radiator  # noqa: E402
from auralis.engine.bands import CENTERS, N_BANDS  # noqa: E402

DX = 0.008                 # 10 cells per wavelength at 4.3 kHz: octaves 125 Hz - 2 kHz
# measured at DX: RMS 0.02 / 0.11 / 0.24 / 0.24 / 0.38 dB, max 0.03 / 0.15 / 0.41 / 0.63 / 0.69 dB,
# pulsating sphere 0.06 dB off omni
RMS_TOL = [0.05, 0.2, 0.4, 0.4, 0.6]
MAX_TOL = [0.06, 0.25, 0.65, 0.95, 1.05]
OMNI_TOL = 0.1


def _db(t):
    return 10.0 * np.log10(np.maximum(np.asarray(t, float), 1e-12))


def _whole(scene):
    """Taps of the whole sphere: both materials, each weighted by its area share."""
    def taps(grid):
        i0, w0 = fdtd.surface_taps(grid, scene, 0)
        i1, w1 = fdtd.surface_taps(grid, scene, 1)
        tv = np.asarray(scene.tri_verts, float)
        ar = 0.5 * np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
        a1 = ar[scene.tri_mat == 1].sum() / ar.sum()
        acc = np.zeros(grid.n_air)
        np.add.at(acc, i0, (1.0 - a1) * w0)
        np.add.at(acc, i1, a1 * w1)
        cells = np.flatnonzero(acc)
        return cells.astype(np.int32), acc[cells]
    return taps


def test_sphere_cap_against_closed_form():
    scene = radiator.sphere_scene(0.1, 30.0, subdivisions=4)
    ff = radiator.far_field(scene, {"cap": radiator.layer_source(scene, 1), "all": _whole(scene)},
                            DX, theta_step=2.0, phi_step=30.0)
    table, spread, valid = radiator.octave_table(ff.H["cap"], ff)
    assert valid[:5].all() and not valid[5:].any()
    ka = 2.0 * np.pi * ff.freqs * 0.1 / 343.0
    ct = np.cos(np.radians(ff.theta_deg))
    ha = np.stack([radiator.sphere_cap_far_field(k, 30.0, ct) for k in ka])[:, :, None]
    ref, _, _ = radiator.octave_table(ha, ff)
    th = np.linspace(0.0, 180.0, table.shape[1])
    w = np.sin(np.radians(th))
    for b in range(5):
        d = _db(table[b]) - _db(ref[b])
        rms = np.sqrt(np.sum(w * d * d) / np.sum(w))
        print("octave %.0f Hz: RMS %.3f dB, max %.3f dB" % (CENTERS[b], rms, np.max(np.abs(d))))
        assert rms < RMS_TOL[b], (CENTERS[b], rms)
        assert np.max(np.abs(d)) < MAX_TOL[b], (CENTERS[b], np.max(np.abs(d)))
    # a pulsating sphere is omnidirectional
    omni, _, _ = radiator.octave_table(ff.H["all"], ff)
    print("pulsating sphere: max %.3f dB off omni" % np.max(np.abs(_db(omni[:5]))))
    assert np.max(np.abs(_db(omni[:5]))) < OMNI_TOL
    assert all(ff.info["tail_db"][k] < -50.0 for k in ff.H)


def test_disc_cover_keeps_area_and_centre():
    scene = radiator.box_scene(0.15, 0.23, 0.14)
    dx = 0.005
    vox = fdtd.voxelize(scene, dx, np.array([0.012, 0.0, 0.0]), margin_cells=4)
    grid = fdtd.FdtdGrid(vox, np.zeros(1), 343.0, order=4)
    r, zc = 0.044, -0.026
    cells, frac = radiator.disc_cover(grid, 0.0, zc, r)
    assert abs(frac.sum() * dx * dx / (np.pi * r * r) - 1.0) < 0.005
    pos = vox.origin + grid.cells[cells] * dx
    assert abs(np.sum(frac * pos[:, 2]) / frac.sum() - zc) < 0.05 * dx
    assert abs(np.sum(frac * pos[:, 1]) / frac.sum()) < 0.05 * dx


def test_crossover_is_flat_on_axis():
    f = np.geomspace(100.0, 10000.0, 50)
    ff = type("F", (), {})()
    ff.freqs = f
    rng = np.random.default_rng(1)
    h = rng.normal(size=(50, 3, 4)) + 1j * rng.normal(size=(50, 3, 4))
    ff.H = {"lo": h, "hi": h[::-1].copy()}
    drv = [radiator.Driver("lo", 0.1, crossover=(None, 3000.0)),
           radiator.Driver("hi", 0.02, crossover=(3000.0, None))]
    tot = radiator.crossover_sum(ff, drv)
    assert np.allclose(np.abs(tot[:, 0, 0]), 1.0, atol=1e-12)


def test_record_imports_in_the_app(tmp_path):
    from webapp.server import directivities as dl
    th = np.linspace(0.0, np.pi, radiator.N_THETA)
    table = np.stack([(0.5 + 0.5 * np.cos(th)) ** (2 * b / N_BANDS) for b in range(N_BANDS)])
    spread = np.zeros_like(table)
    spread[3, 90] = 2.5
    rec = radiator.directivity_record("test box", table, spread, np.ones(N_BANDS, bool),
                                      notes=["flat pistons"])
    p = tmp_path / "box.json"
    p.write_text(json.dumps(rec))
    out = dl.import_file(str(tmp_path), str(p), "", "box.json")
    got = np.asarray(out["table"])
    assert got.shape == (N_BANDS, dl.N_THETA)
    assert np.allclose(got, table, atol=1e-5)
    assert "flat pistons" in out["notes"]
    assert out["asymmetry_db"] == 2.5
    assert any("not axisymmetric" in n for n in out["notes"])
    d = dl.engine_directivity(str(tmp_path), out["id"])
    assert np.allclose(d.directivity_index_db(),
                       radiator.to_directivity(table).directivity_index_db(), atol=1e-3)
