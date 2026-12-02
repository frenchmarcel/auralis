# -*- coding: utf-8 -*-
from dataclasses import replace

import numpy as np

from auralis.engine import add_box, make_shoebox
from auralis.engine.air import config_speed_of_sound
from auralis.engine.metrics import events_to_hist
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake
from auralis.engine.waterhouse import apply, diffuse_gains, room_air, waterhouse_db

MAT = {"absorption": np.full(7, 0.12, np.float32), "scattering": np.full(7, 0.3, np.float32),
       "transmission": np.zeros(7, np.float32)}
SRC = np.array([1.7, 1.4, 1.6])
RCV = np.array([4.2, 3.3, 1.3])


def _box():
    return make_shoebox((6.0, 5.0, 3.0), wall_material=MAT)


def test_waterhouse_db_is_the_octave_mean_of_the_interior_factor():
    V, S, c = 90.0, 126.0, 343.0
    db = waterhouse_db(V, S, c)
    for b, fc in enumerate((125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)):
        f = np.linspace(fc / 2 ** 0.5, fc * 2 ** 0.5, 20001)
        k = np.mean(1.0 / (1.0 + S * c / (8.0 * V * f)))
        assert abs(db[b] - 10 * np.log10(k)) < 1e-4
    # close to the textbook value at the centre frequency, always a loss, fading upwards
    assert abs(db[0] + 10 * np.log10(1 + S * (c / 125.0) / (8 * V))) < 0.1
    assert db[0] < -1.5 and np.all(db < 0) and np.all(np.diff(db) > 0)
    # a larger room loses less
    assert np.all(waterhouse_db(8 * V, 4 * S, c) > db)


def test_room_air_measures_the_box_and_what_stands_in_it():
    V, S = room_air(_box(), [SRC])
    assert abs(V - 90.0) < 0.9 and abs(S - 126.0) < 0.1
    sc = add_box(_box(), (1.0, 1.0, 1.0), (2.5, 2.0, 0.0), MAT)
    V, S = room_air(sc, [SRC])
    assert abs(V - 89.0) < 0.9 and abs(S - 131.0) < 0.1
    no_floor = _box()
    no_floor.tri_verts, no_floor.tri_mat = no_floor.tri_verts[2:], no_floor.tri_mat[2:]
    assert room_air(no_floor, [SRC]) is None
    assert diffuse_gains(no_floor, SRC, 343.0) is None


def test_apply_keeps_the_mean_direction():
    rng = np.random.default_rng(1)
    hist = rng.random((7, 50))
    dirs = rng.standard_normal((50, 3))
    h0, d0 = hist.copy(), dirs.copy()
    k = 10 ** (waterhouse_db(90.0, 126.0, 343.0) / 10)
    apply(hist, dirs, k)
    assert np.allclose(hist, h0 * k[:, None])
    ratio = np.linalg.norm(dirs, axis=1) / hist.sum(axis=0)
    assert np.allclose(ratio, np.linalg.norm(d0, axis=1) / h0.sum(axis=0))
    assert np.allclose(dirs / np.linalg.norm(dirs, axis=1)[:, None],
                       d0 / np.linalg.norm(d0, axis=1)[:, None])


def _cfg(**kw):
    return BakeConfig(fs=8000, n_rays=4000, seed=2, engine="python", output_layout="stereo",
                      max_time=0.6, ambisonic_order=1, normalize=False, **kw)


def test_geometrical_alone_scales_the_diffuse_echogram_only():
    sc = _box()
    off = bake(sc, SourceDef("S", SRC), ReceiverDef("R", RCV), _cfg(waterhouse=False))
    on = bake(sc, SourceDef("S", SRC), ReceiverDef("R", RCV), _cfg(waterhouse=True))
    V, S = room_air(sc, [SRC])
    want = waterhouse_db(V, S, config_speed_of_sound(_cfg()))
    assert off.metrics["waterhouse_db"] is None
    assert np.allclose(on.metrics["waterhouse_db"], want, atol=1e-9)
    k = 10 ** (want / 10)
    assert np.allclose(on.hist, off.hist * k[:, None], rtol=1e-12, atol=0.0)
    # the direct sound and the image sources are untouched
    assert len(on.events) == len(off.events)
    assert all(np.array_equal(a.amps, b.amps) for a, b in zip(on.events, off.events))
    nb = off.hist.shape[1]
    e_ev = events_to_hist(off.events, nb, 0.001, 7).sum(axis=1)
    e_tr = off.hist.sum(axis=1)
    dg = np.asarray(on.metrics["g_bands"]) - np.asarray(off.metrics["g_bands"])
    assert np.allclose(dg, 10 * np.log10((e_ev + k * e_tr) / (e_ev + e_tr)), atol=1e-9)
    assert -1.66 < dg[0] < -0.3                      # 125 Hz: less than the full factor
    assert dg[0] < dg[1] < dg[2] < 0.0
    # the delivered IR carries it: the late 125 Hz energy falls by the same factor
    from auralis.engine.rirmetrics import octave_split
    t0 = int(0.15 * 8000)
    lo = [float((octave_split(r.ambi[:, 0], 8000, [125.0])[0][t0:] ** 2).sum())
          for r in (off, on)]
    assert abs(10 * np.log10(lo[1] / lo[0]) - want[0]) < 0.3


def test_hybrid_path_is_bit_identical_with_the_option():
    sc = make_shoebox((3.0, 2.4, 2.2), wall_material=MAT)
    src = SourceDef("S", np.array([0.9, 0.8, 1.3]))
    rcv = ReceiverDef("R", np.array([2.1, 1.5, 1.2]))
    cfg = _cfg(fdtd=True, fdtd_fcross=150.0)
    a = bake(sc, src, rcv, replace(cfg, waterhouse=False))
    b = bake(sc, src, rcv, replace(cfg, waterhouse=True))
    assert a.stats.get("fdtd_fc", 0.0) > 0.0
    assert np.array_equal(a.ir, b.ir) and np.array_equal(a.ambi, b.ambi)
    assert np.array_equal(a.hist_total, b.hist_total)
    assert np.array_equal(a.metrics["g_bands"], b.metrics["g_bands"])
    assert a.metrics["wave_level_shift_db"] == b.metrics["wave_level_shift_db"]
    assert b.metrics["waterhouse_db"] is None


def test_open_scene_is_not_corrected():
    sc = _box()
    sc.tri_verts, sc.tri_mat = sc.tri_verts[:2], sc.tri_mat[:2]        # a floor alone
    off = bake(sc, SourceDef("S", SRC), ReceiverDef("R", RCV), _cfg(waterhouse=False))
    on = bake(sc, SourceDef("S", SRC), ReceiverDef("R", RCV), _cfg(waterhouse=True))
    assert on.metrics["waterhouse_db"] is None
    assert np.array_equal(on.ir, off.ir)


def test_receiver_grid_follows_the_pairs():
    from auralis.engine.grid import grid_metrics
    sc = _box()
    pts = np.array([RCV, [3.0, 2.5, 1.5]])
    cfg = _cfg()
    off = grid_metrics(sc, SourceDef("S", SRC), pts, replace(cfg, waterhouse=False))
    on = grid_metrics(sc, SourceDef("S", SRC), pts, replace(cfg, waterhouse=True))
    assert off["waterhouse_db"] is None and on["waterhouse_db"][0] < -1.5
    dg = on["G_db"] - off["G_db"]
    assert np.all(dg[:, 0] < -0.3) and np.all(dg[:, 0] > on["waterhouse_db"][0] - 1e-9)
    assert np.allclose(on["SPL_db"] - off["SPL_db"], dg)
    assert np.all(np.isfinite(on["T30"][:, 0]))


def test_static_animated_render_matches_the_corrected_bake():
    from auralis.engine import MotionConfig, fft_convolve, render_moving
    sc = _box()
    cfg = BakeConfig(n_rays=3000, engine="python", seed=11, normalize=False, max_time=0.5,
                     fs=16000, waterhouse=True)
    src, rcv = SourceDef("s", SRC), ReceiverDef("r", RCV, forward=(-1.0, 0.0, 0.0))
    dry = np.random.default_rng(0).standard_normal(8000)
    ref = fft_convolve(dry, bake(sc, src, rcv, cfg).ir)
    out, _ = render_moving(sc, src, rcv, dry, MotionConfig(base=cfg, doppler=False,
                                                           reverb_dt=0.4))
    n = min(len(ref), len(out))
    assert float(np.abs(out[:n] - ref[:n]).max()) < 1e-8 * float(np.abs(ref).max())
    plain = fft_convolve(dry, bake(sc, src, rcv, replace(cfg, waterhouse=False)).ir)
    assert float(np.abs(plain[:n] - ref[:n]).max()) > 1e-3 * float(np.abs(ref).max())


def test_app_setting_reaches_the_engine_in_advanced_mode_only():
    from webapp.server import sim as simlib
    from webapp.server.store import default_settings
    st = dict(default_settings(), mode="advanced")
    assert "waterhouse" not in simlib.engine_settings(st)[0]        # the engine default
    assert simlib.engine_settings(dict(st, waterhouse=True))[0]["waterhouse"] is True
    assert simlib.engine_settings(dict(st, waterhouse=False))[0]["waterhouse"] is False
    survey = dict(default_settings(), mode="survey", waterhouse=True)
    assert "waterhouse" not in simlib.engine_settings(survey)[0]
