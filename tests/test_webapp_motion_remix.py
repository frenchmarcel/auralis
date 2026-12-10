# -*- coding: utf-8 -*-
"""Animated renders remixed from their per-source tracks: same mix, linear gains, loud refusals."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import (BakeConfig, MotionConfig, ReceiverDef, SourceDef,  # noqa: E402
                            make_shoebox, read_wav, render_scene_moving)
from webapp.server import motion_remix  # noqa: E402


def test_keep_tracks_changes_nothing_and_sums_to_the_mix():
    sc = make_shoebox((6.0, 5.0, 3.0))
    cfg = BakeConfig(n_rays=600, engine="python", seed=3, normalize=False, max_time=0.25, fs=16000)
    mc = MotionConfig(base=cfg, reverb_dt=0.5)
    rng = np.random.default_rng(1)
    pairs = [(SourceDef("a", (1.5, 2.0, 1.5)), rng.standard_normal(3200)),
             (SourceDef("b", (4.5, 3.0, 1.5)), rng.standard_normal(3200))]
    rcv = ReceiverDef("r", (3.0, 2.5, 1.6))
    ref, info0 = render_scene_moving(sc, pairs, rcv, mc)
    mix, info = render_scene_moving(sc, pairs, rcv, mc, keep_tracks=True)
    assert np.array_equal(ref, mix) and "tracks" not in info0
    tracks = info["tracks"]
    assert len(tracks) == 2
    acc = np.zeros_like(mix)
    for t in tracks:
        acc[:len(t)] += t
    assert np.array_equal(acc, mix)


def _render_dir(tmp_path, bed=True):
    rng = np.random.default_rng(7)
    n, fs = 4000, 16000
    tracks = [rng.standard_normal((n, 2)) * 0.1, rng.standard_normal((n - 500, 2)) * 0.2]
    b = rng.standard_normal((n, 2)) * 0.01 if bed else None
    strips = [{"source_id": "S1", "sound_id": "gen:clicks", "gain_db": 0.0},
              {"source_id": "S2", "sound_id": "gen:sweep", "gain_db": -6.0}]
    assert motion_remix.save_tracks(str(tmp_path), strips, tracks, b, n, fs, 0.0)
    return tracks, b, n


def _expected(tracks, bed, n, gains, master_db=0.0):
    mix = np.zeros((n, 2))
    for t, g in zip(tracks, gains):
        t32 = np.asarray(t, np.float32).astype(np.float64)
        mix[:len(t32)] += t32 * g
    if bed is not None:
        mix += np.asarray(bed, np.float32).astype(np.float64)
    mix *= 10 ** (master_db / 20)
    return mix * (motion_remix.PEAK / np.abs(mix).max())


def test_remix_gains_mutes_and_master(tmp_path):
    tracks, bed, n = _render_dir(tmp_path)
    out = motion_remix.remix(str(tmp_path), [{"source_id": "S2", "gain_db": 0.0}], 3.0)
    y, fs = read_wav(os.path.join(str(tmp_path), "remix.wav"))
    exp = _expected(tracks, bed, n, [1.0, 10 ** (6 / 20)], 3.0)
    assert fs == 16000 and np.allclose(y, exp, atol=1e-6)
    assert out["gains"][0] == {"source_id": "S1", "gain_db": 0.0, "muted": False}
    motion_remix.remix(str(tmp_path), [{"source_id": "S1", "muted": True}], 0.0)
    y, _ = read_wav(os.path.join(str(tmp_path), "remix.wav"))
    assert np.allclose(y, _expected(tracks, bed, n, [0.0, 1.0]), atol=1e-6)
    pub = motion_remix.public(str(tmp_path))
    assert pub["remixable"] and pub["remix"]["gains"][0]["muted"] and len(pub["tracks"]) == 2


def test_remix_refuses_what_needs_a_new_render(tmp_path):
    _render_dir(tmp_path, bed=False)
    with pytest.raises(ValueError, match="another sound"):
        motion_remix.remix(str(tmp_path), [{"source_id": "S1", "sound_id": "gen:sweep"}], 0.0)
    with pytest.raises(ValueError, match="not in this render"):
        motion_remix.remix(str(tmp_path), [{"source_id": "S9", "sound_id": "gen:sweep"}], 0.0)
    with pytest.raises(ValueError, match="every source"):
        motion_remix.remix(str(tmp_path), [{"source_id": "S1", "muted": True}, {"source_id": "S2", "muted": True}], 0.0)
    # a muted or silent strip that was not rendered is simply ignored
    motion_remix.remix(str(tmp_path), [{"source_id": "S9", "muted": True}], 0.0)
    empty = tmp_path / "old"
    empty.mkdir()
    assert motion_remix.public(str(empty)) == {"remixable": False}
    with pytest.raises(ValueError, match="no per-source tracks"):
        motion_remix.remix(str(empty), [], 0.0)


def test_runner_keeps_tracks_and_a_same_gain_remix_is_the_render(tmp_path):
    """motion_runner keeps the tracks; remixing them with the render's own gains gives render.wav."""
    import importlib.util
    from auralis.engine import native_available, write_wav
    from webapp.server import motion_runner
    if not native_available():
        pytest.skip("native engine absent")
    spec = importlib.util.spec_from_file_location("traj_case", os.path.join(ROOT, "tests", "test_webapp_trajectory.py"))
    case = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(case)
    sim, g, mesh, lib = case._box_case((10.0, 8.0, 3.0), alpha=0.3)
    sim["settings"].update(n_rays=1500)
    sim["sources"][0]["path"] = case._path([[2, 3, 1.5], [4, 3, 1.5]], [0, 0.8])
    sim["sources"].append({"id": "S2", "name": "S2", "position": [3.0, 6.0, 1.5], "azimuth_deg": 0, "elevation_deg": 0})
    fs = 16000
    rng = np.random.default_rng(5)
    wavs = []
    for k in range(2):
        p = os.path.join(str(tmp_path), "dry%d.wav" % k)
        write_wav(p, (0.2 * rng.standard_normal(int(0.8 * fs))).astype(np.float32), fs)
        wavs.append(p)
    d = tmp_path / "render"
    d.mkdir()
    req = {"simulation": sim, "receiver_id": "R1", "duration_s": 0.8, "doppler": True, "master_db": -3.0,
           "strips": [{"source_id": "S1", "sound_id": "a", "path": wavs[0], "gain_db": 0.0},
                      {"source_id": "S2", "sound_id": "b", "path": wavs[1], "gain_db": -6.0}]}
    motion_runner.render(req, g, mesh, lib, None, str(d))
    pub = motion_remix.public(str(d))
    assert pub["remixable"] and [t["source_id"] for t in pub["tracks"]] == ["S1", "S2"]
    ref, _ = read_wav(os.path.join(str(d), "render.wav"))
    motion_remix.remix(str(d), [], -3.0)
    same, _ = read_wav(os.path.join(str(d), "remix.wav"))
    assert same.shape == ref.shape and np.allclose(same, ref, atol=2e-6)
    motion_remix.remix(str(d), [{"source_id": "S2", "gain_db": 0.0}], 0.0)
    other, _ = read_wav(os.path.join(str(d), "remix.wav"))
    assert not np.allclose(other, ref, atol=1e-3)


def test_large_tracks_are_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(motion_remix, "MAX_TRACK_BYTES", 1000)
    t = [np.zeros((4000, 2))]
    assert not motion_remix.save_tracks(str(tmp_path), [{"source_id": "S1"}], t, None, 4000, 16000, 0.0)
    assert motion_remix.public(str(tmp_path)) == {"remixable": False}
