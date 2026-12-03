# -*- coding: utf-8 -*-
"""The public API against the web app on a throwaway store: same manifest, IRs, parameters."""
import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.engine import presets  # noqa: E402

pytest.importorskip("webapp.server.store", reason="needs the web app package of a checkout")

from auralis.engine.geometry import box_triangles  # noqa: E402
from webapp.server import meshcheck  # noqa: E402
from webapp.server import sim as simlib  # noqa: E402
from webapp.server.library import Library  # noqa: E402
from webapp.server.store import Store, default_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")
    monkeypatch.setenv("AURALIS_PAIR_WORKERS", "1")
    monkeypatch.delenv("AURALIS_PROJECTS", raising=False)


def _store(root, settings):
    store = Store(root)
    p = store.create_project("p")
    sp = store.create_space(p["id"], "s")
    tri, names = box_triangles((4.0, 3.0, 2.5))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = np.array([0 if n == "floor" else 1 for n in names], np.int32)
    summary, closed = meshcheck.analyse(v, f, fl, ["floor", "walls"])
    g = store.create_geometry(sp["id"], dict(summary), v, f, fl, ["floor", "walls"], closed,
                              b"", "room.obj")
    m = store.create_simulation(g["id"], "t")
    m["layers"] = {"floor": {"material_id": "auralis:carpet_heavy", "scattering": 0.4},
                   "walls": {"material_id": "auralis:plaster", "scattering": None}}
    m["sources"] = [{"id": "s1", "name": "Talker", "position": [1.2, 1.1, 1.5],
                     "directivity": "cardioid", "azimuth_deg": 20.0, "gain_db": -2.0},
                    {"id": "s2", "name": "Radio", "position": [3.1, 2.2, 1.0],
                     "eq_db": [3.0, 0, 0, -2.0, 0, 0, 0]}]
    m["receivers"] = [{"id": "r1", "name": "Seat", "position": [2.6, 1.6, 1.2],
                       "azimuth_deg": 180.0}]
    m["settings"] = dict(default_settings(), **settings)
    store.save_simulation(m)
    return store, m


SURVEY = dict(mode="survey")
HYBRID = dict(mode="advanced", transition_hz=150.0, ir_length_s=0.4, n_rays=3000, ism_order=1,
              diffraction=False)


@pytest.mark.parametrize("settings", [SURVEY, HYBRID], ids=["survey", "hybrid"])
def test_from_app_runs_like_the_app_runner(settings):
    from webapp.server import runner
    store, m = _store(tempfile.mkdtemp(), settings)
    runner.run(store.root, m["id"])
    app = auralis.Results.from_app(m["id"], store=store.root)
    assert app.keys() == [("Talker", "Seat"), ("Radio", "Seat")]
    sim = auralis.Simulation.from_app(m["id"], store=store.root)
    res = sim.run(progress=False)
    assert res.keys() == app.keys()
    for a, b in zip(app, res):
        assert np.array_equal(a.ir, np.asarray(b.ir, dtype=np.float32))
        assert np.array_equal(a.ambisonic, np.asarray(b.ambisonic, dtype=np.float32))
        assert json.dumps(a.parameters, sort_keys=True) == json.dumps(b.parameters,
                                                                      sort_keys=True)
    assert app.meta["transition_hz"] == res.meta["transition_hz"]
    est = sim.estimate(gpu=False)
    assert "total_s" in est


def test_a_room_built_by_hand_gives_the_app_manifest():
    store, m = _store(tempfile.mkdtemp(), HYBRID)
    mesh = store.load_mesh(m["geometry_id"])
    lib = Library(os.path.join(store.root, "materials_custom.json"))
    ref = simlib.build_manifest(m, mesh, lib, False)
    verts, faces, fl, _closed, names = mesh
    mats = {"floor": auralis.Material.from_library("carpet_heavy"),
            "walls": auralis.Material.from_library("auralis:plaster")}
    mats["floor"].scattering = 0.4
    room = auralis.Room(verts, faces, fl, names, mats, name=m["id"])
    sim = auralis.Simulation(room, [auralis.Source([1.2, 1.1, 1.5])],
                             [auralis.Receiver([2.6, 1.6, 1.2])], mode="advanced",
                             transition_hz=150.0, ir_length=0.4, n_rays=3000, ism_order=1,
                             diffraction=False)
    man = sim.manifest()
    assert json.dumps(man, sort_keys=True, default=lambda o: o.tolist()) == \
        json.dumps(ref, sort_keys=True, default=lambda o: o.tolist())
    geometry = store.get_geometry(m["geometry_id"])
    check = simlib.validate(m, geometry, mesh, lib)
    rt = auralis.Room(verts, faces, fl, names, mats).reverberation_estimate()
    if geometry.get("volume_m3"):
        assert np.allclose(np.round(rt["sabine"], 3), check["rt_estimate"]["sabine"], atol=2e-3)


def test_engine_presets_are_the_app_settings():
    assert default_settings() == presets.default_settings()
    for st in (dict(default_settings(), mode=m) for m in presets.MODES):
        assert simlib.engine_settings(st) == presets.engine_settings(st)
    from auralis.engine.geometry import distance_to_surfaces
    tri = np.random.default_rng(2).uniform(0, 3, (40, 3, 3))
    pts = np.random.default_rng(3).uniform(-1, 4, (25, 3))
    assert np.array_equal(meshcheck.distance_to_surfaces(pts, tri),
                          distance_to_surfaces(pts, tri))


def test_store_errors_are_clear(monkeypatch):
    with pytest.raises(FileNotFoundError):
        auralis.Simulation.from_app("m0", store=os.path.join(tempfile.mkdtemp(), "nothing"))
    store, m = _store(tempfile.mkdtemp(), SURVEY)
    with pytest.raises(ValueError, match="no simulation"):
        auralis.Simulation.from_app("missing", store=store.root)
    with pytest.raises(ValueError, match="no finished run"):
        auralis.Results.from_app(m["id"], store=store.root)
    monkeypatch.setenv("AURALIS_PROJECTS", store.root)
    assert auralis.Simulation.from_app(m["id"]).room.layers == ["floor", "walls"]
