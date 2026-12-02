# -*- coding: utf-8 -*-
"""The runner takes the reciprocal wave band for an ensemble (many directional sources, one
listener) and gets the parameters of the direct path, one or two runs per source."""

import dataclasses
import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine.geometry import box_triangles  # noqa: E402
from webapp.server import meshcheck  # noqa: E402
from webapp.server import sim as simlib  # noqa: E402
from webapp.server.store import Store, default_settings  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")
    monkeypatch.setenv("AURALIS_PAIR_WORKERS", "1")


def _store_with_ensemble(root):
    store = Store(root)
    p = store.create_project("p")
    sp = store.create_space(p["id"], "s")
    tri, names = box_triangles((6.0, 5.0, 3.0))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = np.array([0 if n == "floor" else 1 for n in names], np.int32)
    summary, closed = meshcheck.analyse(v, f, fl, ["floor", "walls"])
    g = store.create_geometry(sp["id"], dict(summary), v, f, fl, ["floor", "walls"], closed,
                              b"", "room.obj")
    m = store.create_simulation(g["id"], "t")
    m["layers"] = {"floor": {"material_id": "auralis:carpet_heavy", "scattering": None},
                   "walls": {"material_id": "auralis:plaster", "scattering": None}}
    m["sources"] = [{"id": "S%d" % k, "name": "S%d" % k, "position": [1.3 + 0.3 * k, 1.4 + 0.6 * k,
                                                                      1.5],
                     "directivity": "cardioid", "azimuth_deg": 10.0 * k}
                    for k in range(4)]
    m["receivers"] = [{"id": "R1", "name": "R1", "position": [4.5, 2.5, 1.3],
                       "azimuth_deg": 180.0}]
    m["settings"] = dict(default_settings(), mode="advanced", transition_hz=140.0,
                         ir_length_s=0.3, n_rays=2000, ism_order=1, diffraction=False)
    store.save_simulation(m)
    return store, m


def _meta(store, mid):
    with open(os.path.join(store.results_dir(mid), "meta.json")) as fh:
        return json.load(fh)


def test_runner_takes_the_reciprocal_path_for_an_ensemble(monkeypatch, capsys):
    from webapp.server import runner
    store, m = _store_with_ensemble(tempfile.mkdtemp())
    assert simlib.wave_run_counts(m, store.root, 140.0) == (8, 3)
    runner.run(store.root, m["id"])
    out = capsys.readouterr().out
    assert "low band by RECIPROCITY: 4 sources, 1 receivers, 3 runs" in out
    assert "low band precomputed: source" not in out
    recip = _meta(store, m["id"])

    real = runner.build_config
    monkeypatch.setattr(runner, "build_config",
                        lambda man: dataclasses.replace(real(man), wave_reciprocal=False))
    store2, m2 = _store_with_ensemble(tempfile.mkdtemp())
    runner.run(store2.root, m2["id"])
    out = capsys.readouterr().out
    assert "RECIPROCITY" not in out and out.count("low band precomputed: source") == 4
    direct = _meta(store2, m2["id"])
    assert recip["transition_hz"] == direct["transition_hz"] == 140.0
    for a, b in zip(recip["pairs"], direct["pairs"]):
        assert (a["source_id"], a["receiver_id"]) == (b["source_id"], b["receiver_id"])
        ga, gb = a["metrics"]["G_db"][0], b["metrics"]["G_db"][0]      # 125 Hz: wave band
        assert abs(ga - gb) < 0.5, (a["source_id"], ga, gb)
