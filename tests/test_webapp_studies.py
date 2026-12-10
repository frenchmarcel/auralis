# -*- coding: utf-8 -*-
"""Parametric studies of the app: variants as simulations, checks, queueing, table, endpoints."""
import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_webapp_resume import _store_with_sim  # noqa: E402
from auralis.study import mean_parameters  # noqa: E402
from webapp.server import studies as studylib  # noqa: E402
from webapp.server.library import Library  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


class FakeJobs:
    def __init__(self):
        self.submitted = []

    def submit(self, m):
        self.submitted.append(m["id"])
        return {"id": "j%d" % len(self.submitted)}


def _setup():
    store, m = _store_with_sim(tempfile.mkdtemp())
    m["sources"] = m["sources"][:1]
    m["settings"].update(mode="advanced", solvers="geometrical", n_rays=2000, ism_order=1,
                         ir_length_s=0.5)
    store.save_simulation(m)
    return store, m, Library(os.path.join(store.root, "materials_custom.json"))


def test_material_study_makes_one_simulation_per_value():
    store, m, lib = _setup()
    jobs = FakeJobs()
    doc = studylib.create(store, lib, jobs, m["id"], {
        "name": "Walls", "parameters": [{"kind": "material", "target": "walls",
                                         "values": ["auralis:plaster", "auralis:concrete"]}]})
    assert len(doc["variants"]) == 2 and len(jobs.submitted) == 2
    v1 = store.get_simulation(doc["variants"][1]["simulation_id"])
    assert v1["layers"]["walls"]["material_id"] == "auralis:concrete"
    assert v1["layers"]["floor"] == m["layers"]["floor"]
    assert v1["sources"] == m["sources"] and v1["study"] == {"id": doc["id"], "index": [1]}
    assert v1["name"].startswith("Walls | walls material = ")
    assert doc["variants"][0]["status"] == "draft"          # FakeJobs does not set it
    assert [d["id"] for d in studylib.list_for(store, m["id"])] == [doc["id"]]
    assert store.get_simulation(m["id"])["layers"] == m["layers"]    # base untouched


def test_bad_requests_create_nothing():
    store, m, lib = _setup()
    jobs = FakeJobs()
    n_before = len(store.simulations_of(m["geometry_id"]))
    bad = [
        [{"kind": "material", "target": "roof", "values": ["auralis:plaster"]}],
        [{"kind": "material", "target": "walls", "values": ["nope"]}],
        [{"kind": "thickness", "target": "walls", "values": [50]}],          # not porous
        [{"kind": "transition", "values": [200]}],                           # no wave solver
        [{"kind": "receiver_position", "target": "R1", "axis": "x", "values": [3.0, 9.0]}],
        [{"kind": "scattering", "target": "walls", "values": [1.5]}],
        [{"kind": "source_position", "target": "S1", "axis": "w", "values": [1.0]}],
    ]
    for params in bad:
        with pytest.raises(ValueError):
            studylib.create(store, lib, jobs, m["id"], {"parameters": params})
    assert len(store.simulations_of(m["geometry_id"])) == n_before and not jobs.submitted


def test_porous_grid_reuses_its_materials():
    store, m, lib = _setup()
    wool = lib.add_custom("Wool", "Porous absorbers", "", [0.2] * 7, 0.1,
                          physical={"type": "porous", "model": "miki", "sigma": 10000.0,
                                    "thickness_mm": 50.0, "air_gap_mm": 0.0})
    m["layers"]["walls"]["material_id"] = wool["id"]
    store.save_simulation(m)
    body = {"run": False, "parameters": [
        {"kind": "thickness", "target": "walls", "values": [25, 100]},
        {"kind": "flow_resistivity", "target": "walls", "values": [5000, 20000]}]}
    doc = studylib.create(store, lib, FakeJobs(), m["id"], body)
    assert len(doc["variants"]) == 4
    phys = [lib.get(store.get_simulation(v["simulation_id"])["layers"]["walls"]["material_id"])
            ["physical"] for v in doc["variants"]]
    assert [(p["thickness_mm"], p["sigma"]) for p in phys] == [
        (25.0, 5000.0), (25.0, 20000.0), (100.0, 5000.0), (100.0, 20000.0)]
    n_custom = len(lib.custom)
    assert n_custom == 5
    studylib.create(store, lib, FakeJobs(), m["id"], body)
    assert len(lib.custom) == n_custom                   # the same materials again


def test_positions_and_run_and_table_and_delete():
    from webapp.server import runner
    store, m, lib = _setup()
    jobs = FakeJobs()
    doc = studylib.create(store, lib, jobs, m["id"], {"run": False, "parameters": [
        {"kind": "receiver_position", "target": "R1", "axis": "x", "values": [2.5, 3.5]}]})
    assert not jobs.submitted
    ids = [v["simulation_id"] for v in doc["variants"]]
    assert store.get_simulation(ids[1])["receivers"][0]["position"] == [3.5, 2.5, 1.2]
    assert doc["parameters"][0]["axis_values"] == [2.5, 3.5]
    runner.run(store.root, ids[0])
    m0 = store.get_simulation(ids[0])
    m0["status"] = "done"
    store.save_simulation(m0)
    assert studylib.run(store, lib, jobs, studylib.get(store, doc["id"])) == ["j1"]
    assert jobs.submitted == [ids[1]]                    # only the variant without results
    tab = studylib.table(store, studylib.get(store, doc["id"]))
    json.dumps(tab, allow_nan=False)
    v0, v1 = tab["variants"]
    assert v0["has_results"] and not v1["has_results"] and v1["sources"] == []
    src = v0["sources"][0]
    assert src["source_id"] == "S1" and [r["receiver_id"] for r in src["receivers"]] == ["R1",
                                                                                           "R2"]
    with open(os.path.join(store.results_dir(ids[0]), "meta.json")) as fh:
        meta = json.load(fh)
    assert src["mean"] == mean_parameters([p["metrics"] for p in meta["pairs"]])
    g = [r["metrics"]["G_db"][3] for r in src["receivers"]]
    assert abs(src["mean"]["G_db"][3] - 10 * np.log10(np.mean(10 ** (np.array(g) / 10)))) < 1e-9
    studylib.delete(store, studylib.get(store, doc["id"]), simulations=True)
    with pytest.raises(KeyError):
        studylib.get(store, doc["id"])
    with pytest.raises(KeyError):
        store.get_simulation(ids[0])
    assert store.get_simulation(m["id"])


def test_transition_study_in_advanced_wave_mode():
    store, m, lib = _setup()
    m["settings"].update(solvers="both", transition_hz=200.0)
    store.save_simulation(m)
    doc = studylib.create(store, lib, FakeJobs(), m["id"], {"run": False, "parameters": [
        {"kind": "transition", "values": [150, 300]}]})
    assert [store.get_simulation(v["simulation_id"])["settings"]["transition_hz"]
            for v in doc["variants"]] == [150.0, 300.0]


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import webapp.server as server_pkg
    if "webapp.server.app" in sys.modules or hasattr(server_pkg, "app"):
        pytest.skip("the app module is already open on another store")
    root = tempfile.mkdtemp()
    with open(os.path.join(root, "examples.json"), "w") as fh:
        json.dump({"version": 999}, fh)               # no example install, no example runs
    old = os.environ.get("AURALIS_PROJECTS")
    os.environ["AURALIS_PROJECTS"] = root
    try:
        from webapp.server import app as appmod
    finally:
        if old is None:
            os.environ.pop("AURALIS_PROJECTS")
        else:
            os.environ["AURALIS_PROJECTS"] = old
    assert appmod.store.root == os.path.abspath(root)
    yield TestClient(appmod.app), appmod


def test_endpoints(client, monkeypatch):
    c, appmod = client
    store, m = _store_with_sim(appmod.store.root)
    m["sources"] = m["sources"][:1]
    m["settings"].update(mode="advanced", solvers="geometrical", n_rays=2000, ism_order=1)
    store.save_simulation(m)
    fake = FakeJobs()
    monkeypatch.setattr(appmod.jobs, "submit", fake.submit)
    r = c.post("/api/simulations/%s/studies" % m["id"], json={"parameters": [
        {"kind": "scattering", "target": "walls", "values": [0.1, 0.4, 0.8]}]})
    assert r.status_code == 200, r.text
    doc = r.json()
    assert len(doc["variants"]) == 3 and len(fake.submitted) == 3
    yid = doc["id"]
    assert [d["id"] for d in c.get("/api/simulations/%s/studies" % m["id"]).json()] == [yid]
    got = c.get("/api/studies/%s" % yid).json()
    assert got["parameters"][0]["value_labels"] == ["0.1", "0.4", "0.8"]
    tab = c.get("/api/studies/%s/table" % yid).json()
    assert len(tab["variants"]) == 3 and tab["bands_hz"][0] == 125
    r = c.post("/api/studies/%s/run" % yid, json={"only_missing": False})
    assert r.status_code == 200 and len(r.json()["jobs"]) == 3
    r = c.post("/api/simulations/%s/studies" % m["id"], json={"parameters": [
        {"kind": "transition", "values": [100]}]})
    assert r.status_code == 400 and "Advanced" in r.json()["detail"]
    assert c.get("/api/studies/ynope").status_code == 404
    assert c.delete("/api/studies/%s?simulations=true" % yid).json() == {"ok": True}
    assert c.get("/api/studies/%s" % yid).status_code == 404
    assert c.get("/api/simulations/%s" % doc["variants"][0]["simulation_id"]).status_code == 404
