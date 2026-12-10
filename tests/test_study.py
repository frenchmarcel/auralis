# -*- coding: utf-8 -*-
"""Parametric studies of the public API: variants, batching, reuse report, tables, files."""
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.study import Study, StudyResults, Vary, grid, line, mean_parameters  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


MATS = {"walls": "plaster", "floor": "carpet_heavy", "ceiling": "acoustic_tile"}
FAST = {"n_rays": 1500, "ism_order": 1, "diffraction": False, "ir_length": 0.4}


def _sim(**kw):
    room = auralis.Room.shoebox((3.2, 2.6, 2.3), materials=MATS)
    args = dict(FAST)
    args.update(kw)
    return auralis.Simulation(room, [auralis.Source((0.8, 0.9, 1.2), name="S1")],
                              [auralis.Receiver((2.3, 1.7, 1.2), name="R1"),
                               auralis.Receiver((2.0, 0.8, 1.4), name="R2")],
                              mode="advanced", solvers="geometrical", **args)


def _same(a, b):
    assert a.keys() == b.keys()
    for pa, pb in zip(a, b):
        assert np.array_equal(pa.omni, pb.omni)
        assert pa.parameters == pb.parameters


def test_parse_text_forms():
    v = Vary.parse("layer=walls:materials=plaster,concrete")
    assert v.kind == "material" and v.target == "walls" and len(v.values) == 2
    v = Vary.parse("layer=walls:thickness=25,50")
    assert v.kind == "thickness" and v.values == [25.0, 50.0]
    v = Vary.parse("layer=floor:sigma=5000..20000/4")
    assert v.kind == "flow_resistivity" and np.allclose(v.values, [5000, 10000, 15000, 20000])
    v = Vary.parse("layer=floor:scattering=0.1,0.5")
    assert v.kind == "scattering" and v.values == [0.1, 0.5]
    v = Vary.parse("source=S1:x=1..2/3")
    assert v.kind == "source_position" and v.axis == "x" and v.values == [1.0, 1.5, 2.0]
    v = Vary.parse("receiver=R1:positions=1,2,1.2;3,2,1.2")
    assert v.kind == "receiver_position" and v.axis is None and v.values[1] == (3.0, 2.0, 1.2)
    v = Vary.parse("transition=250,500")
    assert v.kind == "transition" and v.target is None
    for bad in ("layer=walls", "wall=w:material=a", "layer=w:depth=1", "source=S1:w=1",
                "layer=w:thickness=a,b", "layer=w:thickness=-1", "source=S1:x=1..2/1"):
        with pytest.raises(ValueError):
            Vary.parse(bad)


def test_helpers_line_and_grid():
    pts = line((0, 0, 1), (2, 0, 1), 3)
    assert pts == [(0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0)]
    g = grid((0, 0, 1), (2, 0, 0), (0, 1, 0), 3, 2)
    assert len(g) == 6 and g[0] == (0.0, 0.0, 1.0) and g[-1] == (2.0, 1.0, 1.0)


def test_study_checks_its_inputs():
    sim = _sim()
    with pytest.raises(ValueError):
        Study(sim, Vary.material("roof", ["plaster"]))
    with pytest.raises(ValueError):
        Study(sim, Vary.source_position("S9", x=[1.0]))
    with pytest.raises(ValueError):                 # plaster has no porous model
        Study(sim, Vary.thickness("walls", [25, 50]))
    with pytest.raises(ValueError):                 # not a wave-solver run
        Study(sim, Vary.transition([200, 400]))
    with pytest.raises(ValueError):
        Study(sim, [Vary.scattering("walls", [0.1]), Vary.scattering("walls", [0.2])])
    with pytest.raises(ValueError):
        Study(sim, [Vary.receiver_position("R1", x=[1.0]),
                    Vary.receiver_position("R1", positions=[(1, 1, 1)])])


def test_material_study_equals_separate_runs_and_reuses_the_scene():
    sim = _sim(diffraction=True)
    before = sim.room.materials["walls"]
    v = Vary.material("walls", ["plaster", auralis.Material(0.3, name="absorbing")])
    res = sim.sweep(v, progress=False)
    assert isinstance(res, StudyResults) and len(res) == 2
    assert res.reuse["runs"] == 2 and not res.reuse["batched_positions"]
    sc = res.reuse["caches"]["scene"]
    assert sc["hit"] > 0
    assert res.reuse["per_run"][1]["caches"]["scene"]["miss"] == 0
    alone = _sim(diffraction=True)
    alone.room.set_material("walls", auralis.Material(0.3, name="absorbing"))
    _same(res[1], alone.run(progress=False))
    t30 = res.values("T30")
    assert t30.shape == (2, 7) and np.all(t30[1, 2:5] < t30[0, 2:5])
    assert sim.room.materials["walls"] is before             # the base is untouched


def test_receiver_positions_batched_equal_separate_runs():
    sim = _sim()
    v = Vary.receiver_position("R1", x=[1.6, 2.3, 2.8])
    batched = Study(sim, v).run(progress=False)
    assert batched.reuse["runs"] == 1 and batched.reuse["batched_positions"]
    alone = Study(sim, v, batch_positions=False).run(progress=False)
    assert alone.reuse["runs"] == 3
    for k in range(3):
        _same(batched[k], alone[k])
        assert batched[k].keys() == [("S1", "R1"), ("S1", "R2")]
    assert sim.receivers[0].position[0] == 2.3                # the base is untouched


def test_grid_of_source_position_and_scattering():
    sim = _sim()
    st = Study(sim, [Vary.source_position("S1", positions=[(0.8, 0.9, 1.2), (1.2, 1.4, 1.5)]),
                     Vary.scattering("walls", [0.1, 0.6])])
    assert st.variants == [(0, 0), (0, 1), (1, 0), (1, 1)]
    res = st.run(progress=False)
    assert res.reuse["runs"] == 2                    # one per scattering value
    ref = Study(sim, st.vary, batch_positions=False).run(progress=False)
    for k in range(4):
        _same(res[k], ref[k])
    assert res.labels(3) == {"S1 position": "(1.20, 1.40, 1.50)", "walls scattering": "0.6"}


def test_porous_thickness_table_and_files():
    room = auralis.Room.shoebox((3.2, 2.6, 2.3), materials=MATS)
    room.set_material("ceiling", auralis.Material.porous(sigma=12000, thickness_mm=25))
    sim = auralis.Simulation(room, [(0.8, 0.9, 1.2)], [(2.3, 1.7, 1.2), (2.0, 0.8, 1.4)],
                             mode="advanced", solvers="geometrical", **FAST)
    res = sim.sweep(Vary.thickness("ceiling", [25, 100]), progress=False)
    assert res.vary[0].label == "ceiling thickness (mm)"
    assert res[1][0].parameters["T30"][3] is not None
    rows = res.table(["T30", "STI"], receivers="all")
    rows = rows if isinstance(rows, list) else rows.to_dict("records")
    assert {r["receiver"] for r in rows} == {"R1", "R2", "mean"}
    mean = res.parameters(0)
    assert mean == mean_parameters(res[0].pairs)
    p0, p1 = res[0][0].parameters, res[0][1].parameters
    g = np.array([p0["G_db"][3], p1["G_db"][3]])
    assert abs(mean["G_db"][3] - 10 * np.log10(np.mean(10 ** (g / 10)))) < 1e-9
    assert abs(mean["STI"] - np.mean([p0["STI"], p1["STI"]])) < 1e-12
    with tempfile.TemporaryDirectory() as d:
        res.save(d)
        assert os.path.exists(os.path.join(d, "study.csv"))
        back = StudyResults.load(d)
        assert back.variants == res.variants and back.vary[0].values == [25.0, 100.0]
        assert np.allclose(back.values("T30"), res.values("T30"), equal_nan=True)


def test_wave_solver_studies_reuse_the_grid_and_vary_the_transition():
    room = auralis.Room.shoebox((3.2, 2.6, 2.3), materials=MATS)
    sim = auralis.Simulation(room, [(0.8, 0.9, 1.2)], [(2.3, 1.7, 1.2)], mode="advanced",
                             transition_hz=150.0, n_rays=1500, ism_order=1, diffraction=False,
                             ir_length=0.4)
    res = sim.sweep(Vary.material("walls", ["plaster", auralis.Material(0.2, name="a20")]),
                    progress=False)
    second = res.reuse["per_run"][1]["caches"]
    assert second["voxels"] == {"hit": 1, "miss": 0}
    assert second["calibration"]["miss"] == 0 and second["conformal"]["miss"] == 0
    assert all(p.transition_hz == 150.0 for r in res.results for p in r)
    tr = sim.sweep(Vary.transition([120.0, 150.0]), progress=False)
    assert [r[0].transition_hz for r in tr.results] == [120.0, 150.0]
    assert sim.settings["transition_hz"] == 150.0
