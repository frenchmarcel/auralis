# -*- coding: utf-8 -*-
"""The public API: the app's semantics, and the same arrays as the engine calls it makes."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.engine import pipeline  # noqa: E402
from auralis.engine.parameters import pair_parameters  # noqa: E402
from auralis.engine.project import build_scene  # noqa: E402
from auralis.simulation import _choose_engine  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


MATS = {"walls": "plaster", "floor": "carpet_heavy", "ceiling": "acoustic_tile"}
FAST = {"n_rays": 2000, "ism_order": 1, "diffraction": False}


def _small_room():
    return auralis.Room.shoebox((3.2, 2.6, 2.3), materials=MATS)


def _expected(sim):
    """The pairs of a simulation computed by direct engine calls: one wave run per source for
    all its receivers, then bake_pair."""
    man = sim.manifest()
    scene = build_scene(man, "")
    cfg = sim.config
    _choose_engine(cfg)
    rdefs = [r.engine_def() for r in sim.receivers]
    from auralis.engine.presets import receiver_radii
    radii = receiver_radii(rdefs, sim.room.triangles, cfg.rcv_radius)
    out = {}
    for s in sim.sources:
        sd = s.engine_def()
        low = pipeline.source_low_bands(scene, sd, rdefs, cfg)[0] if cfg.fdtd else {}
        for rd in rdefs:
            lr = {rd.name: low[rd.name]} if rd.name in low else {}
            res = pipeline.bake_pair(scene, sd, rd, cfg, lr, rcv_radius=radii[rd.name],
                                     own_wave_pass=False)
            out[(sd.name, rd.name)] = (res, pair_parameters(res, sim.settings, sd, rd))
    return out


def test_import_is_light():
    code = ("import sys, auralis; assert auralis.__version__ == '0.1.0.dev0'; "
            "assert 'numpy' not in sys.modules and 'auralis.engine' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_room_geometry_and_reverberation_estimate():
    room = auralis.Room.shoebox((7, 5, 3), materials={"walls": "plaster", "floor": "parquet",
                                                     "ceiling": "acoustic_tile"})
    assert room.layers == ["floor", "ceiling", "walls"]
    assert room.is_closed and abs(room.volume - 105.0) < 1e-9 and abs(room.area - 142.0) < 1e-9
    assert room.layer_areas == {"floor": 35.0, "ceiling": 35.0, "walls": 72.0}
    rt = room.reverberation_estimate()
    a = {n: np.asarray(m.absorption) for n, m in room.materials.items()}
    A = 35.0 * a["floor"] + 35.0 * a["ceiling"] + 72.0 * a["walls"]
    assert np.allclose(rt["sabine"], 0.161 * 105.0 / A)
    assert all(e < s for e, s in zip(rt["eyring"], rt["sabine"]))
    split = auralis.Room.shoebox((7, 5, 3), materials="plaster", split_walls=True)
    assert split.layers == ["floor", "ceiling", "wall_x0", "wall_x1", "wall_y0", "wall_y1"]
    assert split.layer_areas["wall_x0"] == 15.0 and not split.missing_materials
    room.set_material("floor", auralis.Material([0.5] * 7, scattering=0.3, name="rug"))
    assert room.materials["floor"].name == "rug"
    with pytest.raises(KeyError):
        room.set_material("roof", "plaster")
    with pytest.raises(ValueError):
        auralis.Material([0.1] * 6)
    opened = auralis.Room(room.vertices, room.faces[:-2], room.face_layer[:-2], room.layers,
                          MATS)
    assert not opened.is_closed and opened.volume is None
    with pytest.raises(ValueError):
        opened.reverberation_estimate()


def test_material_names_and_models():
    m = auralis.Material.from_library("plaster")
    assert len(m.absorption) == 7 and max(m.absorption) <= 0.95
    with pytest.raises(ValueError):
        auralis.Material.from_library("no such material")
    p = auralis.Material.porous(sigma=12000, thickness_mm=50, air_gap_mm=100)
    e = p.manifest_entry()
    assert e["phys"]["model"] == "miki" and e["phys"]["anchor_alpha"] and "absorption" not in e
    with pytest.raises(ValueError):
        auralis.Material.porous(sigma=10, thickness_mm=50)
    t = auralis.Material([0.1] * 7, transmission=0.02).manifest_entry()
    assert t["transmission"] == 0.02
    assert "transmission" not in auralis.Material([0.1] * 7).manifest_entry()


def test_room_from_obj_file():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "box.obj")
    room = auralis.Room.shoebox((4, 3, 2.5))
    with open(path, "w") as fh:
        for v in room.vertices:
            fh.write("v %.17g %.17g %.17g\n" % tuple(v))
        for i, n in enumerate(room.layers):
            fh.write("usemtl %s\n" % n)
            for f in room.faces[room.face_layer == i] + 1:
                fh.write("f %d %d %d\n" % tuple(f))
    r2 = auralis.Room.from_file(path, materials=MATS)
    assert sorted(r2.layers) == sorted(room.layers) and r2.is_closed
    assert abs(r2.volume - 30.0) < 1e-9 and not r2.missing_materials


def test_modes_mean_what_they_mean_in_the_app():
    from auralis.engine import presets
    room = _small_room()
    src, rcv = auralis.Source([1.0, 1.0, 1.2]), auralis.Receiver([2.2, 1.6, 1.2])
    survey = auralis.Simulation(room, [src], [rcv], mode="survey").config
    default = auralis.Simulation(room, [src], [rcv], mode="default").config
    adv = auralis.Simulation(room, [src], [rcv], mode="advanced", transition_hz=180.0,
                             ir_length=0.5, n_rays=5000).config
    assert not survey.fdtd and default.fdtd and default.fdtd_fcross == 0.0
    assert adv.fdtd_fcross == 180.0 and adv.max_time == 0.5 and adv.n_rays == 5000
    eng, _ = presets.engine_settings(dict(presets.default_settings(), mode="default"))
    assert all(getattr(default, k) == v for k, v in eng.items())
    with pytest.raises(ValueError):
        auralis.Simulation(room, [src], [rcv], mode="default", transition_hz=200.0)
    with pytest.raises(TypeError):
        auralis.Simulation(room, [src], [rcv], not_a_setting=1)
    forced = auralis.Simulation(room, [src], [rcv], mode="survey", engine={"n_rays": 1000},
                                seed=7).config
    assert forced.n_rays == 1000 and forced.seed == 7 and forced.ambisonic_order == 2


def test_survey_run_is_bake_pair_bit_for_bit():
    room = _small_room()
    sim = auralis.Simulation(
        room, [auralis.Source([1.0, 1.0, 1.2], directivity="cardioid")],
        [auralis.Receiver([2.2, 1.6, 1.2]), auralis.Receiver([2.5, 0.8, 1.5], azimuth_deg=90)],
        mode="survey", engine=FAST)
    res = sim.run(progress=False)
    exp = _expected(sim)
    assert len(res) == 2 and res.keys() == [("S1", "R1"), ("S1", "R2")]
    for p in res:
        r, met = exp[(p.source_id, p.receiver_id)]
        assert np.array_equal(p.ir, r.ir) and np.array_equal(p.ambisonic, r.ambi[:, :9])
        assert np.array_equal(p.omni, r.ambi[:, 0])
        assert json.dumps(p.parameters, sort_keys=True) == json.dumps(met, sort_keys=True)
    t30 = res["S1", "R1"]["T30"]
    assert all(0.05 < x < 2.0 for x in t30 if x is not None)
    assert 0.0 <= res["S1", "R1"]["STI"] <= 1.0 and res["S1", "R1"]["SPL_dba"] > 0


def test_default_mode_with_a_coarse_wave_band_is_bake_pair_bit_for_bit():
    room = _small_room()
    sim = auralis.Simulation(room, [auralis.Source([1.0, 1.0, 1.2])],
                             [auralis.Receiver([2.2, 1.6, 1.2]), auralis.Receiver([2.5, 0.8, 1.5])],
                             mode="default", engine=dict(FAST, fdtd_fcross=150.0, max_time=0.4))
    res = sim.run(progress=False)
    exp = _expected(sim)
    for p in res:
        r, met = exp[(p.source_id, p.receiver_id)]
        assert np.array_equal(p.ir, r.ir)
        assert json.dumps(p.parameters, sort_keys=True) == json.dumps(met, sort_keys=True)
        assert p.transition_hz == 150.0 and p.solver_omni is not None
        # 150 Hz covers no whole octave: the wave part is masked, the geometrical one is not
        assert set(p.parameters["by_solver"]) == {"geo", "wave"}
        assert p.parameters["by_solver"]["wave"]["G_db"] == [None] * 7
        assert p.parameters["by_solver"]["geo"]["G_db"][0] is not None
        assert p.parameters["band63"]["G_db"] is not None
    assert res.meta["transition_hz"] == 150.0 and res.meta["mode"] == "default"


def test_many_sources_take_the_reciprocal_wave_band(capsys):
    room = _small_room()
    srcs = [auralis.Source([0.6 + 0.4 * k, 0.7 + 0.3 * k, 1.2]) for k in range(4)]
    sim = auralis.Simulation(room, srcs, [auralis.Receiver([2.5, 1.8, 1.3])], mode="default",
                             engine=dict(FAST, fdtd_fcross=150.0, max_time=0.3))
    res = sim.run(progress=False)
    out = capsys.readouterr().out
    assert "RECIPROCITY: 4 sources, 1 receivers, 3 runs" in out
    assert len(res) == 4 and all(p.transition_hz == 150.0 for p in res)


def test_pairs_subset_names_and_heads():
    room = _small_room()
    sim = auralis.Simulation(room, [auralis.Source([1.0, 1.0, 1.2], name="A"),
                                    auralis.Source([2.4, 1.9, 1.2], name="B")],
                             [auralis.Receiver([2.2, 1.0, 1.2], name="L")], mode="survey",
                             engine=FAST, pairs=[("B", "L")])
    res = sim.run(progress=False)
    assert res.keys() == [("B", "L")]
    with pytest.raises(ValueError):
        auralis.Simulation(room, [auralis.Source([1, 1, 1])], [auralis.Receiver([2, 1, 1])],
                           pairs=[("S9", "R1")])
    with pytest.raises(ValueError):
        auralis.Simulation(room, [auralis.Source([1, 1, 1])], [auralis.Receiver([2, 1, 1])],
                           head="no such head")


def test_results_table_save_load_and_auralize():
    room = _small_room()
    sim = auralis.Simulation(room, [auralis.Source([1.0, 1.0, 1.2])],
                             [auralis.Receiver([2.2, 1.6, 1.2])], mode="survey", engine=FAST,
                             ambisonic_order=1)
    res = sim.run(progress=False)
    p = res[0]
    assert p.ambisonic.shape[1] == 4 and p.ir.shape[1] == 2
    rows = res.table(["T30", "STI"])
    rows = rows if isinstance(rows, list) else rows.to_dict("records")
    assert [r["parameter"] for r in rows] == ["T30", "STI"] and rows[0]["unit"] == "s"
    assert rows[0]["1k"] == p["T30"][3] and rows[1]["value"] == p["STI"]
    d = tempfile.mkdtemp()
    res.save(d)
    assert os.path.exists(os.path.join(d, "parameters.csv"))
    back = auralis.Results.load(d)
    q = back["S1", "R1"]
    assert np.array_equal(q.ir, p.ir.astype(np.float32).astype(np.float64))
    assert q.parameters == json.loads(json.dumps(p.parameters))
    assert back.meta["mode"] == "survey"
    dry = np.zeros(4800)
    dry[100] = 1.0
    wet = p.auralize(dry, path=os.path.join(d, "wet.wav"))
    assert wet.shape == (4800 + len(p.ir) - 1, 2) and abs(np.abs(wet).max() - 0.9) < 1e-9
    wet44 = auralis.auralize(p.ir, np.ones(441) * 0.01, fs=p.fs, dry_fs=44100, normalize=False)
    assert wet44.shape[0] == 480 + len(p.ir) - 1
    assert res.ir_scale == pytest.approx(0.9 / np.abs(p.ir).max())


def test_parameters_of_any_ir():
    fs = 48000
    t = np.arange(int(1.5 * fs)) / fs
    rng = np.random.default_rng(3)
    ir = rng.standard_normal(len(t)) * 10 ** (-3.0 * t / 0.8)       # T60 = 0.8 s
    ir[:100] = 0.0
    p = auralis.parameters(ir, fs)
    assert all(abs(x - 0.8) < 0.08 for x in p["T30"][1:6])
    assert set(p) == {"T20", "T30", "EDT", "C50", "C80", "D50", "Ts_ms", "decay_range_db"}
    st = auralis.parameters(np.stack([ir, ir], axis=1), fs, channel=1)
    assert st["T30"] == p["T30"]
    with pytest.raises(ValueError):
        auralis.parameters(ir)


def test_estimate_and_info():
    room = _small_room()
    sim = auralis.Simulation(room, [auralis.Source([1.0, 1.0, 1.2])],
                             [auralis.Receiver([2.2, 1.6, 1.2])], mode="default",
                             engine={"fdtd_fcross": 150.0})
    e = sim.estimate(gpu=False)
    assert e["transition_hz"] == 150.0 and e["wave_runs"]["path"] == "direct"
    assert e["total_s"] >= e["pairs_s"] > 0 and e["memory"]["cells"] > 0
    i = auralis.info()
    assert i["version"] == auralis.__version__ and "native" in i and "cuda" in i


def test_from_manifest_with_labelled_pairs():
    room = _small_room()
    man = {"name": "tiny", "fs": 48000, "duration": 0.3, "engine": dict(FAST, seed=5),
           "geometry": {"triangles": room.triangles.tolist(),
                        "tri_mat": room.face_layer.tolist()},
           "materials": {"floor": {"absorption": [0.1] * 7, "scattering": 0.2},
                         "ceiling": {"absorption": [0.3] * 7},
                         "walls": {"absorption": [0.05] * 7, "transmission": 0.0}},
           "pairs": [{"label": "LS1-MP1", "source": [1.0, 1.0, 1.2], "receiver": [2.2, 1.6, 1.2]},
                     {"label": "LS1-MP2", "source": [1.0, 1.0, 1.2], "receiver": [2.5, 0.8, 1.5]}]}
    sim = auralis.Simulation.from_manifest(man)
    assert sim.mode == "manifest" and [s.name for s in sim.sources] == ["LS1"]
    assert [r.name for r in sim.receivers] == ["MP1", "MP2"]
    cfg = sim.config
    assert cfg.seed == 5 and cfg.max_time == 0.3 and cfg.n_rays == 2000 and not cfg.fdtd
    from auralis.engine.project import build_config
    ref = build_config(man)
    ref.ambisonic_order = 2
    assert cfg == ref
    scene, ref_scene = build_scene(sim.manifest(), ""), build_scene(man, "")
    assert np.array_equal(scene.tri_verts, ref_scene.tri_verts)
    assert np.array_equal(scene.absorption, ref_scene.absorption)
    res = sim.run(progress=False)
    assert res.keys() == [("LS1", "MP1"), ("LS1", "MP2")]
    adv = auralis.Simulation.from_manifest(man, mode="advanced")
    assert adv.config.max_time == 0.3 and adv.settings["mode"] == "advanced"


def test_plot_needs_matplotlib():
    room = _small_room()
    res = auralis.Simulation(room, [auralis.Source([1.0, 1.0, 1.2])],
                             [auralis.Receiver([2.2, 1.6, 1.2])], mode="survey",
                             engine=FAST).run(progress=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        with pytest.raises(ImportError, match="matplotlib"):
            res.plot("T30")
        return
    assert res.plot("T30") is not None and res[0].plot("decay") is not None
    with pytest.raises(ValueError):
        res.plot("STI")
