"""Memory model of the wave run: fit against measured peaks, the free-memory limit, the fixed
override, and the bench configurations under both."""
import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine import memory as M  # noqa: E402

# Peaks measured on one B200 (tools/wave_memory_probe.py, per-process nvidia-smi samples, CUDA
# context included) with the voxel counts of the same runs.
MEASURED = [
    # name, counts, options, GPU peak (bytes), host peak (bytes)
    ("room 600 Hz", dict(n_cells=98633388, n_air=93905154, n_faces=1330386, n_pml=0,
                         is_open=False), dict(order=4, n_steps=8125), 8441036800, 21488590848),
    ("room order 2", dict(n_cells=29674240, n_air=27804072, n_faces=590948, n_pml=0,
                          is_open=False), dict(order=2, n_steps=4685), 2346713088, 6642606080),
    ("room no conformal", dict(n_cells=29674240, n_air=27804072, n_faces=590948, n_pml=0,
                               is_open=False), dict(conformal=False, n_steps=5419),
     3045064704, 5083095040),
    ("room kept", dict(n_cells=50030854, n_air=27702740, n_faces=672214, n_pml=0,
                       is_open=False), dict(kept=True, n_steps=5419), 3021996032, 9013895168),
    ("street indexed empty", dict(n_cells=77034888, n_air=53402132, n_faces=1055288,
                                  n_pml=16739856, is_open=True),
     dict(aniso=True, dense_empty=False, n_steps=3390), 6872367104, 25261576192),
    ("street kept", dict(n_cells=77034888, n_air=53402132, n_faces=1055288, n_pml=16739856,
                         is_open=True), dict(aniso=True, kept=True, n_steps=3390),
     12173967360, 24074100736),
    ("Paris 100 Hz", dict(n_cells=88939845, n_air=73119680, n_faces=1830122, n_pml=24672452,
                          is_open=True), dict(aniso=True, n_steps=1361), 7610564608, 21126270976),
    ("Paris 150 Hz", dict(n_cells=262295532, n_air=209992134, n_faces=4112418, n_pml=52593772,
                          is_open=True), dict(aniso=True, n_steps=2038), 19811794944, 55235870720),
]


@pytest.mark.parametrize("name,counts,opts,gpu,host", MEASURED, ids=[m[0] for m in MEASURED])
def test_model_matches_measured_peaks(name, counts, opts, gpu, host):
    """Within the stated error, and never more than 3 % below the measure (the margin of the
    limit covers the rest)."""
    need = M.wave_bytes(counts, **opts)
    for got, meas in ((need["gpu"], gpu), (need["host"], host)):
        assert -0.03 <= got / meas - 1.0 <= M.FIT_ERROR, (name, got, meas)


def test_dense_empty_pass_and_kept_grids():
    c = dict(n_cells=100_000_000, n_air=60_000_000, n_faces=2_000_000, n_pml=8_000_000,
             is_open=True)
    dense = M.wave_bytes(c, dense_empty=True)
    indexed = M.wave_bytes(c, dense_empty=False)
    kept = M.wave_bytes(c, kept=True)
    assert dense["passes"]["empty"] < dense["passes"]["scene"] == dense["gpu"]
    assert indexed["passes"]["empty"] > dense["passes"]["empty"]
    assert kept["gpu"] > indexed["gpu"]                      # scene and empty both resident
    split = M.wave_bytes(c, n_dev=4)
    assert split["gpu"] < 0.3 * dense["gpu"] + M.GPU_CONTEXT


def test_voxel_counts():
    air = np.zeros((6, 5, 4), bool)
    air[1:5, 1:4, 1:3] = True                                # a 4 x 3 x 2 box of air
    c = M.voxel_counts(air)
    assert c["n_air"] == 24 and c["n_cells"] == 120
    assert c["n_faces"] == 2 * (3 * 2 + 4 * 2 + 4 * 3)
    c = M.voxel_counts(np.ones((6, 6, 6), bool), is_open=True, pml_n=2)
    assert c["n_faces"] == 0 and c["n_pml"] == 3 * 2 * 2 * 36


def _small_room():
    v = np.array([[x, y, z] for z in (0, 3.0) for y in (0, 4.0) for x in (0, 5.0)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
    tv = np.array([t for a, b, c, d in quads for t in ([v[a], v[b], v[c]], [v[a], v[c], v[d]])])
    from auralis.engine.geometry import SceneData
    sc = SceneData(tv.astype(np.float32), np.zeros(len(tv), np.int32),
                   np.full((1, 7), 0.2, np.float32), np.full((1, 7), 0.1, np.float32),
                   np.zeros((1, 7), np.float32), mat_names=["wall"])
    return sc, np.array([1.5, 1.5, 1.2]), np.array([3.5, 2.5, 1.5])


class _Stop(Exception):
    pass


def _run_until_grid(monkeypatch, max_cells, budget=None):
    """Run the wave band of a small room up to its grid: 'checked' when the memory check ran,
    'built' when the grid construction started."""
    seen = []
    check = F.check_wave_memory

    def check_logged(*a, **k):
        seen.append("checked")
        return check(*a, **k)
    monkeypatch.setattr(F, "check_wave_memory", check_logged)

    def stop(*a, **k):
        raise _Stop()
    monkeypatch.setattr(F, "FdtdGrid", stop)
    if budget is not None:
        monkeypatch.setattr(F, "wave_on_gpu", lambda engine: True)
        monkeypatch.setattr(M, "budget", lambda on_gpu, devs=None: dict(
            {"gpu": None, "host": None, "n_dev": 1, "gpu_total": None}, **budget))
    sc, s, r = _small_room()
    with pytest.raises(_Stop):
        F.run_low_band(sc, s, r, fs=8000, duration=0.1, f_cross=200.0, speed_of_sound=343.0,
                       engine="python", max_cells=max_cells, conformal=False,
                       subcell_openings=False)
    return seen


def test_automatic_limit_checks_the_memory(monkeypatch):
    assert _run_until_grid(monkeypatch, 0, {"gpu": 1e12, "host": 1e12}) == ["checked"]


def test_refusal_is_loud_and_gives_the_crossover_that_fits(monkeypatch, capsys):
    with pytest.raises(M.WaveMemoryError) as e:
        _run_until_grid(monkeypatch, 0, {"gpu": M.GPU_CONTEXT + 1e6, "host": 1e12})
    assert "too large for this machine" in str(e.value)
    assert 0.0 < e.value.fc_fit < 200.0
    assert "WAVE RUN REFUSED" in capsys.readouterr().out


def test_fixed_limit_overrides_the_memory_check(monkeypatch):
    # a positive limit: no memory check, even with no memory at all
    assert _run_until_grid(monkeypatch, 10 ** 9, {"gpu": 0.0, "host": 0.0}) == []
    with pytest.raises(ValueError, match="too large"):
        _run_until_grid(monkeypatch, 10, None)


def test_unknown_gpu_memory_keeps_the_legacy_limit(monkeypatch, capsys):
    monkeypatch.setattr(M, "_WARNED", set())
    assert _run_until_grid(monkeypatch, 0, {"gpu": None, "host": 1e12}) == ["checked"]
    assert "free GPU memory unknown" in capsys.readouterr().out


def test_automatic_crossover_is_reduced_when_refused(monkeypatch):
    from auralis.engine import pipeline as P
    calls = []

    def fake(scene, src, rcv, **k):
        calls.append(k["f_cross"])
        if len(calls) == 1:
            raise M.WaveMemoryError("too big", None, fc_fit=90.0)
        n = int(k["duration"] * k["fs"])
        return (np.zeros((n, len(rcv))),
                types.SimpleNamespace(n_air=1, engine="python", dx=0.1, is_open=False,
                                      order=4))
    monkeypatch.setattr(F, "run_low_band", fake)
    sc, s, r = _small_room()
    cfg = P.BakeConfig(fdtd=True, fdtd_fcross=0.0, output_layout="stereo")
    monkeypatch.setattr(P, "low_band_setup", lambda scene, c: (
        343.0, 0.2, float(c.fdtd_fcross) if c.fdtd_fcross > 0 else 150.0))
    out = P.precompute_low_bands(sc, P.SourceDef("s", s), [P.ReceiverDef("r", r)], cfg)
    assert calls[0] == 150.0 and abs(calls[1] - 90.0) < 1e-9
    assert out["r"][2] == pytest.approx(90.0)


def test_default_config_uses_the_automatic_limit():
    from auralis.engine.pipeline import BakeConfig
    assert BakeConfig().fdtd_max_cells == 0


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "BRAS", "CR2", "CR2_RIR.obj")),
                    reason="CR2 model not here")
def test_bench_room_fits_a_laptop_gpu_and_the_old_limit():
    """CR2 as the bench runs it: under the old fixed limit (so it ran the same way before) and
    within an 8 GB card and 16 GB of host memory under the new one."""
    import json
    from auralis.engine.project import build_config, build_scene
    from auralis.engine.pipeline import low_band_setup
    path = os.path.join(ROOT, "BRAS", "CR2", "cr2_dodecahedron_fitted31_dir_omni.json")
    man = json.load(open(path))
    scene, cfg = build_scene(man, os.path.dirname(path)), build_config(man)
    c, _dur, fc = low_band_setup(scene, cfg)
    src = np.asarray(man["pairs"][0]["source"], float)
    vox = F.voxelize(scene, F.wave_dx(fc, c, float(cfg.fdtd_ppw)), src)
    counts = M.voxel_counts(vox.air)
    assert counts["n_cells"] <= M.LEGACY_MAX_CELLS
    need = M.wave_bytes(counts, order=int(cfg.fdtd_order))
    assert need["gpu"] * (1 + M.FIT_ERROR) + M.GPU_RESERVE < 8e9 and need["host"] < 16e9


def test_run_estimate_reports_the_memory_and_the_refusal(monkeypatch):
    import shutil
    import tempfile
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_webapp_resume import _store_with_sim
    from webapp.server import sim as simlib
    from webapp.server.library import Library
    root = tempfile.mkdtemp()
    try:
        store, m = _store_with_sim(root)
        m["settings"]["mode"] = "default"
        geometry = store.get_geometry(m["geometry_id"])
        mesh = store.load_mesh(m["geometry_id"])
        library = Library(os.path.join(store.root, "materials_custom.json"))
        monkeypatch.delenv("AURALIS_FDTD_MAX_CELLS", raising=False)
        monkeypatch.setattr(M, "budget", lambda on_gpu, devs=None: {
            "gpu": 1e12 if on_gpu else None, "host": 1e12, "n_dev": 1, "gpu_total": None})
        est = simlib.estimate_runtime(m, geometry, mesh, library, gpu=True)
        mem = est["memory"]
        assert mem["refusal"] is None and mem["gpu_gb"] > M.GPU_CONTEXT / 1e9
        assert mem["host_gb"] > 0 and mem["cells"] >= mem["air_cells"] > 0
        monkeypatch.setattr(M, "budget", lambda on_gpu, devs=None: {
            "gpu": M.GPU_CONTEXT + 1e6, "host": 1e12, "n_dev": 1, "gpu_total": None})
        mem = simlib.estimate_runtime(m, geometry, mesh, library, gpu=True)["memory"]
        assert "GPU" in mem["refusal"] and 0 < mem["fc_fit_hz"] < est["transition_hz"]
        monkeypatch.setenv("AURALIS_FDTD_MAX_CELLS", "1000")       # the fixed limit wins
        mem = simlib.estimate_runtime(m, geometry, mesh, library, gpu=True)["memory"]
        assert mem["fixed_cap"] == 1000 and "fixed limit" in mem["refusal"]
        assert mem["fc_fit_hz"] is None
    finally:
        shutil.rmtree(root, ignore_errors=True)
