"""GPU count of the wave runs: the rule, the split time model against measured runs, the app's
estimate, refusal and run endpoints, and the environment of a run on several GPUs."""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from auralis.engine import gpuplan as G  # noqa: E402
from auralis.engine import memory as M  # noqa: E402

# Solver time (s) of one wave run of CR3 (5 receivers, omni source, 3.5 s) on B200 cards
# linked by NVLink, at 1, 1.5, 2, 4 and 5 times its automatic transition, with its air cells
# and time steps (tools/gpu_split_bench.py). The responses were identical bit for bit on every
# count.
MEASURED = [
    # GPUs, air cells, time steps, solver s
    (1, 1.2e6, 17720, 0.7), (1, 4.1e6, 26530, 2.2), (1, 9.9e6, 35370, 5.6),
    (1, 80.9e6, 70800, 77.2), (1, 158.8e6, 88500, 183.5),
    (2, 1.2e6, 17720, 1.3), (2, 9.9e6, 35370, 4.5), (2, 80.9e6, 70800, 41.4),
    (2, 158.8e6, 88500, 96.0),
    (4, 1.2e6, 17720, 2.3), (4, 9.9e6, 35370, 3.8), (4, 80.9e6, 70800, 23.1),
]


@pytest.mark.parametrize("n,n_air,steps,solver_s", MEASURED,
                         ids=["%d GPU %.0f M" % (m[0], m[1] / 1e6) for m in MEASURED])
def test_step_time_matches_measured_runs(n, n_air, steps, solver_s):
    model = steps * G.step_seconds(n, n_air)
    assert abs(model / solver_s - 1.0) < (0.45 if n_air < 2e6 else 0.15), model


def test_split_speedup_follows_the_measured_gain():
    meas = {(n, a): t for n, a, _s, t in MEASURED}
    for n, a in ((2, 9.9e6), (2, 80.9e6), (2, 158.8e6), (4, 9.9e6), (4, 80.9e6)):
        got = G.split_speedup(n, a)
        want = meas[(1, a)] / meas[(n, a)]
        assert abs(got / want - 1.0) < 0.1, (n, a, got, want)
    for n in (2, 4):                                  # a small grid: slower split, both ways
        assert meas[(n, 1.2e6)] > meas[(1, 1.2e6)] and G.split_speedup(n, 1.2e6) < 1.0
    assert G.split_speedup(2, 1e6) < 1.0 < G.split_speedup(2, 2e7) < G.split_speedup(4, 2e8)


def test_rule_fewest_gpus_that_fit_then_the_time_gain():
    ch = G.choose_gpu_count
    # fits on one, two barely faster: one
    assert ch({1: True, 2: True, 4: True}, {1: 100.0, 2: 95.0, 4: 93.0})[0] == 1
    # fits on one, two clearly faster, four barely more: two
    n, why = ch({1: True, 2: True, 4: True}, {1: 100.0, 2: 60.0, 4: 57.0})
    assert n == 2 and "faster" in why
    # fits on one, each step pays: four
    assert ch({1: True, 2: True, 4: True}, {1: 400.0, 2: 210.0, 4: 120.0})[0] == 4
    # a gain below the absolute floor is no gain
    assert ch({1: True, 2: True}, {1: 8.0, 2: 4.0})[0] == 1
    # memory first: does not fit on one, two whatever the time
    n, why = ch({1: False, 2: True, 4: True}, {1: 10.0, 2: 10.0, 4: 10.0})
    assert n == 2 and "does not fit on fewer" in why
    assert ch({1: False, 2: False, 4: True}, {1: 1.0, 2: 1.0, 4: 1.0})[0] == 4
    n, why = ch({1: False, 2: False, 4: False}, {1: 1.0, 2: 1.0, 4: 1.0})
    assert n is None and "4 GPUs" in why
    assert ch({1: True}, {1: 1000.0})[0] == 1                  # a one-GPU machine


def test_request_and_best_gpus():
    assert G.parse_request(None) == G.parse_request("auto") == "auto"
    assert G.parse_request("2") == 2
    for bad in ("3", "x", 8):
        with pytest.raises(ValueError):
            G.parse_request(bad)
    gpus = _gpus([50e9, 80e9, 10e9, 80e9])
    assert [g["ordinal"] for g in G.best_gpus(gpus, 2)] == [1, 3]
    assert [g["ordinal"] for g in G.best_gpus(gpus, 1)] == [1]


def test_gpu_env_names_the_devices_and_splits_over_them():
    gpus = _gpus([1e9, 1e9, 1e9])
    env = G.gpu_env([gpus[0], gpus[2]])
    assert env == {"CUDA_VISIBLE_DEVICES": "GPU-0,GPU-2", "AURALIS_FDTD_GPUS": "0,1"}
    env1 = G.gpu_env([gpus[1]])
    assert env1["CUDA_VISIBLE_DEVICES"] == "GPU-1" and env1["AURALIS_FDTD_GPUS"] is None
    environ = {"AURALIS_FDTD_GPUS": "0,1,2"}
    G.apply_env(env1, environ)
    assert environ == {"CUDA_VISIBLE_DEVICES": "GPU-1"}
    assert G.gpu_env([]) == {}


def _gpus(free):
    return [{"ordinal": k, "index": str(k), "uuid": "GPU-%d" % k, "name": "Test GPU",
             "free": float(f), "total": 100e9} for k, f in enumerate(free)]


def _fake_machine(monkeypatch, free):
    """GPUs with `free` bytes each, through memory.visible_gpus and memory.budget."""
    gpus = _gpus(free)
    monkeypatch.delenv("AURALIS_FDTD_GPUS", raising=False)
    monkeypatch.delenv("AURALIS_FDTD_MAX_CELLS", raising=False)
    monkeypatch.setattr(M, "visible_gpus", lambda: [dict(g) for g in gpus])

    def budget(on_gpu, devices=None):
        devs = devices or [0]
        f = min(gpus[d]["free"] for d in devs)
        return {"gpu": max(f - M.GPU_RESERVE, 0.0) / (1 + M.FIT_ERROR) if on_gpu else None,
                "gpu_total": 100e9, "n_dev": len(devs), "host": 1e12}
    monkeypatch.setattr(M, "budget", budget)
    return gpus


def _room_estimate(gpus="auto", wave_time=(15.0, 1000.0)):
    from auralis.engine import presets
    from auralis.engine.geometry import box_triangles
    tri, _names = box_triangles((12.0, 9.0, 6.0))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    return presets.wave_memory_estimate((v, f), 300.0, 343.0, 2.0, {"fdtd_order": 4}, False,
                                        648.0, True, 4, gpus=gpus, wave_time=wave_time)


def test_estimate_takes_the_fewest_gpus_that_hold_the_run(monkeypatch):
    _fake_machine(monkeypatch, [1e12] * 4)
    big = _room_estimate()
    need = {o["n"]: o["gpu_gb"] * 1e9 for o in big["gpu_plan"]["options"]}
    assert need[1] > need[2] > need[4] > M.GPU_CONTEXT
    # room for the run on two GPUs, not on one; GPU 0 is the fullest
    usable = 0.5 * (need[1] + need[2])
    free = usable * (1 + M.FIT_ERROR) + M.GPU_RESERVE
    _fake_machine(monkeypatch, [0.5 * free, free, free, free])
    est = _room_estimate(wave_time=(15.0, 2.0))          # too short to gain anything more
    plan = est["gpu_plan"]
    assert plan["n_gpus"] == est["n_gpus"] == plan["auto_n_gpus"] == 2
    assert est["refusal"] is None and [d["ordinal"] for d in plan["devices"]] == [1, 2]
    # four GPUs include the full one: the smallest free memory decides
    assert [o["fits"] for o in plan["options"]] == [False, True, False]
    # one GPU asked for: refused, and the refusal says what to do
    one = _room_estimate(gpus=1)
    assert one["n_gpus"] == 1 and "GPU" in one["refusal"] and one["fc_fit_hz"] < 300
    from webapp.server import sim as simlib
    msg = simlib.launch_refusal({"memory": one}, {"mode": "advanced", "transition_hz": 300})
    assert "use 2 GPUs (this machine has 4)" in msg and "about %d Hz" % one["fc_fit_hz"] in msg
    # an automatic transition is lowered by the engine: no refusal
    assert simlib.launch_refusal({"memory": one}, {"mode": "default"}) is None
    with pytest.raises(ValueError):
        _room_estimate(gpus=8)                           # not a split count
    _fake_machine(monkeypatch, [free, free])
    with pytest.raises(ValueError, match="this machine shows 2"):
        _room_estimate(gpus=4)


def test_environment_fixes_the_gpus(monkeypatch):
    _fake_machine(monkeypatch, [1e12] * 4)
    monkeypatch.setenv("AURALIS_FDTD_GPUS", "0,1,2")
    est = _room_estimate()
    assert est["n_gpus"] == 3 and est["gpu_plan"]["fixed_by"] == "AURALIS_FDTD_GPUS"


def test_runner_sets_the_chosen_gpus_and_leaves_one_gpu_machines_alone():
    from webapp.server.runner import apply_gpu_plan
    devs = [{"ordinal": 1, "index": "1", "uuid": "GPU-1", "name": "B", "free_gb": 9.0,
             "total_gb": 9.0}, {"ordinal": 3, "index": "3", "uuid": "GPU-3", "name": "B",
                                "free_gb": 9.0, "total_gb": 9.0}]
    est = {"memory": {"gpu_gb": 3.0, "gpu_plan": {"fixed_by": None, "available": 4,
                                                   "n_gpus": 2, "devices": devs,
                                                   "reason": "fits on 1 GPU"}}}
    env = {}
    apply_gpu_plan(est, env)
    assert env == {"CUDA_VISIBLE_DEVICES": "GPU-1,GPU-3", "AURALIS_FDTD_GPUS": "0,1"}
    env = {"AURALIS_GPU": "0"}
    apply_gpu_plan(est, env)
    assert env == {"AURALIS_GPU": "0"}
    est["memory"]["gpu_plan"].update(available=1, n_gpus=1, devices=devs[:1])
    env = {}
    apply_gpu_plan(est, env)
    assert env == {}


def test_split_chosen_by_the_app_equals_one_device(monkeypatch):
    """The environment the app sets for two GPUs, on the emulation library: the same response
    bit for bit as one device (the engine's guarantee, through the app's path)."""
    import test_fdtd_multi_device as T
    lib = T._lib("emu")
    if lib is None:
        pytest.skip("no emulation library with aur_fdtd_run4m (ABI 2.5)")
    ref = T._run(T._closed, lib, None, monkeypatch)
    env = G.gpu_env(_gpus([1e9, 1e9]))
    out = T._run(T._closed, lib, env["AURALIS_FDTD_GPUS"], monkeypatch)
    assert np.abs(ref).max() > 0 and np.array_equal(out, ref)


@pytest.fixture
def app_module(monkeypatch):
    """webapp.server.app on a throwaway store whose examples never install."""
    pytest.importorskip("fastapi")
    root = tempfile.mkdtemp()
    with open(os.path.join(root, "examples.json"), "w") as fh:
        json.dump({"version": 999}, fh)
    monkeypatch.setenv("AURALIS_PROJECTS", root)
    monkeypatch.setenv("AURALIS_GPU", "0")
    if "webapp.server.app" in sys.modules:
        mod = sys.modules["webapp.server.app"]
        if mod.store.root != root:
            pytest.skip("the app module is already open on another store")
    import webapp.server.app as mod
    yield mod
    shutil.rmtree(root, ignore_errors=True)


def test_estimate_and_run_endpoints(app_module, monkeypatch):
    from fastapi import HTTPException
    from test_webapp_resume import _store_with_sim
    mod = app_module
    _store, m = _store_with_sim(mod.store.root)
    m = mod.store.get_simulation(m["id"])
    m["settings"].update(mode="advanced", transition_hz=200.0, solvers="both")
    mod.store.save_simulation(m)
    mod.jobs.wait_probe()                     # its answer would overwrite the GPU flag below
    monkeypatch.setattr(mod.jobs, "gpu", True)
    submitted = []
    monkeypatch.setattr(mod.jobs, "submit", lambda sim, gpus="auto": submitted.append(gpus)
                        or {"id": "j", "gpus": gpus})
    _fake_machine(monkeypatch, [1e12] * 2)
    est = mod.estimate(m["id"])
    plan = est["memory"]["gpu_plan"]
    assert plan["n_gpus"] == 1 and plan["available"] == 2 and est["launch_refusal"] is None
    assert mod.estimate(m["id"], gpus="2")["memory"]["n_gpus"] == 2
    assert mod.run(m["id"], {"gpus": 2})["gpus"] == 2
    # no GPU memory at all: refused with what to do, unless forced
    _fake_machine(monkeypatch, [M.GPU_RESERVE + 1e6] * 2)
    est = mod.estimate(m["id"])
    assert "lower the transition frequency" in est["launch_refusal"]
    with pytest.raises(HTTPException) as e:
        mod.run(m["id"], {})
    assert e.value.status_code == 409 and "does not fit in memory" in e.value.detail
    assert mod.run(m["id"], {"force": True})["gpus"] == "auto"
    with pytest.raises(ValueError):
        mod.run(m["id"], {"gpus": 3})
    assert submitted == [2, "auto"]


def test_cli_gpus_option(monkeypatch):
    import argparse
    from auralis import cli
    assert cli._gpu_spec("auto") == "auto" and cli._gpu_spec("0,2") == [0, 2]
    for bad in ("", "a", "1,1", "-1"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._gpu_spec(bad)
    _fake_machine(monkeypatch, [1e12] * 4)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)   # restored after the test
    cli._use_gpus([3, 1])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-1,GPU-3"
    assert os.environ["AURALIS_FDTD_GPUS"] == "0,1"
    with pytest.raises(ValueError, match="no GPU 7"):
        cli._use_gpus([7])
    line = cli._memory_line({"memory": _room_estimate(gpus=2)})
    assert "on each of 2 GPU(s)" in line and "M cells" in line
