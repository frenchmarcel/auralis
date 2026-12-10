# -*- coding: utf-8 -*-
"""Target level at a listener: the gain change that gives N dB(A) at a receiver, from the last run."""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine.level import dba_total  # noqa: E402
from webapp.server import leveltarget  # noqa: E402
from webapp.server.store import Store  # noqa: E402

SPL_A = [70.0, 72.0, 75.0, 74.0, 70.0, 66.0, 60.0]
SPL_B = [60.0, 61.0, 64.0, 66.0, 63.0, 58.0, 50.0]


def _setup(run_gains=True, stale=False, spl_b=SPL_B):
    """A store whose one simulation has results (meta.json only), without running the engine."""
    store = Store(tempfile.mkdtemp())
    p = store.create_project("p")
    sp = store.create_space(p["id"], "s")
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    g = store.create_geometry(sp["id"], {"layers": [], "bbox": {"min": [0, 0, 0], "max": [1, 1, 1]}},
                              tri, np.array([[0, 1, 2]]), np.array([0], np.int32), ["floor"],
                              None, b"", "room.obj")
    m = store.create_simulation(g["id"], "t")
    m["sources"] = [{"id": "A", "name": "Talker", "position": [1, 1, 1.5], "gain_db": 3.0},
                    {"id": "B", "name": "Radio", "position": [2, 1, 1.0], "gain_db": 0.0}]
    m["receivers"] = [{"id": "R", "name": "Seat", "position": [3, 2, 1.2]}]
    m["results_stale"] = stale
    if stale:                       # gains edited since the run
        m["sources"][0]["gain_db"] = 10.0
    store.save_simulation(m)
    d = store.results_dir(m["id"])
    os.makedirs(d, exist_ok=True)
    meta = {"bands_hz": [125, 250, 500, 1000, 2000, 4000, 8000],
            "pairs": [{"source_id": "A", "receiver_id": "R", "metrics": {"SPL_db": SPL_A}},
                      {"source_id": "B", "receiver_id": "R", "metrics": {"SPL_db": spl_b}}]}
    if run_gains:
        meta["source_gains_db"] = {"A": 3.0, "B": 0.0}
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    return store, m["id"]


def test_one_source_reaches_the_target_exactly():
    store, mid = _setup()
    r = leveltarget.level_target(store, mid, ["A"], "R", 65.0)
    assert r["current_db"] == pytest.approx(dba_total(np.array(SPL_A)), abs=0.01)
    assert r["gains_db"]["A"] == pytest.approx(3.0 + 65.0 - dba_total(np.array(SPL_A)), abs=0.01)
    # levels scale with the gain: the new levels give the target
    new = np.array(SPL_A) + r["gain_change_db"]
    assert dba_total(new) == pytest.approx(65.0, abs=0.01)
    z = leveltarget.level_target(store, mid, ["A"], "R", 80.0, "Z")
    assert z["current_db"] == pytest.approx(10 * np.log10(np.sum(10 ** (np.array(SPL_A) / 10))),
                                            abs=0.01)


def test_a_group_keeps_its_balance_and_sums_in_energy():
    store, mid = _setup()
    r = leveltarget.level_target(store, mid, ["A", "B"], "R", 70.0)
    tot = 10 * np.log10(10 ** (np.array(SPL_A) / 10) + 10 ** (np.array(SPL_B) / 10))
    assert r["current_db"] == pytest.approx(dba_total(tot), abs=0.01)
    assert r["gains_db"]["A"] - r["gains_db"]["B"] == pytest.approx(3.0, abs=0.011)
    assert any("incoherent" in n for n in r["notes"])


def test_gains_of_the_run_are_used_when_the_results_are_stale():
    store, mid = _setup(stale=True)
    r = leveltarget.level_target(store, mid, ["A"], "R", 65.0)
    assert r["stale"] and r["gains_db"]["A"] == pytest.approx(3.0 + r["gain_change_db"], abs=0.01)
    store, mid = _setup(run_gains=False, stale=True)
    r = leveltarget.level_target(store, mid, ["A"], "R", 65.0)
    assert r["gains_db"]["A"] == pytest.approx(10.0 + r["gain_change_db"], abs=0.01)
    assert any("current gain" in n for n in r["notes"])


def test_missing_octaves_are_left_out_loudly_and_bad_requests_fail():
    store, mid = _setup(spl_b=[None] * 5 + [58.0, 50.0])
    r = leveltarget.level_target(store, mid, ["A", "B"], "R", 60.0)
    assert r["bands_used_hz"] == [4000, 8000] and "left out" in r["notes"][0]
    with pytest.raises(ValueError):
        leveltarget.level_target(store, mid, [], "R", 60.0)
    with pytest.raises(ValueError):
        leveltarget.level_target(store, mid, ["A"], "R", None)
    with pytest.raises(ValueError):
        leveltarget.level_target(store, mid, ["A"], "R", 200.0)        # gain out of range
    with pytest.raises(ValueError):
        leveltarget.level_target(store, mid, ["A"], "R", 60.0, "B")
    with pytest.raises(KeyError):
        leveltarget.level_target(store, mid, ["X"], "R", 60.0)
    with pytest.raises(KeyError):
        leveltarget.level_target(store, mid, ["A"], "Q", 60.0)


def test_without_results_it_asks_for_a_run():
    store, mid = _setup()
    os.remove(os.path.join(store.results_dir(mid), "meta.json"))
    with pytest.raises(KeyError):
        leveltarget.level_target(store, mid, ["A"], "R", 60.0)
