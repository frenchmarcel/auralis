# -*- coding: utf-8 -*-
"""Public-address STI in the app: the setting is checked, pairs, sums and grids take the
source's own level, the band is stored with the STI, and a run records the sources' EQ."""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import speech  # noqa: E402
from webapp.server import combine  # noqa: E402
from webapp.server.store import default_settings  # noqa: E402
from test_webapp_combine import _results  # noqa: E402
from test_webapp_resume import _store_with_sim  # noqa: E402

EQ = [6.0, 3.0, 0.0, -3.0, -6.0, -9.0, -12.0]


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")
    monkeypatch.setenv("AURALIS_PAIR_WORKERS", "1")


def test_default_is_the_talker():
    assert default_settings()["sti_mode"] == "talker"


def test_run_takes_the_source_level_and_records_the_eq():
    from webapp.server import runner
    store, m = _store_with_sim(tempfile.mkdtemp())
    m["sources"][0]["eq_db"] = EQ
    m["settings"]["sti_mode"] = "source"
    m["settings"]["background_noise"] = "NC-35"
    store.save_simulation(m)
    runner.run(store.root, m["id"])
    with open(os.path.join(store.results_dir(m["id"]), "meta.json")) as fh:
        meta = json.load(fh)
    assert meta["source_eq"] == {"S1": EQ, "S2": None}
    assert meta["settings"]["sti_mode"] == "source"
    noise = speech.noise_levels("NC-35")
    for p in meta["pairs"]:
        met = p["metrics"]
        assert np.allclose(met["STI_signal_db"], met["SPL_db"])
        assert met["STI_band"] == speech.qualification_band(met["STI"])
        # the STI of the stored response with the SPL as speech level, not the talker's
        omni = np.load(os.path.join(store.results_dir(m["id"]), "irs",
                                    "%s__%s_ambi.npy" % (p["source_id"], p["receiver_id"])))[:, 0]
        mtf = speech.mtf_from_ir(omni.astype(np.float64), meta["fs"])
        pa = speech.sti(mtf, np.asarray(met["SPL_db"]), noise)["sti"]
        talker = speech.sti(mtf, speech.speech_levels_1m("normal") + np.asarray(met["G_db"]) - 20.0,
                            noise)["sti"]
        assert pa == pytest.approx(met["STI"], abs=1e-4) and abs(pa - talker) > 0.01


def test_coherent_sum_in_pa_mode():
    d, meta = _results()
    talker = dict(default_settings(), background_noise="NC-40")
    pa = dict(talker, sti_mode="source")
    k_t, t = combine.combine(d, meta, [{"source_id": "A"}, {"source_id": "B"}], "R1", talker)
    k_p, p = combine.combine(d, meta, [{"source_id": "A"}, {"source_id": "B"}], "R1", pa)
    assert k_t != k_p                       # another speech level: another cached sum
    assert p["metrics"]["STI"] > t["metrics"]["STI"]
    for r in (t, p):
        assert r["metrics"]["STI_band"] == speech.qualification_band(r["metrics"]["STI"])
    # the talker key is the one the sums always had (cached files stay valid)
    import hashlib
    clean = [{"source_id": s, "gain_db": 0.0, "delay_ms": 0.0, "polarity": 1} for s in ("A", "B")]
    old = hashlib.sha1(json.dumps(["R1", clean, "normal", "NC-40"]).encode()).hexdigest()[:12]
    assert k_t == old


def test_grid_sti_takes_the_spl_in_pa_mode():
    from auralis.engine import make_shoebox
    from auralis.engine.grid import grid_metrics
    from auralis.engine.pipeline import BakeConfig, SourceDef
    sc = make_shoebox((9.0, 6.0, 3.0), wall_material="plaster", floor_material="carpet")
    cfg = BakeConfig(n_rays=3000, seed=3, engine="python", ism_order=1, diffraction=False)
    src = SourceDef("S", np.array([2.0, 2.0, 1.5]))
    pts = [np.array([6.0, 4.0, 1.2]), np.array([7.5, 5.0, 1.2])]
    noise = speech.noise_levels("NC-45")
    t = grid_metrics(sc, src, pts, cfg, noise_db=noise)
    p = grid_metrics(sc, src, pts, cfg, noise_db=noise, sti_mode="source")
    for k in ("T30", "G_db", "SPL_db"):
        assert np.array_equal(t[k], p[k], equal_nan=True), k
    assert np.all(p["STI"] > t["STI"])
    with pytest.raises(ValueError):
        grid_metrics(sc, src, pts, cfg, sti_mode="loud")


def test_settings_check_the_mode(monkeypatch):
    root = tempfile.mkdtemp()
    with open(os.path.join(root, "examples.json"), "w") as fh:
        json.dump({"version": 999}, fh)
    store, m = _store_with_sim(root)
    monkeypatch.setenv("AURALIS_PROJECTS", root)
    import importlib
    import webapp.server as server_pkg
    # a fresh app module on this store: drop both the module and the package attribute,
    # or "from webapp.server import app" returns the module another test opened
    sys.modules.pop("webapp.server.app", None)
    if hasattr(server_pkg, "app"):
        delattr(server_pkg, "app")
    appmod = importlib.import_module("webapp.server.app")
    assert appmod.store.root == os.path.abspath(root)
    try:
        out = appmod.put_simulation(m["id"], {"settings": dict(m["settings"], sti_mode="source")})
        assert out["settings"]["sti_mode"] == "source"
        with pytest.raises(ValueError, match="sti_mode"):
            appmod.put_simulation(m["id"], {"settings": dict(m["settings"], sti_mode="loud")})
    finally:
        sys.modules.pop("webapp.server.app", None)
        if getattr(server_pkg, "app", None) is appmod:
            delattr(server_pkg, "app")
