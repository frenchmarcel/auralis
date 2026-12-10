# -*- coding: utf-8 -*-
"""Creating materials: the engine's physical models, alpha files in octaves or third octaves,
unique names, and no deleting a material a simulation still uses."""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import poromat, presets, project  # noqa: E402
from auralis.engine.geometry import box_triangles  # noqa: E402
from auralis.materials.builders import (clean_spec, octaves_from_thirds,  # noqa: E402
                                        parse_alpha_text, spec_alpha)

pytest.importorskip("webapp.server.store", reason="needs the web app package of a checkout")

from webapp.server import meshcheck  # noqa: E402
from webapp.server.library import Library  # noqa: E402
from webapp.server.store import Store  # noqa: E402

CR2 = os.path.join(ROOT, "BRAS", "CR2", "cr2_dodecahedron_fitted31_dir.json")
JCA = {"model": "jca", "sigma": 15000, "thickness_mm": 50, "phi": 0.97, "alpha_inf": 1.05,
       "lam_v_um": 90, "lam_t_um": 180}
PANEL = {"panel": {"m": 12.0, "cavity_mm": 100, "q": 3, "fill_sigma": 10000, "fill_mm": 50}}
STACK = {"layers": [{"model": "screen", "r": 400.0, "m": 0.0},
                    {"model": "miki", "d": 0.04, "sigma": 12000},
                    {"model": "air", "d": 0.15}]}


@pytest.fixture
def appmod(tmp_path, monkeypatch):
    """The app's endpoint functions on a throwaway store (no examples, no GPU)."""
    pytest.importorskip("fastapi", reason="the web app server needs fastapi")
    root = tmp_path / "store"
    root.mkdir()
    (root / "examples.json").write_text(json.dumps({"version": 999}))
    monkeypatch.setenv("AURALIS_PROJECTS", str(root))
    monkeypatch.setenv("AURALIS_GPU", "0")
    import webapp.server.app as mod
    monkeypatch.setattr(mod, "store", Store(str(root)))
    monkeypatch.setattr(mod, "library", Library(str(root / "materials_custom.json")))
    return mod


def _cr2_thirds(name="mat_CR2_floor"):
    with open(CR2) as fh:
        m = json.load(fh)["materials"][name]
    return m["absorption_full"]["f"], m["absorption_full"]["alpha"], m["absorption"]


# -- physical models -----------------------------------------------------------------------------
def test_clean_spec_accepts_the_engine_forms_and_says_what_is_wrong():
    assert clean_spec(JCA)["phi"] == 0.97
    assert clean_spec(PANEL) == {"panel": {"m": 12.0, "cavity_mm": 100.0, "q": 3.0,
                                           "fill_sigma": 10000.0, "fill_mm": 50.0}}
    assert clean_spec(STACK)["layers"][1] == {"model": "miki", "d": 0.04, "sigma": 12000.0}
    for bad, why in (({"model": "jca", "sigma": 1e4, "thickness_mm": 50}, "JCA needs"),
                     ({"model": "miki", "sigma": 1e4, "thickness_mm": 50, "phi": 0.9}, "JCA parameter"),
                     ({"model": "miki", "sigma": 10, "thickness_mm": 50}, "sigma must be within"),
                     ({"panel": {"cavity_mm": 50}}, "surface mass"),
                     ({"panel": {"m": 10, "cavity_mm": 50, "fill_mm": 80, "fill_sigma": 1e4}},
                      "thicker than the cavity"),
                     ({"layers": [{"model": "air", "d": 0.1}]}, "air only"),
                     ({"layers": [{"model": "miki", "d": 0.05}]}, "sigma missing"),
                     ({"layers": [{"model": "foam", "d": 0.05}]}, "model must be"),
                     ({"layers": [{"model": "air", "d": 0.1, "sigma": 5}]}, "unknown parameter"),
                     ({"model": "miki", "panel": {}}, "exactly one"),
                     ([1, 2], "must be an object")):
        with pytest.raises(ValueError, match=why):
            clean_spec(bad)


def test_physical_material_travels_unchanged_to_the_engine(appmod):
    for spec, family in ((JCA, "porous"), (PANEL, "panel"), (STACK, "stack")):
        pv = appmod.physical_preview({"spec": spec})
        ref = poromat.alpha_bands(poromat.normalize_spec(clean_spec(spec)))
        assert np.allclose(pv["absorption"], ref, atol=1e-4)
        assert len(pv["curve"]["f"]) == len(pv["curve"]["alpha"]) > 50
        assert (pv["f0_hz"] is not None) == (family == "panel")
        m = appmod.create_physical({"name": "Phys %s" % family, "spec": spec})
        assert m["physical"] == {"type": "spec", "family": family, "spec": clean_spec(spec)}
        assert m["absorption"] == np.clip(spec_alpha(clean_spec(spec)), 0, 0.95).round(4).tolist()
        d = presets.manifest_material(m)
        assert d["phys"] == clean_spec(spec) and d["absorption"] == m["absorption"]
        mats, _names, _idx = project.build_materials({"x": d})
        assert json.dumps(mats[0]["phys"], sort_keys=True) == json.dumps(
            poromat.normalize_spec(clean_spec(spec)), sort_keys=True)
        det = appmod.material_details(m["id"])
        assert "model" in det["phase_source"] and len(det["alpha_normal"]) == 64
    assert pv["f0_hz"] is None
    assert appmod.create_physical({"name": "Board", "spec": PANEL})["category"] == "Resonant panels"
    with pytest.raises(ValueError, match="give the physical model"):
        appmod.physical_preview({})


# -- alpha files ---------------------------------------------------------------------------------
def test_parse_octaves_in_the_usual_layouts():
    pairs = parse_alpha_text("Frequency;alpha\n125;0,10\n250;0,20\n500;0,30\n1000;0,40\n"
                             "2000;0,50\n4000;0,60\n8000;0,70\n")
    assert pairs["resolution"] == "octave" and pairs["absorption"] == [0.1, 0.2, 0.3, 0.4, 0.5,
                                                                       0.6, 0.7]
    row = parse_alpha_text("0.05 0.1 0.2 0.3 0.4 0.5 0.6 0.7  # 63 Hz first")
    assert row["absorption_63"] == 0.05 and row["absorption"][-1] == 0.7
    pct = parse_alpha_text("125 10\n250 20\n500 30\n1k 40\n2k 50\n4k 60\n8k 70")
    assert pct["absorption"][3] == pytest.approx(0.4) and "percent" in pct["notes"][0]
    part = parse_alpha_text("125 0.1\n250 0.2\n")
    assert part["absorption"] is None and "Missing octave" in part["notes"][0]
    with pytest.raises(ValueError, match="no numbers"):
        parse_alpha_text("alpha\n")
    with pytest.raises(ValueError, match="given twice"):
        parse_alpha_text("125 0.1\n125 0.2\n")


@pytest.mark.skipif(not os.path.exists(CR2), reason="CR2 bench manifest not in this checkout")
def test_third_octaves_are_reduced_as_the_bras_bench():
    with open(CR2) as fh:
        mats = json.load(fh)["materials"]
    for name, m in mats.items():
        octaves, _a63 = octaves_from_thirds(m["absorption_full"]["f"], m["absorption_full"]["alpha"])
        assert octaves == m["absorption"], name
    f, a, octs = _cr2_thirds()
    # a BRAS material CSV: a row of frequencies, a row of alphas, a row of scattering
    csv = "\n".join(",".join("%g" % x for x in r) for r in (f, a, [0.1] * len(f)))
    p = parse_alpha_text(csv)
    assert p["resolution"] == "third" and p["absorption"] == octs and p["scattering"] == [0.1] * len(f)
    assert p["absorption_63"] is not None
    gap = parse_alpha_text("\n".join("%g %g" % (x, y) for x, y in zip(f, a) if abs(x - 500) > 1))
    assert gap["absorption"] is None and "500 Hz third octave is missing" in gap["notes"][0]


@pytest.mark.skipif(not os.path.exists(CR2), reason="CR2 bench manifest not in this checkout")
def test_material_from_third_octaves(appmod):
    f, a, octs = _cr2_thirds("mat_CR2_windows")
    m = appmod.create_material({"name": "Windows (thirds)", "absorption_thirds": {"f": f, "alpha": a},
                                "scattering": 0.05})
    assert m["absorption"] == octs and m["absorption_63"] is not None
    assert m["absorption_thirds"]["f"] == [round(x, 3) for x in f]
    d = presets.manifest_material(m)
    assert d["absorption_full"] == {"f": m["absorption_thirds"]["f"],
                                    "alpha": m["absorption_thirds"]["alpha"]}
    # the octave values, when sent too, must be those of the table
    with pytest.raises(ValueError, match="do not match"):
        appmod.create_material({"name": "W2", "absorption": [0.5] * 7,
                                "absorption_thirds": {"f": f, "alpha": a}})
    with pytest.raises(ValueError, match="63 Hz"):
        appmod.create_material({"name": "W3", "absorption_63": 0.1,
                                "absorption_thirds": {"f": f, "alpha": a}})
    assert appmod.parse_alpha({"text": "125 0.1\n250 0.2\n500 0.3\n1000 0.4\n2000 0.5\n4000 0.6"
                                       "\n8000 0.7"})["absorption"][0] == 0.1


# -- the BRAS room materials as a library --------------------------------------------------------
BRAS_TABLE = os.path.join(ROOT, "BRAS", "materials", "bras_rooms_materials.json")


@pytest.mark.skipif(not (os.path.exists(BRAS_TABLE) and os.path.exists(CR2)),
                    reason="BRAS tables not in this checkout")
def test_bras_room_library_matches_the_bench():
    from auralis.materials import library as libmod
    from auralis.room import Material
    mats = libmod.bras_room_materials()
    assert len(mats) == 48 and len({m["id"] for m in mats}) == 48
    lic = libmod.LIBRARIES["bras_rooms"]
    assert lic["redistributable"] and "CC BY-SA 4.0" in lic["license"]
    assert all("Brinkmann" in m["source"] and m["license"] == lic["license"] for m in mats)
    for m in mats:
        octs, _a63 = octaves_from_thirds(m["absorption_thirds"]["f"], m["absorption_thirds"]["alpha"])
        assert np.allclose(np.clip(octs, 0, 0.95), m["absorption"], atol=1e-3), m["id"]
    with open(CR2) as fh:
        bench = json.load(fh)["materials"]
    for name, b in bench.items():
        m = next(x for x in mats if x["id"] == "bras_rooms:fitted:" + name[4:])
        assert m["absorption"] == b["absorption"]
        d = presets.manifest_material(m)
        assert d["absorption_full"] == {"f": b["absorption_full"]["f"],
                                        "alpha": b["absorption_full"]["alpha"]}
        # the public API keeps the table too
        assert Material.from_entry(m).manifest_entry()["absorption_full"] == d["absorption_full"]
    assert any(m["library"] == "bras_rooms" for m in libmod.builtin_materials())
    assert all(m["library"] != "bras_rooms" for m in libmod.builtin_materials(local=False))


# -- hygiene -------------------------------------------------------------------------------------
def test_material_names_are_unique(appmod):
    appmod.create_material({"name": "Wool", "absorption": [0.2] * 7})
    for name in ("wool", "  WOOL ", "Wool"):
        with pytest.raises(ValueError, match="already named"):
            appmod.create_material({"name": name, "absorption": [0.3] * 7})
    with pytest.raises(ValueError, match="already named"):
        appmod.create_physical({"name": "wool", "spec": JCA})
    a = appmod.create_material({"absorption": [0.3] * 7})
    b = appmod.create_material({"absorption": [0.3] * 7})
    assert a["name"] != b["name"]


def test_a_used_material_cannot_be_deleted(appmod):
    from fastapi import HTTPException
    st = appmod.store
    p = st.create_project("P")
    sp = st.create_space(p["id"], "S")
    tri, names = box_triangles((4.0, 3.0, 2.5))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = np.array([0 if n == "floor" else 1 for n in names], np.int32)
    summary, closed = meshcheck.analyse(v, f, fl, ["floor", "walls"])
    g = st.create_geometry(sp["id"], dict(summary), v, f, fl, ["floor", "walls"], closed, b"",
                           "room.obj")
    mat = appmod.create_material({"name": "Felt", "absorption": [0.3] * 7})
    sim = st.create_simulation(g["id"], "Hall A")
    sim["layers"]["floor"]["material_id"] = mat["id"]
    st.save_simulation(sim)
    with pytest.raises(HTTPException) as err:
        appmod.delete_material(mat["id"])
    assert err.value.status_code == 409 and "Hall A (floor)" in err.value.detail
    # a surface with its own material counts too, through the simulation endpoint
    appmod.put_simulation(sim["id"], {"layers": {
        "floor": {"material_id": "auralis:concrete", "scattering": None},
        "walls": {"material_id": "auralis:plaster", "scattering": None, "surfaces": [
            {"key": "t:0", "label": "Surface 1", "triangles": [0, 1],
             "material_id": mat["id"]}]}}})
    with pytest.raises(HTTPException) as err:
        appmod.delete_material(mat["id"])
    assert "walls / Surface 1" in err.value.detail
    # a body that leaves the surfaces out keeps them; an empty list clears them
    appmod.put_simulation(sim["id"], {"layers": {
        "floor": {"material_id": "auralis:concrete", "scattering": None},
        "walls": {"material_id": "auralis:plaster", "scattering": None}}})
    assert st.get_simulation(sim["id"])["layers"]["walls"]["surfaces"][0]["key"] == "t:0"
    appmod.put_simulation(sim["id"], {"layers": {
        "walls": {"material_id": "auralis:plaster", "scattering": None, "surfaces": []}}})
    assert "surfaces" not in st.get_simulation(sim["id"])["layers"]["walls"]
    assert appmod.delete_material(mat["id"]) == {"ok": True}
    with pytest.raises(ValueError, match="triangle index outside"):
        appmod.put_simulation(sim["id"], {"layers": {"walls": {
            "material_id": "auralis:plaster", "surfaces": [
                {"key": "t:0", "triangles": [0, 999], "material_id": "auralis:brick"}]}}})
