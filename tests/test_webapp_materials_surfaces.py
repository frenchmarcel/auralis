# -*- coding: utf-8 -*-
"""A material per sub-surface: the manifest override, the app's simulation schema, and the
proof that scenes without such overrides are built exactly as before (CR2, an app project)."""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import materials as mat_lib  # noqa: E402
from auralis.engine import presets, project  # noqa: E402
from auralis.engine.geometry import SceneData, box_triangles  # noqa: E402
from auralis.engine.pipeline import BakeConfig  # noqa: E402

pytest.importorskip("webapp.server.store", reason="needs the web app package of a checkout")

from webapp.server import heads, meshcheck  # noqa: E402
from webapp.server import sim as simlib  # noqa: E402
from webapp.server import subsurfaces as sublib  # noqa: E402
from webapp.server.library import Library, perforated_spec  # noqa: E402
from webapp.server.store import Store, default_settings  # noqa: E402

CR2 = os.path.join(ROOT, "BRAS", "CR2", "cr2_dodecahedron_fitted31_dir.json")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


def _scene_reference(man, base_dir):
    """The scene as build_scene made it before per-surface materials existed."""
    mats, names, index = project.build_materials(man["materials"])
    geo = man["geometry"]
    if "obj" in geo:
        tv, tm = project.load_obj(os.path.join(base_dir, geo["obj"]), index)
    else:
        tv = np.ascontiguousarray(np.asarray(geo["triangles"], dtype=np.float64))
        tm = np.asarray(geo.get("tri_mat", [0] * len(tv)), dtype=np.int32)
    a, s, t = mat_lib.build_tables(mats)
    sc = SceneData(tri_verts=tv, tri_mat=tm, absorption=a, scattering=s, transmission=t,
                   mat_phys=[m.get("phys") for m in mats], mat_names=names)
    sc.mat_alpha_full = [m.get("alpha_full") for m in mats]
    if man.get("engine", {}).get("infer_materials", BakeConfig.infer_materials):
        project.infer_physics(sc)
    return sc


def _same_scene(sc, ref):
    for k in ("tri_verts", "tri_mat", "absorption", "scattering", "transmission"):
        x, y = getattr(sc, k), getattr(ref, k)
        assert np.array_equal(x, y) and x.dtype == y.dtype, k
    assert list(sc.mat_names) == list(ref.mat_names)
    assert json.dumps(sc.mat_phys, sort_keys=True) == json.dumps(ref.mat_phys, sort_keys=True)
    for x, y in zip(sc.mat_alpha_full, ref.mat_alpha_full):
        assert (x is None) == (y is None)
        if x is not None:
            assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])


@pytest.mark.skipif(not os.path.exists(CR2), reason="CR2 bench manifest not in this checkout")
def test_cr2_manifest_builds_bit_for_bit_and_takes_overrides():
    with open(CR2) as fh:
        man = json.load(fh)
    base = os.path.dirname(CR2)
    ref = _scene_reference(man, base)
    sc = project.build_scene(man, base)
    _same_scene(sc, ref)
    # an empty override list is no override
    _same_scene(project.build_scene(dict(man, geometry=dict(man["geometry"],
                                                             surface_materials=[])), base), ref)
    assert all(p is None for p in sc.mat_phys)        # no CR2 material is inferred
    # one surface of the concrete takes the windows' material: those triangles only change
    concrete, windows = sc.mat_names.index("mat_CR2_concrete"), sc.mat_names.index(
        "mat_CR2_windows")
    tris = np.flatnonzero(sc.tri_mat == concrete)[:7].tolist()
    man2 = dict(man, geometry=dict(man["geometry"], surface_materials=[
        {"material": "mat_CR2_windows", "triangles": tris}]))
    sc2 = project.build_scene(man2, base)
    expect = ref.tri_mat.copy()
    expect[tris] = windows
    assert np.array_equal(sc2.tri_mat, expect)
    assert np.array_equal(sc2.absorption, sc.absorption)


def test_surface_materials_are_checked():
    tm = np.zeros(4, np.int32)
    idx = {"a": 0, "b": 1}
    assert project.apply_surface_materials(tm, [{"material": "b", "triangles": [1, 3]}],
                                           idx).tolist() == [0, 1, 0, 1]
    assert tm.tolist() == [0, 0, 0, 0]                 # the input is not changed
    for bad, why in (([{"material": "c", "triangles": [0]}], "not in the manifest"),
                     ([{"material": "b", "triangles": [4]}], "out of range"),
                     ([{"material": "b", "triangles": []}], "no triangle"),
                     ([{"material": "b", "triangles": [1]}, {"material": "a", "triangles": [1]}],
                      "assigned twice")):
        with pytest.raises(ValueError, match=why):
            project.apply_surface_materials(tm, bad, idx)


def _app_case():
    tri, names = box_triangles((5.0, 4.0, 3.0))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = np.array([0 if n == "floor" else 1 for n in names], np.int32)
    summary, closed = meshcheck.analyse(v, f, fl, ["floor", "walls"])
    sim = {"id": "mtest", "layers": {
        "floor": {"material_id": "auralis:carpet_heavy", "scattering": 0.4},
        "walls": {"material_id": "auralis:plaster", "scattering": None}},
        "sources": [{"id": "S1", "name": "S1", "position": [1.0, 1.0, 1.5]}],
        "receivers": [{"id": "R1", "name": "R1", "position": [3.5, 2.5, 1.2]}],
        "settings": dict(default_settings(), mode="advanced", stop_decay_db=60.0,
                         ir_length_s=None, transition_hz=None)}
    lib = Library(os.path.join(tempfile.mkdtemp(), "materials_custom.json"))
    return sim, dict(summary), (v, f, fl, closed, ["floor", "walls"]), lib


def _same_manifest(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if k == "geometry":
            assert a[k].keys() == b[k].keys()
            for g in a[k]:
                assert np.array_equal(a[k][g], b[k][g]) and np.asarray(a[k][g]).dtype == \
                    np.asarray(b[k][g]).dtype
        else:
            assert json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True)


def test_app_project_without_surfaces_is_unchanged():
    sim, geometry, mesh, lib = _app_case()
    verts, faces, fl, _c, names = mesh
    man = simlib.build_manifest(sim, mesh, lib)
    mats = {n: lib.get(sim["layers"][n]["material_id"]) for n in names}
    scat = {n: sim["layers"][n]["scattering"] for n in names}
    st = sim["settings"]
    old = presets.build_manifest(sim["id"], st, verts, faces, fl, names, mats, scat, False,
                                 heads.hrtf_path(st.get("head", "model")), perforated_spec)
    _same_manifest(man, old)
    assert "surface_materials" not in man["geometry"] and man.get("duration")
    _same_scene(project.build_scene(man, ""), _scene_reference(man, ""))
    # the RT estimate keeps the layer areas of the geometry
    v = simlib.validate(sim, geometry, mesh, lib)
    areas = {l["name"]: l["area_m2"] for l in geometry["layers"]}
    sab, _eyr = presets.rt_estimate([areas[n] for n in names],
                                    [mats[n]["absorption"] for n in names],
                                    geometry["volume_m3"], geometry["surface_m2"])
    assert v["rt_estimate"]["sabine"] == sab.round(3).tolist()


def test_app_surface_material_reaches_the_scene():
    sim, geometry, mesh, lib = _app_case()
    fl = mesh[2]
    wall_tris = np.flatnonzero(fl == 1)
    # the two triangles of one wall (layer-local indices 0 and 1) become an absorber
    sim["layers"]["walls"]["surfaces"] = sublib.clean_surfaces("walls", [
        {"key": "t:0", "label": "Surface 1", "triangles": [1, 0],
         "material_id": "auralis:acoustic_foam", "scattering": 0.3}], int((fl == 1).sum()))
    assert sim["layers"]["walls"]["surfaces"][0]["triangles"] == [0, 1]
    man = simlib.build_manifest(sim, mesh, lib)
    assert list(man["materials"]) == ["floor", "walls", "walls / Surface 1"]
    assert man["geometry"]["surface_materials"] == [
        {"material": "walls / Surface 1", "triangles": wall_tris[:2].tolist()}]
    assert man["materials"]["walls / Surface 1"]["scattering"] == 0.3
    sc = project.build_scene(man, "")
    expect = fl.copy()
    expect[wall_tris[:2]] = 2
    assert np.array_equal(sc.tri_mat, expect)
    assert np.allclose(sc.absorption[2], lib.get("auralis:acoustic_foam")["absorption"])
    # the absorber shortens the statistical estimate, from the areas of the triangles
    v0 = simlib.validate(dict(sim, layers={k: {kk: vv for kk, vv in x.items() if kk != "surfaces"}
                                           for k, x in sim["layers"].items()}),
                         geometry, mesh, lib)
    v1 = simlib.validate(sim, geometry, mesh, lib)
    assert v1["ok_to_run"], v1["blocking"]
    assert all(a < b for a, b in zip(v1["rt_estimate"]["sabine"], v0["rt_estimate"]["sabine"]))
    # an unknown material, or triangles past the layer, block the run with the reason
    bad = json.loads(json.dumps(sim))
    bad["layers"]["walls"]["surfaces"][0]["material_id"] = "custom:999"
    v2 = simlib.validate(bad, geometry, mesh, lib)
    assert not v2["ok_to_run"] and any("unknown material" in b for b in v2["blocking"])
    bad["layers"]["walls"]["surfaces"][0].update(material_id="auralis:plaster",
                                                 triangles=[0, 99])
    with pytest.raises(ValueError, match="no longer match"):
        simlib.build_manifest(bad, mesh, lib)


def test_clean_surfaces_rules():
    ok = {"key": "t:3", "label": "Surface 2", "triangles": [3, 4], "material_id": "auralis:brick"}
    assert sublib.clean_surfaces("w", None, 10) == []
    assert sublib.clean_surfaces("w", [dict(ok, material_id=None)], 10) == []
    out = sublib.clean_surfaces("w", [dict(ok, scattering=[0.1] * 7)], 10)
    assert out == [dict(ok, scattering=[0.1] * 7)]
    for bad, why in (([dict(ok, key="")], "needs its key"),
                     ([ok, dict(ok)], "listed twice"),
                     ([dict(ok, triangles=[3, 10])], "outside"),
                     ([dict(ok, triangles=[])], "non-empty"),
                     ([dict(ok, triangles=[3, 3])], "two surfaces"),
                     ([ok, dict(ok, key="t:4", triangles=[4])], "two surfaces"),
                     ([dict(ok, scattering=1.5)], "within"),
                     ([dict(ok, scattering=[0.1] * 6)], "7 values")):
        with pytest.raises(ValueError, match=why):
            sublib.clean_surfaces("w", bad, 10)


def test_object_surfaces_follow_their_instances():
    layers = {"walls": {"material_id": "a", "scattering": None},
              "obj:box:body": {"material_id": "b", "scattering": None, "surfaces": [
                  {"key": "o:O2", "label": "Box B", "triangles": [0, 1], "material_id": "c",
                   "scattering": None},
                  {"key": "o:O1", "label": "Box A", "triangles": [5], "material_id": "c",
                   "scattering": None}]}}
    fl = np.array([0, 0, 1, 1, 1, 1], np.int32)
    owners = [None, None, "O1", "O1", "O2", "O2"]
    sublib.resync_object_surfaces(layers, fl, ["walls", "obj:box:body"], owners)
    s = {x["key"]: x["triangles"] for x in layers["obj:box:body"]["surfaces"]}
    assert s == {"o:O2": [2, 3], "o:O1": [0, 1]}
    dropped = sublib.resync_object_surfaces(layers, fl[:4], ["walls", "obj:box:body"],
                                            owners[:4])
    assert dropped == ["obj:box:body / Box B"]
    assert [x["key"] for x in layers["obj:box:body"]["surfaces"]] == ["o:O1"]


def test_subsurfaces_carry_a_stable_key(tmp_path):
    store = Store(str(tmp_path))
    p = store.create_project("P")
    s = store.create_space(p["id"], "S")
    tri, _n = box_triangles((3.0, 3.0, 3.0))
    v = np.asarray(tri, float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = np.zeros(len(f), np.int32)
    g = store.create_geometry(s["id"], {"name": "G", "layers": [], "objects": []}, v, f, fl,
                              ["walls"], np.ones(len(f), bool), b"", "box.obj")
    subs = sublib.for_geometry(store, g["id"])["layers"][0]["subsurfaces"]
    assert [x["key"] for x in subs] == ["t:%d" % x["triangles"][0] for x in subs]
    assert len({x["key"] for x in subs}) == 6
