# -*- coding: utf-8 -*-
"""auralis.io: every format the app imports, OBJ round trip, CLI helpers, and the app using it."""

import hashlib
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis.io as aio  # noqa: E402
from auralis.engine.geometry import box_triangles  # noqa: E402
from auralis.io import _deps, cli, model as model_mod  # noqa: E402

# faces before any usemtl, polygons (fan), negative and slashed indices, names with spaces,
# an empty usemtl and a layer used twice
OBJ = ("v 0 0 0\nv 1.1 0 0\nv 1.1 2.3 0\nv 0 2.3 0\nv 0 0 3.7\nv 1.1 0 3.7\nv 1.1 2.3 3.7\n"
       "v 0 2.3 3.7\nf 1 2 3 4\nusemtl Wall A\nf -8/1 -7/2 -3/3 -4\nusemtl Wall B  \nf 2/1/1 3 7 6\n"
       "usemtl\nf 3 4 8 7\nusemtl Wall A\nf 1 5 8 4\nusemtl ceiling\nf 5 6 7 8\n")
# an Odeon box without trigonometry (bit-exact on every platform): constants, mirrored surfaces
PAR = ("### box without trigonometry\nConst L 10\nConst H 1.5*2\nPt 1 0 0 0\nPt 2 L 0 0\n"
       "Pt 3 L 3 0\nPt 4 0 3 0\nPt 5 0 0 H\nPt 6 L 0 H\nPt 7 L 3 H\nPt 8 0 3 H\n"
       "LSurf -1 1 Floor\n1 2 3 4\nLSurf -2 1 Ceiling\n5 6 7 8\nLSurf -3 1 Walls\n4 3 7 8\n"
       "LSurf -4 1 Walls\n1 4 8 5\nLSurf -5 1 Walls\n2 3 7 6\n")
# digests of (verts, faces, face_layer, names, notes) from the app's import code as it was
# before auralis.io existed: the readers must stay bit for bit identical
GOLDEN = {
    ("m.obj", "m", "z"): "d5ef7aa7ed2568c988f4ce20",
    ("m.obj", "cm", "y"): "345d3ebd169fd67172be4b2f",
    ("m.obj", "mm", "z"): "82700de2fcb6ec75560af047",
    ("b.Par", "m", "z"): "9488d24c55ff3f0237bba5a4",
    ("b.Par", "cm", "y"): "cd8db0dd618bb5b75ab0dda4",
    ("b.Par", "mm", "z"): "4355193ea90b7a57aac8feae",
}


def _digest(r):
    v, f, fl, names, notes = r
    h = hashlib.sha256()
    for a in (v, f, fl):
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(repr(list(names)).encode())
    h.update(repr(list(notes)).encode())
    return h.hexdigest()[:24]


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def _box_model(size=(5.0, 4.0, 3.0)):
    tri, names = box_triangles(size)
    tri = np.asarray(tri, float)
    layers = sorted(set(names))
    order = np.argsort([layers.index(n) for n in names], kind="stable")
    v = tri[order].reshape(-1, 3)
    return aio.Model(v, np.arange(len(v)).reshape(-1, 3),
                     [layers.index(names[k]) for k in order], layers)


def _same(model, r):
    v, f, fl, names, notes = r
    assert model.vertices.dtype == v.dtype and np.array_equal(model.vertices, v)
    assert model.faces.dtype == f.dtype and np.array_equal(model.faces, f)
    assert model.face_layer.dtype == fl.dtype and np.array_equal(model.face_layer, fl)
    assert model.layer_names == list(names) and model.notes == list(notes)


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_readers_match_the_previous_app_code_bit_for_bit(tmp_path, key):
    name, unit, up = key
    p = _write(tmp_path, name, OBJ if name.endswith(".obj") else PAR)
    r = aio.read_model(p, unit=unit, up_axis=up)
    assert _digest(r) == GOLDEN[key]
    m = aio.load_model(p, unit=unit, up_axis=up)
    _same(m, r)
    assert m.units == unit and m.up_axis == up and m.scale == aio.UNIT_SCALE[unit]


def test_obj_layers_types_and_default_layer(tmp_path):
    m = aio.load_model(_write(tmp_path, "m.obj", OBJ))
    assert m.layer_names == ["(default)", "Wall A", "Wall B", "", "ceiling"]
    assert m.vertices.dtype == np.float64 and m.vertices.shape == (8, 3)
    assert m.faces.dtype == np.int64 and m.faces.shape == (12, 3)
    assert m.face_layer.dtype == np.int32 and m.format == "obj"
    assert m.face_layer.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 1, 1, 4, 4]


def test_units_and_up_axis(tmp_path):
    p = _write(tmp_path, "m.obj", OBJ)
    base = aio.load_model(p)
    m = aio.load_model(p, unit="cm", up_axis="y")
    x, y, z = (base.vertices * 0.01).T
    assert np.array_equal(m.vertices, np.stack([x, -z, y], axis=1))
    with pytest.raises(ValueError, match="unit"):
        aio.load_model(p, unit="inch")
    with pytest.raises(ValueError, match="up_axis"):
        aio.load_model(p, up_axis="x")


def test_unknown_extension_is_refused(tmp_path):
    p = _write(tmp_path, "m.stl", "solid x\n")
    with pytest.raises(ValueError, match="unsupported model format"):
        aio.load_model(p)


def test_obj_round_trip_keeps_arrays_and_layers(tmp_path):
    m = _box_model()
    rng = np.random.default_rng(1)
    m.vertices = m.vertices + rng.normal(0, 1e-3, m.vertices.shape)    # non-round floats
    p = str(tmp_path / "box.obj")
    m.to_obj(p)
    back = aio.load_model(p)
    assert np.array_equal(back.vertices, m.vertices)
    assert np.array_equal(back.faces, m.faces)
    assert np.array_equal(back.face_layer, m.face_layer)
    assert back.layer_names == m.layer_names


def test_model_extras_on_a_box():
    m = _box_model()
    lo, hi = m.bounds
    assert lo.tolist() == [0, 0, 0] and hi.tolist() == [5, 4, 3]
    areas = m.area_by_layer()
    assert sum(areas.values()) == pytest.approx(94.0) and areas["floor"] == pytest.approx(20.0)
    assert m.is_closed() and m.volume() == pytest.approx(60.0)
    s = m.check()
    assert s["check"]["watertight"] and [x["name"] for x in s["layers"]] == m.layer_names
    open_box = aio.Model(m.vertices, m.faces[2:], m.face_layer[2:], m.layer_names)
    assert open_box.volume() is None and not open_box.is_closed()
    assert "12 triangles" in repr(m)


def test_model_refuses_inconsistent_arrays():
    m = _box_model()
    with pytest.raises(ValueError, match="face_layer"):
        aio.Model(m.vertices, m.faces, m.face_layer[:-1], m.layer_names)
    with pytest.raises(ValueError, match="vertices"):
        aio.Model(m.vertices[:3], m.faces, m.face_layer, m.layer_names)
    with pytest.raises(ValueError, match="layers"):
        aio.Model(m.vertices, m.faces, m.face_layer, m.layer_names[:2])


def test_par_report_and_parametric_refusal(tmp_path):
    m = aio.load_model(_write(tmp_path, "b.Par", PAR))
    assert m.format == "par" and m.layer_names == ["Floor", "Ceiling", "Walls"]
    assert len(m.report["face_surface"]) == len(m.faces)
    assert m.volume() == pytest.approx(10 * 6 * 3)
    with pytest.raises(ValueError, match="parametric"):
        aio.load_model(_write(tmp_path, "p.Par", "For i 1 3\nPt i 0 0 0\nEnd\n"))


def test_app_modules_are_fronts_for_auralis_io():
    from auralis.io import cad, ifc, meshcheck, par, skp
    from webapp.server import cadfile, ifcfile, parfile, skpfile
    from webapp.server import meshcheck as app_mc
    assert app_mc.analyse is meshcheck.analyse and app_mc.voxel_closure is meshcheck.voxel_closure
    assert app_mc.import_model is aio.read_model and app_mc._weld is meshcheck._weld
    assert app_mc.import_obj is aio.obj.import_obj and app_mc.MAX_EXCLUSIONS == meshcheck.MAX_EXCLUSIONS
    assert parfile.read_par is par.read_par and parfile._triangulate is par._triangulate
    assert cadfile.read_dxf is cad.read_dxf and cadfile.read_3dm is cad.read_3dm
    assert ifcfile.read_ifc is ifc.read_ifc and ifcfile.DEFAULT_EXCLUDE is ifc.DEFAULT_EXCLUDE
    assert skpfile.to_obj is skp.to_obj
    from auralis.engine import project
    assert project.read_obj is aio.read_obj


def test_missing_optional_reader_names_the_package(tmp_path, monkeypatch):
    p = _write(tmp_path, "m.dxf", "0\nEOF\n")
    monkeypatch.setitem(sys.modules, "ezdxf", None)          # as if not installed
    with pytest.raises(ImportError, match=r"pip install 'auralis\[dxf\]'"):
        aio.load_model(p)
    assert "ifcopenshell" in _deps.missing_message("ifcopenshell.geom")


def test_ifc_and_sketchup_frames_warn_when_overridden(tmp_path, monkeypatch):
    from auralis.io import ifc
    m = _box_model()

    def fake(path, exclude=None, space=None):
        return m.vertices, m.faces, m.face_layer, m.layer_names, {"failed": {}, "space": None}
    monkeypatch.setattr(ifc, "read_ifc", fake)
    p = _write(tmp_path, "x.ifc", "")
    with pytest.warns(UserWarning, match="metres with Z up"):
        got = aio.load_model(p, unit="cm")
    assert got.units == "m" and np.array_equal(got.vertices, m.vertices)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aio.load_model(p)


def test_supported_formats_lists_the_app_formats():
    fm = aio.supported_formats()
    assert set(fm) == {".obj", ".par", ".dxf", ".3dm", ".ifc", ".skp"}
    assert fm[".obj"]["installed"] and fm[".par"]["installed"]


def test_cli_convert_and_check(tmp_path, capsys):
    src = str(tmp_path / "box.obj")
    _box_model().to_obj(src)
    out = str(tmp_path / "out.obj")
    assert cli.convert([src, out, "--unit", "cm"]) == 0
    assert aio.load_model(out).bounds[1].tolist() == pytest.approx([0.05, 0.04, 0.03])
    assert cli.check([src]) == 0
    text = capsys.readouterr().out
    assert "closed: yes" in text and "60.000 m3" in text
    m = _box_model()
    aio.Model(m.vertices, m.faces[2:], m.face_layer[2:], m.layer_names).to_obj(src)
    assert cli.check([src, "--json"]) == 1
    with pytest.raises(SystemExit):
        cli.convert([src, str(tmp_path / "out.stl")])


# -- optional formats (each skipped without its reader) -------------------------------------

def _app_path_equals_load_model(path, **kw):
    from webapp.server import meshcheck as app_mc
    r = app_mc.import_model(path, **kw)
    m = aio.load_model(path, **kw)
    _same(m, r)
    return m


def test_dxf(tmp_path):
    ezdxf = pytest.importorskip("ezdxf", reason="ezdxf not installed (pip install 'auralis[dxf]')")
    tri, names = box_triangles((5.0, 4.0, 3.0))
    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 6
    msp = doc.modelspace()
    for t, n in zip(np.asarray(tri, float), names):
        msp.add_3dface([tuple(q) for q in t] + [tuple(t[2])], dxfattribs={"layer": n})
    msp.add_line((0, 0, 0), (1, 1, 1))
    p = str(tmp_path / "box.dxf")
    doc.saveas(p)
    m = _app_path_equals_load_model(p)
    assert m.format == "dxf" and m.report["file_unit"] == "m"
    assert m.volume() == pytest.approx(60.0) and any("LINE x1" in n for n in m.notes)
    _app_path_equals_load_model(p, unit="mm", up_axis="y")


def test_3dm(tmp_path):
    r3 = pytest.importorskip("rhino3dm", reason="rhino3dm not installed (pip install 'auralis[rhino]')")
    tri, names = box_triangles((5.0, 4.0, 3.0))
    model = r3.File3dm()
    model.Settings.ModelUnitSystem = r3.UnitSystem.Meters
    lay = r3.Layer()
    lay.Name = "room"
    model.Layers.Add(lay)
    li = len(model.Layers) - 1        # Add returns the index up to rhino3dm 8, None from 9
    mesh = r3.Mesh()
    for t in np.asarray(tri, float):
        a, b, c = (mesh.Vertices.Add(*q) for q in t)
        mesh.Faces.AddFace(a, b, c)
    attr = r3.ObjectAttributes()
    attr.LayerIndex = li
    model.Objects.AddMesh(mesh, attr)
    p = str(tmp_path / "box.3dm")
    assert model.Write(p, 7)
    m = _app_path_equals_load_model(p)
    assert m.format == "3dm" and m.layer_names == ["room"] and m.volume() == pytest.approx(60.0)


def test_ifc(tmp_path):
    pytest.importorskip("ifcopenshell", reason="ifcopenshell not installed (pip install 'auralis[ifc]')")
    try:
        import ifcopenshell.geom  # noqa: F401
    except ImportError as exc:
        pytest.skip("ifcopenshell installed but not usable here: %s" % exc)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ifc_fixture", os.path.join(ROOT, "tests", "test_webapp_ifc.py"))
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    p = str(tmp_path / "room.ifc")
    fixture._model(p)
    from auralis.io import ifc
    space = ifc.inventory(p)["spaces"][0]["id"]
    m = _app_path_equals_load_model(p, ifc_space=space)
    assert m.format == "ifc" and m.volume() == pytest.approx(60.0)
    m = _app_path_equals_load_model(p)
    assert len(m.faces) == 6 * 12


def test_sketchup_missing_converter_is_a_clear_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("AURALIS_SKP_PYTHON", "/nonexistent/python")
    p = _write(tmp_path, "m.skp", "")
    with pytest.raises(ValueError, match="OpenSKP"):
        aio.load_model(p)


SCENES = os.path.join(ROOT, "data_bras", "1 Scene descriptions")
SKP_FILES = [os.path.join(SCENES, *parts) for parts in (
    ("CR2 small room (seminar room)", "Geometry", "CR2_RIR_Dodecahedron.skp"),
    ("RS5 diffraction (infinite wedge)", "Geometry", "RS5_RIR.skp"))]
SKP = next((p for p in SKP_FILES if os.path.exists(p)), None)


@pytest.mark.skipif(SKP is None, reason="no BRAS SketchUp model present (data_bras)")
def test_sketchup():
    from auralis.io import skp
    if not skp.available():
        pytest.skip("no Python with OpenSKP (pip install 'auralis[skp]' or AURALIS_SKP_PYTHON)")
    m = _app_path_equals_load_model(SKP)
    assert m.format == "skp" and m.units == "m" and m.up_axis == "z"
    areas = m.area_by_layer()
    rows = [ln.split() for ln in m.report["converter"] if ln.startswith("  ")]
    listed = {" ".join(r[:-2]): float(r[-2]) for r in rows}
    assert listed and all(areas[k] == pytest.approx(a, abs=0.01) for k, a in listed.items())


def test_model_module_lists_every_reader_dependency():
    for _ext, (_desc, mod) in model_mod.FORMATS.items():
        assert mod is None or mod in _deps.OPTIONAL
