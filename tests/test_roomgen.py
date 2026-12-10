# -*- coding: utf-8 -*-
"""Parametric rooms (auralis.io.roomgen): closed, normals into the room, exact volumes, CLI."""
import math
import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.cli import main  # noqa: E402
from auralis.io import generate_room, load_model, roomgen, shells  # noqa: E402

POLY = roomgen.DEFAULT_POLYGON


def _prismatoid(lx, ly, lz, tilt):
    d = [lz * math.tan(math.radians(a)) for a in tilt]
    top = (lx + d[0] + d[1]) * (ly + d[2] + d[3])
    mid = (lx + (d[0] + d[1]) / 2) * (ly + (d[2] + d[3]) / 2)
    return lz / 6 * (lx * ly + top + 4 * mid)


CASES = [
    ("box", dict(lx=7, ly=5, lz=3), 105.0),
    ("box", dict(lx=0.6, ly=31.5, lz=12.25), 0.6 * 31.5 * 12.25),
    ("inclined", dict(lx=7, ly=5, lz=3, tilt_deg=10), _prismatoid(7, 5, 3, [10] * 4)),
    ("inclined", dict(lx=20, ly=14, lz=9, tilt_deg=[5, -5, 0, 12]),
     _prismatoid(20, 14, 9, [5, -5, 0, 12])),
    ("l", dict(lx=10, ly=8, lz=3, cut_x=4, cut_y=3), (80 - 12) * 3),
    ("l", dict(lx=3.3, ly=2.2, lz=2.4, cut_x=0.1, cut_y=2.1), (3.3 * 2.2 - 0.21) * 2.4),
    ("t", dict(lx=12, ly=9, lz=3.5, cut_x=4, cut_y=5), (108 - 40) * 3.5),
    ("t", dict(lx=40, ly=25, lz=15, cut_x=12.5, cut_y=10), (1000 - 250) * 15),
    ("u", dict(lx=12, ly=9, lz=3, cut_x=4, cut_y=5), (108 - 20) * 3),
    ("u", dict(lx=5, ly=5, lz=2, cut_x=3, cut_y=3.5), (25 - 3 * 3.5) * 2),
    ("polygon", dict(points=POLY, height=3), 62.5 * 3),
    ("polygon", dict(points=POLY[::-1], height=3), 62.5 * 3),
    ("polygon", dict(points=[(0, 0), (5, 0), (10, 0), (10, 5), (0, 5)], height=2.5), 125.0),
    ("polygon", dict(points=[(0, 0), (6, 0), (6, 6), (3, 1), (0, 6)], height=4), 21 * 4.0),
]


@pytest.mark.parametrize("shape,params,volume", CASES)
@pytest.mark.parametrize("layers", roomgen.LAYER_MODES)
def test_every_shape_passes_the_check(shape, params, volume, layers):
    m = generate_room(shape, layers=layers, **params)
    s = m.check()
    c = s["check"]
    assert c["watertight"] and c["closure"]["method"] == "topology"
    assert all(v == 0 for v in c["counts"].values()), c["counts"]
    assert s["volume_m3"] == pytest.approx(volume, abs=1e-3)      # the check rounds to 1 l
    # normals point into the room: the signed volume of an inward shell is negative
    assert shells.signed_volume(m.triangles) == pytest.approx(-volume, rel=1e-9)
    assert m.format == "generated" and m.report["shape"] == shape
    names = {"single": ["room"], "surfaces": ["floor", "ceiling", "walls"]}.get(layers)
    if names:
        assert m.layer_names == names
    else:
        assert m.layer_names[:2] == ["floor", "ceiling"] and len(m.layer_names) > 3


def test_floor_ceiling_and_wall_layers():
    m = roomgen.box(7, 5, 3, layers="each_wall", origin=(1, 2, -1))
    assert m.layer_names == ["floor", "ceiling", "wall_x0", "wall_x1", "wall_y0", "wall_y1"]
    a = m.area_by_layer()
    assert a["floor"] == pytest.approx(35) and a["wall_x0"] == pytest.approx(15)
    lo, hi = m.bounds
    assert lo.tolist() == [1, 2, -1] and hi.tolist() == [8, 7, 2]
    # the same layout as Room.shoebox, the engine's own box
    ref = auralis.Room.shoebox((7, 5, 3), origin=(1, 2, -1), split_walls=True)
    assert ref.layer_names == m.layer_names
    for i, name in enumerate(ref.layer_names):
        assert a[name] == pytest.approx(float(ref.face_areas[ref.face_layer == i].sum()))
    assert np.allclose(np.sort(ref.triangles.reshape(-1, 3), axis=0),
                       np.sort(m.triangles.reshape(-1, 3), axis=0))
    # wall k of a polygon runs from point k to point k + 1, whatever the direction
    for pts in (POLY, POLY[::-1]):
        m = roomgen.extruded_polygon(pts, 3, layers="each_wall")
        tri = m.triangles
        for k in range(len(pts)):
            sel = m.face_layer == m.layer_names.index("wall_%d" % (k + 1))
            mid = tri[sel].reshape(-1, 3)[:, :2].mean(axis=0)
            want = (np.array(pts[k]) + np.array(pts[(k + 1) % len(pts)])) / 2
            assert np.allclose(mid, want)


def test_reentrant_corners_diffract_and_nothing_else():
    """The engine reads the air side of an edge from the normals: only the inner corners
    of an L, T or U plan are diffracting edges."""
    from auralis.engine.diffraction import extract_edges
    from auralis.engine.project import build_scene
    for shape, params, want in (("box", dict(lx=7, ly=5, lz=3), 0),
                                ("l", dict(lx=10, ly=8, lz=3, cut_x=4, cut_y=3), 1),
                                ("t", dict(lx=12, ly=9, lz=3, cut_x=4, cut_y=5), 2),
                                ("u", dict(lx=12, ly=9, lz=3, cut_x=4, cut_y=5), 2)):
        m = generate_room(shape, layers="single", **params)
        t = m.triangles
        scene = build_scene({"geometry": {"triangles": t, "tri_mat": np.zeros(len(t), np.int32)},
                             "materials": {"m": {"absorption": [0.1] * 7}}}, "")
        edges = extract_edges(scene)
        assert len(edges) == want, shape
        assert all(abs(e.e[2]) == pytest.approx(1.0) for e in edges)   # the vertical corners


@pytest.mark.parametrize("call,match", [
    (lambda: roomgen.box(0, 5, 3), "positive"),
    (lambda: roomgen.box(7, float("nan"), 3), "positive"),
    (lambda: roomgen.l_shape(10, 8, 3, 10, 3), "smaller"),
    (lambda: roomgen.t_shape(10, 8, 3, 5, 3), "stem"),
    (lambda: roomgen.u_shape(10, 8, 3, 4, 8), "notch"),
    (lambda: roomgen.inclined_box(7, 5, 3, tilt_deg=-60), "60"),
    (lambda: roomgen.inclined_box(2, 5, 3, tilt_deg=[-30, -30, 0, 0]), "vanishes"),
    (lambda: roomgen.inclined_box(7, 5, 3, tilt_deg=[1, 2]), "four"),
    (lambda: roomgen.extruded_polygon([(0, 0), (4, 0), (0, 4), (4, 4)], 3), "crosses"),
    (lambda: roomgen.extruded_polygon([(0, 0), (4, 0), (2, 0), (2, 3)], 3), "touches"),
    (lambda: roomgen.extruded_polygon([(0, 0), (4, 0)], 3), "3 points"),
    (lambda: generate_room("dome", lx=1), "unknown room shape"),
    (lambda: generate_room("box", lx=1, ly=2), "missing"),
    (lambda: generate_room("box", lx=1, ly=2, lz=3, cut_x=1), "unknown parameter"),
    (lambda: generate_room("box", layers="every", lx=1, ly=2, lz=3), "layers"),
])
def test_bad_dimensions_are_refused(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_thin_plans_are_flagged():
    """The geometry check takes a closed shell filling under a quarter of its bounding box
    for a closed object, not a room: the generator says so."""
    with pytest.warns(UserWarning, match="bounding box"):
        m = roomgen.u_shape(5, 5, 2, cut_x=4.8, cut_y=4.9)
    assert any("bounding box" in n for n in m.notes)
    assert not m.is_closed()


def test_room_from_a_generated_model():
    room = auralis.Room.from_model(generate_room("l", lx=10, ly=8, lz=3, cut_x=4, cut_y=3),
                                   materials="concrete")
    assert room.layer_names == ["floor", "ceiling", "walls"]
    assert room.volume == pytest.approx(204.0)


def test_shapes_listing_matches_the_functions():
    doc = roomgen.shapes()
    assert [s["id"] for s in doc["shapes"]] == list(roomgen.SHAPES) == roomgen.KINDS
    assert doc["layers"] == list(roomgen.LAYER_MODES)
    for s in doc["shapes"]:
        params = {p["key"]: p["default"] for p in s["params"]}
        if s["id"] == "polygon":
            params["points"] = s["points_default"]
        assert generate_room(s["id"], **params).is_closed()


def test_cli_generate_writes_a_closed_obj(capsys):
    d = tempfile.mkdtemp()
    runs = [(["box", "7", "5", "3"], 105.0, 3),
            (["inclined", "7", "5", "3", "--tilt", "5", "5", "0", "0", "--layers", "each_wall"],
             _prismatoid(7, 5, 3, [5, 5, 0, 0]), 6),
            (["l", "10", "8", "3", "--cut", "4", "3", "--layers", "single"], 204.0, 1),
            (["t", "12", "9", "3.5", "--cut", "4", "5"], 238.0, 3),
            (["u", "12", "9", "3", "--cut", "4", "5", "--origin", "-6", "-4.5", "0"], 264.0, 3),
            (["polygon", "--points", "0,0 8,0 10,5 5,8 0,6", "--height", "3"], 187.5, 3),
            (["polygon", "--points=-2,-2;6,-2;6,3;-2,3", "--height", "2"], 80.0, 3)]
    for k, (args, volume, n_layers) in enumerate(runs):
        out = os.path.join(d, "room%d.obj" % k)
        assert main(["generate"] + args + ["-o", out]) == 0
        assert "closed" in capsys.readouterr().out
        m = load_model(out)
        assert len(m.layer_names) == n_layers
        assert m.check()["volume_m3"] == pytest.approx(volume, rel=1e-6)
        assert main(["check", out]) == 0
        capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["generate", "box", "7", "-5", "3", "-o", os.path.join(d, "bad.obj")])
    assert "positive" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["generate", "box", "7", "5", "3", "-o", os.path.join(d, "bad.stl")])


def test_called_as_the_mcp_workspace_does():
    """generate(kind, **params) with lengths in metres, as auralis.mcp.workspace calls it."""
    for kind in roomgen.KINDS:
        spec = {k: d for k, _l, d in roomgen.SHAPES[kind][2]}
        if kind == "polygon":
            spec["points"] = roomgen.DEFAULT_POLYGON
        m = roomgen.generate(kind, **spec)
        assert isinstance(m, auralis.io.Model) and m.is_closed()
