# -*- coding: utf-8 -*-
"""IFC import (skipped without IfcOpenShell): building elements per class/material, and
an IfcSpace as a closed acoustic volume labelled by the nearest elements."""

import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from webapp.server import meshcheck  # noqa: E402


def _model(path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    import ifcopenshell.api as api
    m = ifcopenshell.file(schema="IFC4")
    proj = api.run("root.create_entity", m, ifc_class="IfcProject", name="P")
    api.run("unit.assign_unit", m)
    ctx = api.run("context.add_context", m, context_type="Model")
    body = api.run("context.add_context", m, context_type="Model", context_identifier="Body",
                   target_view="MODEL_VIEW", parent=ctx)
    site = api.run("root.create_entity", m, ifc_class="IfcSite")
    bld = api.run("root.create_entity", m, ifc_class="IfcBuilding")
    sto = api.run("root.create_entity", m, ifc_class="IfcBuildingStorey")
    api.run("aggregate.assign_object", m, relating_object=proj, products=[site])
    api.run("aggregate.assign_object", m, relating_object=site, products=[bld])
    api.run("aggregate.assign_object", m, relating_object=bld, products=[sto])
    concrete = api.run("material.add_material", m, name="Concrete")

    def box(cls, name, size, origin, material=None):
        el = api.run("root.create_entity", m, ifc_class=cls, name=name)
        rep = api.run("geometry.add_wall_representation", m, context=body, length=size[0],
                      thickness=size[1], height=size[2])
        api.run("geometry.assign_representation", m, product=el, representation=rep)
        mat = np.eye(4)
        mat[:3, 3] = origin
        api.run("geometry.edit_object_placement", m, product=el, matrix=mat)
        if cls == "IfcSpace":
            api.run("aggregate.assign_object", m, relating_object=sto, products=[el])
        else:
            api.run("spatial.assign_container", m, relating_structure=sto, products=[el])
        if material is not None:
            api.run("material.assign_material", m, products=[el], material=material)
        return el

    box("IfcSpace", "Room", (5.0, 4.0, 3.0), (0, 0, 0))
    box("IfcSlab", "Floor", (5.0, 4.0, 0.2), (0, 0, -0.2), concrete)
    box("IfcSlab", "Roof", (5.0, 4.0, 0.2), (0, 0, 3.0), concrete)
    box("IfcWall", "S", (5.0, 0.2, 3.0), (0, -0.2, 0), concrete)
    box("IfcWall", "N", (5.0, 0.2, 3.0), (0, 4.0, 0))
    box("IfcWall", "W", (0.2, 4.0, 3.0), (-0.2, 0, 0))
    box("IfcWall", "E", (0.2, 4.0, 3.0), (5.0, 0, 0))
    m.write(path)
    return m


def test_ifc_space_is_a_closed_room_with_element_layers():
    path = os.path.join(tempfile.mkdtemp(), "room.ifc")
    m = _model(path)
    from webapp.server import ifcfile
    inv = ifcfile.inventory(path)
    assert inv["classes"]["IfcWall"] == 4 and len(inv["spaces"]) == 1
    v, f, fl, names, rep = ifcfile.read_ifc(path, space=inv["spaces"][0]["id"])
    s, _closed = meshcheck.analyse(v, f, fl, names)
    assert s["check"]["watertight"] and abs(s["volume_m3"] - 60.0) < 1e-6
    assert set(names) == {"IfcSlab / Concrete", "IfcWall / Concrete", "IfcWall"}
    v, f, fl, names, rep = ifcfile.read_ifc(path)               # elements mode
    assert "IfcSpace" not in " ".join(names) and len(f) == 6 * 12


def _coupled(path):
    """Spaces A and B behind a 0.2 m wall with a door opening (open) and a window opening
    (closed), and space C touching A along y = 4 with no wall (a virtual boundary)."""
    pytest.importorskip("ifcopenshell")
    import ifcopenshell
    import ifcopenshell.api as api
    m = ifcopenshell.file(schema="IFC4")
    proj = api.run("root.create_entity", m, ifc_class="IfcProject", name="P")
    api.run("unit.assign_unit", m)
    ctx = api.run("context.add_context", m, context_type="Model")
    body = api.run("context.add_context", m, context_type="Model", context_identifier="Body",
                   target_view="MODEL_VIEW", parent=ctx)
    sto = api.run("root.create_entity", m, ifc_class="IfcBuildingStorey")
    api.run("aggregate.assign_object", m, relating_object=proj, products=[sto])

    def box(cls, name, size, origin):
        el = api.run("root.create_entity", m, ifc_class=cls, name=name)
        rep = api.run("geometry.add_wall_representation", m, context=body, length=size[0],
                      thickness=size[1], height=size[2])
        api.run("geometry.assign_representation", m, product=el, representation=rep)
        mat = np.eye(4)
        mat[:3, 3] = origin
        api.run("geometry.edit_object_placement", m, product=el, matrix=mat)
        if cls == "IfcSpace":
            api.run("aggregate.assign_object", m, relating_object=sto, products=[el])
        elif cls != "IfcOpeningElement":
            api.run("spatial.assign_container", m, relating_structure=sto, products=[el])
        return el

    a = box("IfcSpace", "A", (5.0, 4.0, 3.0), (0, 0, 0))
    b = box("IfcSpace", "B", (4.0, 4.0, 3.0), (5.2, 0, 0))
    c = box("IfcSpace", "C", (5.0, 3.0, 3.0), (0, 4.0, 0))
    wall = box("IfcWall", "Party wall", (0.2, 4.0, 3.0), (5.0, 0, 0))
    box("IfcSlab", "Floor", (9.2, 7.0, 0.2), (0, 0, -0.2))
    # the door opening is deeper than the wall, as many exporters write it
    door_op = box("IfcOpeningElement", "Door opening", (0.4, 1.0, 2.1), (4.9, 1.0, 0.0))
    api.run("feature.add_feature", m, feature=door_op, element=wall)
    door = box("IfcDoor", "Door", (0.05, 1.0, 2.1), (5.075, 1.0, 0.0))
    api.run("feature.add_filling", m, opening=door_op, element=door)
    win_op = box("IfcOpeningElement", "Window opening", (0.2, 1.0, 1.0), (5.0, 2.5, 1.0))
    api.run("feature.add_feature", m, feature=win_op, element=wall)
    win = box("IfcWindow", "Window", (0.05, 1.0, 1.0), (5.075, 2.5, 1.0))
    api.run("feature.add_filling", m, opening=win_op, element=win)
    m.write(path)
    return a.GlobalId, b.GlobalId, c.GlobalId


def test_ifc_single_space_normals_point_into_the_room():
    from auralis.io import ifc, shells
    path = os.path.join(tempfile.mkdtemp(), "room.ifc")
    _model(path)
    sid = ifc.inventory(path)["spaces"][0]["id"]
    v, f, _fl, _names, _rep = ifc.read_ifc(path, space=sid)
    assert shells.signed_volume(v[f]) == pytest.approx(-60.0)


def test_ifc_several_spaces_join_into_one_closed_room():
    from auralis.io import load_model, shells
    path = os.path.join(tempfile.mkdtemp(), "coupled.ifc")
    a, b, c = _coupled(path)
    m = load_model(path, ifc_space=[a, b, c])
    s = m.check()
    assert s["check"]["watertight"] and s["check"]["closure"]["method"] == "topology"
    counts = s["check"]["counts"]
    assert counts["open_edges"] == 0 and counts["overlapping_faces"] == 0
    # 60 + 48 + 45 m3 of rooms and the door passage through the wall (0.2 x 1 x 2.1)
    assert s["volume_m3"] == pytest.approx(60 + 48 + 45 + 0.2 * 1.0 * 2.1, abs=1e-3)
    assert shells.signed_volume(m.triangles) < 0          # normals into the air
    rep = m.report
    assert [p["name"] for p in rep["passages"]] == ["Door opening"]
    assert rep["passages"][0]["area_m2"] == pytest.approx(2.1)
    assert [p["name"] for p in rep["closed_openings"]] == ["Window opening"]
    assert rep["joined_area_m2"] == pytest.approx(15.0)    # A and C touch over 5 x 3 m
    assert any("IfcSpaces A, B, C joined as one volume" in n for n in m.notes)
    # the comma-separated form of the app and the CLI reads the same room
    m2 = load_model(path, ifc_space="%s, %s,%s" % (a, b, a))       # repeats are ignored
    assert m2.check()["volume_m3"] == pytest.approx(108.42, abs=1e-3)
    with pytest.raises(ValueError, match="not found"):
        load_model(path, ifc_space=[a, "0000000000000000000000"])
