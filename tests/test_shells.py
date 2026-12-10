# -*- coding: utf-8 -*-
"""Closed shells joined into one room (auralis.io.shells): the IFC import of several spaces."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.io import meshcheck, roomgen, shells  # noqa: E402


def _box(size, origin=(0, 0, 0), outward=False):
    t = roomgen.box(*size, origin=origin).triangles
    return t[:, ::-1] if outward else t


def _check(v, f, fl):
    fl = np.asarray(fl, np.int32)
    s, _ = meshcheck.analyse(v, f, fl, [str(i) for i in range(int(fl.max()) + 1)])
    return s


def _closed(s):
    c = s["check"]
    return (c["watertight"] and c["closure"]["method"] == "topology"
            and c["counts"]["open_edges"] == 0 and c["counts"]["nonmanifold_edges"] == 0
            and c["counts"]["overlapping_faces"] == 0 and c["counts"]["degenerate_triangles"] == 0)


@pytest.mark.parametrize("outward", [False, True])
def test_rooms_side_by_side_open_where_they_touch(outward):
    a = _box((5, 4, 3), outward=outward)
    b = _box((4, 4, 3), (5, 0, 0), outward=not outward)      # mixed windings are fine
    v, f, fl, removed = shells.union([a, b])
    s = _check(v, f, fl)
    assert _closed(s) and s["volume_m3"] == pytest.approx(108.0)
    assert removed == pytest.approx(12.0)
    assert shells.signed_volume(v[f]) == pytest.approx(-108.0)       # normals into the air
    assert sorted(np.unique(fl).tolist()) == [0, 1]                    # labels follow shells


def test_partial_contact_and_three_rooms():
    a = _box((5, 4, 3))
    b = _box((3, 2, 2), (5, 1, 0.5))           # its face lies inside the wall of a
    c = _box((5, 3, 3), (0, 4, 0))             # touches a over its whole north wall
    v, f, fl, removed = shells.union([a, b, c])
    s = _check(v, f, fl)
    assert _closed(s) and s["volume_m3"] == pytest.approx(60 + 12 + 45)
    assert removed == pytest.approx(4 + 15)


def test_rooms_that_do_not_touch_stay_apart():
    v, f, fl, removed = shells.union([_box((5, 4, 3)), _box((4, 4, 3), (5.2, 0, 0))])
    assert removed == 0.0 and len(f) == 24
    assert shells.signed_volume(v[f]) == pytest.approx(-108.0)


@pytest.mark.parametrize("op_origin,op_size,area", [
    ((4.9, 1.0, 0.0), (0.4, 1.0, 2.1), 2.1),      # deeper than the wall, door to the floor
    ((5.0, 1.0, -0.3), (0.2, 1.0, 2.4), 2.1),     # reaching below the floor: clipped there
    ((5.0, 1.5, 1.0), (0.2, 0.8, 0.6), 0.48),     # a hatch in the middle of the wall
])
def test_passage_through_a_wall(op_origin, op_size, area):
    a, b = _box((5, 4, 3)), _box((4, 4, 3), (5.2, 0, 0))
    p, info = shells.passage(a, b, _box(op_size, op_origin))
    assert p is not None, info
    assert info["area_m2"] == pytest.approx(area) and info["gap_m"] == pytest.approx(0.2)
    v, f, fl, removed = shells.union([a, b, p])
    s = _check(v, f, fl)
    assert _closed(s)
    assert s["volume_m3"] == pytest.approx(60 + 48 + 0.2 * area)
    assert removed == pytest.approx(2 * area)


def test_no_passage_without_a_way_through():
    a, b = _box((5, 4, 3)), _box((4, 4, 3), (5.2, 0, 0))
    niche = _box((0.1, 1.0, 2.0), (5.0, 1.0, 0.0))            # stops inside the wall
    assert shells.passage(a, b, niche)[0] is None
    elsewhere = _box((0.2, 1.0, 2.0), (-0.2, 1.0, 0.0))       # in an outer wall of a
    p, info = shells.passage(a, b, elsewhere)
    assert p is None and "reason" in info
    far = _box((4, 4, 3), (7.0, 0, 0))                         # a 2 m thick "wall"
    assert shells.passage(a, far, _box((2.4, 1, 2), (4.8, 1, 0)))[0] is None


def test_t_junctions_are_split():
    """A big face meeting two small ones along one edge: the result shares every edge."""
    a = _box((6, 4, 3))
    b = _box((2, 4, 3), (6, 0, 0))
    c = _box((1, 1, 1), (2, 4, 0))             # touches a on its north wall, at the floor
    v, f, fl, _removed = shells.union([a, b, c])
    s = _check(v, f, fl)
    assert _closed(s) and s["volume_m3"] == pytest.approx(72 + 24 + 1)
