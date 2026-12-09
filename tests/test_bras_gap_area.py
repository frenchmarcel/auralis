"""Area hidden in narrow gaps of a room model (BRAS/bras_gap_area.py)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "BRAS"))
import bras_gap_area as ga  # noqa: E402


def _box(lo, hi, inward):
    """12 triangles of an axis-aligned box, normals into the box (room) or out of it (object)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        for t in ((a, b, c), (a, c, d)):
            tri = v[list(t)]
            tris.append(tri[[0, 2, 1]] if inward else tri)
    return np.array(tris)


def test_box_against_a_wall(tmp_path):
    room = _box((0, 0, 0), (5, 4, 3), inward=True)
    # a 1 x 0.6 x 1 m block 3 cm in front of the wall x = 0: its back face (0.6 m2) and the
    # wall behind it (0.6 m2) face each other across the gap
    block = _box((0.03, 1.0, 0.0), (1.03, 1.6, 1.0), inward=False)
    obj = tmp_path / "m.obj"
    with open(obj, "w") as fh:
        k = 1
        for name, tris in (("wall", room), ("block", block)):
            fh.write("usemtl %s\n" % name)
            for t in tris:
                for p in t:
                    fh.write("v %.6f %.6f %.6f\n" % tuple(p))
                fh.write("f %d %d %d\n" % (k, k + 1, k + 2))
                k += 3
    tris, mats = ga.read_obj(str(obj))
    total, gap = ga.gap_areas(tris, mats, (0.02, 0.05), density=400.0)
    assert total["wall"] == pytest.approx(94.0)
    assert total["block"] == pytest.approx(2 * (0.6 + 1.0 + 0.6))
    assert gap[0.02].get("block", 0.0) == pytest.approx(0.0)
    assert gap[0.05]["block"] == pytest.approx(0.6, abs=0.05)
    # the strip of wall behind the block; the floor under it is inside the block, not a gap
    assert gap[0.05]["wall"] == pytest.approx(0.6, abs=0.05)
    assert ga.main([str(obj), "0.05"]) == 0
