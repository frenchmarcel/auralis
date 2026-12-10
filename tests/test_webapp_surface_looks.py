# -*- coding: utf-8 -*-
"""Hand-picked surface looks of the realistic view: checked, stored per geometry, kept by a copy."""

import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine.geometry import box_triangles  # noqa: E402
from webapp.server import looks  # noqa: E402
from webapp.server.store import Store  # noqa: E402


def _geometry(tmp_path):
    store = Store(str(tmp_path))
    p = store.create_project("P")
    s = store.create_space(p["id"], "S")
    v = np.asarray(box_triangles((6.0, 5.0, 3.0))[0], float).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    fl = (np.arange(len(f)) % 2).astype(np.int32)
    layers = [{"name": "walls"}, {"name": "floor"}]
    g = store.create_geometry(s["id"], {"name": "G", "layers": layers, "objects": []}, v, f, fl,
                              ["walls", "floor"], np.ones(len(f), bool), b"", "box.obj")
    return store, g


def test_replace_merge_and_clear(tmp_path):
    store, g = _geometry(tmp_path)
    out = looks.set_surface_looks(store, g["id"], {"looks": {"walls": "concrete"}})
    assert out["surface_looks"] == {"walls": "concrete"}
    out = looks.set_surface_looks(store, g["id"], {"looks": {"floor": "carpet"}, "merge": True})
    assert out["surface_looks"] == {"walls": "concrete", "floor": "carpet"}
    out = looks.set_surface_looks(store, g["id"], {"looks": {"walls": None}, "merge": True})
    assert out["surface_looks"] == {"floor": "carpet"}
    assert store.get_geometry(g["id"])["surface_looks"] == {"floor": "carpet"}
    out = looks.set_surface_looks(store, g["id"], {"looks": {}})
    assert out["surface_looks"] == {}


def test_bad_requests(tmp_path):
    store, g = _geometry(tmp_path)
    with pytest.raises(ValueError, match="not a layer"):
        looks.set_surface_looks(store, g["id"], {"looks": {"roof": "concrete"}})
    with pytest.raises(ValueError, match="not a known look"):
        looks.set_surface_looks(store, g["id"], {"looks": {"walls": "chocolate"}})
    with pytest.raises(ValueError, match="an object"):
        looks.set_surface_looks(store, g["id"], {"looks": ["walls"]})
    assert "surface_looks" not in store.get_geometry(g["id"])


def test_copy_keeps_the_looks(tmp_path):
    store, g = _geometry(tmp_path)
    looks.set_surface_looks(store, g["id"], {"looks": {"walls": "brick"}})
    dup = store.duplicate_geometry(g["id"], None)
    assert dup["surface_looks"] == {"walls": "brick"}


def test_kinds_match_the_ui():
    path = os.path.join(ROOT, "webapp", "web", "src", "lib", "surfaces.ts")
    if not os.path.exists(path):
        pytest.skip("the UI sources are not in this checkout")
    src = open(path, encoding="utf-8").read()
    block = re.search(r"export type SurfaceKind =(.*?);", src, re.S).group(1)
    assert tuple(re.findall(r"'([a-z_]+)'", block)) == looks.SURFACE_KINDS
