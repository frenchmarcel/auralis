# -*- coding: utf-8 -*-
"""Room generator in the app: shapes, preview and stored geometry (throwaway store, no GPU)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from webapp.server import roomgen as genlib  # noqa: E402


def test_preview_of_every_default_shape():
    doc = genlib.shapes()
    for s in doc["shapes"]:
        params = {p["key"]: p["default"] for p in s["params"]}
        if s["id"] == "polygon":
            params["points"] = s["points_default"]
        for layers in doc["layers"]:
            p = genlib.preview({"shape": s["id"], "params": params, "layers": layers})
            assert p["watertight"] and p["volume_m3"] > 0
            n = len(p["positions"]) // 3
            assert sum(len(x["indices"]) for x in p["layers"]) == 3 * p["n_triangles"]
            assert all(0 <= i < n for x in p["layers"] for i in x["indices"])


@pytest.mark.parametrize("body,match", [
    ({"shape": "box", "params": {"lx": "seven", "ly": 5, "lz": 3}}, "number"),
    ({"shape": "box", "params": {"lx": 7, "ly": 5}}, "missing"),
    ({"shape": "polygon", "params": {"points": [[0, 0], [1]], "height": 3}}, "pairs"),
    ({"shape": "sphere", "params": {}}, "unknown room shape"),
    ([1, 2], "object"),
])
def test_bad_requests_are_refused(body, match):
    with pytest.raises(ValueError, match=match):
        genlib.build(body)


SCRIPT = r"""
import json, os, sys
sys.path.insert(0, %(root)r)
from webapp.server import app as A
p = A.create_project({"name": "P"})
s = A.create_space(p["id"], {"name": "S"})
shapes = A.roomgen_shapes()
prev = A.roomgen_preview({"shape": "l", "params": {"lx": 10, "ly": 8, "lz": 3, "cut_x": 4,
                                                   "cut_y": 3}, "layers": "each_wall"})
g = A.generate_geometry(s["id"], {"shape": "l", "name": "L room", "layers": "each_wall",
                                  "params": {"lx": 10, "ly": 8, "lz": 3, "cut_x": 4,
                                             "cut_y": 3}})
mesh = A.get_mesh(g["id"])
src = A.get_source_model(g["id"])
with open(src.path) as fh:
    usemtl = sum(ln.startswith("usemtl ") for ln in fh.read().splitlines())
try:
    A.generate_geometry(s["id"], {"shape": "box", "params": {"lx": -1, "ly": 2, "lz": 3}})
    err = None
except ValueError as exc:
    err = str(exc)
print("JSON" + json.dumps({"shapes": [x["id"] for x in shapes["shapes"]], "prev": prev["volume_m3"],
                           "g": g, "mesh_layers": [l["name"] for l in mesh["layers"]],
                           "obj_usemtl": usemtl, "src_name": src.filename,
                           "err": err}))
"""


def test_generate_endpoint_stores_a_checked_geometry():
    pytest.importorskip("fastapi")
    store = tempfile.mkdtemp()
    with open(os.path.join(store, "examples.json"), "w") as fh:
        json.dump({"version": 999}, fh)                 # no example project in this store
    env = dict(os.environ, AURALIS_PROJECTS=store, AURALIS_GPU="0")
    try:
        res = subprocess.run([sys.executable, "-c", SCRIPT % {"root": ROOT}],
                             capture_output=True, text=True, timeout=120, env=env, cwd=ROOT)
    finally:
        shutil.rmtree(store, ignore_errors=True)
    if "python-multipart" in res.stderr:
        pytest.skip("the app needs python-multipart")
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.split("JSON", 1)[1])
    assert out["shapes"] == ["box", "inclined", "l", "t", "u", "polygon"]
    assert out["prev"] == pytest.approx(204.0)
    g = out["g"]
    assert g["name"] == "L room" and g["volume_m3"] == pytest.approx(204.0)
    assert g["check"]["watertight"] and g["check"]["closure"]["method"] == "topology"
    assert g["generated"]["shape"] == "l" and g["unit_in"] == "m"
    assert g["source_filename"] == "L_room.obj"
    assert out["mesh_layers"] == ["floor", "ceiling"] + ["wall_%d" % k for k in range(1, 7)]
    assert out["obj_usemtl"] == 8
    assert out["err"] and "positive" in out["err"]
