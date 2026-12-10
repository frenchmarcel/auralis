# -*- coding: utf-8 -*-
"""Generated rooms for the app: the shapes for its form, a preview mesh and the stored model."""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np

from auralis.io import roomgen as _gen

LAYER_PREVIEW_KIND = "room"


def shapes():
    """Shapes, parameters, defaults and layer modes of auralis.io.roomgen."""
    return _gen.shapes()


def _number(key, x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError("%s: a number is expected (got %r)" % (key, x))
    if not math.isfinite(v):
        raise ValueError("%s: a finite number is expected" % key)
    return v


def build(body):
    """The generated `Model` of a request body {"shape", "params", "layers"}."""
    if not isinstance(body, dict):
        raise ValueError("a JSON object is expected")
    shape = body.get("shape")
    raw = body.get("params") or {}
    if not isinstance(raw, dict):
        raise ValueError("params: an object of numbers is expected")
    params = {}
    for k, x in raw.items():
        if k == "points":
            if not isinstance(x, (list, tuple)) or not all(
                    isinstance(p, (list, tuple)) and len(p) == 2 for p in x):
                raise ValueError("points: a list of [x, y] pairs is expected")
            params[k] = [(_number("points", p[0]), _number("points", p[1])) for p in x]
        elif k == "tilt_deg" and isinstance(x, (list, tuple)):
            params[k] = [_number(k, a) for a in x]
        else:
            params[k] = _number(k, x)
    return _gen.generate(shape, layers=body.get("layers") or "surfaces", **params)


def preview(body):
    """Mesh (as GET /geometries/{gid}/mesh) and check summary of a generated room."""
    m = build(body)
    s = m.check()
    layers = []
    for i, n in enumerate(m.layer_names):
        sel = np.flatnonzero(m.face_layer == i)
        layers.append({"name": n, "kind": LAYER_PREVIEW_KIND,
                       "indices": m.faces[sel].reshape(-1).tolist()})
    return {"positions": np.round(m.vertices, 6).reshape(-1).tolist(), "layers": layers,
            "watertight": bool(s["check"]["watertight"]), "volume_m3": s["volume_m3"],
            "surface_m2": s["surface_m2"], "n_triangles": s["n_triangles"], "bbox": s["bbox"],
            "layer_areas": s["layers"], "notes": list(m.notes)}


def obj_bytes(model):
    """The model as an OBJ file (metres, Z up, one usemtl per layer), kept as its source."""
    fd, path = tempfile.mkstemp(suffix=".obj")
    os.close(fd)
    try:
        model.to_obj(path, header="Auralis generated room: %s; metres, Z up, one usemtl per "
                                  "layer" % model.notes[0])
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        os.remove(path)
