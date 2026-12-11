# -*- coding: utf-8 -*-
"""Wavefront OBJ: the reader shared by the engine and the app, and a writer that keeps layers."""
from __future__ import annotations

import numpy as np

UNIT_SCALE = {"m": 1.0, "cm": 0.01, "mm": 0.001}
UP_AXES = ("z", "y")
DEFAULT_LAYER = "(default)"


def read_obj(path: str):
    """Minimal OBJ reader: v / f (fan) / usemtl.
    Returns (verts (nv,3), faces (nf,3) int64, face_layer list[str|None])."""
    verts, tris, layer = [], [], []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            t = line.split()
            if not t:
                continue
            if t[0] == "v":
                verts.append([float(t[1]), float(t[2]), float(t[3])])
            elif t[0] == "usemtl":
                # the whole name: "Wall A" and "Wall B" are two layers
                cur = line.split(None, 1)[1].strip() if len(t) > 1 else ""
            elif t[0] == "f":
                idx = [int(w.split("/")[0]) for w in t[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    tris.append([idx[0], idx[k], idx[k + 1]])
                    layer.append(cur)
    return (np.asarray(verts, dtype=np.float64),
            np.asarray(tris, dtype=np.int64).reshape(-1, 3), layer)


def check_frame(unit, up_axis):
    """ValueError unless the unit and the up axis are ones the readers know."""
    if unit not in UNIT_SCALE:
        raise ValueError("unit must be one of %s" % ", ".join(UNIT_SCALE))
    if up_axis not in UP_AXES:
        raise ValueError("up_axis must be 'z' or 'y'")


def to_metres_z_up(v, unit, up_axis):
    """Scale to metres and turn a Y-up model Z-up (+90 deg about X, handedness kept)."""
    v = v * UNIT_SCALE[unit]
    if up_axis == "y":
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    return v


def import_obj(path: str, unit: str = "m", up_axis: str = "z"):
    """OBJ -> (verts (nv,3) in metres Z-up, faces (nf,3), face_layer idx, layer names).
    Faces before the first `usemtl` go to the layer DEFAULT_LAYER."""
    check_frame(unit, up_axis)
    v, f, layer = read_obj(path)
    if len(f) == 0:
        raise ValueError("no faces found in the OBJ file")
    v = to_metres_z_up(v, unit, up_axis)
    names = []
    index = {}
    fl = np.empty(len(f), dtype=np.int32)
    for i, n in enumerate(layer):
        n = DEFAULT_LAYER if n is None else n
        if n not in index:
            index[n] = len(names)
            names.append(n)
        fl[i] = index[n]
    return v, f, fl, names


def write_obj(path, vertices, faces, face_layer, layer_names, header=None):
    """Write triangles grouped by layer, one `usemtl` per layer in layer order. Vertices are
    written with repr(), so reading the file back gives the same floats. Faces come out
    grouped by layer, and layer names lose surrounding spaces (as read_obj reads them)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    fl = np.asarray(face_layer)
    lines = []
    if header:
        lines += ["# " + ln for ln in str(header).splitlines()]
    lines += ["v %r %r %r" % (float(x), float(y), float(z)) for x, y, z in v]
    for k, name in enumerate(layer_names):
        sel = np.flatnonzero(fl == k)
        if not len(sel):
            continue
        if "\n" in name or "\r" in name:
            raise ValueError("layer name %r cannot be written as an OBJ usemtl" % name)
        lines.append("usemtl %s" % name)
        lines += ["f %d %d %d" % (a + 1, b + 1, c + 1) for a, b, c in f[sel].tolist()]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
