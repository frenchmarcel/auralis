# -*- coding: utf-8 -*-
"""Parametric rooms: box, box with inclined walls, L, T and U plans, extruded polygon."""
from __future__ import annotations

import math
import warnings

import numpy as np

from .model import Model

LAYER_MODES = ("surfaces", "single", "each_wall")
BOX_WALLS = ("wall_x0", "wall_x1", "wall_y0", "wall_y1")


def _positive(**dims):
    for k, x in dims.items():
        if not (isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(x)
                and x > 0):
            raise ValueError("%s must be a positive length in metres (got %r)" % (k, x))


def _layer_names(mode, walls):
    if mode not in LAYER_MODES:
        raise ValueError("layers must be one of %s (got %r)" % (", ".join(LAYER_MODES), mode))
    if mode == "single":
        return ["room"], lambda _k: 0, 0, 0
    if mode == "surfaces":
        return ["floor", "ceiling", "walls"], lambda _k: 2, 0, 1
    return ["floor", "ceiling"] + list(walls), lambda k: 2 + k, 0, 1


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, q1, q2, eps):
    d1, d2 = _cross(q1, q2, p1), _cross(q1, q2, p2)
    d3, d4 = _cross(p1, p2, q1), _cross(p1, p2, q2)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
        ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps))


def _check_polygon(p):
    """Raise unless p is a simple polygon (no repeated point, no crossing edges)."""
    n = len(p)
    if n < 3:
        raise ValueError("a polygon needs at least 3 points")
    if not np.all(np.isfinite(p)):
        raise ValueError("polygon points must be finite numbers")
    edges = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    if edges.min() < 1e-6:
        raise ValueError("the polygon has two equal consecutive points")
    scale = float(np.ptp(p, axis=0).max())
    eps = 1e-12 * scale * scale
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_cross(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n], eps):
                raise ValueError("the polygon crosses itself (edges %d and %d)" % (i + 1, j + 1))
    d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2) + np.eye(n)
    if d.min() < 1e-6:
        raise ValueError("the polygon goes twice through the same point")
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        ab = b - a
        t = np.clip((p - a) @ ab / float(ab @ ab), 0.0, 1.0)
        dist = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
        dist[[i, (i + 1) % n]] = np.inf
        if dist.min() < 1e-6:
            raise ValueError("the polygon touches itself (point %d on edge %d)"
                             % (int(np.argmin(dist)) + 1, i + 1))
    if abs(_area(p)) < 1e-9:
        raise ValueError("the polygon has no area")


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _ear_clip(p):
    """Triangles (index triples, counter-clockwise) of a simple counter-clockwise polygon.
    Every point is used, collinear ones included, so the walls meet the floor vertex to
    vertex."""
    idx = list(range(len(p)))
    scale = float(np.ptp(p, axis=0).max())
    eps = 1e-12 * scale * scale
    out = []
    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 10 * len(p) ** 2:
            raise ValueError("could not triangulate the polygon")
        n = len(idx)
        for k in range(n):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % n]
            if _cross(p[a], p[b], p[c]) <= eps:
                continue                            # reflex or flat corner: not an ear
            blocked = False
            for m in idx:
                if m in (a, b, c):
                    continue
                q = p[m]
                # inside or on the border: clipping this ear would touch another vertex
                if (_cross(p[a], p[b], q) >= -eps and _cross(p[b], p[c], q) >= -eps
                        and _cross(p[c], p[a], q) >= -eps):
                    blocked = True
                    break
            if blocked:
                continue
            out.append((a, b, c))
            idx.pop(k)
            break
        else:
            raise ValueError("could not triangulate the polygon")
    if _cross(p[idx[0]], p[idx[1]], p[idx[2]]) <= eps:
        raise ValueError("could not triangulate the polygon (flat last triangle)")
    out.append(tuple(idx))
    return out


def _prism(points, height, layers, origin, wall_names=None):
    """Vertical walls on a simple polygon, floor and ceiling flat: vertices, faces, face
    layer and layer names. Normals point into the room."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    _check_polygon(p)
    _positive(height=height)
    n = len(p)
    order = np.arange(n)
    if _area(p) < 0:                                # work counter-clockwise, seen from above
        order = order[::-1]
    q = p[order]
    walls = wall_names or ["wall_%d" % (k + 1) for k in range(n)]
    names, wall_layer, floor, ceiling = _layer_names(layers, walls)
    ox, oy, oz = (float(x) for x in origin)
    bottom = np.column_stack([q[:, 0] + ox, q[:, 1] + oy, np.full(n, oz)])
    top = bottom + [0.0, 0.0, float(height)]
    v = np.concatenate([bottom, top])
    faces, fl = [], []
    for a, b, c in _ear_clip(q):
        faces.append((a, b, c))                     # floor, normal +z
        fl.append(floor)
        faces.append((n + c, n + b, n + a))         # ceiling, normal -z
        fl.append(ceiling)
    flipped = order[0] != 0
    for k in range(n):
        j = (k + 1) % n
        # edge k -> j of the counter-clockwise outline (the room on its left) is the
        # caller's edge k, or the caller's edge order[j] when the points were reversed
        faces += [(k, n + k, n + j), (k, n + j, j)]
        fl += [wall_layer(int(order[j]) if flipped else k)] * 2
    return v, faces, fl, names


def _model(v, faces, fl, names, shape, params, layers, description):
    from .meshcheck import CLOSED_FRACTION
    used = sorted(set(fl))
    remap = {u: i for i, u in enumerate(used)}
    notes = [description]
    tri = np.asarray(v)[np.asarray(faces)]
    vol = -float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6.0
    box_vol = float(np.prod(np.ptp(np.asarray(v), axis=0)))
    if vol < CLOSED_FRACTION * box_vol:
        msg = ("the room fills %.0f %% of its bounding box: the geometry check reads a closed "
               "shell under %.0f %% as a closed object, not a room, and calls it not closed"
               % (100 * vol / box_vol, 100 * CLOSED_FRACTION))
        warnings.warn(msg, UserWarning, stacklevel=3)
        notes.append(msg)
    return Model(v, faces, [remap[x] for x in fl], [names[u] for u in used], path=None,
                 format="generated", notes=notes,
                 report={"shape": shape, "params": params, "layers": layers})


def _fmt(x):
    return ("%.3f" % x).rstrip("0").rstrip(".")


def box(lx, ly, lz, layers="surfaces", origin=(0.0, 0.0, 0.0)):
    """A rectangular room lx x ly x lz metres from `origin` (its floor corner).

    layers: "surfaces" (floor, ceiling, walls), "single" (one layer "room") or "each_wall"
    (floor, ceiling, wall_x0, wall_x1, wall_y0, wall_y1, the names of Room.shoebox)."""
    _positive(lx=lx, ly=ly, lz=lz)
    return inclined_box(lx, ly, lz, tilt_deg=0.0, layers=layers, origin=origin,
                        _shape="box")


def inclined_box(lx, ly, lz, tilt_deg=10.0, layers="surfaces", origin=(0.0, 0.0, 0.0),
                 _shape="inclined"):
    """A box whose walls lean: floor lx x ly, height lz, each wall tilted from the vertical.

    tilt_deg: one angle for the four walls, or four (wall_x0, wall_x1, wall_y0, wall_y1), in
    degrees. Positive leans out (the room is wider at the ceiling), negative leans in. The
    ceiling stays flat and horizontal. Layers as in `box`."""
    _positive(lx=lx, ly=ly, lz=lz)
    t = np.atleast_1d(np.asarray(tilt_deg, dtype=np.float64))
    if t.shape == (1,):
        t = np.repeat(t, 4)
    if t.shape != (4,) or not np.all(np.isfinite(t)) or np.abs(t).max() >= 60.0:
        raise ValueError("tilt_deg: one angle or four (x0, x1, y0, y1), each within +-60 degrees")
    dx0, dx1, dy0, dy1 = (float(lz) * math.tan(math.radians(a)) for a in t)
    tx0, tx1, ty0, ty1 = -dx0, lx + dx1, -dy0, ly + dy1
    if tx1 - tx0 <= 1e-3 or ty1 - ty0 <= 1e-3:
        raise ValueError("the walls lean in so much that the ceiling vanishes")
    names, wall_layer, floor, ceiling = _layer_names(layers, BOX_WALLS)
    ox, oy, oz = (float(x) for x in origin)
    v = np.array([[0, 0, 0], [lx, 0, 0], [lx, ly, 0], [0, ly, 0],
                  [tx0, ty0, lz], [tx1, ty0, lz], [tx1, ty1, lz], [tx0, ty1, lz]],
                 dtype=np.float64) + [ox, oy, oz]
    quads = [((0, 1, 2, 3), floor), ((7, 6, 5, 4), ceiling),
             ((3, 7, 4, 0), wall_layer(0)), ((1, 5, 6, 2), wall_layer(1)),
             ((0, 4, 5, 1), wall_layer(2)), ((2, 6, 7, 3), wall_layer(3))]
    faces, fl = [], []
    for (a, b, c, d), lay in quads:
        faces += [(a, b, c), (a, c, d)]
        fl += [lay, lay]
    if _shape == "box":
        params = {"lx": lx, "ly": ly, "lz": lz}
        desc = "box %s x %s x %s m" % (_fmt(lx), _fmt(ly), _fmt(lz))
    else:
        params = {"lx": lx, "ly": ly, "lz": lz, "tilt_deg": [float(x) for x in t]}
        desc = "box %s x %s x %s m, walls tilted %s degrees" % (
            _fmt(lx), _fmt(ly), _fmt(lz), " / ".join(_fmt(x) for x in t))
    return _model(v, faces, fl, names, _shape, params, layers, desc)


def l_shape(lx, ly, lz, cut_x, cut_y, layers="surfaces", origin=(0.0, 0.0, 0.0)):
    """An L plan: the lx x ly rectangle without its cut_x x cut_y corner at (lx, ly).
    Walls are wall_1 ... wall_6, counter-clockwise from the one along y = 0."""
    _positive(lx=lx, ly=ly, lz=lz, cut_x=cut_x, cut_y=cut_y)
    if cut_x >= lx or cut_y >= ly:
        raise ValueError("the cut must be smaller than the room (cut_x < lx, cut_y < ly)")
    pts = [(0, 0), (lx, 0), (lx, ly - cut_y), (lx - cut_x, ly - cut_y), (lx - cut_x, ly),
           (0, ly)]
    v, f, fl, names = _prism(pts, lz, layers, origin)
    return _model(v, f, fl, names, "l", {"lx": lx, "ly": ly, "lz": lz, "cut_x": cut_x,
                                         "cut_y": cut_y}, layers,
                  "L plan %s x %s x %s m, corner %s x %s m cut"
                  % (_fmt(lx), _fmt(ly), _fmt(lz), _fmt(cut_x), _fmt(cut_y)))


def t_shape(lx, ly, lz, cut_x, cut_y, layers="surfaces", origin=(0.0, 0.0, 0.0)):
    """A T plan: the lx x ly rectangle without two cut_x x cut_y corners at y = 0. The bar
    runs along x at y = ly, the stem (lx - 2 cut_x wide) is centred. Walls are wall_1 ...
    wall_8, counter-clockwise from the one along y = 0."""
    _positive(lx=lx, ly=ly, lz=lz, cut_x=cut_x, cut_y=cut_y)
    if 2 * cut_x >= lx or cut_y >= ly:
        raise ValueError("the cuts must leave a stem and a bar (2 cut_x < lx, cut_y < ly)")
    pts = [(cut_x, 0), (lx - cut_x, 0), (lx - cut_x, cut_y), (lx, cut_y), (lx, ly), (0, ly),
           (0, cut_y), (cut_x, cut_y)]
    v, f, fl, names = _prism(pts, lz, layers, origin)
    return _model(v, f, fl, names, "t", {"lx": lx, "ly": ly, "lz": lz, "cut_x": cut_x,
                                         "cut_y": cut_y}, layers,
                  "T plan %s x %s x %s m, two corners %s x %s m cut"
                  % (_fmt(lx), _fmt(ly), _fmt(lz), _fmt(cut_x), _fmt(cut_y)))


def u_shape(lx, ly, lz, cut_x, cut_y, layers="surfaces", origin=(0.0, 0.0, 0.0)):
    """A U plan: the lx x ly rectangle without a centred notch cut_x wide and cut_y deep at
    y = ly. Walls are wall_1 ... wall_8, counter-clockwise from the one along y = 0."""
    _positive(lx=lx, ly=ly, lz=lz, cut_x=cut_x, cut_y=cut_y)
    if cut_x >= lx or cut_y >= ly:
        raise ValueError("the notch must leave two arms and a base (cut_x < lx, cut_y < ly)")
    a = 0.5 * (lx - cut_x)
    pts = [(0, 0), (lx, 0), (lx, ly), (lx - a, ly), (lx - a, ly - cut_y), (a, ly - cut_y),
           (a, ly), (0, ly)]
    v, f, fl, names = _prism(pts, lz, layers, origin)
    return _model(v, f, fl, names, "u", {"lx": lx, "ly": ly, "lz": lz, "cut_x": cut_x,
                                         "cut_y": cut_y}, layers,
                  "U plan %s x %s x %s m, notch %s x %s m"
                  % (_fmt(lx), _fmt(ly), _fmt(lz), _fmt(cut_x), _fmt(cut_y)))


def extruded_polygon(points, height, layers="surfaces", origin=(0.0, 0.0, 0.0)):
    """A room whose plan is any simple polygon (x, y points in metres, either direction),
    with vertical walls `height` metres high. Wall k runs from point k to point k + 1
    (wall_1 ... wall_n with layers="each_wall")."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("points: a list of (x, y) pairs")
    v, f, fl, names = _prism(p, height, layers, origin)
    return _model(v, f, fl, names, "polygon",
                  {"points": p.tolist(), "height": float(height)}, layers,
                  "polygon plan of %d points, %s m high, %.2f m2"
                  % (len(p), _fmt(height), abs(_area(p))))


# id -> (function, label, numeric parameters (key, label, default)); used by the CLI and the app
SHAPES = {
    "box": (box, "Box", [("lx", "Length x", 7.0), ("ly", "Width y", 5.0),
                         ("lz", "Height z", 3.0)]),
    "inclined": (inclined_box, "Box with inclined walls",
                 [("lx", "Floor length x", 7.0), ("ly", "Floor width y", 5.0),
                  ("lz", "Height z", 3.0), ("tilt_deg", "Wall tilt (degrees)", 10.0)]),
    "l": (l_shape, "L plan", [("lx", "Length x", 10.0), ("ly", "Width y", 8.0),
                              ("lz", "Height z", 3.0), ("cut_x", "Cut corner x", 4.0),
                              ("cut_y", "Cut corner y", 3.0)]),
    "t": (t_shape, "T plan", [("lx", "Length x", 12.0), ("ly", "Width y", 9.0),
                              ("lz", "Height z", 3.5), ("cut_x", "Cut corners x", 4.0),
                              ("cut_y", "Cut corners y", 5.0)]),
    "u": (u_shape, "U plan", [("lx", "Length x", 12.0), ("ly", "Width y", 9.0),
                              ("lz", "Height z", 3.0), ("cut_x", "Notch x", 4.0),
                              ("cut_y", "Notch y", 5.0)]),
    "polygon": (extruded_polygon, "Extruded polygon", [("height", "Height z", 3.0)]),
}
KINDS = list(SHAPES)                     # the shape ids `generate` takes
DEFAULT_POLYGON = [[0.0, 0.0], [8.0, 0.0], [10.0, 5.0], [5.0, 8.0], [0.0, 6.0]]


def shapes():
    """The shapes, their parameters and defaults, as plain data (for forms and help)."""
    out = []
    for sid, (fn, label, params) in SHAPES.items():
        d = {"id": sid, "label": label, "doc": (fn.__doc__ or "").split("\n\n")[0].strip(),
             "params": [{"key": k, "label": lab, "default": dflt} for k, lab, dflt in params]}
        if sid == "polygon":
            d["points_default"] = DEFAULT_POLYGON
        out.append(d)
    return {"shapes": out, "layers": list(LAYER_MODES)}


def generate(shape, layers="surfaces", origin=(0.0, 0.0, 0.0), **params):
    """A generated room by shape id ("box", "inclined", "l", "t", "u", "polygon") and its
    parameters, as a `Model` (metres, Z up, normals into the room, closed)."""
    if shape not in SHAPES:
        raise ValueError("unknown room shape %r: choose from %s" % (shape, ", ".join(SHAPES)))
    fn, _label, spec = SHAPES[shape]
    keys = [k for k, _l, _d in spec] + (["points"] if shape == "polygon" else [])
    unknown = sorted(set(params) - set(keys))
    if unknown:
        raise ValueError("%s: unknown parameter(s) %s (expected %s)"
                         % (shape, ", ".join(unknown), ", ".join(keys)))
    missing = [k for k in keys if k not in params]
    if missing:
        raise ValueError("%s: missing parameter(s) %s" % (shape, ", ".join(missing)))
    return fn(layers=layers, origin=origin, **params)
