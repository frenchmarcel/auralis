# -*- coding: utf-8 -*-
"""IFC reader (IfcOpenShell): building elements by class and material, or IfcSpaces joined as the room."""
from __future__ import annotations

import collections

import numpy as np

from . import shells as _shells
from ._deps import require

# classes that are not room surfaces by default (the user can include them)
DEFAULT_EXCLUDE = ("IfcSpace", "IfcOpeningElement", "IfcAnnotation", "IfcGrid",
                   "IfcVirtualElement", "IfcSite", "IfcBuildingElementProxy")


def _settings():
    geom = require("ifcopenshell.geom")
    st = geom.settings()
    st.set("use-world-coords", True)
    return st


def _layer(el):
    ue = require("ifcopenshell.util.element")
    mat = ue.get_material(el)
    name = getattr(mat, "Name", None) if mat is not None else None
    if mat is not None and name is None and mat.is_a("IfcMaterialLayerSetUsage"):
        name = getattr(mat.ForLayerSet, "LayerSetName", None)
    return el.is_a() + (" / %s" % name if name else "")


def _shape_tris(shape):
    v = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
    return v[f]


def _nearest(a, b, chunk=256):
    """Index of the nearest point of b for every point of a (numpy only)."""
    out = np.empty(len(a), dtype=np.int64)
    bb = (b * b).sum(axis=1)
    for i in range(0, len(a), chunk):
        x = a[i:i + chunk]
        d = bb[None, :] - 2.0 * x @ b.T
        out[i:i + chunk] = np.argmin(d, axis=1)
    return out


def inventory(path):
    """Classes with geometry and their counts, and the spaces (GlobalId, name)."""
    model = require("ifcopenshell").open(path)
    counts = collections.Counter(p.is_a() for p in model.by_type("IfcProduct")
                                 if getattr(p, "Representation", None) is not None)
    spaces = [{"id": s.GlobalId, "name": s.LongName or s.Name or s.GlobalId}
              for s in model.by_type("IfcSpace") if s.Representation is not None]
    return {"classes": dict(counts), "spaces": spaces, "schema": model.schema}


def space_ids(space):
    """GlobalIds of the chosen IfcSpaces: one id, a comma-separated string or a list."""
    if space is None:
        return []
    items = space.split(",") if isinstance(space, str) else list(space)
    out = []
    for x in items:
        x = str(x).strip()
        if x and x not in out:
            out.append(x)
    return out


def _label_nearest(tris, by_layer):
    """Layer of the nearest included element for every triangle -> (labels, names)."""
    names = sorted(by_layer) or ["IfcSpace"]
    if by_layer:
        el_tris = np.concatenate([np.concatenate(by_layer[n]) for n in names])
        el_lab = np.concatenate([np.full(sum(len(t) for t in by_layer[n]), i)
                                 for i, n in enumerate(names)])
        fl = el_lab[_nearest(tris.mean(axis=1), el_tris.mean(axis=1))].astype(np.int32)
    else:
        fl = np.zeros(len(tris), np.int32)
    used = np.unique(fl)
    remap = {int(u): i for i, u in enumerate(used)}
    fl = np.array([remap[int(x)] for x in fl], np.int32)
    return fl, [names[int(u)] for u in used]


def _fill_class(opening):
    """IFC class of the element filling an opening (IfcDoor, IfcWindow...), or None."""
    for rel in getattr(opening, "HasFillings", None) or ():
        el = getattr(rel, "RelatedBuildingElement", None)
        if el is not None:
            return el.is_a()
    return None


def _join_spaces(ids, space_tris, openings, report):
    """One closed mesh from several IfcSpaces: back-to-back faces of touching spaces open,
    and every opening element between two chosen spaces becomes an air passage, unless a
    window fills it. Returns the triangles."""
    shells = [space_tris[i] for i in ids]
    passages, cut = [], []
    for gid, name, fill, tris in openings:
        if fill == "IfcWindow":
            report["closed_openings"].append({"opening": gid, "name": name, "fill": fill})
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                p, info = _shells.passage(shells[a], shells[b], tris)
                if p is None:
                    continue
                lo, hi = p.reshape(-1, 3).min(axis=0), p.reshape(-1, 3).max(axis=0)
                if any(np.all(lo < h - 1e-6) and np.all(hi > l + 1e-6) for l, h in cut):
                    print("[Auralis] WARNING: IFC opening %s overlaps another passage between "
                          "the same spaces: left out" % gid, flush=True)
                    continue
                cut.append((lo, hi))
                passages.append(p)
                report["passages"].append({
                    "opening": gid, "name": name, "fill": fill, "spaces": [ids[a], ids[b]],
                    "area_m2": round(info["area_m2"], 4), "wall_m": round(info["gap_m"], 4)})
    v, f, _fl, removed = _shells.union(shells + passages)
    # each passage opens its two ends: what is left is where spaces touch directly
    removed -= 2.0 * sum(p["area_m2"] for p in report["passages"])
    report["joined_area_m2"] = round(max(float(removed), 0.0), 4)
    return v[f]


def read_ifc(path, exclude=DEFAULT_EXCLUDE, space=None):
    """(verts, faces, face_layer, names, report). space = an IfcSpace GlobalId, a
    comma-separated string or a list of them: the closed shell of the space (or of the
    spaces joined into one room), its normals into the air, each face labelled by the
    nearest included element's layer. Spaces that touch are open to each other where they
    touch. An opening element between two chosen spaces is an open passage, unless a
    window fills it. None reads the building elements themselves."""
    model = require("ifcopenshell").open(path)
    geom = require("ifcopenshell.geom")
    st = _settings()
    ids = space_ids(space)
    wanted = set(ids)
    by_layer = collections.defaultdict(list)
    failed = collections.Counter()
    space_tris, space_names = {}, {}
    openings = []
    excl = set(exclude or ())
    for el in model.by_type("IfcProduct"):
        if getattr(el, "Representation", None) is None:
            continue
        cls = el.is_a()
        if cls == "IfcSpace" and el.GlobalId in wanted:
            space_tris[el.GlobalId] = _shells.orient_inward(
                _shape_tris(geom.create_shape(st, el)))
            space_names[el.GlobalId] = el.LongName or el.Name or el.GlobalId
            continue
        if cls == "IfcOpeningElement" and len(ids) > 1:
            try:
                openings.append((el.GlobalId, el.Name or el.GlobalId, _fill_class(el),
                                 _shape_tris(geom.create_shape(st, el))))
            except Exception:
                failed[cls] += 1
        if cls in excl:
            continue
        try:
            tris = _shape_tris(geom.create_shape(st, el))
        except Exception:
            failed[cls] += 1
            continue
        by_layer[_layer(el)].append(tris)
    report = {"failed": dict(failed), "space": None}
    if ids:
        missing = [i for i in ids if i not in space_tris]
        if missing:
            raise ValueError("IfcSpace %s not found (or without geometry)" % ", ".join(missing))
        if len(ids) == 1:
            tris = space_tris[ids[0]]
            report["space"] = ids[0]
        else:
            report.update(space=list(ids), space_names=[space_names[i] for i in ids],
                          passages=[], closed_openings=[])
            tris = _join_spaces(ids, space_tris, openings, report)
        fl, names = _label_nearest(tris, by_layer)
        v = tris.reshape(-1, 3)
        return v, np.arange(len(v)).reshape(-1, 3), fl, names, report
    names = sorted(by_layer)
    if not names:
        raise ValueError("no building element with geometry (check the excluded classes)")
    tris = np.concatenate([np.concatenate(by_layer[n]) for n in names])
    fl = np.concatenate([np.full(sum(len(t) for t in by_layer[n]), i)
                         for i, n in enumerate(names)]).astype(np.int32)
    v = tris.reshape(-1, 3)
    return v, np.arange(len(v)).reshape(-1, 3), fl, names, report
