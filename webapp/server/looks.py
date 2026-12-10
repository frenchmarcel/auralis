# -*- coding: utf-8 -*-
"""Surface looks chosen by hand for the realistic 3D view (display only, never read by a run)."""
from __future__ import annotations

# The looks of the UI (web/src/lib/surfaces.ts, SurfaceKind): keep both lists in step.
SURFACE_KINDS = (
    "plaster", "render", "concrete", "brick", "stone", "marble", "tiles", "parquet",
    "wood_floor", "wood_panel", "linoleum", "carpet", "curtain", "seating", "acoustic",
    "ceiling_tiles", "metal", "metal_sheet", "glass", "opening", "water", "asphalt", "paving",
    "grass", "gravel",
)


def clean_looks(geometry, looks):
    """The {layer: look} map of a request, checked against the geometry's layers.

    A null look removes the layer's choice (back to the automatic look from its material).
    """
    if not isinstance(looks, dict):
        raise ValueError("looks: an object {layer name: look}")
    known = {x["name"] for x in geometry.get("layers") or []}
    out = {}
    for name, kind in looks.items():
        if name not in known:
            raise ValueError("looks: '%s' is not a layer of this geometry" % name)
        if kind is None:
            continue
        if kind not in SURFACE_KINDS:
            raise ValueError("looks: '%s' is not a known look (%s)" % (kind, ", ".join(SURFACE_KINDS)))
        out[name] = kind
    return out


def set_surface_looks(store, gid, body):
    """Replace (or, with "merge": true, update) the hand-picked looks of a geometry's layers."""
    with store.lock:
        g = store.get_geometry(gid)
        looks = (body or {}).get("looks")
        if (body or {}).get("merge"):
            if not isinstance(looks, dict):
                raise ValueError("looks: an object {layer name: look}")
            new = clean_looks(g, looks)
            # Layers that left the geometry since (removed objects) drop their old choice.
            known = {x["name"] for x in g.get("layers") or []}
            cur = {k: v for k, v in (g.get("surface_looks") or {}).items()
                   if k in known and v in SURFACE_KINDS and looks.get(k, v) is not None}
            cur.update(new)
            g["surface_looks"] = cur
        else:
            g["surface_looks"] = clean_looks(g, looks)
        return store.save_geometry(g)
