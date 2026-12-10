# -*- coding: utf-8 -*-
"""Parametric studies of the app: one simulation per value of one or two parameters, queued."""
from __future__ import annotations

import copy
import itertools
import json
import os
import re

import numpy as np

from auralis.study import BAND_KEYS, SINGLE_KEYS, mean_parameters
from auralis.engine.presets import uses_wave

from . import sim as simlib
from .library import porous_alpha, porous_spec
from .store import new_id, now

KINDS = ("material", "thickness", "flow_resistivity", "scattering", "source_position",
         "receiver_position", "transition")
LAYER_KINDS = ("material", "thickness", "flow_resistivity", "scattering")
POSITION_KINDS = ("source_position", "receiver_position")
AXES = ("x", "y", "z")
MAX_VARIANTS = 64
KIND_LABELS = {"material": "material", "thickness": "thickness (mm)",
               "flow_resistivity": "flow resistivity (Pa s/m2)", "scattering": "scattering",
               "transition": "transition (Hz)"}
PORE_LIMITS = {"thickness": (0.1, 2000.0), "flow_resistivity": (200.0, 5e6)}


def studies_dir(store):
    d = os.path.join(store.root, "studies")
    os.makedirs(d, exist_ok=True)
    return d


def _path(store, yid):
    if not yid or not yid.startswith("y") or not yid.isalnum():
        raise KeyError(yid)
    return os.path.join(studies_dir(store), yid + ".json")


def get(store, yid):
    p = _path(store, yid)
    if not os.path.exists(p):
        raise KeyError(yid)
    return store._read(p)


def _save(store, doc):
    store._write(_path(store, doc["id"]), doc)
    return doc


def list_for(store, mid):
    """Studies whose base simulation is `mid`, newest first (with their variants' status)."""
    out = []
    for name in sorted(os.listdir(studies_dir(store))):
        if not name.endswith(".json"):
            continue
        try:
            doc = store._read(os.path.join(studies_dir(store), name))
        except (OSError, ValueError):
            continue
        if doc.get("base_simulation_id") == mid:
            out.append(with_status(store, doc))
    return sorted(out, key=lambda d: d["created"], reverse=True)


def _numbers(values, what):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("%s: a non-empty list of values" % what)
    out = []
    for v in values:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError("%s: numbers only (got %r)" % (what, v))
        if not np.isfinite(x):
            raise ValueError("%s: finite numbers only" % what)
        out.append(x)
    return out


def _point(m, kind, pid):
    items = m["sources"] if kind == "source_position" else m["receivers"]
    for x in items:
        if x["id"] == pid:
            return x
    raise ValueError("no %s with id '%s'" % (kind.split("_")[0], pid))


def clean_parameter(p, m, geometry, library):
    """A varied parameter of the request, checked: {kind, target, axis, values, label,
    value_labels, axis_values, axis_label}."""
    if not isinstance(p, dict):
        raise ValueError("a parameter is an object {kind, target, values}")
    kind = p.get("kind")
    if kind not in KINDS:
        raise ValueError("parameter kind must be one of %s" % ", ".join(KINDS))
    target, axis, values = p.get("target"), p.get("axis"), p.get("values")
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("%s: give at least one value" % kind)
    out = {"kind": kind, "target": target, "axis": None}
    if kind in LAYER_KINDS:
        names = [l["name"] for l in geometry["layers"]]
        if target not in names:
            raise ValueError("no layer '%s'" % target)
        label = "%s %s" % (target, KIND_LABELS[kind])
        if kind == "material":
            vals = [str(v) for v in values]
            for v in vals:
                if library.get(v) is None:
                    raise ValueError("unknown material '%s'" % v)
            labels = [library.get(v)["name"] for v in vals]
            axis_values = list(range(len(vals)))
        else:
            vals = _numbers(values, label)
            if kind == "scattering" and not all(0.0 <= v <= 1.0 for v in vals):
                raise ValueError("scattering values must be within [0, 1]")
            if kind in PORE_LIMITS:
                lo, hi = PORE_LIMITS[kind]
                if not all(lo <= v <= hi for v in vals):
                    raise ValueError("%s: values within %g - %g" % (label, lo, hi))
                _porous_of(m, target, library)
            labels = ["%g" % v for v in vals]
            axis_values = vals
    elif kind in POSITION_KINDS:
        pt = _point(m, kind, target)
        if pt.get("path"):
            raise ValueError("%s moves along a trajectory: its position cannot vary"
                             % pt["name"])
        if kind == "source_position" and pt.get("surface_layer"):
            raise ValueError("%s is a vibrating layer: it has no position to vary" % pt["name"])
        if axis not in (None, "") + AXES:
            raise ValueError("axis: x, y, z, or none for full positions")
        if axis:
            vals = _numbers(values, "%s %s" % (pt["name"], axis))
            labels = ["%g" % v for v in vals]
            axis_values = vals
            label = "%s %s (m)" % (pt["name"], axis)
            out["axis"] = axis
        else:
            vals = []
            for v in values:
                vals.append(_numbers(v, "%s position" % pt["name"]))
                if len(vals[-1]) != 3:
                    raise ValueError("%s: each position is [x, y, z]" % pt["name"])
            labels = ["(%s)" % ", ".join("%.2f" % c for c in v) for v in vals]
            pts = np.asarray(vals)
            axis_values = np.concatenate([[0.0], np.cumsum(np.linalg.norm(
                np.diff(pts, axis=0), axis=1))]).round(4).tolist()
            label = "%s position" % pt["name"]
    else:
        st = m["settings"]
        if st.get("mode") != "advanced" or not uses_wave(st):
            raise ValueError("the transition frequency is an Advanced setting of the wave "
                             "solver: set the mode to Advanced with the wave solver on first")
        vals = _numbers(values, "transition")
        if not all(20.0 <= v <= 20000.0 for v in vals):
            raise ValueError("transition: values within 20 - 20000 Hz")
        labels = ["%g Hz" % v for v in vals]
        axis_values = vals
        label = KIND_LABELS["transition"]
    out.update(values=vals, label=label, value_labels=labels, axis_values=axis_values,
               axis_label=(label + " (index)" if kind == "material" else
                           "%s: distance along the positions (m)" % label.split(" ")[0]
                           if kind in POSITION_KINDS and not out["axis"] else label))
    return out


def _porous_of(m, layer, library):
    mid = (m["layers"].get(layer) or {}).get("material_id")
    mat = library.get(mid) if mid else None
    phys = (mat or {}).get("physical") or {}
    if phys.get("type") != "porous":
        raise ValueError("layer '%s': its material has no porous model; give it a porous "
                         "absorber (New material: porous) to vary its thickness or flow "
                         "resistivity" % layer)
    return mat


def _porous_material(library, base, **change):
    """The custom porous material of `base` with its thickness or flow resistivity changed;
    an existing identical one is reused, so a study run twice adds no duplicates."""
    phys = dict(base["physical"])
    phys.pop("sigma_from", None)
    phys.update(change)
    for m in library.custom:
        p = m.get("physical") or {}
        if (p.get("type") == "porous" and all(p.get(k) == phys.get(k) for k in
                                              ("model", "sigma", "thickness_mm", "air_gap_mm"))
                and m.get("scattering") == base.get("scattering")):
            return m
    porous_spec(phys["model"], phys["sigma"], phys["thickness_mm"], phys.get("air_gap_mm", 0))
    alpha = porous_alpha(phys["model"], phys["sigma"], phys["thickness_mm"],
                         phys.get("air_gap_mm", 0))
    stem = re.sub(r", [0-9.]+ mm, [0-9.e+]+ Pa s/m2( \(\d+\))?$", "", base["name"])
    name = "%s, %g mm, %g Pa s/m2" % (stem, phys["thickness_mm"], phys["sigma"])
    taken = {" ".join(x["name"].split()).casefold() for x in library.custom}
    k, unique = 2, name
    while unique.casefold() in taken:
        unique, k = "%s (%d)" % (name, k), k + 1
    sc = base.get("scattering", 0.15)
    return library.add_custom(unique, "Porous absorbers", "Made by a parametric study from "
                              "'%s'" % base["name"], alpha,
                              float(np.mean(sc)) if isinstance(sc, list) else sc,
                              physical={"type": "porous", "model": phys["model"],
                                        "sigma": float(phys["sigma"]),
                                        "thickness_mm": float(phys["thickness_mm"]),
                                        "air_gap_mm": float(phys.get("air_gap_mm", 0.0))})


def _apply_all(m, params, idx, library):
    """Set a variant's values on `m`; a layer's thickness and flow resistivity make one
    porous material."""
    pore = {}
    for p, k in zip(params, idx):
        if p["kind"] in PORE_LIMITS:
            key = "thickness_mm" if p["kind"] == "thickness" else "sigma"
            pore.setdefault(p["target"], {})[key] = float(p["values"][k])
        else:
            _apply(m, p, k)
    for layer, change in pore.items():
        mat = _porous_material(library, _porous_of(m, layer, library), **change)
        m["layers"][layer] = dict(m["layers"][layer], material_id=mat["id"])


def _apply(m, p, k):
    kind, target, value = p["kind"], p["target"], p["values"][k]
    if kind == "material":
        m["layers"][target] = dict(m["layers"].get(target) or {}, material_id=value)
    elif kind == "scattering":
        m["layers"][target] = dict(m["layers"].get(target) or {}, scattering=float(value))
    elif kind in POSITION_KINDS:
        pt = _point(m, kind, target)
        if p["axis"]:
            pos = list(pt["position"])
            pos[AXES.index(p["axis"])] = float(value)
            pt["position"] = pos
        else:
            pt["position"] = [float(c) for c in value]
    else:
        m["settings"]["transition_hz"] = float(value)


def create(store, library, jobs, mid, body):
    """A study of simulation `mid`: its variants become simulations of the same geometry
    (validated first, all or none), queued when body["run"] is true."""
    base = store.get_simulation(mid)
    if base["status"] in ("queued", "running"):
        raise ValueError("the simulation is running: wait for it before a study")
    g = store.get_geometry(base["geometry_id"])
    mesh, closure = store.load_mesh(base["geometry_id"]), store.load_closure(base["geometry_id"])
    params = body.get("parameters")
    if not isinstance(params, list) or not 1 <= len(params) <= 2:
        raise ValueError("parameters: one or two varied parameters")
    params = [clean_parameter(p, base, g, library) for p in params]
    if len(params) == 2 and (params[0]["kind"], params[0]["target"], params[0]["axis"]) == \
            (params[1]["kind"], params[1]["target"], params[1]["axis"]):
        raise ValueError("the two parameters vary the same thing")
    if (len(params) == 2 and params[0]["target"] == params[1]["target"]
            and "material" in {params[0]["kind"], params[1]["kind"]}
            and {params[0]["kind"], params[1]["kind"]} & set(PORE_LIMITS)):
        raise ValueError("layer '%s': its material and its porous model cannot both vary"
                         % params[0]["target"])
    for a, b in itertools.combinations(params, 2):
        if (a["kind"] in POSITION_KINDS and a["kind"] == b["kind"]
                and a["target"] == b["target"] and not (a["axis"] and b["axis"])):
            raise ValueError("a full position and a coordinate of the same point cannot both "
                             "vary")
    idxs = list(itertools.product(*[range(len(p["values"])) for p in params]))
    if len(idxs) > MAX_VARIANTS:
        raise ValueError("%d variants: at most %d in one study" % (len(idxs), MAX_VARIANTS))
    variants = []
    for idx in idxs:
        m = copy.deepcopy(base)
        _apply_all(m, params, idx, library)
        check = simlib.validate(m, g, mesh, library, closure)
        labels = {p["label"]: p["value_labels"][k] for p, k in zip(params, idx)}
        if not check["ok_to_run"]:
            raise ValueError("variant %s cannot run: %s" % (
                ", ".join("%s = %s" % kv for kv in labels.items()), "; ".join(check["blocking"])))
        variants.append((idx, labels, m))
    yid = new_id("y")
    name = str(body.get("name") or "Study of %s" % base["name"])
    doc = {"id": yid, "name": name, "base_simulation_id": mid,
           "geometry_id": base["geometry_id"], "created": now(), "parameters": params,
           "variants": []}
    for idx, labels, m in variants:
        vname = "%s | %s" % (name, ", ".join("%s = %s" % kv for kv in labels.items()))
        v = store.create_simulation(base["geometry_id"], vname, copy_from=mid)
        for key in ("layers", "sources", "receivers", "settings", "receiver_grids"):
            v[key] = m[key]
        v["description"] = "Variant of the parametric study '%s'." % name
        v["study"] = {"id": yid, "index": list(idx)}
        store.save_simulation(v)
        doc["variants"].append({"index": list(idx), "labels": labels, "simulation_id": v["id"]})
    _save(store, doc)
    if body.get("run", True):
        run(store, library, jobs, doc)
    return with_status(store, doc)


def run(store, library, jobs, doc, only_missing=True):
    """Queue the variants (those without up-to-date results when only_missing)."""
    out = []
    for v in doc["variants"]:
        try:
            m = store.get_simulation(v["simulation_id"])
        except KeyError:
            continue
        if m["status"] in ("queued", "running"):
            continue
        fresh = store.sim_summary(m)["has_results"] and not m.get("results_stale")
        if only_missing and fresh and m["status"] == "done":
            continue
        g = store.get_geometry(m["geometry_id"])
        check = simlib.validate(m, g, store.load_mesh(m["geometry_id"]), library,
                                store.load_closure(m["geometry_id"]))
        if not check["ok_to_run"]:
            raise ValueError("%s cannot run: %s" % (m["name"], "; ".join(check["blocking"])))
        out.append(jobs.submit(m)["id"])
    return out


def with_status(store, doc):
    """The study with each variant's simulation status."""
    doc = json.loads(json.dumps(doc))
    for v in doc["variants"]:
        try:
            m = store.get_simulation(v["simulation_id"])
        except KeyError:
            v.update(status="deleted", has_results=False, stale=False, name=None)
            continue
        s = store.sim_summary(m)
        v.update(status=m["status"], has_results=s["has_results"],
                 stale=bool(m.get("results_stale")), name=m["name"])
    st = [v["status"] for v in doc["variants"]]
    doc["counts"] = {k: st.count(k) for k in sorted(set(st))}
    return doc


def _metrics(metrics):
    return {k: metrics[k] for k in BAND_KEYS + SINGLE_KEYS if k in metrics}


def table(store, doc):
    """Each variant's parameters per source: per receiver, and their mean over receivers
    (arithmetic for times, ratios and STI, energetic for levels)."""
    doc = with_status(store, doc)
    out = []
    for v in doc["variants"]:
        row = {k: v.get(k) for k in ("index", "labels", "simulation_id", "status",
                                      "has_results", "stale", "name")}
        row["sources"] = []
        p = os.path.join(store.results_dir(v["simulation_id"]), "meta.json")
        if v["status"] != "deleted" and os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                meta = json.load(fh)
            m = store.get_simulation(v["simulation_id"])
            names = {x["id"]: x.get("name") or x["id"] for x in m["sources"] + m["receivers"]}
            by_src = {}
            for pair in meta.get("pairs", []):
                by_src.setdefault(pair["source_id"], []).append(pair)
            for sid, pairs in by_src.items():
                row["sources"].append({
                    "source_id": sid, "name": names.get(sid, sid),
                    "mean": mean_parameters([q["metrics"] for q in pairs]),
                    "receivers": [{"receiver_id": q["receiver_id"],
                                   "name": names.get(q["receiver_id"], q["receiver_id"]),
                                   "metrics": _metrics(q["metrics"])} for q in pairs]})
        out.append(row)
    return {"study": {k: doc[k] for k in ("id", "name", "base_simulation_id", "parameters",
                                          "counts")},
            "bands_hz": [125, 250, 500, 1000, 2000, 4000, 8000], "variants": out}


def delete(store, doc, simulations=False):
    """Remove the study; with `simulations`, its variant simulations too (not running ones)."""
    if simulations:
        for v in doc["variants"]:
            try:
                m = store.get_simulation(v["simulation_id"])
            except KeyError:
                continue
            if m["status"] in ("queued", "running"):
                raise ValueError("%s is queued or running: cancel it first" % m["name"])
        for v in doc["variants"]:
            try:
                store.delete_simulation(v["simulation_id"])
            except KeyError:
                pass
    os.remove(_path(store, doc["id"]))
    return {"ok": True}
