# -*- coding: utf-8 -*-
"""Scene manifest -> engine objects, shared by the BRAS harnesses and the web app."""
from __future__ import annotations

import os

import numpy as np

from ..io.obj import read_obj
from . import materials as mat_lib
from . import matinfer
from . import poromat
from .geometry import SceneData
from .pipeline import BakeConfig


def _bands7(v, default):
    if v is None:
        return np.full(mat_lib.N_BANDS, float(default), dtype=np.float32)
    a = np.asarray(v, dtype=np.float32)
    if a.ndim == 0:
        return np.full(mat_lib.N_BANDS, float(a), dtype=np.float32)
    if len(a) != mat_lib.N_BANDS:
        raise ValueError("expected %d bands, got %d"
                         % (mat_lib.N_BANDS, len(a)))
    return a


def build_materials(mspec: dict):
    """Engine materials of a manifest: (list of material dicts, names, index by name)."""
    mats, names, index = [], [], {}
    for name, m in mspec.items():
        d = {"scattering": _bands7(m.get("scattering"), 0.15),
             "transmission": _bands7(m.get("transmission"), 0.0)}
        if "absorption_full" in m:
            af = m["absorption_full"]
            d["alpha_full"] = (np.asarray(af["f"], np.float64),
                               np.asarray(af["alpha"], np.float64))
        if "phys" in m:
            spec = poromat.normalize_spec(dict(m["phys"]))
            for flag in ("anchor_alpha", "inferred"):
                if m["phys"].get(flag):
                    spec = dict(spec, **{flag: True})
            if "absorption" in m:
                # Explicit alphas (BRAS fitted, for example) serve the geometric band. The
                # physical spec serves the wave band (complex admittance or resonant wall).
                d["absorption"] = _bands7(m["absorption"], 0.1)
            else:
                d["absorption"] = poromat.alpha_bands(spec).astype(
                    np.float32)
            d["phys"] = spec
        elif "absorption" in m:
            d["absorption"] = _bands7(m["absorption"], 0.1)
        else:
            raise ValueError("material '%s': neither 'absorption' nor "
                             "'phys'" % name)
        index[name] = len(mats)
        mats.append(d)
        names.append(name)
    return mats, names, index


def load_obj(path: str, mat_index: dict):
    """Read an OBJ as (tri_verts (n, 3, 3), tri_mat (n,)).

    Every usemtl must be in mat_index. Faces before the first usemtl get material 0."""
    v, f, layer = read_obj(path)
    unknown = sorted({n for n in layer if n is not None and n not in mat_index})
    if unknown:
        raise ValueError("usemtl '%s' not in the manifest (known: %s)"
                         % (unknown[0], ", ".join(sorted(mat_index))))
    n_none = sum(1 for n in layer if n is None)
    if n_none and len(mat_index) > 1:
        print("[Auralis] WARNING: %d faces of %s come before any usemtl: "
              "material 0 assigned." % (n_none, os.path.basename(path)))
    tmat = [0 if n is None else mat_index[n] for n in layer]
    return v[f], np.asarray(tmat, dtype=np.int32)


def apply_surface_materials(tri_mat, entries, mat_index):
    """Apply per-triangle material overrides.

    entries is [{"material": manifest material name, "triangles": [triangle indices]}].
    A triangle may be overridden only once."""
    tm = np.array(tri_mat, dtype=np.int32, copy=True)
    seen = np.zeros(len(tm), dtype=bool)
    for k, e in enumerate(entries):
        name = e.get("material")
        if name not in mat_index:
            raise ValueError("surface_materials[%d]: material '%s' not in the manifest"
                             % (k, name))
        idx = np.asarray(e.get("triangles", []), dtype=np.int64).reshape(-1)
        if idx.size == 0:
            raise ValueError("surface_materials[%d]: no triangle" % k)
        if idx.min() < 0 or idx.max() >= len(tm):
            raise ValueError("surface_materials[%d]: triangle index out of range (0-%d)"
                             % (k, len(tm) - 1))
        if seen[idx].any() or len(np.unique(idx)) != len(idx):
            raise ValueError("surface_materials[%d]: a triangle is assigned twice" % k)
        seen[idx] = True
        tm[idx] = mat_index[name]
    return tm


def build_scene(man: dict, base_dir: str):
    """Build the SceneData of a manifest.

    The geometry comes from 'obj' or inline 'triangles', then the optional per-triangle
    overrides of 'surface_materials' are applied. base_dir resolves the OBJ path."""
    mats, names, index = build_materials(man["materials"])
    geo = man["geometry"]
    if "obj" in geo:
        tv, tm = load_obj(os.path.join(base_dir, geo["obj"]), index)
    else:
        tv = np.ascontiguousarray(np.asarray(geo["triangles"],
                                             dtype=np.float64))
        tm = np.asarray(geo.get("tri_mat", [0] * len(tv)),
                        dtype=np.int32)
    if tv.ndim != 3 or tv.shape[1:] != (3, 3):
        raise ValueError("triangles: expected shape (n, 3, 3)")
    if geo.get("surface_materials"):
        tm = apply_surface_materials(tm, geo["surface_materials"], index)
    a, s, t = mat_lib.build_tables(mats)
    sc = SceneData(tri_verts=tv, tri_mat=tm, absorption=a,
                    scattering=s, transmission=t,
                    mat_phys=[m.get("phys") for m in mats],
                    mat_names=names)
    # Full absorption curves (BRAS third octaves, 20 Hz to 20 kHz) give the wave band its
    # alpha below the first octave instead of a flat clamp.
    sc.mat_alpha_full = [m.get("alpha_full") for m in mats]
    if man.get("engine", {}).get("infer_materials", BakeConfig.infer_materials):
        infer_physics(sc)
    return sc


_TOLD = set()


def infer_physics(sc: SceneData) -> list:
    """Give every alpha-only material the physical model that reproduces its alpha.

    The model (matinfer) serves the wave band and the complex reflections. Materials with
    their own physical description are left alone. Each decision is printed once per
    process."""
    phys = list(sc.mat_phys or [None] * sc.n_mats)
    full = getattr(sc, "mat_alpha_full", None) or [None] * sc.n_mats
    out = []
    for i in range(sc.n_mats):
        if phys[i]:
            out.append(None)
            continue
        c, a = matinfer.octave_targets(sc.absorption[i], full[i])
        res = matinfer.infer(a, c)
        line = "[Auralis] material '%s': %s" % (sc.mat_names[i], matinfer.describe(res))
        if line not in _TOLD:              # the same scene is often built several times
            _TOLD.add(line)
            print(line)
        if res["family"] is not None:
            phys[i] = dict(res["spec"], inferred=True)
        out.append(res)
    sc.mat_phys = phys
    return out


def build_config(man: dict) -> BakeConfig:
    """Build the BakeConfig of a manifest: fs, duration and the engine.* fields.

    The output is never normalized, so levels stay comparable across pairs."""
    cfg = BakeConfig(normalize=False)
    cfg.fs = int(man.get("fs", cfg.fs))
    if man.get("duration"):
        cfg.max_time = float(man["duration"])
    eng = man.get("engine", {})
    for key, val in eng.items():
        if not hasattr(cfg, key):
            raise ValueError("engine.%s: unknown BakeConfig field" % key)
        setattr(cfg, key, type(getattr(cfg, key))(val)
                if getattr(cfg, key) is not None else val)
    cfg.normalize = False          # levels comparable across pairs
    return cfg
