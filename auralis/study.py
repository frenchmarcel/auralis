# -*- coding: utf-8 -*-
"""Parametric studies of the public API: one run per value of one or two parameters."""
from __future__ import annotations

import copy
import itertools
import json
import os
import re
import time

import numpy as np

from .results import (BAND_COLUMNS, BAND_KEYS, SINGLE_KEYS, PairResult, Results, _frame,
                      _jsonable, _need_matplotlib, _units, write_csv)
from .room import Material, _bands, resolve_material

KINDS = ("material", "thickness", "flow_resistivity", "scattering", "source_position",
         "receiver_position", "transition")
LAYER_KINDS = ("material", "thickness", "flow_resistivity", "scattering")
POSITION_KINDS = ("source_position", "receiver_position")
AXES = {"x": 0, "y": 1, "z": 2}
# the app's averaging rule over receivers: energetic for levels, arithmetic for the others
ENERGETIC = frozenset(("G_db", "SPL_db", "LJ_db", "STI_signal_db", "SPL_dbz", "SPL_dba",
                       "SPL_dbc"))
FORMAT = "auralis-study"


def line(start, end, n):
    """`n` positions evenly spaced from `start` to `end` (both included), for a position study."""
    a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if a.shape != (3,) or b.shape != (3,) or int(n) < 2:
        raise ValueError("line: two (x, y, z) points and n >= 2")
    return [tuple(float(v) for v in a + (b - a) * t) for t in np.linspace(0.0, 1.0, int(n))]


def grid(origin, u, v, nu, nv):
    """A grid of nu x nv positions: origin + i/(nu-1) u + j/(nv-1) v (u and v are the two edge
    vectors in metres), row by row."""
    o, u, v = (np.asarray(x, dtype=float) for x in (origin, u, v))
    if o.shape != (3,) or u.shape != (3,) or v.shape != (3,) or int(nu) < 1 or int(nv) < 1:
        raise ValueError("grid: an origin, two edge vectors (x, y, z) and two counts >= 1")
    su = np.linspace(0.0, 1.0, int(nu)) if int(nu) > 1 else np.zeros(1)
    sv = np.linspace(0.0, 1.0, int(nv)) if int(nv) > 1 else np.zeros(1)
    return [tuple(float(x) for x in o + a * u + b * v) for b in sv for a in su]


def _fmt(x):
    return ("%.4g" % x) if isinstance(x, float) else str(x)


class Vary:
    """One varied parameter of a study: what changes, and its list of values.

    Build it with a class method: material, thickness, flow_resistivity, scattering,
    source_position, receiver_position or transition. Two Vary of one study make a grid of
    variants (every combination)."""

    def __init__(self, kind, target, values, axis=None):
        if kind not in KINDS:
            raise ValueError("kind must be one of %s" % ", ".join(KINDS))
        values = list(values)
        if not values:
            raise ValueError("%s: give at least one value" % kind)
        self.kind = kind
        self.target = None if target is None else str(target)
        self.axis = axis
        self.values = values

    def __repr__(self):
        return "Vary(%s, %d values)" % (self.label, len(self.values))

    # -- constructors ---------------------------------------------------------
    @classmethod
    def material(cls, layer, materials):
        """The material of a layer: a list of Material objects or library names."""
        return cls("material", layer, [resolve_material(m) for m in materials])

    @classmethod
    def thickness(cls, layer, thickness_mm):
        """The thickness (mm) of the layer's porous material (a Material.porous, or a library
        material with a porous model). Its flow resistivity and air gap are kept."""
        return cls("thickness", layer, [_positive(x, "thickness_mm") for x in thickness_mm])

    @classmethod
    def flow_resistivity(cls, layer, sigma):
        """The flow resistivity (Pa s/m^2) of the layer's porous material; its thickness and
        air gap are kept."""
        return cls("flow_resistivity", layer, [_positive(x, "sigma") for x in sigma])

    @classmethod
    def scattering(cls, layer, values):
        """The scattering coefficient of a layer: one value or 7 octave values each."""
        return cls("scattering", layer, [_bands(v, "scattering") for v in values])

    @classmethod
    def source_position(cls, source, positions=None, x=None, y=None, z=None):
        """The position of a source (by name): full positions [(x, y, z), ...], or the values
        of one coordinate (x=, y= or z=, metres; the others stay). line() and grid() make
        positions."""
        return cls._position("source_position", source, positions, x, y, z)

    @classmethod
    def receiver_position(cls, receiver, positions=None, x=None, y=None, z=None):
        """The position of a receiver (by name), as source_position."""
        return cls._position("receiver_position", receiver, positions, x, y, z)

    @classmethod
    def transition(cls, frequencies_hz):
        """The transition frequency (Hz) between the wave and the geometrical solver
        (advanced mode with the wave solver, or a manifest that runs it)."""
        return cls("transition", None, [_positive(x, "transition frequency") for x in
                                        frequencies_hz])

    @classmethod
    def _position(cls, kind, target, positions, x, y, z):
        given = [(k, v) for k, v in (("x", x), ("y", y), ("z", z)) if v is not None]
        if (positions is None) == (not given) or len(given) > 1:
            raise ValueError("%s: give positions, or the values of one coordinate (x, y or z)"
                             % kind)
        if positions is not None:
            pts = []
            for p in positions:
                a = np.asarray(p, dtype=float).reshape(-1)
                if a.shape != (3,) or not np.all(np.isfinite(a)):
                    raise ValueError("%s: each position is (x, y, z) in metres" % kind)
                pts.append(tuple(float(v) for v in a))
            return cls(kind, target, pts)
        axis, vals = given[0]
        vals = [float(v) for v in np.asarray(vals, dtype=float).reshape(-1)]
        if not np.all(np.isfinite(vals)):
            raise ValueError("%s: finite coordinates" % kind)
        return cls(kind, target, vals, axis=axis)

    # -- descriptions ----------------------------------------------------------
    @property
    def label(self):
        """Short name of the varied parameter, for tables and axes."""
        what = {"material": "material", "thickness": "thickness (mm)",
                "flow_resistivity": "flow resistivity (Pa s/m2)", "scattering": "scattering",
                "transition": "transition (Hz)"}.get(self.kind)
        if self.kind in POSITION_KINDS:
            what = "%s (m)" % self.axis if self.axis else "position"
        return what if self.target is None else "%s %s" % (self.target, what)

    def value_label(self, k):
        """The value k as text."""
        v = self.values[k]
        if self.kind == "material":
            return v.name or "material %d" % (k + 1)
        if self.kind in POSITION_KINDS and self.axis is None:
            return "(%s)" % ", ".join("%.2f" % c for c in v)
        if isinstance(v, list):
            return "[%s]" % ", ".join("%.2f" % c for c in v)
        return _fmt(v)

    def axis_values(self):
        """A numeric axis of the values: the number itself, the distance along the path for
        full positions, the index for materials and per-octave scattering."""
        if self.kind == "material" or any(isinstance(v, list) for v in self.values):
            return np.arange(len(self.values), dtype=float)
        if self.kind in POSITION_KINDS and self.axis is None:
            p = np.asarray(self.values, dtype=float)
            return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        return np.asarray(self.values, dtype=float)

    def axis_label(self):
        """Label of axis_values()."""
        if self.kind == "material":
            return "%s (index)" % self.label
        if self.kind in POSITION_KINDS and self.axis is None:
            return "%s: distance along the positions (m)" % self.target
        return self.label

    def to_dict(self):
        """JSON form (materials by name and absorption)."""
        vals = self.values
        if self.kind == "material":
            vals = [{"name": m.name, "absorption": list(m.absorption)} for m in vals]
        return {"kind": self.kind, "target": self.target, "axis": self.axis,
                "label": self.label, "values": _jsonable(vals),
                "value_labels": [self.value_label(k) for k in range(len(self.values))]}

    @classmethod
    def from_dict(cls, d):
        """A Vary from a study file entry: the text form as a string, or a dict like
        {"layer": "walls", "material": ["a", "b"]}, {"layer": "ceiling", "thickness": [25, 50]},
        {"receiver": "R1", "x": [1, 2]}, {"source": "S1", "positions": [[1, 2, 1.5], ...]} or
        {"transition": [250, 500]}. Materials may be library names or material dicts."""
        if isinstance(d, str):
            return cls.parse(d)
        if not isinstance(d, dict):
            raise ValueError("a vary entry is a string or an object, not %r" % (d,))
        d = dict(d)
        if "transition" in d:
            return cls.transition(_listed(d.pop("transition"), "transition"))
        heads = [k for k in ("layer", "source", "receiver") if k in d]
        if len(heads) != 1 or len(d) != 2:
            raise ValueError("vary entry %r: one of layer, source, receiver or transition, and "
                             "one field" % (d,))
        key = heads[0]
        target = d.pop(key)
        field, vals = next(iter(d.items()))
        field = str(field).lower()
        if key == "layer":
            make = {"material": cls.material, "materials": cls.material,
                    "thickness": cls.thickness, "thickness_mm": cls.thickness,
                    "sigma": cls.flow_resistivity, "flow_resistivity": cls.flow_resistivity,
                    "scattering": cls.scattering}.get(field)
            if make is None:
                raise ValueError("layer field %r: material, thickness, sigma or scattering"
                                 % field)
            return make(target, _listed(vals, field, numbers=make is not cls.material))
        make = cls.source_position if key == "source" else cls.receiver_position
        if field in AXES:
            return make(target, **{field: _listed(vals, field)})
        if field == "positions":
            return make(target, positions=vals)
        raise ValueError("%s field %r: x, y, z or positions" % (key, field))

    # -- text form (the command line) -------------------------------------------
    @classmethod
    def parse(cls, text):
        """A Vary from its text form, as the command line takes it:

        layer=NAME:material=a,b,c     layer=NAME:thickness=25,50,100 (mm)
        layer=NAME:sigma=5000,20000   layer=NAME:scattering=0.1,0.5
        source=NAME:x=1,1.5,2         receiver=NAME:positions=1,2,1.2;3,2,1.2
        transition=250,500,1000

        A number list may be a range START..STOP/N (N values, both ends included)."""
        text = str(text).strip()
        head, _, rest = text.partition(":")
        key, _, target = head.partition("=")
        key = key.strip().lower()
        if key == "transition":
            if rest:
                raise ValueError("transition=F1,F2,... takes no target")
            return cls.transition(_numbers(target, "transition"))
        if key not in ("layer", "source", "receiver") or not target or "=" not in rest:
            raise ValueError("--vary %r: expected layer=NAME:FIELD=VALUES, source=NAME:FIELD="
                             "VALUES, receiver=NAME:FIELD=VALUES or transition=VALUES" % text)
        field, _, vals = rest.partition("=")
        field = field.strip().lower()
        if key == "layer":
            if field in ("material", "materials"):
                names = [v.strip() for v in vals.split(",") if v.strip()]
                return cls.material(target, names)
            if field in ("thickness", "thickness_mm"):
                return cls.thickness(target, _numbers(vals, field))
            if field in ("sigma", "flow_resistivity"):
                return cls.flow_resistivity(target, _numbers(vals, field))
            if field == "scattering":
                return cls.scattering(target, _numbers(vals, field))
            raise ValueError("layer field %r: material, thickness, sigma or scattering" % field)
        make = cls.source_position if key == "source" else cls.receiver_position
        if field in AXES:
            return make(target, **{field: _numbers(vals, field)})
        if field == "positions":
            pts = [_numbers(p, "positions") for p in vals.split(";") if p.strip()]
            return make(target, positions=pts)
        raise ValueError("%s field %r: x, y, z or positions" % (key, field))


def _positive(x, what):
    x = float(x)
    if not np.isfinite(x) or x <= 0:
        raise ValueError("%s: positive values" % what)
    return x


def _listed(vals, what, numbers=True):
    """A list from a study file: a list, or the text form ("1,2,3" or "1..3/5")."""
    if isinstance(vals, str):
        return _numbers(vals, what) if numbers else [v.strip() for v in vals.split(",")
                                                     if v.strip()]
    if not isinstance(vals, (list, tuple)):
        raise ValueError("%s: a list of values" % what)
    return list(vals)


def _numbers(text, what):
    """Comma-separated numbers, or a range START..STOP/N."""
    text = str(text).strip()
    m = re.fullmatch(r"\s*([-+0-9.eE]+)\s*\.\.\s*([-+0-9.eE]+)\s*/\s*(\d+)\s*", text)
    try:
        if m:
            n = int(m.group(3))
            if n < 2:
                raise ValueError
            return [float(x) for x in np.linspace(float(m.group(1)), float(m.group(2)), n)]
        out = [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise ValueError("%s: numbers separated by commas, or START..STOP/N (got %r)"
                         % (what, text))
    if not out:
        raise ValueError("%s: no value" % what)
    return out


# -- variants of a simulation ----------------------------------------------------
def _clone(sim):
    """A copy of a Simulation that variants can change without touching the original."""
    out = copy.copy(sim)
    out.room = copy.copy(sim.room)
    out.room._materials = dict(sim.room._materials)
    out.settings = dict(sim.settings)
    out.engine_overrides = dict(sim.engine_overrides)
    out.sources = [copy.copy(s) for s in sim.sources]
    out.receivers = [copy.copy(r) for r in sim.receivers]
    if sim._raw is not None:
        out._raw = dict(sim._raw, engine=dict(sim._raw["engine"]))
    return out


def _porous_with(mat, layer, **change):
    phys = mat.physical or {}
    if phys.get("type") != "porous":
        raise ValueError("layer '%s': its material %r has no porous model; give it a "
                         "Material.porous(...) or a library material with a porous model"
                         % (layer, mat.name))
    p = dict(model=phys.get("model", "miki"), sigma=phys["sigma"],
             thickness_mm=phys["thickness_mm"], air_gap_mm=phys.get("air_gap_mm", 0.0))
    p.update(change)
    sc = mat.scattering
    name = "%s, %g mm, %g Pa s/m2" % (p["model"], p["thickness_mm"], p["sigma"])
    return Material.porous(p["sigma"], p["thickness_mm"], p["air_gap_mm"], model=p["model"],
                           scattering=sc, name=name)


def _apply(sim, vary, value):
    """Set one non-position value on a cloned simulation."""
    if vary.kind in LAYER_KINDS:
        layer = vary.target
        if layer not in sim.room.layer_names:
            raise ValueError("no layer '%s' (layers: %s)"
                             % (layer, ", ".join(sim.room.layer_names)))
        if vary.kind == "material":
            sim.room.set_material(layer, value)
            return
        mat = sim.room._materials.get(layer)
        if mat is None:
            raise ValueError("layer '%s' has no material to vary" % layer)
        if vary.kind == "scattering":
            m = copy.copy(mat)
            m.scattering = value
            if mat._manifest is not None:
                m._manifest = dict(mat._manifest, scattering=value)
            sim.room._materials[layer] = m
        elif vary.kind == "thickness":
            sim.room._materials[layer] = _porous_with(mat, layer, thickness_mm=value)
        else:
            sim.room._materials[layer] = _porous_with(mat, layer, sigma=value)
    elif vary.kind == "transition":
        if sim._raw is not None:
            sim._raw["engine"]["fdtd_fcross"] = float(value)
        else:
            sim.settings["transition_hz"] = float(value)


def _check_transition(sim):
    from .engine import presets
    if sim._raw is not None:
        if not sim.config.fdtd:
            raise ValueError("a transition study needs the wave solver: this manifest does not "
                             "run it (engine fdtd)")
        return
    if sim.settings["mode"] != "advanced" or not presets.uses_wave(sim.settings):
        raise ValueError("the transition frequency is an advanced setting of the wave solver: "
                         "use mode='advanced' with solvers 'both' or 'wave'")


def _point_of(sim, kind, name):
    items = sim.sources if kind == "source_position" else sim.receivers
    for x in items:
        if x.name == name:
            return x
    raise ValueError("no %s named '%s' (%s)" % (kind.split("_")[0], name,
                                               ", ".join(x.name for x in items)))


def _moved(point, specs):
    """The position of `point` after the position values `specs` [(vary, value), ...]."""
    pos = np.array(point.position, dtype=float)
    for vary, value in specs:
        if vary.axis is None:
            pos = np.asarray(value, dtype=float).copy()
        else:
            pos[AXES[vary.axis]] = float(value)
    return pos


class Study:
    """A parametric study: the simulation run once for every value of one or two parameters.

    simulation: an auralis.Simulation (built in Python or from a manifest). vary: a Vary, or a
    list of one or two (two make a grid: every combination). batch_positions: when only
    positions differ between variants, run them as one simulation with every position (the
    wave solver then runs once per source, or once per receiver probe by reciprocity, for all
    of them); False runs each variant on its own.

    Variants that share the geometry reuse the engine's caches (edges and surface sizes; the
    voxel grid, conformal corrections and calibration of the wave solver when the cell size is
    the same). StudyResults.reuse reports what was reused."""

    def __init__(self, simulation, vary, name=None, batch_positions=True):
        from .simulation import Simulation
        if not isinstance(simulation, Simulation):
            raise TypeError("simulation must be an auralis.Simulation")
        if simulation._app is not None:
            raise ValueError("a web-app simulation runs its study in the app (Parametric "
                             "study), or build it with Simulation.from_manifest")
        varies = [vary] if isinstance(vary, Vary) else list(vary)
        if not 1 <= len(varies) <= 2 or not all(isinstance(v, Vary) for v in varies):
            raise ValueError("vary: one Vary, or a list of one or two")
        seen = set()
        for v in varies:
            key = (v.kind if v.kind not in POSITION_KINDS else "position:" + v.kind, v.target,
                   v.axis)
            if key in seen:
                raise ValueError("two Vary set the same thing (%s)" % v.label)
            seen.add(key)
            # a thickness and a flow resistivity of one layer make a grid; a material list
            # would replace the porous layer they change
            kinds = {k for k, t, _a in seen if t == v.target}
            if "material" in kinds and kinds & {"thickness", "flow_resistivity"}:
                raise ValueError("layer '%s': its material list and its porous model cannot "
                                 "both vary" % v.target)
            if v.kind in LAYER_KINDS and v.target not in simulation.room.layer_names:
                raise ValueError("no layer '%s' (layers: %s)"
                                 % (v.target, ", ".join(simulation.room.layer_names)))
            if v.kind in POSITION_KINDS:
                p = _point_of(simulation, v.kind, v.target)
                if v.kind == "source_position" and p.position_low is not None:
                    raise ValueError("source '%s' has a separate position_low: its position "
                                     "cannot vary" % p.name)
            if v.kind == "transition":
                _check_transition(simulation)
            if v.kind in ("thickness", "flow_resistivity"):
                _porous_with(simulation.room._materials.get(v.target) or Material(0.0),
                             v.target, **({"thickness_mm": v.values[0]}
                                          if v.kind == "thickness" else {"sigma": v.values[0]}))
        for a, b in itertools.combinations(varies, 2):
            if (a.kind in POSITION_KINDS and a.kind == b.kind and a.target == b.target
                    and (a.axis is None or b.axis is None)):
                raise ValueError("%s: full positions and a coordinate cannot both vary"
                                 % a.target)
        if len({v.label for v in varies}) < len(varies):
            raise ValueError("two varied parameters are both named '%s': give the source and "
                             "the receiver different names" % varies[0].label)
        self.simulation = simulation
        self.vary = varies
        self.name = name or "%s study" % simulation.room.name
        self.batch_positions = bool(batch_positions)

    def __repr__(self):
        return "Study(%r, %s, %d variants)" % (self.name, " x ".join(v.label for v in self.vary),
                                               len(self.variants))

    @property
    def variants(self):
        """Index tuples of the variants (one index per Vary), in run order."""
        return list(itertools.product(*[range(len(v.values)) for v in self.vary]))

    def variant_labels(self, idx):
        """{Vary label: value text} of a variant."""
        return {v.label: v.value_label(k) for v, k in zip(self.vary, idx)}

    def variant_simulation(self, idx):
        """The Simulation of one variant on its own (positions moved in place)."""
        sim = _clone(self.simulation)
        pos = {}
        for v, k in zip(self.vary, idx):
            if v.kind in POSITION_KINDS:
                pos.setdefault((v.kind, v.target), []).append((v, v.values[k]))
            else:
                _apply(sim, v, v.values[k])
        for (kind, name), specs in pos.items():
            pt = _point_of(sim, kind, name)
            pt.position = _moved(pt, specs)
        return sim

    def estimate(self, gpu=None):
        """Rough run time of the whole study (s): the sum of Simulation.estimate over the
        variants, without the reuse (an upper bound). {"total_s", "variants": [...]}"""
        per = [self.variant_simulation(idx).estimate(gpu=gpu)["total_s"]
               for idx in self.variants]
        return {"total_s": round(float(sum(per)), 1), "variants": per}

    # -- run --------------------------------------------------------------------
    def run(self, progress=True):
        """Run every variant and return the StudyResults."""
        from .engine import cachestats
        from .simulation import _reporter
        t0 = time.time()
        report = _reporter(progress)
        before_all = cachestats.snapshot()
        has_pos = any(v.kind in POSITION_KINDS for v in self.vary)
        groups = {}
        for idx in self.variants:
            key = tuple(k if v.kind not in POSITION_KINDS else None
                        for v, k in zip(self.vary, idx))
            groups.setdefault(key if (self.batch_positions and has_pos) else idx, []).append(idx)
        per_variant, runs = {}, []
        n_var, n_runs = len(self.variants), len(groups)
        done = 0
        for k, members in enumerate(groups.values()):
            before = cachestats.snapshot()
            label = ("run %d of %d" % (k + 1, n_runs) if len(members) == 1 else
                     "run %d of %d (%d variants, positions batched)"
                     % (k + 1, n_runs, len(members)))

            def cb(frac, stage, _d=done, _n=len(members), _l=label):
                report((_d + float(frac) * _n) / n_var, "%s: %s" % (_l, stage))
            shown = {lab: val for (lab, val), v in zip(self.variant_labels(members[0]).items(),
                                                       self.vary)
                     if len(members) == 1 or v.kind not in POSITION_KINDS}
            text = "; ".join("%s = %s" % kv for kv in shown.items())
            report(done / n_var, label + (" (%s)" % text if text else ""))
            if len(members) == 1:
                res = self.variant_simulation(members[0]).run(progress=cb)
                per_variant[members[0]] = res
            else:
                sim, mapping = self._batched(members)
                res = sim.run(progress=cb)
                for idx in members:
                    per_variant[idx] = _split(res, mapping[idx])
            runs.append({"variants": len(members), "pairs": len(res.pairs),
                         "duration_s": res.meta.get("duration_s"),
                         "caches": cachestats.since(before)})
            done += len(members)
        report(1.0, "study done: %d variants in %d runs" % (n_var, len(runs)))
        reuse = {"variants": n_var, "runs": len(runs),
                 "batched_positions": bool(self.batch_positions and has_pos),
                 "caches": cachestats.since(before_all), "per_run": runs}
        out = StudyResults(self, [per_variant[idx] for idx in self.variants], reuse,
                           duration_s=round(time.time() - t0, 1))
        print("[Auralis] %s" % out.reuse_summary(), flush=True)
        return out

    def _batched(self, members):
        """One simulation holding every position of `members` (which differ only in
        positions), and per variant its {batched name: original name} of sources and
        receivers."""
        sim = self.variant_simulation(members[0])
        varied = {}
        for v in self.vary:
            if v.kind in POSITION_KINDS:
                varied.setdefault((v.kind, v.target), [])
        taken = {x.name for x in sim.sources + sim.receivers}
        copies = {}                       # (kind, name, position) -> copy
        per = {}
        for idx in members:
            specs = {}
            for v, k in zip(self.vary, idx):
                if v.kind in POSITION_KINDS:
                    specs.setdefault((v.kind, v.target), []).append((v, v.values[k]))
            names = {}
            for (kind, name), sp in specs.items():
                base = _point_of(self.simulation, kind, name)
                pos = _moved(base, sp)
                ck = (kind, name, tuple(np.round(pos, 9)))
                if ck not in copies:
                    c = copy.copy(base)
                    c.position = pos
                    n, j = "%s@%d" % (name, len(varied[(kind, name)]) + 1), 1
                    while n in taken:
                        j += 1
                        n = "%s@%d.%d" % (name, len(varied[(kind, name)]) + 1, j)
                    taken.add(n)
                    c.name = c.id = n
                    copies[ck] = c
                    varied[(kind, name)].append(c)
                names[copies[ck].name] = name
            per[idx] = names
        # the copies take the place of their original, so pairs keep the simulation's order
        sim.sources = [c for s in sim.sources
                       for c in varied.get(("source_position", s.name), [s])]
        sim.receivers = [c for r in sim.receivers
                         for c in varied.get(("receiver_position", r.name), [r])]
        base_pairs = None if self.simulation.pairs is None else set(self.simulation.pairs)
        pairs, mapping = [], {}
        for idx in members:
            names = per[idx]
            own = {(k, o): n for (k, o), cs in varied.items() for n in names
                   if names[n] == o and n in {c.name for c in cs}}
            srcs = [own.get(("source_position", s.name), s.name) for s in self.simulation.sources]
            rcvs = [own.get(("receiver_position", r.name), r.name)
                    for r in self.simulation.receivers]
            m = {}
            for s in srcs:
                for r in rcvs:
                    orig = (names.get(s, s), names.get(r, r))
                    if base_pairs is not None and orig not in base_pairs:
                        continue
                    m[(s, r)] = orig
                    if (s, r) not in pairs:
                        pairs.append((s, r))
            mapping[idx] = m
        sim.pairs = pairs
        return sim, mapping


def _split(res, mapping):
    """The Results of one variant out of a batched run, with the original names."""
    pairs = []
    for (s, r), (so, ro) in mapping.items():
        p = copy.copy(res[s, r])
        p.source, p.receiver, p.source_id, p.receiver_id = so, ro, so, ro
        pairs.append(p)
    return Results(pairs, dict(res.meta, batched=True))


def mean_parameters(pairs):
    """Mean of the parameters of several pairs (receivers): arithmetic for times, ratios and
    STI, energetic for levels in dB (the app's rule); None where no pair has a value."""
    out = {}
    params = [p.parameters if isinstance(p, PairResult) else p for p in pairs]
    for k in BAND_KEYS + SINGLE_KEYS:
        vals = [q.get(k) for q in params if q.get(k) is not None]
        if not vals or isinstance(vals[0], str):
            continue                        # labels (the STI band) follow the mean STI below
        if isinstance(vals[0], (list, tuple)):
            out[k] = [_mean([v[i] for v in vals], k in ENERGETIC) for i in range(len(vals[0]))]
        else:
            out[k] = _mean(vals, k in ENERGETIC)
    if out.get("STI") is not None and "STI_band" in SINGLE_KEYS:
        from .engine.speech import qualification_band
        out["STI_band"] = qualification_band(out["STI"])
    return out


def _mean(values, energetic):
    v = [float(x) for x in values if x is not None and np.isfinite(float(x))]
    if not v:
        return None
    if energetic:
        return float(10.0 * np.log10(np.mean(10.0 ** (np.asarray(v) / 10.0))))
    return float(np.mean(v))


class StudyResults:
    """The results of a study: one auralis.Results per variant, in Study.variants order.

    study: the Study (None after load). vary: its Vary list. variants: index tuples.
    results: Results per variant. reuse: what the engine reused ({"runs", "variants",
    "batched_positions", "caches": {cache: {"hit", "miss"}}, "per_run"})."""

    def __init__(self, study, results, reuse, duration_s=None, vary=None, variants=None,
                 name=None):
        self.study = study
        self.vary = list(vary if vary is not None else study.vary)
        self.variants = list(variants if variants is not None else study.variants)
        self.results = list(results)
        self.reuse = reuse
        self.duration_s = duration_s
        self.name = name or (study.name if study is not None else "study")

    def __repr__(self):
        return "StudyResults(%r, %d variants)" % (self.name, len(self.variants))

    def __len__(self):
        return len(self.variants)

    def __getitem__(self, k):
        """The Results of variant k (its position in variants, or its index tuple)."""
        if isinstance(k, tuple):
            k = self.variants.index(k)
        return self.results[k]

    def labels(self, k):
        """{Vary label: value text} of variant k."""
        return {v.label: v.value_label(i) for v, i in zip(self.vary, self.variants[k])}

    def reuse_summary(self):
        """One line on the runs and the reused caches."""
        r = self.reuse
        names = {"scene": "edges and surface sizes", "voxels": "voxel grid",
                 "conformal": "conformal corrections", "calibration": "free-field calibration",
                 "wall_fit": "wall fits"}
        parts = ["%s %d of %d" % (names.get(c, c), d["hit"], d["hit"] + d["miss"])
                 for c, d in sorted(r["caches"].items())]
        return ("study: %d variants in %d run%s%s; reused: %s" % (
            r["variants"], r["runs"], "" if r["runs"] == 1 else "s",
            " (positions batched)" if r["batched_positions"] else "",
            ", ".join(parts) if parts else "nothing (no cached stage ran)"))

    # -- values -------------------------------------------------------------------
    def _pairs(self, k, source, receiver):
        pairs = self.results[k].pairs
        if source is not None:
            pairs = [p for p in pairs if source in (p.source, p.source_id)]
        if receiver not in (None, "mean"):
            pairs = [p for p in pairs if receiver in (p.receiver, p.receiver_id)]
        if not pairs:
            raise KeyError("variant %d has no pair for source %r and receiver %r"
                           % (k, source, receiver))
        return pairs

    def parameters(self, k, source=None, receiver="mean"):
        """Parameters of variant k: of one receiver, or their mean over receivers (and over
        sources when source is None)."""
        pairs = self._pairs(k, source, receiver)
        if len(pairs) == 1:
            return pairs[0].parameters
        return mean_parameters(pairs)

    def values(self, parameter, source=None, receiver="mean"):
        """A parameter per variant: an array (variants, 7 octaves) for a per-octave parameter,
        (variants,) for a single number (STI, SPL_dba ...); NaN where undefined."""
        rows = []
        for k in range(len(self.variants)):
            v = self.parameters(k, source, receiver).get(parameter)
            if isinstance(v, str):
                raise ValueError("%s is a label, not a number: use values('STI')" % parameter)
            if isinstance(v, (list, tuple)):
                rows.append([np.nan if x is None else float(x) for x in v])
            else:
                rows.append(np.nan if v is None else float(v))
        return np.asarray(rows, dtype=float)

    def table(self, parameters=None, receivers="all"):
        """One row per variant, source, receiver and parameter, one column per octave (or
        "value" for a single number), plus a column per varied parameter. receivers: "all"
        (each receiver, then their mean), "mean" (the mean only) or "each". A pandas
        DataFrame when pandas is installed, else a list of dicts."""
        return _frame(self._rows(parameters, receivers))

    def _rows(self, parameters=None, receivers="all"):
        from .results import _param_rows
        if receivers not in ("all", "mean", "each"):
            raise ValueError("receivers: 'all', 'mean' or 'each'")
        rows = []
        for k in range(len(self.variants)):
            head = dict({"variant": k + 1}, **self.labels(k))
            srcs = []
            for p in self.results[k].pairs:
                if p.source not in srcs:
                    srcs.append(p.source)
            for s in srcs:
                pairs = [p for p in self.results[k].pairs if p.source == s]
                if receivers in ("all", "each"):
                    for p in pairs:
                        rows += _param_rows(p.parameters, parameters,
                                            dict(head, source=s, receiver=p.receiver))
                if receivers in ("all", "mean") and (len(pairs) > 1 or receivers == "mean"):
                    rows += _param_rows(mean_parameters(pairs), parameters,
                                        dict(head, source=s, receiver="mean"))
        return rows

    # -- plots and files --------------------------------------------------------------
    def plot(self, parameter="T30", bands=None, source=None, receiver="mean", ax=None):
        """A parameter against the varied value. One Vary: one line per octave band (bands:
        labels like "500" or "1k", default all; a single number has one line). Two Vary: the
        first on the x axis, one line per value of the second, at one band (default 1k).
        Needs matplotlib; returns the axes."""
        plt = _need_matplotlib()
        if ax is None:
            _fig, ax = plt.subplots()
        y = self.values(parameter, source, receiver)
        units = _units()
        v0 = self.vary[0]
        x = v0.axis_values()
        cols = list(BAND_COLUMNS)
        if len(self.vary) == 1:
            if y.ndim == 1:
                ax.plot(x, y, marker="o")
            else:
                for b in (bands or cols):
                    ax.plot(x, y[:, cols.index(str(b))], marker="o", label="%s Hz" % b)
                ax.legend(fontsize="small", title="octave")
        else:
            v1 = self.vary[1]
            n0, n1 = len(v0.values), len(v1.values)
            band = (bands[0] if isinstance(bands, (list, tuple)) else bands) or "1k"
            yy = y.reshape(n0, n1, -1)
            for j in range(n1):
                col = yy[:, j, 0] if y.ndim == 1 else yy[:, j, cols.index(str(band))]
                ax.plot(x, col, marker="o", label=v1.value_label(j))
            ax.legend(fontsize="small", title=v1.label)
            if y.ndim > 1:
                ax.set_title("%s at %s Hz" % (parameter, band))
        if v0.kind == "material":
            ax.set_xticks(x)
            ax.set_xticklabels([v0.value_label(k) for k in range(len(v0.values))],
                               rotation=20, ha="right", fontsize="small")
            ax.set_xlabel(v0.label)
        else:
            ax.set_xlabel(v0.axis_label())
        ax.set_ylabel(parameter + (" (%s)" % units[parameter] if units.get(parameter) else ""))
        ax.grid(alpha=0.3)
        return ax

    def to_dict(self):
        """JSON form: the varied parameters, each variant's labels and mean parameters, and
        the reuse report."""
        out = []
        for k, idx in enumerate(self.variants):
            out.append({"index": list(idx), "labels": self.labels(k),
                        "mean": mean_parameters(self.results[k].pairs)})
        return {"format": FORMAT, "version": 1, "name": self.name,
                "vary": [v.to_dict() for v in self.vary], "variants": out,
                "reuse": self.reuse, "duration_s": self.duration_s}

    def save(self, folder, wav=False):
        """Write study.json, study.csv (every row of table()) and each variant's Results in
        variant_NN/ (results.json, parameters.csv; WAV files with wav=True)."""
        os.makedirs(folder, exist_ok=True)
        doc = self.to_dict()
        for k, res in enumerate(self.results):
            sub = "variant_%02d" % (k + 1)
            res.save(os.path.join(folder, sub), wav=wav)
            doc["variants"][k]["folder"] = sub
        with open(os.path.join(folder, "study.json"), "w", encoding="utf-8") as fh:
            json.dump(_jsonable(doc), fh, indent=1)
        write_csv(os.path.join(folder, "study.csv"), self._rows())
        return folder

    @classmethod
    def load(cls, folder):
        """A study written by save()."""
        with open(os.path.join(folder, "study.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("format") != FORMAT:
            raise ValueError("%s is not an Auralis study folder" % folder)
        vary = []
        for d in doc["vary"]:
            vals = d["values"]
            if d["kind"] == "material":
                vals = [Material(m["absorption"], name=m["name"]) for m in vals]
            elif d["kind"] in POSITION_KINDS and d["axis"] is None:
                vals = [tuple(p) for p in vals]
            vary.append(Vary(d["kind"], d["target"], vals, axis=d["axis"]))
        results = [Results.load(os.path.join(folder, v["folder"])) for v in doc["variants"]]
        return cls(None, results, doc.get("reuse"), doc.get("duration_s"), vary=vary,
                   variants=[tuple(v["index"]) for v in doc["variants"]], name=doc.get("name"))
