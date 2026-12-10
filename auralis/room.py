# -*- coding: utf-8 -*-
"""Rooms and materials of the public API: a triangle mesh with named layers."""
from __future__ import annotations

import json
import os

import numpy as np

BANDS_HZ = (125, 250, 500, 1000, 2000, 4000, 8000)
ALPHA_MAX = 0.95          # the app's material library caps alpha here (no surface absorbs all)

_NOTED = set()


def _note_once(key, text):
    if key not in _NOTED:
        _NOTED.add(key)
        print("[Auralis] " + text, flush=True)


def _bands(v, what, lo=0.0, hi=1.0):
    """One value or 7 octave values (125 Hz - 8 kHz), checked within [lo, hi]."""
    a = np.asarray(v, dtype=float)
    if a.ndim == 0:
        vals = float(a)
    elif a.shape == (len(BANDS_HZ),):
        vals = [float(x) for x in a]
    else:
        raise ValueError("%s: one value or %d octave values (125 Hz - 8 kHz), got shape %s"
                         % (what, len(BANDS_HZ), a.shape))
    arr = np.atleast_1d(np.asarray(vals, dtype=float))
    if not np.all(np.isfinite(arr)) or (arr < lo).any() or (arr > hi).any():
        raise ValueError("%s must be finite and within [%g, %g]" % (what, lo, hi))
    return vals


def _field(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class Material:
    """Acoustic material of a layer, per octave band 125 Hz - 8 kHz.

    absorption: 7 random-incidence alphas (or one value for all bands), 0-1.
    scattering: one value or 7 values, 0-1 (share of the reflected energy scattered).
    transmission: one value or 7 values, 0-1 (share of the energy passing through).
    absorption_63: optional alpha at 63 Hz, used by the wave solver only.
    physical: optional physical model in the material library's format (for example
    {"type": "porous", "model": "miki", "sigma": ..., "thickness_mm": ..., "air_gap_mm": ...});
    the wave solver and the complex reflections use it, the rays keep `absorption`.
    absorption_thirds: optional {"f", "alpha"} third-octave table behind `absorption`; the
    wave solver follows it instead of the octaves.
    A material given by alpha only gets the physical model that reproduces its alphas in the
    wave solver (the engine's material inference)."""

    def __init__(self, absorption, scattering=0.1, transmission=0.0, name=None,
                 absorption_63=None, physical=None, absorption_thirds=None):
        a = _bands(absorption, "absorption")
        self.absorption = [a] * len(BANDS_HZ) if isinstance(a, float) else a
        self.scattering = _bands(scattering, "scattering")
        self.transmission = _bands(transmission, "transmission")
        self.name = name
        self.absorption_63 = None if absorption_63 is None else float(absorption_63)
        self.physical = dict(physical) if physical else None
        self.absorption_thirds = ({"f": [float(x) for x in absorption_thirds["f"]],
                                   "alpha": [float(x) for x in absorption_thirds["alpha"]]}
                                  if absorption_thirds else None)
        self._manifest = None          # an engine manifest entry kept as is (from_manifest)

    def __repr__(self):
        return "Material(%s%s, scattering=%s)" % (
            ("name=%r, " % self.name) if self.name else "",
            "absorption=[%s]" % ", ".join("%.2f" % x for x in self.absorption),
            self.scattering)

    @classmethod
    def porous(cls, sigma, thickness_mm, air_gap_mm=0.0, model="miki", scattering=0.1,
               name=None):
        """A porous layer on a rigid backing, with an optional air gap behind it.

        sigma: flow resistivity (Pa s/m^2, 200 - 5e6); thickness_mm and air_gap_mm in mm;
        model: "miki" or "jca". The wave solver uses the model's complex impedance, the rays
        its diffuse-field alphas."""
        from .engine import poromat
        model = str(model or "miki").lower()
        if model not in ("miki", "jca"):
            raise ValueError("model must be 'miki' or 'jca'")
        if not (200.0 <= float(sigma) <= 5e6):
            raise ValueError("flow resistivity must be within 200 - 5e6 Pa.s/m2")
        if not (0.1 <= float(thickness_mm) <= 2000.0) or not (0.0 <= float(air_gap_mm) <= 5000.0):
            raise ValueError("thickness must be 0.1-2000 mm and air gap 0-5000 mm")
        spec = poromat.spec_from_params(model, float(sigma), float(thickness_mm),
                                        float(air_gap_mm))
        alpha = np.clip(poromat.alpha_bands(spec), 0.0, ALPHA_MAX).round(4).tolist()
        return cls(alpha, scattering=scattering, name=name or "porous %s %g mm" % (
            model, float(thickness_mm)),
            physical={"type": "porous", "model": model, "sigma": float(sigma),
                      "thickness_mm": float(thickness_mm), "air_gap_mm": float(air_gap_mm)})

    @classmethod
    def from_library(cls, name):
        """A material of the library by id or name (auralis.materials.get), with the same
        values as in the web app. Without auralis.materials: the engine presets
        (auralis.engine.materials.PRESET_NAMES)."""
        return resolve_material(name)

    @classmethod
    def from_entry(cls, entry):
        """A material from a library entry: an auralis.materials.LibraryMaterial or the app
        library's dict (absorption, scattering, absorption_63, physical, name). Its
        transmission is not used, as in the app, so a library material gives the app's
        numbers; set Material(transmission=...) to model transmission."""
        sc = _field(entry, "scattering", 0.1)
        if isinstance(sc, (np.ndarray, tuple)):
            sc = list(sc)
        phys = _field(entry, "physical")
        return cls(list(_field(entry, "absorption")), scattering=sc,
                   name=_field(entry, "name") or _field(entry, "id"),
                   absorption_63=_field(entry, "absorption_63"),
                   physical=dict(phys) if phys else None,
                   absorption_thirds=_field(entry, "absorption_thirds"))

    @classmethod
    def from_manifest_entry(cls, entry, name=None):
        """A material from an engine manifest entry (absorption, scattering, transmission,
        phys, absorption_full); the entry is passed to the engine unchanged."""
        if "absorption" in entry:
            a = entry["absorption"]
        else:
            from .engine import poromat
            a = poromat.alpha_bands(poromat.normalize_spec(dict(entry["phys"]))).tolist()
        m = cls(np.clip(a, 0.0, 1.0), scattering=entry.get("scattering", 0.15),
                transmission=entry.get("transmission", 0.0), name=name)
        m._manifest = json.loads(json.dumps(entry))
        return m

    def entry(self):
        """This material as a library entry (the format of the web app's material library)."""
        d = {"name": self.name, "absorption": list(self.absorption),
             "absorption_63": self.absorption_63, "scattering": self.scattering,
             "transmission": self.transmission, "physical": self.physical}
        if self.absorption_thirds:
            d["absorption_thirds"] = self.absorption_thirds
        return d

    def manifest_entry(self, scattering=None):
        """Engine manifest entry of this material (auralis.engine.project format)."""
        if self._manifest is not None:
            d = json.loads(json.dumps(self._manifest))
            if scattering is not None:
                d["scattering"] = scattering
            return d
        from .engine.presets import manifest_material
        return manifest_material(self.entry(), scattering, _perforated_builder()
                                 if (self.physical or {}).get("type") == "perforated" else None)


def _perforated_builder():
    try:
        from .materials import perforated_spec
    except ImportError:
        raise ImportError("a perforated panel needs the material library (auralis.materials)")
    return perforated_spec


def resolve_material(m):
    """A Material from a Material, a library entry dict or a name / id of the library."""
    if isinstance(m, Material):
        return m
    if isinstance(m, dict):
        if "absorption" in m and "phys" not in m and "absorption_full" not in m:
            return Material.from_entry(m)
        return Material.from_manifest_entry(m)
    if not isinstance(m, str):
        raise TypeError("a material is a Material, a dict or a library name, not %r" % (m,))
    try:
        from . import materials as lib
    except ImportError:
        lib = None
    if lib is not None:
        try:
            entry = lib.get(m)
        except KeyError as exc:            # the library's message lists close names
            raise ValueError(exc.args[0] if exc.args else "unknown material '%s'" % m)
        return Material.from_entry(entry)
    _note_once("presets", "auralis.materials is not available: material names resolve to the "
                          "engine presets only (auralis.engine.materials.PRESET_NAMES).")
    return preset_material(m)


def preset_material(name):
    """An engine preset (auralis.engine.materials.PRESET_NAMES, "auralis:" prefix optional)
    in the app library's form: alphas capped at 0.95 and rounded, mean scattering, no
    transmission."""
    from .engine import materials as mat_lib
    key = name.split(":", 1)[1] if name.startswith("auralis:") else name
    if key not in mat_lib.PRESETS:
        raise ValueError("unknown material '%s' (engine presets: %s)"
                         % (name, ", ".join(mat_lib.PRESET_NAMES)))
    p = mat_lib.PRESETS[key]
    return Material(np.clip(p["absorption"].astype(float), 0.0, ALPHA_MAX).round(4).tolist(),
                    scattering=round(float(np.mean(p["scattering"])), 4),
                    name=key)


def _weld_key(verts, tol=1e-6):
    q = np.round(np.asarray(verts, dtype=np.float64) / tol).astype(np.int64)
    _u, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.reshape(-1)


class Room:
    """A room: a triangle mesh whose triangles belong to named layers, one material per layer.

    vertices: (n, 3) in metres; faces: (m, 3) vertex indices; face_layer: (m,) layer index of
    each face; layer_names: one name per layer; materials: {layer name: Material, library name
    or dict}. Z is up."""

    def __init__(self, vertices, faces, face_layer, layer_names, materials=None, name="room"):
        self.vertices = np.ascontiguousarray(np.asarray(vertices, dtype=np.float64).reshape(-1, 3))
        self.faces = np.ascontiguousarray(np.asarray(faces, dtype=np.int64).reshape(-1, 3))
        self.face_layer = np.asarray(face_layer, dtype=np.int32).reshape(-1)
        self.layer_names = [str(n) for n in layer_names]
        self.name = name
        if len(self.face_layer) != len(self.faces):
            raise ValueError("face_layer needs one layer index per face")
        if len(self.faces) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("faces index vertices that do not exist")
        if len(self.face_layer) and (self.face_layer.min() < 0
                                     or self.face_layer.max() >= len(self.layer_names)):
            raise ValueError("face_layer holds an index outside layer_names")
        if len(set(self.layer_names)) != len(self.layer_names):
            raise ValueError("layer names must be unique")
        self._materials = {}
        if materials is not None:
            self.set_materials(materials)

    def __repr__(self):
        return "Room(%r, %d triangles, layers=%s)" % (self.name, len(self.faces), self.layer_names)

    # -- construction ------------------------------------------------------
    @classmethod
    def shoebox(cls, size, materials=None, origin=(0.0, 0.0, 0.0), split_walls=False,
                name="shoebox"):
        """A rectangular room of `size` (x, y, z) metres from `origin`, faces pointing inside.

        Layers: "floor", "ceiling" and "walls", or with split_walls the four walls
        "wall_x0", "wall_x1", "wall_y0", "wall_y1". `materials` maps layers to materials; one
        Material or name sets every layer."""
        lx, ly, lz = (float(x) for x in size)
        if min(lx, ly, lz) <= 0:
            raise ValueError("size: three positive lengths in metres")
        ox, oy, oz = (float(x) for x in origin)
        v = np.array([[ox, oy, oz], [ox + lx, oy, oz], [ox + lx, oy + ly, oz], [ox, oy + ly, oz],
                      [ox, oy, oz + lz], [ox + lx, oy, oz + lz], [ox + lx, oy + ly, oz + lz],
                      [ox, oy + ly, oz + lz]], dtype=np.float64)
        quads = [((0, 1, 2, 3), "floor"), ((7, 6, 5, 4), "ceiling"),
                 ((4, 5, 1, 0), "wall_y0"), ((2, 6, 7, 3), "wall_y1"),
                 ((1, 5, 6, 2), "wall_x1"), ((3, 7, 4, 0), "wall_x0")]
        names = (["floor", "ceiling", "wall_x0", "wall_x1", "wall_y0", "wall_y1"] if split_walls
                 else ["floor", "ceiling", "walls"])
        faces, layer = [], []
        for (a, b, c, d), face in quads:
            lname = face if (split_walls or not face.startswith("wall")) else "walls"
            faces += [(a, b, c), (a, c, d)]
            layer += [names.index(lname)] * 2
        if materials is not None and not isinstance(materials, dict):
            materials = {n: materials for n in names}
        return cls(v, faces, layer, names, materials, name=name)

    @classmethod
    def from_file(cls, path, materials=None, name=None, **options):
        """A room from a model file. Layers come from the file (OBJ usemtl, DXF and 3DM
        layers, IFC types ...). Formats other than OBJ need the model readers of auralis.io;
        `options` go to auralis.io.load_model (for example the unit or the up axis)."""
        ext = os.path.splitext(str(path))[1].lower()
        try:
            from .io import load_model
        except ImportError:
            load_model = None
        if load_model is not None:
            model = load_model(path, **options)
            room = cls(model.vertices, model.faces, model.face_layer, model.layer_names,
                       name=name or os.path.splitext(os.path.basename(str(path)))[0])
        elif ext == ".obj":
            if options:
                raise ValueError("options %s need auralis.io, which is not installed"
                                 % ", ".join(sorted(options)))
            _note_once("io", "auralis.io is not available: reading OBJ files with the engine's "
                             "minimal reader (usemtl names are the layers).")
            from .engine.project import read_obj
            v, f, layer = read_obj(str(path))
            names = []
            for n in layer:
                key = "default" if n is None else n
                if key not in names:
                    names.append(key)
            idx = {n: i for i, n in enumerate(names)}
            fl = [idx["default" if n is None else n] for n in layer]
            room = cls(v, f, fl, names,
                       name=name or os.path.splitext(os.path.basename(str(path)))[0])
        else:
            raise ImportError("reading %s files needs the model readers of auralis.io, which "
                              "are not installed; convert the model to OBJ or install "
                              "auralis with its model readers" % (ext or "these"))
        if materials is not None:
            room.set_materials(materials)
        return room

    @classmethod
    def from_model(cls, model, materials=None, name=None):
        """A room from an `auralis.io.Model`: a loaded file or a generated room
        (`auralis.io.generate_room`). Its layers become the room's layers. `materials` maps
        layers to materials; one Material or name sets every layer."""
        room = cls(model.vertices, model.faces, model.face_layer, model.layer_names,
                   name=name or (os.path.splitext(os.path.basename(model.path))[0]
                                 if getattr(model, "path", None) else "room"))
        if materials is not None and not isinstance(materials, dict):
            materials = {n: materials for n in room.layer_names}
        if materials is not None:
            room.set_materials(materials)
        return room

    @classmethod
    def from_manifest(cls, manifest, base_dir=None):
        """A room from an engine manifest (a JSON path or a dict): its geometry ("obj" or
        "triangles" with "tri_mat") and its materials, passed to the engine unchanged."""
        man, base = _load_manifest(manifest, base_dir)
        names = list(man["materials"])
        index = {n: i for i, n in enumerate(names)}
        geo = man["geometry"]
        if "obj" in geo:
            from .engine.project import read_obj
            v, f, layer = read_obj(os.path.join(base, geo["obj"]))
            unknown = sorted({n for n in layer if n is not None and n not in index})
            if unknown:
                raise ValueError("usemtl '%s' not in the manifest (known: %s)"
                                 % (unknown[0], ", ".join(sorted(index))))
            if any(n is None for n in layer) and len(index) > 1:
                print("[Auralis] WARNING: %d faces come before any usemtl: material 0 assigned."
                      % sum(1 for n in layer if n is None), flush=True)
            fl = [0 if n is None else index[n] for n in layer]
        else:
            tv = np.asarray(geo["triangles"], dtype=np.float64).reshape(-1, 3, 3)
            v = tv.reshape(-1, 3)
            f = np.arange(len(v)).reshape(-1, 3)
            fl = np.asarray(geo.get("tri_mat", [0] * len(tv)), dtype=np.int32)
        mats = {n: Material.from_manifest_entry(man["materials"][n], name=n) for n in names}
        return cls(v, f, fl, names, mats, name=man.get("name", "room"))

    # -- materials ---------------------------------------------------------
    @property
    def layers(self):
        """Layer names, in layer order."""
        return list(self.layer_names)

    @property
    def materials(self):
        """{layer name: Material} of the layers that have one."""
        return dict(self._materials)

    @property
    def missing_materials(self):
        """Layers without a material yet."""
        return [n for n in self.layer_names if n not in self._materials]

    def set_material(self, layer, material):
        """Give `layer` a material: a Material, a library name (auralis.materials or an engine
        preset) or a dict."""
        if layer not in self.layer_names:
            raise KeyError("no layer '%s' (layers: %s)" % (layer, ", ".join(self.layer_names)))
        self._materials[layer] = resolve_material(material)

    def set_materials(self, materials):
        """Give several layers a material: {layer name: material}."""
        for layer, m in materials.items():
            self.set_material(layer, m)

    # -- geometry ----------------------------------------------------------
    @property
    def triangles(self):
        """(m, 3, 3) triangle corners in metres."""
        return self.vertices[self.faces]

    @property
    def face_areas(self):
        """Area of each face (m^2)."""
        from .engine.presets import triangle_areas
        return triangle_areas(self.vertices, self.faces)

    @property
    def area(self):
        """Total surface area (m^2)."""
        return float(self.face_areas.sum())

    @property
    def layer_areas(self):
        """{layer name: area in m^2}."""
        a = self.face_areas
        return {n: float(a[self.face_layer == i].sum()) for i, n in enumerate(self.layer_names)}

    @property
    def bbox(self):
        """(min corner, max corner) in metres."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def is_closed(self):
        """True when the mesh is watertight: every edge (after welding vertices closer than
        1 um) is shared by exactly two faces."""
        if not len(self.faces):
            return False
        w = _weld_key(self.vertices)[self.faces]
        e = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]])
        e = e[e[:, 0] != e[:, 1]]
        e.sort(axis=1)
        _u, counts = np.unique(e, axis=0, return_counts=True)
        return bool(len(counts) and np.all(counts == 2))

    @property
    def volume(self):
        """Air volume (m^3) of a closed room (divergence theorem), None if it is not closed."""
        if not self.is_closed:
            return None
        t = self.triangles
        return float(abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)

    def reverberation_estimate(self):
        """Sabine and Eyring reverberation times (s) per octave, 125 Hz - 8 kHz, from the
        volume, the layer areas and the materials' alphas (no air absorption), as the app's
        pre-run check: {"bands_hz", "sabine", "eyring"}."""
        from .engine.presets import rt_estimate
        if self.missing_materials:
            raise ValueError("layers without material: %s" % ", ".join(self.missing_materials))
        V = self.volume
        if not V:
            raise ValueError("no statistical estimate for an open model: the sound leaves it")
        areas = self.layer_areas
        sab, eyr = rt_estimate([areas[n] for n in self.layer_names],
                               [self._materials[n].absorption for n in self.layer_names],
                               V, self.area)
        return {"bands_hz": list(BANDS_HZ), "sabine": sab.tolist(), "eyring": eyr.tolist()}

    # -- engine ------------------------------------------------------------
    def check_materials(self):
        """Raise a ValueError naming the layers without material."""
        if self.missing_materials:
            raise ValueError("layers without material: %s (use set_material)"
                             % ", ".join(self.missing_materials))


def _load_manifest(manifest, base_dir=None):
    if isinstance(manifest, dict):
        return manifest, base_dir or os.getcwd()
    path = os.fspath(manifest)
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    return man, base_dir or os.path.dirname(os.path.abspath(path))
