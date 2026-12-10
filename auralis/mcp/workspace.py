# -*- coding: utf-8 -*-
"""The tools of the MCP server as plain methods, sandboxed in one working directory."""
import fnmatch
import importlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

ROOMS = "rooms"
RUNS = "runs"
MODES = ("survey", "default")
TERMINAL = ("done", "failed", "cancelled", "interrupted")
SIGNALS = ("speechish", "clicks", "sweep", "noise_bursts")
SOURCE_KEYS = ("name", "position", "directivity", "azimuth_deg", "elevation_deg", "forward",
               "gain_db", "spl_1m")
RECEIVER_KEYS = ("name", "position", "azimuth_deg", "elevation_deg", "forward", "head")
NAMED_HEADS = ("model", "fabian")
# Engine settings that name files: they must stay inside the root.
PATH_OVERRIDES = ("hrtf_path",)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
JOB_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
DOC_RE = re.compile(r"^[A-Za-z0-9_-]+$")
PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS_DIR = os.path.join(PACKAGE_PARENT, "docs")
DOCS_URL = "https://auralis.readthedocs.io"


class ToolError(ValueError):
    """A refused or failed tool call; the message is meant for the assistant."""


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


def _write_json(path, data):
    """Write atomically, so that a reader never sees half a file."""
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def _tail(path, n=15):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()[-n:]
    except FileNotFoundError:
        return []


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def _num_list(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [float(v) for v in x]
    return float(x)


def material_kwargs(m):
    """Keyword arguments that rebuild an auralis.Material exactly (JSON-ready)."""
    return {"absorption": [float(v) for v in m.absorption], "scattering": _num_list(m.scattering),
            "transmission": _num_list(m.transmission), "name": m.name,
            "absorption_63": m.absorption_63,
            "physical": None if m.physical is None else dict(m.physical)}


def build_simulation(job):
    """The auralis.Simulation of a job dict (written by Workspace.run_simulation)."""
    from ..room import Material, Room
    from ..simulation import Receiver, Simulation, Source
    root = job["root"]
    kw = {}
    if job.get("engine"):
        kw["engine"] = dict(job["engine"])
    if job.get("pairs"):
        kw["pairs"] = [tuple(p) for p in job["pairs"]]
    if job.get("manifest"):
        mode = None if job["mode"] == "manifest" else job["mode"]
        return Simulation.from_manifest(os.path.join(root, job["manifest"]), mode=mode, **kw)
    spec = job["room"]
    g = spec["geometry"]
    if "shoebox" in g:
        room = Room.shoebox(g["shoebox"], split_walls=bool(g.get("split_walls")),
                            name=spec["name"])
    else:
        room = Room.from_file(os.path.join(root, g["model"]), name=spec["name"],
                              unit=g.get("unit", "m"), up_axis=g.get("up_axis", "z"))
    room.set_materials({n: Material(**d) for n, d in job["materials"].items()})
    srcs = [Source(**s) for s in spec.get("sources", [])]
    rcvs = []
    for r in spec.get("receivers", []):
        r = dict(r)
        if r.get("head") not in (None,) + NAMED_HEADS:
            r["head"] = os.path.join(root, r["head"])
        rcvs.append(Receiver(**r))
    air = spec.get("air", {})
    return Simulation(room, srcs, rcvs, mode=job["mode"],
                      temperature_c=air.get("temperature_c", 20.0),
                      humidity_percent=air.get("humidity_percent", 50.0), **kw)


class Workspace:
    """Auralis tools that read and write only inside `root`.

    Rooms are JSON files in root/rooms, runs are folders in root/runs. local_materials: also
    offer the local, licensed libraries (Odeon) to the assistant; off by default, because
    what a tool returns leaves the machine for the assistant's provider."""

    def __init__(self, root, local_materials=False, python=None):
        real = os.path.realpath(os.fspath(root))
        if not os.path.isdir(real):
            raise ToolError("the working directory %s does not exist" % root)
        self.root = real
        self.local_materials = bool(local_materials)
        self.python = python or sys.executable
        self._procs = {}
        self._gpu = None

    # -- sandbox ---------------------------------------------------------------
    def path(self, rel, must_exist=False):
        """Real absolute path of `rel` (relative to the root, or absolute inside it).
        Anything that resolves outside the root, symbolic links included, is refused."""
        if not isinstance(rel, str) or not rel.strip():
            raise ToolError("a path is required")
        full = rel if os.path.isabs(rel) else os.path.join(self.root, rel)
        real = os.path.realpath(full)
        if real != self.root and not real.startswith(self.root + os.sep):
            raise ToolError("'%s' is outside the working directory %s: refused" % (rel, self.root))
        if must_exist and not os.path.exists(real):
            raise ToolError("no such file in the working directory: %s" % rel)
        return real

    def rel(self, path):
        """`path` relative to the root, with forward slashes."""
        return os.path.relpath(path, self.root).replace(os.sep, "/")

    def _room_file(self, name):
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise ToolError("room name '%s': letters, digits, '.', '_' and '-' only (64 at most)"
                            % name)
        return os.path.join(self.root, ROOMS, name + ".json")

    def _run_dir(self, job_id):
        if not isinstance(job_id, str) or not JOB_RE.match(job_id):
            raise ToolError("'%s' is not a run id (list_runs gives them)" % job_id)
        d = os.path.join(self.root, RUNS, job_id)
        if not os.path.isdir(d):
            raise ToolError("no run '%s' in this working directory" % job_id)
        return d

    def _gpu_available(self):
        """Whether a GPU answers, probed once in a child process: the server itself never
        opens a CUDA context, so that it holds no GPU memory between runs."""
        if self._gpu is None:
            if os.environ.get("AURALIS_GPU", "") == "0":
                self._gpu = False
            else:
                try:
                    out = subprocess.run(
                        [self.python, "-c", "from auralis.engine import gpu_available; "
                         "print(int(gpu_available()))"], capture_output=True, text=True,
                        timeout=120, env=self._child_env(), cwd=self.root)
                    self._gpu = out.stdout.strip().endswith("1")
                except (OSError, subprocess.SubprocessError) as exc:
                    print("[Auralis] WARNING: the GPU probe failed (%s): estimates assume the "
                          "CPU." % exc, file=sys.stderr, flush=True)
                    self._gpu = False
        return self._gpu

    def _child_env(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [PACKAGE_PARENT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
        env["PYTHONUNBUFFERED"] = "1"
        return env

    # -- information -----------------------------------------------------------
    def server_info(self) -> Dict[str, Any]:
        """Version, working directory, native libraries, GPU, the run modes and the options
        a room accepts (directivities, heads, dry signals). Call it first."""
        from .. import __version__
        from ..engine import DIRECTIVITY_NAMES, native
        from ..engine.parameters import OCTAVE_LABELS, UNITS
        try:
            rg = importlib.import_module("auralis.io.roomgen")
            gen = {"available": True, "kinds": _roomgen_kinds(rg)}
        except ImportError as exc:
            gen = {"available": False, "reason": str(exc)}
        return {"version": __version__, "root": self.root,
                "native_library": native.is_available(), "gpu": self._gpu_available(),
                "modes": {"survey": "geometrical solver only (image sources and rays), fast "
                                    "on a CPU",
                          "default": "wave solver (FDTD) below an automatic transition "
                                     "frequency, rays above; much faster on a GPU"},
                "directivities": list(DIRECTIVITY_NAMES), "heads": list(NAMED_HEADS),
                "dry_signals": list(SIGNALS), "octave_bands": list(OCTAVE_LABELS),
                "parameter_units": UNITS, "local_materials": self.local_materials,
                "room_generator": gen,
                "layout": {"rooms": ROOMS + "/<name>.json", "runs": RUNS + "/<run id>/"}}

    def list_files(self, folder: str = ".", pattern: str = "*") -> Dict[str, Any]:
        """Files in a folder of the working directory (recursive, 500 at most), with sizes.
        pattern: a shell pattern on the file name, for example '*.obj' or '*.wav'."""
        base = self.path(folder, must_exist=True)
        out = []
        for d, dirs, files in os.walk(base):
            dirs[:] = sorted(x for x in dirs if not x.startswith("."))
            for f in sorted(files):
                if f.startswith(".") or not fnmatch.fnmatch(f, pattern):
                    continue
                p = os.path.join(d, f)
                out.append({"path": self.rel(p), "bytes": os.path.getsize(p)})
                if len(out) >= 500:
                    return {"files": out, "truncated": True}
        return {"files": out, "truncated": False}

    def read_docs(self, page: Optional[str] = None) -> Dict[str, Any]:
        """The Auralis documentation. Without `page`: the list of pages. With a page such as
        'scripting/python-api' or 'user-guide/materials': its Markdown text."""
        if not os.path.isdir(DOCS_DIR):
            raise ToolError("the documentation pages are not in this installation: read them "
                            "at %s" % DOCS_URL)
        if page is None:
            return {"pages": doc_pages(), "online": DOCS_URL}
        return {"page": page, "text": doc_text(page)}

    # -- models ----------------------------------------------------------------
    def _model(self, path, unit, up_axis):
        from ..io import load_model
        p = self.path(path, must_exist=True)
        try:
            return load_model(p, unit=unit, up_axis=up_axis)
        except (ValueError, ImportError, OSError) as exc:
            raise ToolError("%s: %s" % (path, exc))

    def load_model(self, path: str, unit: str = "m", up_axis: str = "z") -> Dict[str, Any]:
        """Read a room model (OBJ, Odeon .Par, DXF, 3DM, IFC, SketchUp) from the working
        directory: its layers (one material each) with their areas, bounding box, closure and
        volume. unit: m, cm or mm; up_axis: z or y. check_model gives the full geometry check."""
        m = self._model(path, unit, up_axis)
        lo, hi = m.bounds
        areas = m.area_by_layer()
        counts = {n: 0 for n in m.layer_names}
        for i in m.face_layer:
            counts[m.layer_names[i]] += 1
        closed = m.is_closed()
        return {"path": self.rel(m.path), "format": m.format, "n_triangles": int(len(m.faces)),
                "layers": [{"name": n, "area_m2": round(areas[n], 3), "n_triangles": counts[n]}
                           for n in m.layer_names],
                "bbox_m": {"min": [round(float(x), 4) for x in lo],
                           "max": [round(float(x), 4) for x in hi]},
                "closed": closed,
                "volume_m3": None if not closed else round(float(m.volume()), 3),
                "notes": list(m.notes)}

    def check_model(self, path: str, unit: str = "m", up_axis: str = "z",
                    transition_hz: Optional[float] = None) -> Dict[str, Any]:
        """The geometry check of a model, as the web app runs it on import: closure, volume,
        open edges, overlapping faces, small gaps, with blocking problems listed. Short edges
        and gaps are judged against a quarter wavelength at transition_hz when given."""
        m = self._model(path, unit, up_axis)
        s = m.check(transition_hz=transition_hz)
        c = s["check"]
        shown = [f for f in c["findings"] if f.get("severity") != "info"]
        return {"path": self.rel(m.path), "n_triangles": s["n_triangles"],
                "closed": bool(c["watertight"]), "closure_method": c["closure"]["method"],
                "volume_m3": s["volume_m3"], "surface_m2": s["surface_m2"],
                "layers": s["layers"], "counts": c["counts"],
                "findings": [{"severity": f.get("severity"), "message": f.get("message")}
                             for f in shown[:30]],
                "n_findings": len(shown), "blocking": c["blocking"],
                "notes": list(m.notes) + list(c.get("notes", []))}

    # -- materials -------------------------------------------------------------
    def _library(self):
        try:
            from .. import materials as lib
        except ImportError:
            raise ToolError("the material library (auralis.materials) is not installed")
        return lib

    def search_materials(self, query: str = "", category: Optional[str] = None,
                         library: Optional[str] = None, limit: int = 30) -> Dict[str, Any]:
        """Search the material library: every word of `query` must appear in the id, name,
        category or description (empty: all). Absorption has 7 octave values, 125 Hz to 8 kHz.
        Use the `id` in build_room."""
        lib = self._library()
        try:
            hits = lib.search(query or "", category=category, library=library,
                              include_local=self.local_materials)
        except ValueError as exc:
            raise ToolError(str(exc))
        limit = max(1, min(int(limit), 500))
        return {"count": len(hits), "shown": min(len(hits), limit),
                "bands_hz": list(lib.BANDS_HZ),
                "categories": lib.categories(include_local=self.local_materials),
                "materials": [_compact(m) for m in hits[:limit]]}

    def get_material(self, name_or_id: str) -> Dict[str, Any]:
        """One material of the library by id ('auralis:concrete'), preset key or exact name:
        absorption per octave, scattering, source and licence."""
        lib = self._library()
        try:
            return lib.get(name_or_id, include_local=self.local_materials).to_dict()
        except (KeyError, ValueError) as exc:
            raise ToolError(exc.args[0] if exc.args else str(exc))

    def material_library(self):
        """Every material the assistant may use, with the libraries and their licences."""
        lib = self._library()
        return {"bands_hz": list(lib.BANDS_HZ),
                "libraries": lib.libraries(include_local=self.local_materials),
                "materials": [_compact(m) for m in lib.all(include_local=self.local_materials)]}

    def _resolve_material(self, m, layer):
        from ..room import Material
        try:
            if isinstance(m, str):
                try:
                    from .. import materials as lib
                except ImportError:
                    lib = None
                if lib is None:
                    from ..room import preset_material
                    print("[Auralis] auralis.materials is not available: material names "
                          "resolve to the engine presets only.", file=sys.stderr, flush=True)
                    return material_kwargs(preset_material(m)), m
                entry = lib.get(m, include_local=self.local_materials)
                return material_kwargs(Material.from_entry(entry)), entry.id
            if isinstance(m, dict) and "porous" in m:
                p = dict(m["porous"])
                mat = Material.porous(**p)
                if m.get("name"):
                    mat.name = str(m["name"])
                return material_kwargs(mat), None
            if isinstance(m, dict) and "absorption" in m:
                extra = sorted(set(m) - {"absorption", "scattering", "transmission", "name",
                                         "absorption_63"})
                if extra:
                    raise ValueError("unknown keys %s" % extra)
                mat = Material(m["absorption"], scattering=m.get("scattering", 0.1),
                               transmission=m.get("transmission", 0.0), name=m.get("name"),
                               absorption_63=m.get("absorption_63"))
                return material_kwargs(mat), None
        except (KeyError, ValueError, TypeError) as exc:
            raise ToolError("material of layer '%s': %s" % (layer, exc.args[0] if exc.args
                                                            else exc))
        raise ToolError("material of layer '%s': a library id or name, {'absorption': [7 "
                        "values], 'scattering': s} or {'porous': {'sigma': ..., "
                        "'thickness_mm': ..., 'air_gap_mm': ...}}" % layer)

    # -- rooms -----------------------------------------------------------------
    def build_room(self, name: str, shoebox: Optional[List[float]] = None,
                   model: Optional[str] = None, unit: str = "m", up_axis: str = "z",
                   split_walls: bool = False, materials: Any = None,
                   sources: Optional[List[Dict[str, Any]]] = None,
                   receivers: Optional[List[Dict[str, Any]]] = None,
                   temperature_c: float = 20.0, humidity_percent: float = 50.0
                   ) -> Dict[str, Any]:
        """Create (or replace) a room: a geometry, a material per layer, sources and
        receivers. Saved as rooms/<name>.json.

        Geometry: shoebox [x, y, z] in metres (layers floor, ceiling, walls; with split_walls
        wall_x0, wall_x1, wall_y0, wall_y1), or model: a model file in the working directory.
        materials: {layer: material} or one material for every layer; a material is a library
        id or name (search_materials), {"absorption": [7 values 125 Hz-8 kHz], "scattering":
        0.1}, or {"porous": {"sigma": Pa s/m2, "thickness_mm": ..., "air_gap_mm": ...}}.
        sources: [{"name", "position": [x, y, z], "directivity", "azimuth_deg",
        "elevation_deg", "gain_db"}]; receivers: [{"name", "position", "azimuth_deg",
        "elevation_deg", "head": "model" or "fabian"}]. Z is up, azimuth 0 is +X."""
        if (shoebox is None) == (model is None):
            raise ToolError("give either shoebox [x, y, z] or model (a file path)")
        if shoebox is not None:
            geo = {"shoebox": [float(x) for x in shoebox], "split_walls": bool(split_walls)}
        else:
            geo = {"model": self.rel(self.path(model, must_exist=True)), "unit": unit,
                   "up_axis": up_axis}
        spec = {"name": name, "geometry": geo, "materials": {}, "sources": [],
                "receivers": [], "air": {"temperature_c": float(temperature_c),
                                         "humidity_percent": float(humidity_percent)}}
        return self._save_room(spec, materials, sources, receivers)

    def update_room(self, name: str, materials: Any = None,
                    sources: Optional[List[Dict[str, Any]]] = None,
                    receivers: Optional[List[Dict[str, Any]]] = None,
                    temperature_c: Optional[float] = None,
                    humidity_percent: Optional[float] = None) -> Dict[str, Any]:
        """Change a room: materials are merged layer by layer; sources or receivers, when
        given, replace the lists; the air changes when given. Same formats as build_room."""
        spec = self._load_room(name)
        if temperature_c is not None:
            spec["air"]["temperature_c"] = float(temperature_c)
        if humidity_percent is not None:
            spec["air"]["humidity_percent"] = float(humidity_percent)
        return self._save_room(spec, materials, sources, receivers)

    def _load_room(self, name):
        spec = _read_json(self._room_file(name))
        if spec is None:
            raise ToolError("no room '%s' (list_rooms gives them)" % name)
        return spec

    def _room_object(self, spec):
        from ..room import Room
        g = spec["geometry"]
        try:
            if "shoebox" in g:
                return Room.shoebox(g["shoebox"], split_walls=bool(g.get("split_walls")),
                                    name=spec["name"])
            return Room.from_file(self.path(g["model"], must_exist=True), name=spec["name"],
                                  unit=g.get("unit", "m"), up_axis=g.get("up_axis", "z"))
        except (ValueError, ImportError, OSError) as exc:
            raise ToolError("room geometry: %s" % exc)

    def _points(self, items, keys, kind):
        from ..simulation import Receiver, Source
        cls = Source if kind == "source" else Receiver
        out = []
        for k, d in enumerate(items or []):
            if not isinstance(d, dict) or "position" not in d:
                raise ToolError("%s %d: a dict with at least 'position': [x, y, z]" % (kind, k + 1))
            extra = sorted(set(d) - set(keys))
            if extra:
                raise ToolError("%s %d: unknown keys %s (known: %s)"
                                % (kind, k + 1, extra, ", ".join(keys)))
            d = {key: v for key, v in d.items() if v is not None}
            d.setdefault("name", "%s%d" % ("S" if kind == "source" else "R", k + 1))
            check = dict(d)
            if kind == "receiver" and d.get("head") not in (None,) + NAMED_HEADS:
                p = self.path(d["head"], must_exist=True)
                d["head"] = self.rel(p)
                check["head"] = p
            try:
                cls(**check)
            except (ValueError, TypeError, KeyError) as exc:
                raise ToolError("%s %s: %s" % (kind, d["name"], exc))
            if kind == "receiver" and check.get("head") is not None:
                from ..simulation import head_path
                try:
                    head_path(check["head"])
                except ValueError as exc:
                    raise ToolError("receiver %s: %s" % (d["name"], exc))
            out.append(d)
        names = [d["name"] for d in out]
        if len(set(names)) != len(names):
            raise ToolError("%s names must be unique: %s" % (kind, names))
        return out

    def _save_room(self, spec, materials, sources, receivers):
        room = self._room_object(spec)
        if materials is not None:
            if not isinstance(materials, dict):
                materials = {n: materials for n in room.layer_names}
            unknown = [n for n in materials if n not in room.layer_names]
            if unknown:
                raise ToolError("no layer %s in this room (layers: %s)"
                                % (unknown, ", ".join(room.layer_names)))
            for layer, m in materials.items():
                spec["materials"][layer] = m
        if sources is not None:
            spec["sources"] = self._points(sources, SOURCE_KEYS, "source")
        if receivers is not None:
            spec["receivers"] = self._points(receivers, RECEIVER_KEYS, "receiver")
        for layer, m in spec["materials"].items():      # fail now, not at run time
            self._resolve_material(m, layer)
        os.makedirs(os.path.join(self.root, ROOMS), exist_ok=True)
        _write_json(self._room_file(spec["name"]), spec)
        return self._describe(spec, room)

    def list_rooms(self) -> Dict[str, Any]:
        """The rooms saved in the working directory."""
        d = os.path.join(self.root, ROOMS)
        names = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) \
            if os.path.isdir(d) else []
        return {"rooms": names}

    def describe_room(self, name: str) -> Dict[str, Any]:
        """A saved room: layers with areas and materials, volume, sources, receivers, what is
        missing before a run, and the Sabine and Eyring reverberation estimates."""
        spec = self._load_room(name)
        return self._describe(spec, self._room_object(spec))

    def _describe(self, spec, room):
        from ..room import Material
        resolved = {}
        for layer, m in spec["materials"].items():
            kw, lib_id = self._resolve_material(m, layer)
            resolved[layer] = (kw, lib_id)
            room.set_material(layer, Material(**kw))
        areas = room.layer_areas
        layers = []
        for n in room.layer_names:
            entry = {"name": n, "area_m2": round(areas[n], 3)}
            if n in resolved:
                kw, lib_id = resolved[n]
                entry.update(material=lib_id or kw["name"] or "custom",
                             absorption=[round(x, 3) for x in kw["absorption"]],
                             scattering=kw["scattering"])
            layers.append(entry)
        warnings = []
        if room.missing_materials:
            warnings.append("layers without material: %s" % ", ".join(room.missing_materials))
        if not spec["sources"]:
            warnings.append("no source yet")
        if not spec["receivers"]:
            warnings.append("no receiver yet")
        lo, hi = room.bbox
        closed = room.is_closed
        for kind in ("sources", "receivers"):
            for d in spec[kind]:
                p = d["position"]
                if any(p[i] < lo[i] or p[i] > hi[i] for i in range(3)):
                    warnings.append("%s %s is outside the bounding box of the room"
                                    % (kind[:-1], d["name"]))
        if not closed:
            warnings.append("the mesh is not closed: it runs as an open scene (sound leaves it)")
        out = {"name": spec["name"], "file": self.rel(self._room_file(spec["name"])),
               "geometry": spec["geometry"], "closed": closed,
               "volume_m3": None if room.volume is None else round(room.volume, 3),
               "surface_m2": round(room.area, 3),
               "bbox_m": {"min": [round(float(x), 4) for x in lo],
                          "max": [round(float(x), 4) for x in hi]},
               "layers": layers, "sources": spec["sources"], "receivers": spec["receivers"],
               "air": spec["air"], "ready": not room.missing_materials and bool(
                   spec["sources"]) and bool(spec["receivers"]), "warnings": warnings}
        if closed and not room.missing_materials:
            rt = room.reverberation_estimate()
            out["reverberation_estimate_s"] = {
                "bands_hz": rt["bands_hz"], "sabine": [round(x, 3) for x in rt["sabine"]],
                "eyring": [round(x, 3) for x in rt["eyring"]],
                "note": "diffuse-field formulas without air absorption: a simulation can "
                        "differ a lot"}
        return out

    def generate_room(self, name: str, kind: str, params: Optional[Dict[str, Any]] = None,
                      materials: Any = None, sources: Optional[List[Dict[str, Any]]] = None,
                      receivers: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Generate a parametric room with the room generator (server_info lists its kinds),
        write it to rooms/<name>.obj and save it as a room, as build_room does with a model.
        params: the generator's parameters for that kind (lengths in metres)."""
        try:
            rg = importlib.import_module("auralis.io.roomgen")
        except ImportError as exc:
            raise ToolError("the room generator (auralis.io.roomgen) is not installed in this "
                            "copy of Auralis (%s): use build_room with a shoebox or a model "
                            "file" % exc)
        from ..io import write_obj
        params = dict(params or {})
        try:
            fn = getattr(rg, "generate", None)
            made = fn(kind, **params) if fn is not None else getattr(rg, kind)(**params)
        except AttributeError:
            raise ToolError("unknown room kind '%s' (known: %s)" % (kind, _roomgen_kinds(rg)))
        except (TypeError, ValueError, KeyError) as exc:
            raise ToolError("generate_room %s: %s" % (kind, exc))
        v, f, fl, names = _mesh_of(made)
        self._room_file(name)
        obj = os.path.join(self.root, ROOMS, name + ".obj")
        os.makedirs(os.path.dirname(obj), exist_ok=True)
        write_obj(obj, v, f, fl, names, header="Auralis room generator: %s %s"
                  % (kind, json.dumps(params, sort_keys=True)))
        return self.build_room(name, model=self.rel(obj), materials=materials, sources=sources,
                               receivers=receivers)

    # -- runs ------------------------------------------------------------------
    def _file_settings(self, engine, where):
        """Engine settings that name a file must point inside the root (the run's working
        directory); they come back as absolute paths."""
        out = dict(engine)
        for k, v in engine.items():
            if (k in PATH_OVERRIDES or k.endswith(("_path", "_dir", "_file"))) and v:
                if not isinstance(v, str):
                    raise ToolError("%s %s: a file path" % (where, k))
                out[k] = self.path(v, must_exist=True)
        return out

    def _check_engine(self, engine):
        if engine is None:
            return None
        if not isinstance(engine, dict):
            raise ToolError("engine: a dict of auralis.engine.BakeConfig fields")
        return self._file_settings(engine, "engine override")

    def _job(self, room, manifest, mode, engine, pairs):
        if (room is None) == (manifest is None):
            raise ToolError("give either room (a name from list_rooms) or manifest (a JSON file)")
        if mode not in MODES and not (manifest is not None and mode == "manifest"):
            raise ToolError("mode must be one of %s%s" % (", ".join(MODES), "" if manifest is None
                            else ", or manifest (the manifest's own engine settings)"))
        job = {"root": self.root, "mode": mode, "engine": self._check_engine(engine),
               "pairs": [list(map(str, p)) for p in pairs] if pairs else None}
        if room is not None:
            spec = self._load_room(room)
            mats = {}
            for layer, m in spec["materials"].items():
                mats[layer] = self._resolve_material(m, layer)[0]
            job.update(room=spec, materials=mats)
            if not spec["sources"] or not spec["receivers"]:
                raise ToolError("room '%s' needs at least one source and one receiver" % room)
        else:
            p = self.path(manifest, must_exist=True)
            self._check_manifest_files(p)
            job["manifest"] = self.rel(p)
        return job

    def _check_manifest_files(self, path):
        man = _read_json(path)
        if not isinstance(man, dict):
            raise ToolError("%s is not a JSON manifest" % self.rel(path))
        base = os.path.dirname(path)
        refs = [(man.get("geometry") or {}).get("obj"),
                (man.get("source") or {}).get("directivity_json")]
        for ref in refs:
            if ref:
                self.path(os.path.join(base, ref), must_exist=True)
        self._file_settings(man.get("engine") or {}, "manifest engine setting")

    def _simulation(self, job):
        try:
            return build_simulation(job)
        except (ValueError, TypeError, KeyError, ImportError, OSError) as exc:
            raise ToolError(str(exc.args[0]) if exc.args else str(exc))

    def estimate_run(self, room: Optional[str] = None, manifest: Optional[str] = None,
                     mode: str = "survey", engine: Optional[Dict[str, Any]] = None,
                     pairs: Optional[List[List[str]]] = None) -> Dict[str, Any]:
        """Rough run time (s) and wave-solver memory of a run before starting it. Give a room
        name or a manifest file. mode: survey or default ("manifest" for a manifest's own
        engine settings). It is rough: the wave solver's time on a CPU is the least sure."""
        sim = self._simulation(self._job(room, manifest, mode, engine, pairs))
        try:
            return sim.estimate(gpu=self._gpu_available())
        except (ValueError, KeyError) as exc:
            raise ToolError(str(exc))

    def _running(self):
        d = os.path.join(self.root, RUNS)
        if not os.path.isdir(d):
            return None
        for job_id in sorted(os.listdir(d)):
            if JOB_RE.match(job_id) and self.run_status(job_id)["state"] not in TERMINAL:
                return job_id
        return None

    def run_simulation(self, room: Optional[str] = None, manifest: Optional[str] = None,
                       mode: str = "survey", engine: Optional[Dict[str, Any]] = None,
                       pairs: Optional[List[List[str]]] = None, wait: bool = False,
                       timeout_s: float = 600.0) -> Dict[str, Any]:
        """Start a simulation of a room (or a manifest file) in a separate process and return
        its run id at once. mode: survey (rays only) or default (wave solver + rays); with a
        manifest, "manifest" runs its own engine settings unchanged (the benchmark's rule). pairs:
        [[source, receiver], ...] to run only those. engine: advanced overrides of
        auralis.engine.BakeConfig fields, for example {"n_rays": 5000}. wait: block until
        the run ends (or timeout_s). One run at a time; follow it with run_status, then read
        get_results."""
        job = self._job(room, manifest, mode, engine, pairs)
        self._simulation(job)                       # refuse a bad run before starting it
        busy = self._running()
        if busy:
            raise ToolError("run %s is still going: one run at a time (run_status, or "
                            "cancel_run)" % busy)
        job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = os.path.join(self.root, RUNS, job_id)
        os.makedirs(d)
        job["id"] = job_id
        _write_json(os.path.join(d, "job.json"), job)
        _write_json(os.path.join(d, "status.json"),
                    {"state": "starting", "progress": 0.0, "stage": "starting",
                     "created": time.time()})
        log = open(os.path.join(d, "log.txt"), "w", encoding="utf-8")
        try:
            self._procs[job_id] = subprocess.Popen(
                [self.python, "-m", "auralis.mcp.job", d], cwd=self.root, stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=self._child_env())
        finally:
            log.close()
        if not wait:
            return self.run_status(job_id)
        return self.wait_run(job_id, timeout_s)

    def wait_run(self, job_id: str, timeout_s: float = 600.0) -> Dict[str, Any]:
        """Wait until a run ends, at most timeout_s seconds, and return its status."""
        t_end = time.time() + float(timeout_s)
        st = self.run_status(job_id)
        while st["state"] not in TERMINAL and time.time() < t_end:
            time.sleep(0.5)
            st = self.run_status(job_id)
        return st

    def run_status(self, job_id: str) -> Dict[str, Any]:
        """State of a run (starting, running, done, failed, cancelled, interrupted), progress
        from 0 to 1, current stage, the end of its log, and where its results are."""
        d = self._run_dir(job_id)
        sfile = os.path.join(d, "status.json")
        st = _read_json(sfile, {"state": "starting", "progress": 0.0})
        if st.get("state") not in TERMINAL:
            proc = self._procs.get(job_id)
            if proc is not None and proc.poll() is not None:
                st = _read_json(sfile, st)
                if st.get("state") not in TERMINAL:
                    st.update(state="failed", error="the run process ended (exit code %s) "
                              "before finishing: see its log" % proc.returncode)
                    _write_json(sfile, st)
            elif proc is None and not _pid_alive(st.get("pid")) \
                    and time.time() - st.get("created", 0) > 60:
                st.update(state="interrupted", error="the run process is gone (the server or "
                          "the machine stopped): start the run again")
                _write_json(sfile, st)
        st["id"] = job_id
        st["log_tail"] = _tail(os.path.join(d, "log.txt"))
        if st.get("state") == "done":
            st["results"] = self.rel(os.path.join(d, "results"))
        return st

    def list_runs(self) -> Dict[str, Any]:
        """The runs of the working directory, newest first: id, room or manifest, mode, state."""
        d = os.path.join(self.root, RUNS)
        out = []
        if os.path.isdir(d):
            for job_id in sorted(os.listdir(d), reverse=True):
                if not JOB_RE.match(job_id):
                    continue
                job = _read_json(os.path.join(d, job_id, "job.json"), {})
                st = self.run_status(job_id)
                out.append({"id": job_id, "room": (job.get("room") or {}).get("name"),
                            "manifest": job.get("manifest"), "mode": job.get("mode"),
                            "state": st["state"], "progress": st.get("progress")})
        return {"runs": out}

    def cancel_run(self, job_id: str) -> Dict[str, Any]:
        """Stop a run that is still going."""
        st = self.run_status(job_id)
        if st["state"] in TERMINAL:
            return st
        proc = self._procs.get(job_id)
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        elif _pid_alive(st.get("pid")):
            import signal
            os.kill(int(st["pid"]), signal.SIGTERM)
        sfile = os.path.join(self._run_dir(job_id), "status.json")
        cur = _read_json(sfile, {})
        cur.update(state="cancelled", finished=time.time())
        _write_json(sfile, cur)
        return self.run_status(job_id)

    # -- results ---------------------------------------------------------------
    def _results_doc(self, job_id):
        d = self._run_dir(job_id)
        doc = _read_json(os.path.join(d, "results", "results.json"))
        if doc is None:
            st = self.run_status(job_id)
            raise ToolError("run %s has no results (state: %s%s)" % (
                job_id, st["state"], ", " + st["error"] if st.get("error") else ""))
        return d, doc

    def _pick(self, doc, source, receiver):
        pairs = [p for p in doc["pairs"]
                 if (source is None or p["source"] == source)
                 and (receiver is None or p["receiver"] == receiver)]
        if not pairs:
            raise ToolError("no pair %s -> %s (pairs: %s)" % (
                source or "*", receiver or "*",
                ", ".join("%s -> %s" % (p["source"], p["receiver"]) for p in doc["pairs"])))
        return pairs

    def get_results(self, job_id: str, parameters: Optional[List[str]] = None,
                    source: Optional[str] = None, receiver: Optional[str] = None
                    ) -> Dict[str, Any]:
        """Room-acoustic parameters of a finished run, per source-receiver pair: ISO 3382
        values per octave band 125 Hz to 8 kHz (T20, T30, EDT in s; C50, C80, G_db, SPL_db
        in dB; D50; Ts_ms in ms), STI and overall levels (one value each), and the WAV files
        of the responses. parameters: only these keys (default: all)."""
        from ..engine.parameters import OCTAVE_LABELS, UNITS
        d, doc = self._results_doc(job_id)
        rdir = os.path.join(d, "results")
        out = []
        for p in self._pick(doc, source, receiver):
            par = p["parameters"]
            if parameters:
                unknown = [k for k in parameters if k not in par]
                if unknown:
                    raise ToolError("unknown parameters %s (known: %s)"
                                    % (unknown, ", ".join(sorted(par))))
                par = {k: par[k] for k in parameters}
            out.append({"source": p["source"], "receiver": p["receiver"], "fs": p["fs"],
                        "transition_hz": p.get("transition_hz"),
                        "engine_used": p.get("engine_used"), "parameters": par,
                        "files": {k: self.rel(os.path.join(rdir, f))
                                  for k, f in p.get("files", {}).items()}})
        meta = doc.get("meta", {})
        return {"id": job_id, "bands": list(OCTAVE_LABELS),
                "units": {k: v for k, v in UNITS.items()},
                "mode": meta.get("mode"), "transition_hz": meta.get("transition_hz"),
                "duration_s": meta.get("duration_s"), "wave_failed": meta.get("wave_failed"),
                "csv": self.rel(os.path.join(rdir, "parameters.csv")), "pairs": out}

    def measure_ir(self, path: str, channel: Optional[int] = None) -> Dict[str, Any]:
        """ISO 3382 parameters of any impulse response WAV in the working directory, measured
        or simulated (T20, T30, EDT, C50, C80, D50, Ts_ms per octave 125 Hz to 8 kHz).
        channel: the channel to measure (default: W of an ambisonic file, the mean of a
        stereo one)."""
        from ..engine.parameters import OCTAVE_LABELS
        from ..results import parameters
        p = self.path(path, must_exist=True)
        try:
            par = parameters(p, channel=channel)
        except (ValueError, OSError, IndexError) as exc:
            raise ToolError("%s: %s" % (path, exc))
        return {"path": self.rel(p), "bands": list(OCTAVE_LABELS),
                "parameters": json.loads(json.dumps(par, default=float))}

    def auralize(self, job_id: Optional[str] = None, source: Optional[str] = None,
                 receiver: Optional[str] = None, ir_path: Optional[str] = None,
                 dry_path: Optional[str] = None, signal: str = "speechish",
                 duration_s: float = 4.0, which: str = "binaural",
                 output: Optional[str] = None) -> Dict[str, Any]:
        """Convolve a dry sound with a response and write a WAV to listen to. The response is
        a pair of a finished run (job_id, source, receiver; which: binaural, omni or
        ambisonic) or any IR WAV (ir_path). The dry sound is a mono WAV of the working
        directory (dry_path) or a synthetic signal (signal: speechish, clicks, sweep,
        noise_bursts; duration_s). output: the WAV path (default: in the run folder)."""
        from ..engine.convolve import make_test_signal
        from ..engine.wavio import read_wav
        from ..results import auralize
        if (job_id is None) == (ir_path is None):
            raise ToolError("give either job_id (with source and receiver) or ir_path")
        if job_id is not None:
            d, doc = self._results_doc(job_id)
            pairs = self._pick(doc, source, receiver)
            if len(pairs) > 1:
                raise ToolError("several pairs match: name the source and the receiver")
            pr = pairs[0]
            if which not in pr.get("files", {}):
                raise ToolError("no %s response for this pair (have: %s)"
                                % (which, ", ".join(pr.get("files", {}))))
            ir = os.path.join(d, "results", pr["files"][which])
            stem = "%s__%s_%s" % (pr["source"], pr["receiver"], which)
            out_dir = os.path.join(d, "auralized")
        else:
            ir = self.path(ir_path, must_exist=True)
            stem = os.path.splitext(os.path.basename(ir))[0]
            out_dir = os.path.dirname(ir)
        h, fs = read_wav(ir)
        if dry_path is not None:
            dry = self.path(dry_path, must_exist=True)
            dry_fs = None
            tag = os.path.splitext(os.path.basename(dry))[0]
        else:
            if signal not in SIGNALS:
                raise ToolError("signal must be one of %s" % ", ".join(SIGNALS))
            if not 0.5 <= float(duration_s) <= 60.0:
                raise ToolError("duration_s must be within 0.5-60 s")
            dry, dry_fs, tag = make_test_signal(fs, signal, duration=float(duration_s)), fs, signal
        if output is None:
            out = os.path.join(out_dir, re.sub(r"[^A-Za-z0-9._-]+", "_", "%s_%s.wav"
                                               % (stem, tag)))
        else:
            out = self.path(output)
            if not out.lower().endswith(".wav"):
                raise ToolError("output must be a .wav file")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            wet = auralize(h, dry, fs=fs, dry_fs=dry_fs, path=out)
        except (ValueError, OSError) as exc:
            raise ToolError("auralize: %s" % exc)
        return {"output": self.rel(out), "fs": int(fs), "seconds": round(len(wet) / fs, 3),
                "channels": int(wet.shape[1]) if wet.ndim == 2 else 1,
                "response": self.rel(ir), "dry": self.rel(dry) if dry_path else signal}


def _compact(m):
    return {"id": m.id, "name": m.name, "library": m.library, "category": m.category,
            "absorption": [round(float(x), 3) for x in m.absorption],
            "absorption_63": m.absorption_63, "scattering": m.scattering}


def _roomgen_kinds(rg):
    kinds = getattr(rg, "KINDS", None)
    if kinds is None:
        kinds = [n for n in dir(rg) if not n.startswith("_") and callable(getattr(rg, n))
                 and n not in ("generate",)]
    return list(kinds)


def _mesh_of(made):
    """(vertices, faces, face_layer, layer_names) of what the room generator returns."""
    if isinstance(made, dict):
        return made["vertices"], made["faces"], made["face_layer"], made["layer_names"]
    if isinstance(made, (tuple, list)) and len(made) >= 4:
        return tuple(made[:4])
    try:
        return made.vertices, made.faces, made.face_layer, made.layer_names
    except AttributeError:
        raise ToolError("the room generator returned %r, not a mesh" % type(made).__name__)


def doc_pages():
    """'section/page' names of the documentation pages (Markdown only)."""
    out = []
    for d, dirs, files in os.walk(DOCS_DIR):
        dirs[:] = sorted(x for x in dirs if not x.startswith(("_", ".")) and x not in
                         ("images", "figures"))
        for f in sorted(files):
            if f.endswith(".md"):
                rel = os.path.relpath(os.path.join(d, f[:-3]), DOCS_DIR).replace(os.sep, "/")
                out.append(rel)
    return out


def doc_text(page):
    """The Markdown text of a documentation page ('scripting/python-api')."""
    parts = str(page).strip("/").split("/")
    if not parts or not all(DOC_RE.match(p) for p in parts):
        raise ToolError("page names look like 'scripting/python-api' (read_docs lists them)")
    path = os.path.join(DOCS_DIR, *parts) + ".md"
    if not os.path.isfile(path):
        raise ToolError("no page '%s' (read_docs lists them)" % page)
    with open(path, encoding="utf-8") as fh:
        return fh.read()
