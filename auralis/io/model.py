# -*- coding: utf-8 -*-
"""Room models as triangles with layers: `load_model` reads every supported format into a `Model`."""
from __future__ import annotations

import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import _deps
from .obj import UNIT_SCALE, UP_AXES, check_frame, import_obj, to_metres_z_up, write_obj

# extension -> (description, optional module it needs or None)
FORMATS = {
    ".obj": ("Wavefront OBJ (layers from usemtl)", None),
    ".par": ("Odeon room model (layers from surface names)", None),
    ".dxf": ("AutoCAD DXF (3DFACE, MESH, polyface; layers from CAD layers)", "ezdxf"),
    ".3dm": ("Rhino 3DM (meshes and render meshes; layers from Rhino layers)", "rhino3dm"),
    ".ifc": ("IFC (building elements by class and material, or IfcSpaces as the room)",
             "ifcopenshell"),
    ".skp": ("SketchUp 2013-2020 (layers from materials)", "openskp"),
}


def supported_formats():
    """{extension: {"description", "needs", "installed"}} for every format load_model reads.
    `.skp` counts as installed when OpenSKP is in this Python or in a separate interpreter."""
    from . import skp
    out = {}
    for ext, (desc, mod) in FORMATS.items():
        installed = skp.available() if ext == ".skp" else (mod is None or _deps.available(mod))
        out[ext] = {"description": desc, "needs": mod, "installed": bool(installed)}
    return out


def _ignored_frame(fmt, unit, up_axis):
    if (unit, up_axis) != ("m", "z"):
        warnings.warn("%s files are in metres with Z up by definition: unit=%r and up_axis=%r "
                      "are ignored" % (fmt, unit, up_axis), UserWarning, stacklevel=4)


def _read_any(path, unit="m", up_axis="z", ifc_space=None, ifc_exclude=None):
    """(verts, faces, face_layer, names, notes, report, format) of any supported file."""
    ext = os.path.splitext(str(path))[1].lower()
    if ext not in FORMATS:
        raise ValueError("unsupported model format '%s' (%s): supported are %s"
                         % (ext or "no extension", os.path.basename(str(path)),
                            ", ".join(FORMATS)))
    if ext == ".par":
        from .par import read_par
        v, f, fl, names, rep = read_par(path)
        notes = ["Odeon model: %d points, %d surfaces, %d layers"
                 % (rep["points"], rep["surfaces"], rep["layers"])]
        if rep["ignored_lines"]:
            notes.append("%d line(s) of free text ignored (%s)"
                         % (rep["ignored_lines"], ", ".join(rep["ignored_words"])))
        if rep["offset_fallbacks"]:
            notes.append("%d point reference(s) resolved without NumbOffSet"
                         % rep["offset_fallbacks"])
        if unit not in UNIT_SCALE or up_axis not in UP_AXES:
            raise ValueError("unit must be m/cm/mm and up_axis z/y")
        return to_metres_z_up(v, unit, up_axis), f, fl, names, notes, rep, "par"
    if ext == ".ifc":
        from . import ifc
        _ignored_frame("IFC", unit, up_axis)
        v, f, fl, names, rep = ifc.read_ifc(
            path, exclude=ifc.DEFAULT_EXCLUDE if ifc_exclude is None else ifc_exclude,
            space=ifc_space or None)
        ids = ifc.space_ids(ifc_space)
        notes = ["IFC: %d triangles on %d layers%s" % (
            len(f), len(names),
            " (IfcSpace %s as the volume)" % ids[0] if len(ids) == 1 else
            " (IfcSpaces %s joined as one volume)" % ", ".join(rep["space_names"]) if ids else
            "")]
        if len(ids) > 1:
            notes.append("%d opening(s) between the spaces left open%s" % (
                len(rep["passages"]), "".join(
                    "; %s (%.2f m2)" % (p["name"], p["area_m2"]) for p in rep["passages"])))
            if rep["joined_area_m2"] > 0:
                notes.append("spaces touching over %.2f m2: open to each other there"
                             % rep["joined_area_m2"])
            for p in rep["closed_openings"]:
                notes.append("opening %s filled by an %s: kept closed" % (p["name"], p["fill"]))
        if rep["failed"]:
            notes.append("elements whose geometry failed: " + ", ".join(
                "%s x%d" % kv for kv in sorted(rep["failed"].items())))
        return v, f, fl, names, notes, rep, "ifc"
    if ext in (".dxf", ".3dm"):
        from . import cad
        reader = cad.read_dxf if ext == ".dxf" else cad.read_3dm
        v, f, fl, names, rep = reader(path)
        notes = ["%d triangles on %d layers" % (len(f), len(names))]
        if rep["skipped"]:
            notes.append("entities without surface, not imported: " + ", ".join(
                "%s x%d" % kv for kv in sorted(rep["skipped"].items())))
        if rep["file_unit"] and rep["file_unit"] != unit:
            notes.append("the file declares its unit as '%s' (you chose '%s')"
                         % (rep["file_unit"], unit))
        if unit not in UNIT_SCALE or up_axis not in UP_AXES:
            raise ValueError("unit must be m/cm/mm and up_axis z/y")
        return to_metres_z_up(v, unit, up_axis), f, fl, names, notes, rep, ext[1:]
    if ext == ".skp":
        from . import skp
        _ignored_frame("SketchUp", unit, up_axis)
        tmp = tempfile.mkdtemp(prefix="auralis_skp_")
        try:
            obj = os.path.join(tmp, "model.obj")
            lines = skp.to_obj(path, obj)
            notes = ["SketchUp model converted by OpenSKP (metres, Z up, one layer per "
                     "material)"] + [ln.split(" -> ")[0].strip() for ln in lines
                                     if ln.startswith(("bounding", "WARNING"))]
            v, f, fl, names = import_obj(obj, unit="m", up_axis="z")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return v, f, fl, names, notes, {"converter": lines}, "skp"
    v, f, fl, names = import_obj(path, unit=unit, up_axis=up_axis)
    return v, f, fl, names, [], {}, "obj"


def read_model(path, unit="m", up_axis="z", ifc_space=None, ifc_exclude=None):
    """Any supported file -> (verts (nv,3) metres Z up, faces (nf,3), face_layer idx,
    layer names, notes). The tuple form of `load_model`."""
    v, f, fl, names, notes, _rep, _fmt = _read_any(path, unit, up_axis, ifc_space, ifc_exclude)
    return v, f, fl, names, notes


@dataclass(repr=False, eq=False)
class Model:
    """Triangles in metres, Z up, each on a named layer (the unit of material assignment).

    vertices (n, 3) float64, faces (m, 3) int64 vertex indices, face_layer (m,) int32 index
    into layer_names. `units` and `up_axis` say how the file was read (it is converted
    already), `notes` are the reader's remarks and `report` its details (for example the
    Odeon surface number of each face, `report["face_surface"]`, for .Par files)."""
    vertices: np.ndarray
    faces: np.ndarray
    face_layer: np.ndarray
    layer_names: list
    path: str | None = None
    format: str | None = None
    units: str = "m"
    up_axis: str = "z"
    notes: list = field(default_factory=list)
    report: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        self.face_layer = np.asarray(self.face_layer, dtype=np.int32).reshape(-1)
        self.layer_names = [str(n) for n in self.layer_names]
        if len(self.face_layer) != len(self.faces):
            raise ValueError("face_layer needs one entry per face (%d faces, %d entries)"
                             % (len(self.faces), len(self.face_layer)))
        if len(self.faces) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise ValueError("faces refer to vertices that do not exist")
        if len(self.face_layer) and (self.face_layer.min() < 0
                                     or self.face_layer.max() >= len(self.layer_names)):
            raise ValueError("face_layer refers to layers that do not exist")
        self._checked = None

    def __repr__(self):
        return ("Model(%d vertices, %d triangles, %d layers%s)"
                % (len(self.vertices), len(self.faces), len(self.layer_names),
                   ", from %s" % os.path.basename(self.path) if self.path else ""))

    @property
    def scale(self):
        """Factor applied to the file's coordinates to get metres."""
        return UNIT_SCALE[self.units]

    @property
    def bounds(self):
        """(min, max) corners of the bounding box, in metres."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def triangles(self):
        """(m, 3, 3) corner coordinates of every face."""
        return self.vertices[self.faces]

    def face_areas(self):
        """Area of every triangle, m2."""
        t = self.triangles
        return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    def area_by_layer(self):
        """{layer name: total area in m2}, in layer order."""
        a = np.bincount(self.face_layer, weights=self.face_areas(),
                        minlength=len(self.layer_names))
        return {n: float(a[i]) for i, n in enumerate(self.layer_names)}

    def check(self, transition_hz=None, exclusions=None):
        """The geometry check report (dict): layers, closure, volume, findings (open edges,
        overlaps, small gaps...). Short edges and gaps are judged against a quarter wavelength
        at `transition_hz` when given. Same report as the app's import check."""
        from . import meshcheck
        default = transition_hz is None and exclusions is None
        if default and self._checked is not None:
            return self._checked
        summary, _closed = meshcheck.analyse(self.vertices, self.faces, self.face_layer,
                                             self.layer_names, transition_hz=transition_hz,
                                             exclusions=exclusions)
        if default:
            self._checked = summary
        return summary

    def is_closed(self):
        """True when the model encloses its air (watertight, by topology or at voxel scale)."""
        return bool(self.check()["check"]["watertight"])

    def volume(self):
        """Enclosed air volume in m3 (closed objects inside excluded), or None if not closed."""
        return self.check()["volume_m3"]

    def to_obj(self, path, header=None):
        """Write an OBJ in metres, Z up, one `usemtl` per layer. Loading it back with the
        default options gives the same vertices, and the same faces when they are already
        grouped by layer (the writer groups them)."""
        write_obj(path, self.vertices, self.faces, self.face_layer, self.layer_names,
                  header=header if header is not None else
                  "Auralis model: metres, Z up, one usemtl per layer")


def load_model(path, unit="m", up_axis="z", ifc_space=None, ifc_exclude=None):
    """Read a room model into a `Model` (metres, Z up), dispatching on the file extension.

    unit: "m", "cm" or "mm", the unit of the file's coordinates (OBJ, Par, DXF, 3DM).
    up_axis: "z" or "y"; a Y-up model is turned Z-up (OBJ, Par, DXF, 3DM).
    ifc_space: GlobalId of an IfcSpace whose closed shell becomes the room, each face on the
    layer of the nearest building element. Several GlobalIds (a list, or one comma-separated
    string) join their spaces into one room (coupled rooms): faces where two spaces touch
    are open, and an opening element between two chosen spaces is an open passage unless a
    window fills it. None reads the building elements themselves.
    ifc_exclude: IFC classes left out (default: ifc.DEFAULT_EXCLUDE).
    IFC and SketchUp files are in metres with Z up by definition. Formats that need an
    optional package raise ImportError naming it when it is missing."""
    path = os.fspath(path)
    check_frame(unit, up_axis)
    v, f, fl, names, notes, rep, fmt = _read_any(path, unit, up_axis, ifc_space, ifc_exclude)
    frame_fixed = fmt in ("ifc", "skp")
    return Model(v, f, fl, names, path=path, format=fmt,
                 units="m" if frame_fixed else unit, up_axis="z" if frame_fixed else up_axis,
                 notes=list(notes), report=rep)
