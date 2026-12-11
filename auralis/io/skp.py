#!/usr/bin/env python3
"""SketchUp .skp (2013-2020) to OBJ with OpenSKP: metres, Z up, one `usemtl` per material."""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

# This file also runs as a plain script in a separate Python that has OpenSKP (which needs a
# newer numpy than some Auralis environments): it imports nothing from Auralis.

INCH = 0.0254
TIMEOUT_S = 600
DEFAULT_PY = os.path.expanduser("~/auralis-tools/skp-venv/bin/python")
INSTALL_HINT = ("pip install openskp in this Python (pip install 'auralis[skp]'), or install it "
                "in its own environment and point AURALIS_SKP_PYTHON at that interpreter: "
                "python3 -m venv ~/auralis-tools/skp-venv && ~/auralis-tools/skp-venv/bin/pip "
                "install openskp; or export the model to .obj from SketchUp")


def resolve(mat_id, names):
    return names.get(mat_id) if mat_id is not None else None


def instance_material(inst, names):
    """Material painted on a group / component instance (legacy key or VFF D107 tag)."""
    from openskp import _core
    mid = inst.get("material_id")
    if mid is None:
        d007 = next((c for c in inst.get("children", []) if c.get("tag") == "D007"), None)
        d107 = d007 and next((c for c in d007["children"] if c["tag"] == "D107"), None)
        if d107:
            mid = _core.parse_var_int(d107["payload"], 0, len(d107["payload"]))
    return resolve(mid, names)


def triangles_by_material(path):
    """{material name: (n, 3, 3) triangles in metres}, every placed instance flattened. A
    face takes its front material, else its back one, else its group's (SketchUp's rule)."""
    from openskp import _core
    from openskp._face_groups import reconstruct_loop_vertices
    parsed = _core.full_parse(path)
    defs, names = parsed["defs_dict"], parsed.get("material_id_to_name", {})
    out = defaultdict(list)

    def walk(def_id, matrix, inherited, active):
        d = defs.get(def_id)
        if d is None:
            return
        b = d["builder"]
        for f in b.faces.values():
            mat = (resolve(f.get("material_id"), names) or resolve(f.get("back_material_id"), names)
                   or inherited or "default")
            loops = [lv for lv in (reconstruct_loop_vertices(lp, b.edges) for lp in f["loops"]) if lv]
            if not loops:
                continue
            for tri in _core.triangulate_face_3d(b.vertices, loops, f["normal"]):
                if all(v in b.vertices for v in tri):
                    out[mat].append([_core.transform_point(b.vertices[v], matrix) for v in tri])
        for inst in b.instances:
            ref = inst["ref_idx"]
            if ref in active:
                raise SystemExit("recursive component %r" % ref)
            walk(ref, _core.multiply_matrices(matrix, inst["matrix"]),
                 instance_material(inst, names) or inherited, active | {ref})

    walk("ROOT", [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1.0], None, frozenset())
    return {k: np.asarray(v, dtype=np.float64) * INCH for k, v in out.items()}


def areas(tris):
    return 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)


def write_obj(path, groups):
    """Triangles per material -> OBJ, vertices merged at the micrometre, degenerate faces
    dropped. Returns the number of vertices."""
    verts, idx = [], {}
    lines = ["# from SketchUp by auralis.io.skp (OpenSKP): metres, Z up"]
    for mat in sorted(groups):
        lines.append("g %s\nusemtl %s" % (mat, mat))
        for tri in groups[mat]:
            ids = []
            for p in tri:
                key = tuple(np.round(p, 6))
                if key not in idx:
                    idx[key] = len(verts) + 1
                    verts.append(key)
                ids.append(idx[key])
            if len(set(ids)) == 3:
                lines.append("f %d %d %d" % tuple(ids))
    with open(path, "w") as fh:
        fh.write("\n".join("v %.6f %.6f %.6f" % v for v in verts) + "\n" + "\n".join(lines) + "\n")
    return len(verts)


def convert(skp_path, obj_path, keep=None):
    """Convert in this Python (needs OpenSKP). Returns the report lines: area and triangle
    count per material, dropped materials (with a warning), bounding box."""
    report = []
    groups = triangles_by_material(os.path.abspath(skp_path))
    report.append("materials (area m2, triangles):")
    for m in sorted(groups):
        t = groups[m]
        report.append("  %-28s %10.2f  %6d%s" % (m, areas(t).sum(), len(t),
                                                "" if not keep or m.startswith(keep) else "   DROPPED"))
    if keep:
        dropped = {m: areas(t).sum() for m, t in groups.items() if not m.startswith(keep)}
        groups = {m: t for m, t in groups.items() if m.startswith(keep)}
        if dropped:
            report.append("WARNING: %.2f m2 dropped outside %s*: %s"
                          % (sum(dropped.values()), keep, ", ".join(sorted(dropped))))
    if not groups:
        raise ValueError("no surface found in the SketchUp model")
    allt = np.concatenate(list(groups.values()))
    lo, hi = allt.reshape(-1, 3).min(0), allt.reshape(-1, 3).max(0)
    n_v = write_obj(obj_path, groups)
    report.append("bounding box %s .. %s m; %d triangles, %d vertices -> %s"
                  % (np.round(lo, 3), np.round(hi, 3), len(allt), n_v, obj_path))
    return report


def python():
    """The interpreter that runs the conversion: AURALIS_SKP_PYTHON, else this one when it has
    OpenSKP, else the default separate environment."""
    env = os.environ.get("AURALIS_SKP_PYTHON")
    if env:
        return env
    if importlib.util.find_spec("openskp") is not None:
        return sys.executable
    return DEFAULT_PY


def available():
    """True when some interpreter can convert SketchUp files."""
    return os.path.isfile(python())


def to_obj(skp_path, obj_path):
    """Convert, in this Python when it has OpenSKP (and AURALIS_SKP_PYTHON is unset), else in
    the separate interpreter. Returns the report lines. Raises ValueError with the reason
    when no interpreter has OpenSKP or the conversion fails."""
    py = python()
    if py == sys.executable and not os.environ.get("AURALIS_SKP_PYTHON"):
        try:
            return convert(skp_path, obj_path)
        except Exception as exc:
            raise ValueError("SketchUp conversion failed (OpenSKP reads SketchUp 2013-2020 "
                             "files): %s" % exc) from exc
    if not available():
        raise ValueError("SketchUp import needs OpenSKP, not found in this Python nor at %s. %s"
                         % (py, INSTALL_HINT))
    code = "import runpy, sys; sys.argv[0] = %r; runpy.run_path(%r, run_name='__main__')" % (
        __file__, os.path.abspath(__file__))
    try:
        out = subprocess.run([py, "-c", code, os.path.abspath(skp_path), os.path.abspath(obj_path)],
                             capture_output=True, text=True, timeout=TIMEOUT_S,
                             cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        raise ValueError("SketchUp conversion took more than %d s: export the model to .obj "
                         "from SketchUp instead" % TIMEOUT_S)
    if out.returncode != 0 or not os.path.exists(obj_path):
        tail = (out.stderr or out.stdout or "").strip().splitlines()[-3:]
        raise ValueError("SketchUp conversion failed (OpenSKP reads SketchUp 2013-2020 files): "
                         + " | ".join(tail))
    return [ln.rstrip() for ln in out.stdout.splitlines() if ln.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert a SketchUp .skp file (2013-2020) to OBJ: "
                                             "metres, Z up, one usemtl per material. Needs OpenSKP.")
    ap.add_argument("skp", help="input .skp file")
    ap.add_argument("obj", help="output .obj file")
    ap.add_argument("--keep", default=None,
                    help="keep only the materials starting with this prefix (e.g. mat_CR3_): "
                         "source / receiver markers and their colours are dropped, loudly")
    a = ap.parse_args(argv)
    for line in convert(a.skp, a.obj, keep=a.keep):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
