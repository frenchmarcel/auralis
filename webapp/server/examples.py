# -*- coding: utf-8 -*-
"""Example project built on first launch: a small furnished meeting room, concerts in Odeon hall
models (local data), the BRAS rooms CR1-CR4 of TU Berlin, and a Paris street with real recordings.
Everything is derived from the source files or the material library, nothing is tuned."""
from __future__ import annotations

import json
import math
import os
import re
import threading

import numpy as np

from . import directivities as dirlib
from . import heads as headlib
from . import meshcheck, parfile
from . import objects as objlib
from . import sim as simlib
from . import sounds as soundlib
from . import trajectory as trajlib
from .store import new_id, now

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOMS = os.path.join(REPO, "data_odeon", "rooms")
MARK = "examples.json"
VERSION = 8               # 1: halls + CR2. 6: the Paris street with real recordings. 7: the
                          # BRAS rooms CR1, CR3 and CR4. 8: a small meeting room that runs in about
                          # a minute on a CPU. The examples of versions 2-5 are no longer built: a
                          # store that has them keeps them.
# Without a GPU, a newcomer must see results quickly: only the examples estimated under
# CPU_AUTO_RUN_S each, and CPU_AUTO_BUDGET_S in all (shortest first), start on their own.
# The others wait with their estimate and a Run button.
CPU_AUTO_RUN_S = 60.0
CPU_AUTO_BUDGET_S = 120.0
ODEON_DIR = os.path.join(REPO, "data_odeon")
BRAS_DIR = os.path.join(REPO, "BRAS")
# key, geometry name, bench manifest (BRAS/: geometry converted from BRAS, materials fitted by
# BRAS, measurement positions and air of the session), CC BY-SA 4.0
BRAS_ROOMS = [
    ("cr1_door30", "Coupled rooms, door open 30.4° (BRAS CR1)",
     "CR1/cr1_door3_dodecahedron_fitted31_dir.json"),
    ("cr1_door4", "Coupled rooms, door open 4.1° (BRAS CR1)",
     "CR1/cr1_door1_dodecahedron_fitted31_dir.json"),
    ("cr2", "Seminar room (BRAS CR2)", "CR2/cr2_dodecahedron_fitted31_dir.json"),
    ("cr3", "Chamber music hall (BRAS CR3)", "CR3/cr3_dodecahedron_fitted31_dir.json"),
    ("cr4", "Auditorium (BRAS CR4)", "CR4/cr4_dodecahedron_fitted31_dir.json"),
]
BRAS_DODECA = os.path.join(BRAS_DIR, "CR2", "ita_dodeca_directivity.json")
BRAS_DODECA_NAME = "ITA dodecahedron (BRAS)"
BRAS_CREDIT = ("BRAS database, TU Berlin (Brinkmann et al., DepositOnce), CC BY-SA 4.0")
HALLS = [  # key, hall, Odeon model, ensemble
    ("musikverein", "Musikverein, Vienna", "Musikverein", "mozart40"),
    ("goteborg", "Konserthus, Gothenburg", "Goteborg_Koncerthus", "mahler1"),
    ("rfh", "Royal Festival Hall, London", "Royal_Festival_Hall", "bruckner8"),
]
STAGE = re.compile(r"stage|podium|platform", re.I)
AUDIENCE = re.compile(r"audience|seat|stall|parterre|chair|parkett", re.I)
NOT_MAIN = re.compile(r"back ?stage|choir|box|balcon|gallery|wall|riser", re.I)
_lock = threading.Lock()


def _horizontal(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return np.abs(n[:, 2]) > 0.9 * np.linalg.norm(n, axis=1)


def _stage_and_audience(v, f, fl, names):
    """Horizontal faces of the stage and of the main audience area, from surface names."""
    tri = v[f]
    horiz = _horizontal(tri)
    stage = np.array([bool(STAGE.search(names[k])) and not NOT_MAIN.search(names[k]) for k in fl])
    aud = np.array([bool(AUDIENCE.search(names[k])) and not NOT_MAIN.search(names[k]) for k in fl])
    return tri[stage & horiz], tri[aud & horiz]


def _floor_under(tri, xy):
    """Height of the lowest audience floor right under `xy` (stalls under a balcony)."""
    a, b, c = tri[:, 0, :2], tri[:, 1, :2], tri[:, 2, :2]

    def side(p, q, r):
        return (q[:, 0] - p[:, 0]) * (r[1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[0] - p[:, 0])

    d1, d2, d3 = side(a, b, xy), side(b, c, xy), side(c, a, xy)
    hit = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
    if hit.any():
        return float(tri[hit][:, :, 2].mean(axis=1).min())
    near = tri.reshape(-1, 3)
    near = near[np.linalg.norm(near[:, :2] - xy, axis=1) < 3.0]
    return float(near[:, 2].min()) if len(near) else float(np.median(tri[:, :, 2]))


def _placement(stage, aud):
    """Conductor on the stage front edge facing the audience, stage size, and two
    listening points on the hall axis (a third and three quarters into the stalls)."""
    w_s = meshcheck.triangle_areas(stage)
    w_a = meshcheck.triangle_areas(aud)
    cs = (stage.mean(axis=1) * w_s[:, None]).sum(0) / w_s.sum()
    ca = (aud.mean(axis=1) * w_a[:, None]).sum(0) / w_a.sum()
    a = (ca - cs)[:2]
    a /= np.linalg.norm(a)
    lat = np.array([-a[1], a[0]])
    ps, pa = stage.reshape(-1, 3), aud.reshape(-1, 3)
    u_s = (ps[:, :2] - cs[:2]) @ a
    front, back = u_s.max(), u_s.min()
    conductor = np.r_[cs[:2] + (front - 0.6) * a, np.median(ps[:, 2])]
    width = 0.9 * float(np.ptp((ps[:, :2] - cs[:2]) @ lat))
    depth = max(2.0, 0.9 * float(front - back) - 0.6)
    u_a = (pa[:, :2] - conductor[:2]) @ a
    far = float(np.percentile(u_a, 95))
    listeners = []
    for frac in (0.35, 0.75):
        xy = conductor[:2] + frac * far * a
        listeners.append(np.r_[xy, _floor_under(aud, xy) + 1.2])
    facing = math.degrees(math.atan2(a[1], a[0]))
    return conductor, facing, width, depth, listeners


def _nudge(sim, geometry, mesh, library, closure):
    """Move invalid receivers sideways/up until the validation accepts them."""
    for _ in range(12):
        v = simlib.validate(sim, geometry, mesh, library, closure)
        bad = [r for r in v["receivers"] if not r["valid"]]
        if not bad:
            return v
        for r in sim["receivers"]:
            if any(b["id"] == r["id"] for b in bad):
                r["position"][0] += 0.7
                r["position"][2] += 0.2
    return simlib.validate(sim, geometry, mesh, library, closure)


def _hall(store, library, sid, key, hall, model, ensemble_id):
    par = os.path.join(ROOMS, model + ".Par")
    matfile = os.path.join(ROOMS, model + ".Mat")
    ens = next((e for e in soundlib.ensembles() if e["id"] == ensemble_id), None)
    if not (os.path.exists(par) and os.path.exists(matfile) and ens):
        return None
    v, f, fl, surf_names, rep = parfile.read_par(par)
    mat = parfile.read_mat(matfile)
    if mat is None:
        return None
    stage, aud = _stage_and_audience(v, f, fl, surf_names)
    if not len(stage) or not len(aud):
        return None
    # one layer per material of the Odeon model, with the model's own coefficients
    table = mat["materials"]
    face_mat, face_scat = [], []
    for s in rep["face_surface"]:
        midx, scat = mat["surfaces"].get(int(s), mat["surfaces"].get(-int(s), (1, 0.05)))
        face_mat.append(min(max(midx, 1), len(table)) - 1)
        face_scat.append(scat)
    face_mat, face_scat = np.array(face_mat), np.array(face_scat)
    used = sorted(set(face_mat.tolist()))
    names = []
    for k in used:
        nm = table[k][2] or "Material %d" % (k + 1)
        names.append(nm if nm not in names else "%s (%d)" % (nm, k + 1))
    fl2 = np.array([used.index(k) for k in face_mat], dtype=np.int32)
    closure = {}
    summary, closed = meshcheck.analyse(v, f, fl2, names, closure_out=closure)
    for layer in summary["layers"]:
        layer["kind"] = "room"
    with open(par, "rb") as fh:
        src = fh.read()
    meta = dict(summary, name=hall, unit_in="m", up_axis_in="z", objects=[],
                import_notes=["Odeon model with its own material table (example)"])
    g = store.create_geometry(sid, meta, v, f, fl2, names, closed, src, model + ".Par",
                              closure=closure or None)
    m = store.create_simulation(g["id"], "Concert – " + ens["title"].split(" (")[0])
    for k, name in zip(used, names):
        lib_id, alpha, _ = table[k]
        scat = float(np.mean(face_scat[face_mat == k]))
        mm = library.add_local("odeon_rooms", "%s:%d" % (key, k + 1), table[k][2], "Odeon · " + hall,
                               alpha[1:8], scat,
                               "Odeon model of the %s, material #%d (library id %d)" % (hall, k + 1, lib_id),
                               a63=alpha[0])
        m["layers"][name] = {"material_id": mm["id"], "scattering": round(scat, 3)}
    conductor, facing, width, depth, listeners = _placement(stage, aud)
    mesh, closure_g = store.load_mesh(g["id"]), store.load_closure(g["id"])
    for _ in range(8):
        # the stage outline from surface names can reach past its back wall: shrink
        # the layout until every player is in the air
        m["sources"], _scale = soundlib.ensemble_sources(ens, conductor.tolist(), facing, width,
                                                         depth, "E1_")
        m["receivers"] = []
        chk = simlib.validate(m, g, mesh, library, closure_g)
        if all(x["valid"] for x in chk["sources"]):
            break
        depth *= 0.85
        width *= 0.95
    m["receivers"] = [{"id": "R%d" % (i + 1), "name": nm, "position": p.round(3).tolist(),
                       "azimuth_deg": round((facing + 180) % 360, 1), "elevation_deg": 0.0}
                      for i, (nm, p) in enumerate(zip(("Stalls, centre", "Stalls, rear"), listeners))]
    m["description"] = ("%s on the stage of the %s, with the materials of the Odeon model."
                        % (ens["title"].split(" (")[0], hall))
    v_ = _nudge(m, g, mesh, library, closure_g)
    store.save_simulation(m)
    return {"simulation": m["id"], "ok": v_["ok_to_run"], "blocking": v_["blocking"]}


def _bras_dodecahedron(store):
    """Id of the ITA dodecahedron of BRAS: the built-in entry (the bench's table, its spectrum
    included). Without it, the table is imported once into the store, with a warning."""
    if "bras-ita-dodecahedron" in dirlib.bras_builtins():
        return "bras-ita-dodecahedron"
    print("[Auralis] WARNING: no built-in BRAS dodecahedron; importing %s into the store"
          % BRAS_DODECA, flush=True)
    for d in dirlib.listing(store.root):
        if d.get("kind") == "imported" and d.get("name") == BRAS_DODECA_NAME:
            return d["id"]
    return dirlib.import_file(store.root, BRAS_DODECA, BRAS_DODECA_NAME,
                              os.path.basename(BRAS_DODECA))["id"]


def _bras_room(store, library, sid, key, name, manifest_path):
    """A BRAS room as in the validation bench: its geometry, its materials (absorption and
    scattering per octave, 63 Hz from the mean of its three third octaves), the dodecahedron at
    the measured LS positions, the microphones at the MP positions (facing LS1) and the air of
    the session. The positions are kept exactly: nothing is nudged."""
    path = os.path.join(BRAS_DIR, manifest_path)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        man = json.load(fh)
    obj = os.path.join(os.path.dirname(path), man["geometry"]["obj"])
    v, f, fl, names, notes = meshcheck.import_model(obj, "m", "z")
    closure = {}
    summary, closed = meshcheck.analyse(v, f, fl, names, closure_out=closure)
    for layer in summary["layers"]:
        layer["kind"] = "room"
    with open(obj, "rb") as fh:
        src = fh.read()
    meta = dict(summary, name=name, unit_in="m", up_axis_in="z", objects=[],
                import_notes=["BRAS geometry converted for the validation bench (BRAS/%s), "
                              "CC BY-SA 4.0" % os.path.dirname(manifest_path)] + list(notes))
    g = store.create_geometry(sid, meta, v, f, fl, names, closed, src, os.path.basename(obj),
                              closure=closure or None)
    room = key.split("_")[0]
    m = store.create_simulation(g["id"], "BRAS measurement positions")
    for layer in names:
        spec = man["materials"].get(layer)
        if spec is None:
            continue
        full = spec.get("absorption_full") or {}
        a63 = None
        if full.get("f"):
            fa = dict(zip(full["f"], full["alpha"]))
            if all(x in fa for x in (50.0, 63.0, 80.0)):
                a63 = round(float(np.mean([fa[50.0], fa[63.0], fa[80.0]])), 4)
        scat = spec.get("scattering", 0.1)
        scat_mean = float(np.mean(scat))
        label = layer.replace("mat_%s_" % room.upper(), "")
        mm = library.add_local("bras", "%s:%s" % (room, layer), "BRAS %s – %s" % (room.upper(), label),
                               "BRAS " + room.upper(), spec["absorption"], scat_mean,
                               "BRAS %s bench manifest (absorption fitted by BRAS to the measured "
                               "reverberation time), CC BY-SA 4.0" % room.upper(), a63=a63)
        m["layers"][layer] = {"material_id": mm["id"],
                              "scattering": ([round(float(x), 4) for x in scat]
                                             if isinstance(scat, list) else round(scat_mean, 4))}
    eng = man.get("engine", {})
    m["settings"].update(temperature_c=float(eng.get("temperature_c", 20.0)),
                         humidity_percent=float(eng.get("humidity_percent", 50.0)))
    if room == "cr1":
        # the reverberation chamber decays in 5-7.5 s (T30 at 125 Hz-2 kHz): the automatic length,
        # from the whole model's Eyring estimate, ends before a 45 dB decay there
        m["settings"].update(mode="advanced", solvers="geometrical", ir_length_s=8.0)
    dodeca = _bras_dodecahedron(store)
    pos = {}
    for pr in man["pairs"]:
        ls, mp = pr["label"].split("-")
        pos[ls], pos[mp] = pr["source"], pr["receiver"]
    sources = sorted(k for k in pos if k.startswith("LS"))
    mics = sorted((k for k in pos if k.startswith("MP")), key=lambda k: int(k[2:]))
    speech = next((s for s in soundlib.odeon_sounds().values()
                   if s["track"] == "SI Harvard Word Lists Male"), None)
    m["sources"] = [{"id": ls, "name": "Dodecahedron %s" % ls,
                     "position": [float(x) for x in pos[ls]], "directivity": dodeca,
                     "azimuth_deg": 0.0, "elevation_deg": 90.0, "gain_db": 0.0,
                     **({"sound_id": speech["id"]} if speech and ls == sources[0] else {})}
                    for ls in sources]
    s1 = np.asarray(pos[sources[0]], float)
    m["receivers"] = []
    for mp in mics:
        d = s1 - np.asarray(pos[mp], float)
        m["receivers"].append({"id": mp, "name": "Microphone %s" % mp,
                               "position": [float(x) for x in pos[mp]],
                               "azimuth_deg": round(math.degrees(math.atan2(d[1], d[0])) % 360, 1),
                               "elevation_deg": 0.0})
    m["description"] = ("%s from the BRAS database: measured geometry, materials, positions and "
                        "air. Data: %s." % (name, BRAS_CREDIT))
    store.save_simulation(m)
    v_ = simlib.validate(m, g, store.load_mesh(g["id"]), library, store.load_closure(g["id"]))
    return {"simulation": m["id"], "ok": v_["ok_to_run"], "blocking": v_["blocking"],
            "example": name}


MEETING_NAME = "Meeting room"
MEETING_SIZE = (6.0, 4.5, 2.8)       # m, a meeting room for eight, z up
MEETING_OPENINGS = [                 # layer, wall (normal axis, side), span along it, z span
    ("Door", (0, 0), (0.4, 1.3), (0.0, 2.1)),
    ("Window", (1, 0), (1.0, 5.0), (0.9, 2.3)),
]
MEETING_MATERIALS = {                # library materials of a typical office meeting room
    "Walls": "pyroomacoustics:plasterboard",
    "Ceiling": "pyroomacoustics:ceiling_fissured_tile",
    "Floor": "pyroomacoustics:carpet_thin",
    "Window": "pyroomacoustics:double_glazing_10mm",
    "Door": "pyroomacoustics:wooden_door",
}
MEETING_TABLE = (3.2, 2.25)          # centre of the table (x, y)
MEETING_TABLE_SCALE = (1.25, 1.1, 1.0)
MEETING_EAR_Z = 1.2                  # seated ear and mouth height
MEETING_SPEECH = "SI Harvard Word Lists Male"


def _box_room(size, openings, names):
    """Closed box with each opening as its own layer. Every face is cut on the same
    coordinate breaks, so neighbouring faces share their edges (a watertight mesh)."""
    br = [{0.0, size[0]}, {0.0, size[1]}, {0.0, size[2]}]
    for _name, (ax, _side), (a0, a1), (z0, z1) in openings:
        br[1 - ax] |= {a0, a1}
        br[2] |= {z0, z1}
    br = [sorted(b) for b in br]
    verts, index, faces, fl = [], {}, [], []

    def vid(p):
        k = tuple(round(float(c), 6) for c in p)
        if k not in index:
            index[k] = len(verts)
            verts.append(k)
        return index[k]

    for axis in range(3):
        ua, va = [a for a in range(3) if a != axis]
        winding = 1 if axis != 1 else -1                 # sign of e_ua x e_va along the axis
        for side in (0, 1):
            for u0, u1 in zip(br[ua][:-1], br[ua][1:]):
                for v0, v1 in zip(br[va][:-1], br[va][1:]):
                    um, vm = (u0 + u1) / 2, (v0 + v1) / 2
                    if axis == 2:
                        name = "Ceiling" if side else "Floor"
                    else:
                        name = next((n for n, wall, span, zs in openings
                                     if wall == (axis, side) and span[0] < um < span[1]
                                     and zs[0] < vm < zs[1]), "Walls")
                    quad = []
                    for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
                        p = [0.0, 0.0, 0.0]
                        p[axis], p[ua], p[va] = side * size[axis], u, v
                        quad.append(vid(p))
                    if winding != (1 if side == 0 else -1):    # normals into the room
                        quad = quad[::-1]
                    faces += [quad[:3], [quad[0], quad[2], quad[3]]]
                    fl += [names.index(name)] * 2
    return (np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64),
            np.array(fl, dtype=np.int32), list(names))


def _meeting_objects(dims):
    """Table, eight chairs, a bookshelf and a screen on a cabinet, from the catalog dims
    (the visual models' own size when they are downloaded)."""
    L, W, _H = MEETING_SIZE
    tx, ty = MEETING_TABLE
    k = MEETING_TABLE_SCALE
    half_w, half_d = 0.5 * dims["dining_table"][0] * k[0], 0.5 * dims["dining_table"][1] * k[1]
    _, cd, _ = dims["dining_chair_02"]
    _, sd, _ = dims["Shelf_01"]
    _, bd, bh = dims["modern_wooden_cabinet"]
    items = [("dining_table", "Meeting table", (tx, ty, 0.0), 0.0, list(k))]
    n = 0
    for x in (tx - 0.75, tx, tx + 0.75):
        for side, rot in ((-1, 180.0), (1, 0.0)):         # a chair faces -y in its own frame
            n += 1
            items.append(("dining_chair_02", "Chair %d" % n,
                          (x, ty + side * (half_d + cd / 2 - 0.08), 0.0), rot, None))
    for side, rot, name in ((-1, 90.0, "Chair at the head"), (1, -90.0, "Chair at the foot")):
        items.append(("dining_chair_02", name, (tx + side * (half_w + cd / 2 - 0.05), ty, 0.0),
                      rot, None))
    items += [
        ("Shelf_01", "Bookshelf", (1.2, W - sd / 2 - 0.03, 0.0), 0.0, None),
        ("modern_wooden_cabinet", "Screen cabinet", (L - bd / 2 - 0.04, ty, 0.0), -90.0, None),
        ("Television_01", "Screen", (L - bd / 2 - 0.04, ty, bh), -90.0, None),
        ("potted_plant_01", "Plant", (L - 0.4, W - 0.4, 0.0), 0.0, None),
    ]
    return [{"id": "O%d" % (i + 1), "catalog_id": cid, "name": name,
             "position": [round(c, 4) for c in pos], "rotation_deg": rot,
             "scale": scale or [1.0, 1.0, 1.0]}
            for i, (cid, name, pos, rot, scale) in enumerate(items)]


def _obj_text(v, f, fl, names, title):
    lines = ["# Auralis example: %s (generated, z up, metres)" % title]
    lines += ["v %.4f %.4f %.4f" % tuple(p) for p in v]
    for k, name in enumerate(names):
        lines += ["g " + name, "usemtl " + name]
        lines += ["f %d %d %d" % tuple(t + 1) for t in f[fl == k]]
    return ("\n".join(lines) + "\n").encode()


def _meeting_room(store, library, sid):
    """A small furnished meeting room from simple geometry and library materials: one talker
    at the head of the table, two listeners at the table. Light enough to run in about a
    minute without a GPU, so a newcomer sees results, parameters and the auralizer at once."""
    missing = [mid for mid in MEETING_MATERIALS.values() if library.get(mid) is None]
    if missing:
        raise ValueError("library materials missing: %s" % ", ".join(missing))
    names = ["Walls", "Ceiling", "Floor", "Window", "Door"]
    v, f, fl, names = _box_room(MEETING_SIZE, MEETING_OPENINGS, names)
    closure = {}
    summary, closed = meshcheck.analyse(v, f, fl, names, closure_out=closure)
    for layer in summary["layers"]:
        layer["kind"] = "room"
    meta = dict(summary, name="Meeting room (6 x 4.5 m)", unit_in="m", up_axis_in="z",
                objects=[], import_notes=["generated room with catalog furniture (example)"])
    g = store.create_geometry(sid, meta, v, f, fl, names, closed,
                              _obj_text(v, f, fl, names, "meeting room"), "meeting_room.obj",
                              closure=closure or None)
    catalog = objlib.load_catalog()
    items = _meeting_objects({e["id"]: e["dims"] for e in catalog["objects"]})
    v2, f2, fl2, names2, owners = objlib.assemble((v, f, fl, names), items, catalog)
    summary, closed2 = meshcheck.analyse(v2, f2, fl2, names2, closure=store.load_closure(g["id"]))
    store.save_assembled(g["id"], v2, f2, fl2, closed2, names2, owners)
    for layer in summary["layers"]:
        layer["kind"] = "object" if layer["name"].startswith(objlib.LAYER_PREFIX) else "room"
    g.update(summary)
    g["objects"] = items
    store.save_geometry(g)

    m = store.create_simulation(g["id"], "Talk at the table")
    for n in names2:
        m["layers"][n] = (objlib.default_layer_settings(catalog, n)
                          if n.startswith(objlib.LAYER_PREFIX)
                          else {"material_id": MEETING_MATERIALS[n], "scattering": None})
    head = next(o for o in items if o["name"] == "Chair at the head")
    speech = next((s for s in soundlib.odeon_sounds().values()
                   if s["track"] == MEETING_SPEECH), None)
    m["sources"] = [{"id": "S1", "name": "Talker at the head of the table",
                     "position": [round(head["position"][0] + 0.1, 3), MEETING_TABLE[1],
                                  MEETING_EAR_Z],
                     "directivity": "voice", "azimuth_deg": 0.0, "elevation_deg": 0.0,
                     "gain_db": 0.0, "sound_id": speech["id"] if speech else "gen:speechish"}]
    middle = next(o for o in items if o["name"] == "Chair 4")
    foot = next(o for o in items if o["name"] == "Chair at the foot")
    m["receivers"] = [
        {"id": "R1", "name": "Seat in the middle of the table", "position": [
            middle["position"][0], round(middle["position"][1] - 0.05, 3), MEETING_EAR_Z],
         "azimuth_deg": 270.0, "elevation_deg": 0.0},
        {"id": "R2", "name": "Seat at the foot of the table", "position": [
            foot["position"][0], foot["position"][1], MEETING_EAR_Z],
         "azimuth_deg": 180.0, "elevation_deg": 0.0}]
    for r in m["receivers"]:                           # each listener faces the talker
        d = np.asarray(m["sources"][0]["position"]) - np.asarray(r["position"])
        r["azimuth_deg"] = round(math.degrees(math.atan2(d[1], d[0])) % 360, 1)
    m["settings"]["background_noise"] = "NC-30"
    m["description"] = (
        "A meeting room for eight (6 x 4.5 x 2.8 m): plasterboard walls, a suspended mineral "
        "tile ceiling, thin carpet, a window and a door, furniture from the object library. "
        "A person talks at the head of the table. It runs in about a minute without a GPU: "
        "look at the results, then listen in the auralizer. Materials: the library's "
        "pyroomacoustics tables (Vorlaender), background noise NC-30 for the STI. %s"
        % ("Voice: Odeon's Harvard sentences (local licence)." if speech else
           "Voice: the synthetic speech-like signal (pick any sound in the auralizer)."))
    v_ = _nudge(m, g, store.load_mesh(g["id"]), library, store.load_closure(g["id"]))
    store.save_simulation(m)
    return {"simulation": m["id"], "ok": v_["ok_to_run"], "blocking": v_["blocking"],
            "example": MEETING_NAME}


FABIAN_CREDIT = ("FABIAN HRTF database, TU Berlin (Brinkmann et al., JAES 2017), CC BY 4.0")


def _street_sound(store, name, x, fs, credit=None):
    """A sound of the store's library (sounds/<id>.wav + .json), like an uploaded one."""
    from auralis.engine.wavio import write_wav
    d = os.path.join(store.root, "sounds")
    sid = new_id("u")
    write_wav(os.path.join(d, sid + ".wav"), np.asarray(x, np.float32), fs)
    meta = {"id": sid, "name": name, "kind": "uploaded", "duration_s": round(len(x) / fs, 2),
            "created": now()}
    if credit:
        meta["credit"] = credit
    with open(os.path.join(d, sid + ".json"), "w") as fh:
        json.dump(meta, fh)
    return sid, os.path.join(d, sid + ".wav")


PARIS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "examples", "paris")
PARIS_T, PARIS_FS = 40.0, 32000
# City hum: ISO 717-1 spectrum No. 2 (urban road traffic, A-weighted, normalised), summed into
# octaves (-14.5 / -10.2 / -7.2 / -3.9 / -6.4 dB, the standard's octave spectrum), 4 and 8 kHz
# continued at its -2 dB per third-octave slope, set to 60 dB(A): the background of a busy
# city centre. Octave levels, dB re 20 uPa, 125 Hz - 8 kHz.
CITY_HUM_60DBA = [61.5, 58.3, 55.9, 55.9, 52.2, 46.9, 43.0]
# Emission levels (orders of magnitude of the road-noise literature, CNOSSOS-EU / Harmonoise; not
# fitted): a car at 30 km/h passes at ~66 dB(A) at 7.5 m, i.e. 83.5 dB(A) at 1 m; with a
# background noise the renders set every track to 60 dB(A) at 1 m first (speech), hence the gains.
CAR_GAIN_DB = 83.5 - 60.0
FLOW_GAIN_DB = {"boulevard": 24.0, "street": 18.0}     # a lane of traffic seen from its end
PARIS_LIGHTING = {"preset": "daylight", "env_intensity": 1.0, "sun_intensity": 3.0,
                  "sun_azimuth_deg": 210.0, "sun_elevation_deg": 38.0, "sun_color": "#fff3e0",
                  "view_lights": True, "exposure_ev": 0.0}


def _paris_simulation(store, library, sid, sim_name):
    """The Paris street's geometry (OpenStreetMap; its textured display model and lighting), its
    three materials and a simulation of it: (geometry, simulation, layer names)."""
    import shutil
    obj = os.path.join(PARIS_DIR, "street.obj")
    v, f, fl, names, notes = meshcheck.import_model(obj, unit="m", up_axis="z")
    summary, closed = meshcheck.analyse(v, f, fl, names)
    for layer in summary["layers"]:
        layer["kind"] = "room"
    meta = dict(summary, name="Réaumur Street, Paris (OpenStreetMap)", unit_in="m", up_axis_in="z",
                objects=[], import_notes=["(c) OpenStreetMap contributors, ODbL; heights from "
                                          "storey counts (tools/osm_street.py)"] + list(notes))
    with open(obj, "rb") as fh:
        g = store.create_geometry(sid, meta, v, f, fl, names, closed, fh.read(), "rue_reaumur.obj")
    glb = os.path.join(PARIS_DIR, "reaumur.glb")
    if os.path.exists(glb):
        shutil.copyfile(glb, os.path.join(store.geometry_dir(g["id"]), "visual.glb"))
        g["visual"] = {"filename": "reaumur.glb", "bytes": os.path.getsize(glb), "uploaded": now(),
                       "transform": {"position": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0],
                                     "scale": 1.0, "up_axis": "y"},
                       "lighting": dict(PARIS_LIGHTING)}
        store.save_geometry(g)
    stone = [0.6 * a + 0.4 * b for a, b in zip((0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05),
                                               (0.18, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02))]
    mats = {}
    for n, label, ab, sc in (("facade", "facade (limestone, 40 % windows)", stone, 0.2),
                             ("roof", "roof (zinc)", (0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.04), 0.1),
                             ("ground", "road and sidewalks (asphalt)",
                              (0.01, 0.01, 0.015, 0.02, 0.02, 0.02, 0.02), 0.1)):
        # names are unique: a store that has the other Paris example reuses its materials
        found = [e for e in library.custom if e.get("name") == "Paris street example – " + label]
        mats[n] = (found[0]["id"] if found else library.add_custom(
            "Paris street example – " + label, "Paris street example",
            "Paris street example.", list(ab), sc)["id"])
    m = store.create_simulation(g["id"], sim_name)
    for n in names:
        m["layers"][n] = {"material_id": mats.get(n, mats["facade"]), "scattering": None}
    return g, m, names


def _paris_drive(a, b, speed, t0, T=PARIS_T):
    """Hold at a until t0, drive to b at speed, hold there; waypoints within [0, T]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t1 = t0 + L / speed
    wps = [(a, 0.0)] + ([(a, t0)] if t0 > 0 else [])
    if t1 <= T:
        wps += [(b, t1)] + ([(b, T)] if t1 < T else [])
    else:
        wps += [(a + (b - a) * (T - t0) / (t1 - t0), T)]
    return trajlib.clean_path({"waypoints": [{"position": [round(float(x), 3) for x in p],
                                              "t": round(t, 3)} for p, t in wps],
                               "orientation": "follow"}, "path")


PARIS_LANES = (-2.2, 1.3, 4.8)                   # lanes centred between the facades
PARIS_V30 = 30.0 / 3.6


def _paris_pedestrian(m, T=PARIS_T):
    a, b = (70.0, -6.8, 1.6), (70.0 + 1.4 * T, -6.8, 1.6)
    m["receivers"] = [{"id": "R1", "name": "Pedestrian (south sidewalk, walking east)",
                       "position": list(a), "azimuth_deg": 0.0, "elevation_deg": 0.0,
                       "path": trajlib.clean_path({"waypoints": [{"position": list(a), "t": 0.0},
                                                                 {"position": list(b), "t": T}],
                                                   "orientation": "follow"}, "path")}]


def _paris_ship_render(store, m, req, wav, meta_json, credits):
    """A finished animated render of m from the example's files: True when they exist."""
    import shutil
    if not os.path.exists(wav):
        return False
    info = store.create_motion(m["id"], req)
    d = store.motion_dir(m["id"], info["id"])
    shutil.copyfile(wav, os.path.join(d, "render.wav"))
    meta = json.load(open(meta_json)) if os.path.exists(meta_json) else {
        "fs": PARIS_FS, "duration_s": PARIS_T, "render_s": None, "credits": [FABIAN_CREDIT],
        "doppler": True, "warnings": [], "background_noise": None, "turns": None}
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    with open(os.path.join(d, "credits.txt"), "w", encoding="utf-8") as fh:
        fh.write("Paris street walk. Buildings: (c) OpenStreetMap contributors, ODbL.\n"
                 "Credits (required by the licences):\n" + "".join(
                     "  - %s\n" % c for c in credits))
    store.set_motion(m["id"], info["id"], status="done", finished=now())
    return True


PARIS_SOUNDS_DIR = os.path.join(PARIS_DIR, "sounds")
# a heavy vehicle at 30 km/h: ~6 dB over a car (order of magnitude of CNOSSOS-EU, not fitted)
BUS_GAIN_DB = CAR_GAIN_DB + 6.0
CROWD_GAIN_DB = 6.0                  # a group of a few people: +6 dB of a normal voice
PARIS_HUM_DBA = 60.0                 # the recorded city hum at the pedestrian, as CITY_HUM_60DBA
# pedestrian groups: (id, name, position, recording, offset in it (s)), 1.1-3 m off the facades
# as OpenStreetMap draws them (the south side steps back to y -13...-17 west of Saint-Denis Street;
# the walk is at y -6.8); Saint-Denis Street (pedestrian) between x 43.5 and 59.5
PARIS_CROWDS = [("G1", "People, south side (Saint-Denis corner)", (38.0, -11.8, 1.6), 566891, 0.0),
                ("G2", "People, south sidewalk (cafe)", (88.0, -7.9, 1.6), 634880, 0.0),
                ("G3", "People, south sidewalk (boulevard corner)", (141.0, -9.0, 1.6), 869048, 0.0),
                ("G4", "People, north sidewalk (west)", (8.0, 9.4, 1.6), 634880, 25.0),
                ("G5", "People, north sidewalk (Saint-Denis corner)", (62.0, 9.8, 1.6), 869048, 30.0),
                ("G6", "People, north sidewalk (east)", (110.0, 9.9, 1.6), 566891, 30.0),
                ("G7", "People, Saint-Denis Street", (51.0, 20.0, 1.6), 566891, 15.0),
                ("G8", "People, south side (west)", (-30.0, -14.0, 1.6), 869048, 15.0)]
PARIS_REC_RENDERS = (
    ("walk_recordings_full_physics", "Full physics (wave band to 250 Hz)", "both"),
    ("walk_recordings_geometrical", "Geometrical solver only", "geometrical"))
# short names and credits of the Freesound recordings (titles and links are in sounds.json)
PARIS_SOUND_NAMES = {522221: "Car (Peugeot 308)", 268622: "Car (VW Golf)", 451668: "Bus engine",
                     635757: "Boulevard traffic", 451516: "Side street traffic",
                     512142: "Paris traffic hum", 566891: "People talking 1",
                     634880: "People talking 2", 869048: "People talking 3"}


def _short_credit(e):
    """'author (freesound.org/s/id), CC0' from a sounds.json entry."""
    m = re.search(r"^.* by ([^()]+?) \((freesound\.org/s/\d+)/?\), (CC0)", e["credit"])
    return "%s (%s), %s" % m.groups() if m else e["credit"]


def _measured_head():
    """The FABIAN head when it is installed (data_hrtf/, not in the repository), else the model."""
    return "fabian" if any(h["id"] == "fabian" and h["available"] for h in headlib.listing()) \
        else "model"


def _paris_recording(store, rec_id, index, cache):
    """(sound id, path, credit) of a recording of data/examples/paris/sounds in the store's
    library, added once per recording."""
    if rec_id not in cache:
        e = index[str(rec_id)]
        x, fs = soundlib.load_sound(os.path.join(PARIS_SOUNDS_DIR, e["file"]))
        credit = _short_credit(e)
        sid, wav = _street_sound(store, PARIS_SOUND_NAMES[rec_id], x, fs, credit=credit)
        cache[rec_id] = (sid, wav, credit)
    return cache[rec_id]


def _paris_recordings(store, library, sid):
    """The Paris street walk with real CC0 recordings from Freesound. Its two renders come
    finished: nothing runs."""
    with open(os.path.join(PARIS_SOUNDS_DIR, "sounds.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    g, m, names = _paris_simulation(store, library, sid,
                                    "Walk to Sébastopol Boulevard")
    cache = {}
    hum_sid, hum_wav, hum_credit = _paris_recording(store, 512142, index, cache)
    m["settings"].update(mode="advanced", solvers="both", transition_hz=250.0, open_scene=True,
                         head=_measured_head(), ir_length_s=1.5, background_noise=list(CITY_HUM_60DBA),
                         background_recording={"sound_id": hum_sid, "dba": PARIS_HUM_DBA,
                                               "path": hum_wav, "name": PARIS_SOUND_NAMES[512142],
                                               "credit": hum_credit})
    lanes, v30 = PARIS_LANES, PARIS_V30
    movers = [("C1", "Car 1", (-100, lanes[1]), (200, lanes[1]), 0.0, 522221, 0.0, CAR_GAIN_DB),
              ("C2", "Car 2", (-100, lanes[0]), (200, lanes[0]), 11.0, 268622, 0.0, CAR_GAIN_DB),
              ("C3", "Car 3", (-100, lanes[2]), (200, lanes[2]), 22.0, 522221, 20.0, CAR_GAIN_DB),
              ("B1", "Bus (boulevard)", (157.2, -60), (162.0, 60), 5.0, 451668, 0.0, BUS_GAIN_DB)]
    flows = [("F1", "Traffic, west end", (-98.0, 1.3, 0.6), 451516, 0.0, "street"),
             ("F2", "Traffic, boulevard south", (156.5, -60.0, 0.6), 635757, 0.0, "boulevard"),
             ("F3", "Traffic, boulevard north", (162.0, 60.0, 0.6), 635757, 30.0, "boulevard")]
    strips = []

    def add(src, rec_id, offset):
        snd, wav, credit = _paris_recording(store, rec_id, index, cache)
        m["sources"].append(dict(src, directivity="omni", azimuth_deg=0.0, elevation_deg=0.0,
                                 sound_id=snd))
        strips.append({"source_id": src["id"], "sound_id": snd, "gain_db": 0.0, "path": wav,
                       "credit": credit, "loop": True, "offset_s": float(offset)})
    for cid, cname, a, b, t0, rec, off, gain in movers:
        path = _paris_drive((a[0], a[1], 0.5), (b[0], b[1], 0.5), v30, t0)
        add({"id": cid, "name": cname, "position": path["waypoints"][0]["position"],
             "gain_db": gain, "path": path}, rec, off)
    for fid, fname, pos, rec, off, kind in flows:
        add({"id": fid, "name": fname, "position": list(pos), "gain_db": FLOW_GAIN_DB[kind]},
            rec, off)
    for gid, gname, pos, rec, off in PARIS_CROWDS:
        add({"id": gid, "name": gname, "position": list(pos), "gain_db": CROWD_GAIN_DB},
            rec, off)
    _paris_pedestrian(m)
    m["description"] = ("Réaumur Street in Paris, from OpenStreetMap, with real recordings. A "
                        "pedestrian walks to Sébastopol Boulevard while cars and a bus pass. "
                        "Two finished renders: full physics, and the geometrical solver only.")
    if m["settings"]["head"] == "model":
        m["description"] += (" The two renders were made with the measured FABIAN head. It is not "
                             "installed here, so new runs use the spherical model head.")
    store.save_simulation(m)
    v_ = simlib.validate(m, g, store.load_mesh(g["id"]), library, store.load_closure(g["id"]))
    out = {"simulation": m["id"], "ok": v_["ok_to_run"], "blocking": v_["blocking"],
           "queue": False, "example": "Paris street"}
    credits = sorted({st["credit"] for st in strips} | {hum_credit}) + [FABIAN_CREDIT]
    requests = {}
    for stem, label, solvers in PARIS_REC_RENDERS:
        sim = json.loads(json.dumps(m))
        sim["settings"]["solvers"] = solvers
        req = {"simulation": sim, "receiver_id": "R1", "strips": strips, "duration_s": PARIS_T,
               "doppler": True, "reverb_dt": 0.75, "master_db": 0.0, "label": label,
               "turn_taking": None, "background_noise": True}
        if solvers == "both":
            req["wave_max_runs"] = 4000          # a run per key of the walker's ears, uncapped
        if not _paris_ship_render(store, m, req, os.path.join(PARIS_DIR, stem + ".wav"),
                                  os.path.join(PARIS_DIR, stem + ".json"), credits):
            requests[stem] = req
    if requests:
        out["motion_requests"] = requests
    return out


def _gpu_present(jobs):
    """True when the job manager's engine probe found a GPU (waits for the probe)."""
    wait = getattr(jobs, "wait_probe", None)
    if wait is not None:
        wait(90.0)
    return bool(getattr(jobs, "gpu", False))


def _cpu_estimate(store, library, sim_id):
    """Rough CPU run time (s) of a simulation, or None when it cannot be estimated."""
    m = store.get_simulation(sim_id)
    g = store.get_geometry(m["geometry_id"])
    try:
        est = simlib.estimate_runtime(m, g, store.load_mesh(g["id"]), library, gpu=False,
                                      closure=store.load_closure(g["id"]), root=store.root)
        return float(est["total_s"])
    except Exception as exc:                  # a run the estimate cannot price waits for the user
        print("[Auralis] WARNING: no run-time estimate for example %s: %s" % (sim_id, exc),
              flush=True)
        return None


def _fmt_duration(s):
    return "about %d s" % max(10, round(s, -1)) if s < 90 else "about %d min" % round(s / 60.0)


def _schedule(store, library, built, gpu):
    """Which built examples to queue now. With a GPU: all of them. Without one: the light
    ones only, shortest first (CPU_AUTO_RUN_S each, CPU_AUTO_BUDGET_S in all). The others get
    their CPU estimate and a note: the user starts them from the home page or the editor."""
    todo = [b for b in built if b.get("ok") and b.get("queue", True)]
    if gpu:
        return todo
    for b in todo:
        b["estimate_s"] = _cpu_estimate(store, library, b["simulation"])
    picked, total = [], 0.0
    for b in sorted(todo, key=lambda b: float("inf") if b["estimate_s"] is None
                    else b["estimate_s"]):
        est = b["estimate_s"]
        if est is not None and est <= CPU_AUTO_RUN_S and total + est <= CPU_AUTO_BUDGET_S:
            picked.append(b)
            total += est
            continue
        b["queue"] = False
        b["note"] = ("Not started: no GPU on this machine%s. Press Run to compute it."
                     % ("" if est is None else ", %s on the CPU" % _fmt_duration(est)))
        print("[Auralis] example '%s' not started automatically (no GPU, estimate %s): "
              "run it from the app." % (b.get("example"), "unknown" if est is None
                                        else "%.0f s" % est), flush=True)
    return [b for b in todo if b in picked]


def install(store, library, jobs=None, run=True, force=False):
    """Create the 'Examples' project (once, unless forced) and queue its runs; a store
    made by an older version only gets the examples added since. Examples whose data is
    missing are skipped with a reason; without a GPU only the light runs start on their own."""
    with _lock:
        mark = os.path.join(store.root, MARK)
        old = None
        if os.path.exists(mark) and not force:
            with open(mark) as fh:
                old = json.load(fh)
            if old.get("version", 1) >= VERSION:
                return old
        since = old.get("version", 1) if old else 0
        p = None
        if old:
            try:
                p = store.get_project(old["project_id"])
            except KeyError:                      # deleted: the new examples get a new one
                p = None
        if p is None:
            p = store.create_project("Examples",
                                     "Ready-made scenes: a small meeting room to start with, "
                                     "concerts in Odeon's hall models (their own materials, local "
                                     "licence), the BRAS rooms of TU Berlin (measured geometry, "
                                     "materials and positions) and a Paris street with real "
                                     "recordings.")

        def guarded(fn, *a):
            try:
                return fn(store, library, *a)
            except Exception as exc:              # an example must never break the app
                print("[Auralis] WARNING: example not built (%s): %s: %s"
                      % (fn.__name__.strip("_"), type(exc).__name__, exc), flush=True)
                return {"error": "%s: %s" % (type(exc).__name__, exc)}

        built, skipped = [], []

        def skip(example, reason):
            print("[Auralis] example '%s' skipped: %s" % (example, reason), flush=True)
            skipped.append({"example": example, "reason": reason})

        if since < 8:
            s = store.create_space(p["id"], MEETING_NAME, "")
            built.append(dict(guarded(_meeting_room, s["id"]), example=MEETING_NAME))
        if since < 1:
            s = store.create_space(p["id"], "Concert halls", "")
            halls = [dict(r, example=spec[1]) for spec in HALLS
                     for r in [guarded(_hall, s["id"], *spec)] if r]
            built.extend(halls)
            if not halls:                         # no local Odeon data: no empty space
                store.delete_space(s["id"])
                skip("Concert halls (%s)" % ", ".join(h[1].split(",")[0] for h in HALLS),
                     "needs the local Odeon data (data_odeon/), which is not part of the "
                     "repository" if not os.path.isdir(ODEON_DIR) else
                     "the Odeon hall models or recordings were not found in data_odeon/")
        if since < 7:
            # a store from before version 7 already has CR2 (its own space): the others join
            rooms = BRAS_ROOMS if since < 1 else [x for x in BRAS_ROOMS if x[0] != "cr2"]
            s = store.create_space(p["id"], "BRAS rooms (TU Berlin)", "")
            for spec in rooms:
                r = guarded(_bras_room, s["id"], *spec)
                if r:
                    built.append(dict(r, example=spec[1]))
                else:
                    skip(spec[1], "its bench manifest BRAS/%s is missing" % spec[2])
        if since < 6:
            r = guarded(_paris_recordings,
                        store.create_space(p["id"], "Paris street", "")["id"])
            if r:
                r.pop("motion_requests", None)
                built.append(dict(r, example=r.get("example",
                                                   "Paris street")))
        motions = {b["simulation"]: b.pop("motion", None) for b in built if b.get("simulation")}
        if run and jobs is not None:
            for b in _schedule(store, library, built, _gpu_present(jobs)):
                m = store.get_simulation(b["simulation"])
                jobs.submit(m)
                req = motions.get(b["simulation"])
                if req:
                    rinfo = store.create_motion(m["id"], req)
                    jobs.submit_motion(m, rinfo)
                    b["motion_render"] = rinfo["id"]
        info = {"version": VERSION, "project_id": p["id"],
                "examples": (old["examples"] if old and old.get("project_id") == p["id"] else [])
                + built,
                "skipped": skipped}
        with open(mark, "w") as fh:
            json.dump(info, fh, indent=1)
        return info
