# -*- coding: utf-8 -*-
"""The built-in material libraries as dicts: engine presets, grounds, pyroomacoustics, local Odeon."""
from __future__ import annotations

import json
import os
import re

import numpy as np

ALPHA_MAX = 0.95
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PACKAGE, "data")
PRA_FILE = os.path.join(DATA_DIR, "pyroomacoustics_materials.json")
# Odeon's library is licensed for local research use: it is read where it lies (a checkout's
# data_odeon folder, or AURALIS_ODEON_MATERIALS) and never shipped with the package.
ODEON_FILE = os.path.join(os.path.dirname(PACKAGE), "data_odeon", "raw", "Material.Li8")
ODEON_ENV = "AURALIS_ODEON_MATERIALS"
# The BRAS room materials: a CC BY-SA table in a checkout's BRAS folder (kept apart from the MIT
# package data), written by BRAS/bras_material_library.py.
BRAS_ROOMS_FILE = os.path.join(os.path.dirname(PACKAGE), "BRAS", "materials",
                               "bras_rooms_materials.json")

LIBRARIES = {
    "auralis": {"id": "auralis", "name": "Auralis presets", "redistributable": True,
                "license": "MIT"},
    "pyroomacoustics": {"id": "pyroomacoustics", "name": "pyroomacoustics (Vorländer tables)",
                        "redistributable": True, "license": "MIT (EPFL-LCAV)"},
    "odeon_local": {"id": "odeon_local", "name": "Odeon library (local, research licence)",
                    "redistributable": False,
                    "license": "Odeon A/S - research use only, do not redistribute"},
    "odeon_rooms": {"id": "odeon_rooms", "name": "Odeon room materials (local, research licence)",
                    "redistributable": False,
                    "license": "Odeon A/S - research use only, do not redistribute"},
    "bras": {"id": "bras", "name": "BRAS measured materials (local)", "redistributable": False,
             "license": "BRAS database (TU Berlin), CC BY-SA 4.0: credit, share-alike for "
                        "derived tables (DepositOnce record v3)"},
    "bras_rooms": {"id": "bras_rooms", "name": "BRAS room materials (TU Berlin, CC BY-SA 4.0)",
                   "redistributable": True,
                   "license": "CC BY-SA 4.0, BRAS (TU Berlin): Brinkmann, Aspöck, Ackermann, "
                              "Lepa, Vorländer and Weinzierl. Credit them; derived tables stay "
                              "CC BY-SA"},
    "custom": {"id": "custom", "name": "My materials", "redistributable": True,
               "license": "user"},
}

_PRESET_CATEGORY = {
    "concrete": "Hard surfaces", "brick": "Hard surfaces", "marble": "Hard surfaces",
    "plaster": "Hard surfaces", "drywall": "Lightweight constructions",
    "wood_panel": "Wood", "wood_floor": "Floors", "parquet": "Floors",
    "glass_window": "Glazing", "glass_heavy": "Glazing", "carpet_thin": "Floors",
    "carpet_heavy": "Floors", "curtain_heavy": "Curtains", "acoustic_tile": "Ceiling absorbers",
    "acoustic_foam": "Absorbers", "audience": "Audience", "metal_panel": "Lightweight constructions",
    "door_wood": "Wood", "water_surface": "Outdoor", "grass": "Outdoor", "default": "Generic",
    "opening": "Openings",
}


def material_dict(mid, library, name, category, absorption, scattering, source,
                  description="", a63=None, physical=None):
    """One library entry. Absorption is clipped to ALPHA_MAX (flagged by `clipped`) and
    rounded to 4 decimals; `scattering` is one broadband value."""
    a = np.asarray(absorption, dtype=float)
    clipped = bool((a > ALPHA_MAX).any() or (a63 is not None and a63 > ALPHA_MAX))
    return {"id": mid, "library": library, "name": name, "category": category,
            "description": description,
            "absorption": np.clip(a, 0.0, ALPHA_MAX).round(4).tolist(),
            "absorption_63": None if a63 is None else round(min(max(a63, 0.0), ALPHA_MAX), 4),
            "scattering": round(float(scattering), 4), "source": source,
            "license": LIBRARIES[library]["license"], "clipped": clipped,
            "physical": physical}


def preset_materials():
    """The engine presets (auralis.engine.materials), one broadband scattering each."""
    from auralis.engine import materials as mat_lib
    out = []
    for name in mat_lib.PRESET_NAMES:
        p = mat_lib.PRESETS[name]
        out.append(material_dict("auralis:" + name, "auralis", name.replace("_", " ").capitalize(),
                                 _PRESET_CATEGORY.get(name, "Generic"), p["absorption"],
                                 float(np.mean(p["scattering"])), "Auralis engine preset"))
    return out


def ground_materials():
    """Outdoor grounds: the Nord2000 impedance classes, Delany-Bazley on a semi-infinite
    ground. Their phase is known, so image sources get the ground effect in open scenes."""
    from auralis.engine import ground, poromat
    out = []
    for key, (sigma, desc) in ground.GROUND_CLASSES.items():
        spec = ground.ground_spec(key)
        name = "Ground class %s: %s" % (key, desc.split(" (")[0].lower())
        out.append(material_dict("auralis:ground_" + key, "auralis", name, "Outdoor ground",
                                 poromat.alpha_bands(spec), 0.1,
                                 "Nord2000 impedance class %s (Jonasson and Storeheier, SP Rapport "
                                 "2001:11, Table 3.1)" % key,
                                 description="%s. Effective flow resistivity %g kPa.s/m2, "
                                             "Delany-Bazley model on a semi-infinite ground."
                                 % (desc, sigma / 1e3),
                                 physical={"type": "ground", "class": key, "sigma": sigma,
                                           "model": "delany_bazley"}))
    return out


def pyroomacoustics_materials(path=PRA_FILE):
    """Vorländer's tables as shipped by pyroomacoustics (MIT). A table without 8 kHz repeats
    its 4 kHz value, said in the description; other lengths are skipped."""
    if not os.path.exists(path):
        print("[Auralis] WARNING: the pyroomacoustics material table is missing (%s): "
              "that library is empty" % path)
        return []
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for cat, entries in data["absorption"].items():
        for key, e in entries.items():
            c = list(e["coeffs"])
            desc = e.get("description", key)
            if len(c) == 6:
                c.append(c[-1])
                desc += " [8 kHz value repeated from 4 kHz: not in the source table]"
            elif len(c) != 7:
                continue
            out.append(material_dict("pyroomacoustics:" + key, "pyroomacoustics", desc[:90],
                                     cat, c, 0.15,
                                     "Vorländer, Auralization (2008), via pyroomacoustics",
                                     description=desc))
    return out


def odeon_path():
    """Where the local Odeon library is looked for: AURALIS_ODEON_MATERIALS, else the
    data_odeon folder next to the package (a source checkout)."""
    return os.environ.get(ODEON_ENV) or ODEON_FILE


def odeon_materials(path=None):
    """The local Odeon Material.Li8 (63 Hz + 7 octaves) when the file is present, else []."""
    path = path or odeon_path()
    if not os.path.exists(path):
        if os.environ.get(ODEON_ENV):
            print("[Auralis] WARNING: %s points to %s, which does not exist: no Odeon library"
                  % (ODEON_ENV, path))
        return []
    lines = [l.rstrip("\r\n") for l in open(path, encoding="utf-8-sig")]
    out = []
    for i, line in enumerate(lines[:-1]):
        m = re.match(r"^(\d+)\s+(.*)$", line.strip())
        if not m:
            continue
        fields = dict((k.strip().rstrip("*"), v.strip())
                      for k, v in re.findall(r"\{([^=}]+)=([^}]*)\}", m.group(2)))
        vals = lines[i + 1].split()
        if "/Area" in vals:
            vals = vals[:vals.index("/Area")]
        try:
            a = [float(x) for x in vals]
        except ValueError:
            continue
        name = fields.get("Product name", "Odeon %s" % m.group(1))
        if len(a) != 8 or name.lower().startswith("transparent"):
            continue    # 'Transparent' means "no surface" in Odeon: meaningless here
        layered = "LayerType" in m.group(2)
        out.append(material_dict(
            "odeon_local:%s" % m.group(1), "odeon_local", name,
            fields.get("Category", "Odeon"), a[1:], 0.15,
            "Odeon Material.Li8 #%s" % m.group(1),
            description=("Layer model available in the source (not used yet). " if layered else "")
            + "The 63 Hz value feeds the wave band.",
            a63=a[0]))
    return out


def bras_room_materials(path=BRAS_ROOMS_FILE):
    """The BRAS room materials (CR1-CR4, initial and fitted estimates) when the table of a
    checkout is present, else []. Each keeps its third-octave table (the wave band follows
    it); its octaves are the means of their thirds, as the BRAS bench manifests."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        table = json.load(fh)
    out = []
    for e in table["materials"]:
        sc = e["scattering_octaves"]
        m = material_dict("bras_rooms:" + e["key"], "bras_rooms", e["name"], e["category"],
                          e["absorption"], float(np.mean(sc)), table["credit"],
                          description="%s Scattering per octave: %s (the mean is the default)."
                          % (e["description"], ", ".join("%.2f" % x for x in sc)),
                          a63=e.get("absorption_63"))
        m["absorption_thirds"] = {"f": list(e["absorption_thirds"]["f"]),
                                  "alpha": np.clip(e["absorption_thirds"]["alpha"], 0.0,
                                                   ALPHA_MAX).round(4).tolist()}
        out.append(m)
    return out


def builtin_materials(local=True):
    """Every built-in entry, in library order; `local` adds what a checkout holds besides the
    package: the Odeon library if present, and the BRAS room materials."""
    out = preset_materials() + ground_materials() + pyroomacoustics_materials()
    return out + odeon_materials() + bras_room_materials() if local else out
