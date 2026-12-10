# -*- coding: utf-8 -*-
"""The app's material library: the built-in libraries of auralis.materials, plus local and user materials."""
from __future__ import annotations

import json
import os

import numpy as np

from auralis.engine import materials as mat_lib
from auralis.engine.bands import CENTERS
from auralis.materials.builders import (PANEL_KINDS, Z0, gamma_from_input,  # noqa: F401
                                        perforated_alpha, perforated_spec, porous_alpha,
                                        porous_spec, table_alpha)
from auralis.materials.builders import (clean_spec, octaves_from_thirds,  # noqa: F401
                                        parse_alpha_text, spec_alpha, spec_curve, spec_family)
from auralis.materials.library import (ALPHA_MAX, LIBRARIES, ODEON_FILE,  # noqa: F401
                                       PRA_FILE, builtin_materials)
from auralis.materials.library import material_dict as _material
from auralis.materials.library import ground_materials as _grounds  # noqa: F401
from auralis.materials.library import odeon_materials as _odeon  # noqa: F401
from auralis.materials.library import preset_materials as _presets  # noqa: F401
from auralis.materials.library import pyroomacoustics_materials as _pyroomacoustics  # noqa: F401


def _name_key(name):
    """Names compare without case and extra spaces."""
    return " ".join(str(name).split()).casefold()


class Library:
    """All materials, plus persistence of the user's own ones."""

    def __init__(self, custom_path):
        self.custom_path = custom_path
        self.reload()

    def reload(self):
        self.builtin = builtin_materials()
        self.custom = []
        if os.path.exists(self.custom_path):
            with open(self.custom_path, encoding="utf-8") as fh:
                self.custom = json.load(fh)
        self.local = []
        if os.path.exists(self.local_path):
            with open(self.local_path, encoding="utf-8") as fh:
                self.local = json.load(fh)

    @property
    def local_path(self):
        """Materials extracted from local data (Odeon room models, BRAS): never redistributed."""
        return os.path.join(os.path.dirname(self.custom_path), "materials_local.json")

    def add_local(self, library, key, name, category, absorption, scattering, source,
                  description="", a63=None):
        """Idempotent: the same `key` (e.g. 'musikverein:9') always maps to one material."""
        mid = "%s:%s" % (library, key)
        for m in self.local:
            if m["id"] == mid:
                return m
        m = _material(mid, library, name, category, absorption, scattering, source,
                      description=description, a63=a63)
        self.local.append(m)
        tmp = self.local_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.local, fh, indent=1)
        os.replace(tmp, self.local_path)
        return m

    def _save(self):
        tmp = self.custom_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.custom, fh, indent=1)
        os.replace(tmp, self.custom_path)

    def all(self):
        mats = self.builtin + self.local + self.custom
        present = sorted({m["library"] for m in mats} | {"custom"})
        return {"bands_hz": [int(c) for c in CENTERS],
                "libraries": [LIBRARIES[k] for k in LIBRARIES if k in present],
                "materials": mats}

    def get(self, mid):
        for m in self.builtin + self.local + self.custom:
            if m["id"] == mid:
                return m
        return None

    def add_custom(self, name, category, description, absorption, scattering, physical=None,
                   a63=None, thirds=None):
        """a63: optional 63 Hz alpha, used by the wave band only. thirds: optional
        {"f", "alpha"} third-octave table; the octaves are then the means of its thirds (as
        the BRAS bench), and the wave band follows the table. Names are unique among your
        materials (case and extra spaces ignored)."""
        if thirds is not None:
            if physical:
                raise ValueError("a physical material defines its own curve: no third-octave "
                                 "table")
            if a63 is not None:
                raise ValueError("the third-octave table gives the low end: no separate 63 Hz "
                                 "value")
            f = np.asarray(thirds.get("f"), dtype=float)
            ta = np.asarray(thirds.get("alpha"), dtype=float)
            octaves, a63 = octaves_from_thirds(f, ta)
            if absorption is not None and not np.allclose(absorption, octaves, atol=5e-4):
                raise ValueError("the octave values do not match the third-octave table "
                                 "(each octave is the mean of its three thirds): send the table "
                                 "alone")
            absorption = octaves
            thirds = {"f": [round(float(x), 3) for x in f],
                      "alpha": np.clip(ta, 0.0, ALPHA_MAX).round(4).tolist()}
        name = self._check_name(name) if name is not None and str(name).strip() else None
        if absorption is None:
            raise ValueError("absorption needs %d octave values (125 Hz - 8 kHz)" % mat_lib.N_BANDS)
        a = np.asarray(absorption, dtype=float)
        if a.shape != (mat_lib.N_BANDS,):
            raise ValueError("absorption needs %d octave values (125 Hz - 8 kHz)" % mat_lib.N_BANDS)
        if not np.all(np.isfinite(a)) or (a < 0).any():
            raise ValueError("absorption values must be finite and >= 0")
        if a63 is not None:
            a63 = float(a63)
            if not np.isfinite(a63) or a63 < 0:
                raise ValueError("the 63 Hz absorption must be finite and >= 0")
            if physical:
                raise ValueError("a physical material defines its own low-frequency curve: "
                                 "no separate 63 Hz value")
        if not 0.0 <= float(scattering) <= 1.0:
            raise ValueError("scattering must be within [0, 1]")
        n = self._next_number()
        if name is None:
            taken = {_name_key(m["name"]) for m in self.custom}
            name, k = "Material %d" % n, 2
            while _name_key(name) in taken:
                name, k = "Material %d (%d)" % (n, k), k + 1
        m = _material("custom:%d" % n, "custom", name,
                      category or "Custom", a, scattering, "User", description or "",
                      a63=a63, physical=physical)
        if thirds is not None:
            m["absorption_thirds"] = thirds
        self.custom.append(m)
        self._save()
        return m

    def delete_custom(self, mid):
        if not mid.startswith("custom:"):
            raise ValueError("only your own materials can be deleted")
        before = len(self.custom)
        self.custom = [m for m in self.custom if m["id"] != mid]
        if len(self.custom) == before:
            raise KeyError(mid)
        self._mark_issued(int(mid.split(":")[1]))
        self._save()

    # -- ids, rename, duplicate ------------------------------------------------
    @property
    def _seq_path(self):
        return os.path.join(os.path.dirname(self.custom_path), "materials_custom_seq.json")

    def _last_issued(self):
        try:
            with open(self._seq_path, encoding="utf-8") as fh:
                return int(json.load(fh)["last"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0

    def _mark_issued(self, n):
        n = max(n, self._last_issued())
        tmp = self._seq_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"last": n}, fh)
        os.replace(tmp, self._seq_path)

    def _next_number(self):
        """A custom id is never reused: a simulation still naming a deleted material must
        show it missing, not silently pick up the next material created."""
        n = 1 + max([int(m["id"].split(":")[1]) for m in self.custom] + [self._last_issued()])
        self._mark_issued(n)
        return n

    def _check_name(self, name, exclude=None):
        name = " ".join(str(name or "").split())
        if not name:
            raise ValueError("a material name cannot be empty")
        if len(name) > 200:
            raise ValueError("a material name is at most 200 characters")
        for m in self.custom:
            if m["id"] != exclude and _name_key(m["name"]) == _name_key(name):
                raise ValueError("one of your materials is already named '%s'" % m["name"])
        return name

    def rename_custom(self, mid, name):
        """Only the name changes: the id (what simulations store) and the data stay."""
        if not mid.startswith("custom:"):
            if self.get(mid) is None:
                raise KeyError(mid)
            raise ValueError("only your own materials can be renamed: duplicate this one first")
        m = next((x for x in self.custom if x["id"] == mid), None)
        if m is None:
            raise KeyError(mid)
        m["name"] = self._check_name(name, exclude=mid)
        self._save()
        return m

    def duplicate(self, mid, name=None):
        """A custom copy of any material (new id). A copy of a library material keeps its
        source, licence and redistributability; `derived_from` names the original."""
        src = self.get(mid)
        if src is None:
            raise KeyError(mid)
        if name is None or not str(name).strip():
            base = "%s (copy)" % src["name"]
            taken = {_name_key(m["name"]) for m in self.custom}
            name, k = base, 2
            while _name_key(name) in taken:
                name, k = "%s (copy %d)" % (src["name"], k), k + 1
        name = self._check_name(name)
        m = json.loads(json.dumps(src))
        if src["library"] != "custom":
            m["redistributable"] = LIBRARIES[src["library"]]["redistributable"]
        m.update(id="custom:%d" % self._next_number(), library="custom", name=name,
                 derived_from=mid)
        self.custom.append(m)
        self._save()
        return m
