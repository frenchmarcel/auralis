# -*- coding: utf-8 -*-
"""The built-in material library: `get`, `search` and `all` return `LibraryMaterial` entries."""
from __future__ import annotations

import builtins
import difflib
from dataclasses import dataclass, field

from .builders import perforated_alpha, perforated_spec, porous_alpha, porous_spec
from .library import ALPHA_MAX, LIBRARIES, builtin_materials

BANDS_HZ = (125, 250, 500, 1000, 2000, 4000, 8000)

# `all` stays out of __all__: a star import must not shadow the builtin
__all__ = ["ALPHA_MAX", "BANDS_HZ", "LibraryMaterial", "categories", "get", "libraries",
           "perforated_alpha", "perforated_spec", "porous_alpha", "porous_spec", "reload",
           "search"]


@dataclass(frozen=True)
class LibraryMaterial:
    """One library entry.

    absorption: random-incidence alpha in the 7 octaves BANDS_HZ (125 Hz-8 kHz), clipped to
    ALPHA_MAX (`clipped` says so). absorption_63: alpha at 63 Hz when the source gives it (the
    wave band uses it), else None. scattering: one broadband scattering coefficient.
    transmission: per octave (zero unless the source gives it). physical: the physical model
    behind the curve when there is one (grounds), else None. source and license name where
    the data comes from. redistributable is False for local-only libraries (Odeon)."""
    id: str
    name: str
    library: str
    category: str
    absorption: tuple
    scattering: float
    transmission: tuple
    absorption_63: float | None = None
    source: str = ""
    license: str = ""
    redistributable: bool = True
    description: str = ""
    clipped: bool = False
    physical: dict | None = field(default=None, compare=False, hash=False)
    # {"f", "alpha"}: the third-octave table the octaves come from (the wave band follows it)
    absorption_thirds: dict | None = field(default=None, compare=False, hash=False)

    @property
    def absorption_full(self):
        """(63 Hz + 7 octaves) when the 63 Hz value is known, else None."""
        if self.absorption_63 is None:
            return None
        return (self.absorption_63,) + self.absorption

    def to_dict(self):
        """Plain dict (JSON-ready), same keys as the fields."""
        return {"id": self.id, "name": self.name, "library": self.library,
                "category": self.category, "absorption": list(self.absorption),
                "absorption_63": self.absorption_63, "scattering": self.scattering,
                "transmission": list(self.transmission), "source": self.source,
                "license": self.license, "redistributable": self.redistributable,
                "description": self.description, "clipped": self.clipped,
                "physical": None if self.physical is None else dict(self.physical),
                "absorption_thirds": None if self.absorption_thirds is None
                else {k: list(v) for k, v in self.absorption_thirds.items()}}


def _transmission(d):
    if d["library"] == "auralis" and not d["id"].startswith("auralis:ground_"):
        from auralis.engine import materials as mat_lib
        p = mat_lib.PRESETS.get(d["id"].split(":", 1)[1])
        if p is not None:
            return tuple(round(float(x), 6) for x in p["transmission"])
    return (0.0,) * len(BANDS_HZ)


def from_dict(d):
    """A LibraryMaterial from a library dict (as the app stores them)."""
    lib = LIBRARIES.get(d["library"], {})
    return LibraryMaterial(
        id=d["id"], name=d["name"], library=d["library"], category=d["category"],
        absorption=tuple(float(x) for x in d["absorption"]),
        scattering=float(d["scattering"]), transmission=_transmission(d),
        absorption_63=d.get("absorption_63"), source=d.get("source", ""),
        license=d.get("license", lib.get("license", "")),
        redistributable=bool(d.get("redistributable", lib.get("redistributable", False))),
        description=d.get("description", ""), clipped=bool(d.get("clipped", False)),
        physical=d.get("physical"), absorption_thirds=d.get("absorption_thirds"))


_CACHE = {}


def _entries(include_local=True):
    key = bool(include_local)
    if key not in _CACHE:
        _CACHE[key] = tuple(from_dict(d) for d in builtin_materials(local=key))
    return _CACHE[key]


def reload():
    """Forget the cached library (after the local Odeon file appeared or changed)."""
    _CACHE.clear()


def all(include_local=True):   # noqa: A001  (the library's natural name)
    """Every built-in material: Auralis presets, outdoor grounds, the pyroomacoustics tables,
    and with include_local the local libraries of a source checkout (Odeon when its file is
    present, the BRAS room materials)."""
    return list(_entries(include_local))


def libraries(include_local=True):
    """The libraries that hold at least one material: id, name, licence, redistributable."""
    present = {m.library for m in _entries(include_local)}
    return [dict(LIBRARIES[k]) for k in LIBRARIES if k in present]


def categories(include_local=True):
    """Sorted category names."""
    return sorted({m.category for m in _entries(include_local)})


def _norm(text):
    return " ".join(str(text).replace("_", " ").split()).casefold()


def get(name_or_id, include_local=True):
    """One material by id ('auralis:concrete', 'pyroomacoustics:hard_surface'), by preset key
    ('concrete') or by name (case and spaces ignored). KeyError with close names when nothing
    matches, ValueError listing the ids when a name is ambiguous. include_local: also look
    in the local libraries (see all)."""
    entries = _entries(include_local)
    key = str(name_or_id).strip()
    for m in entries:
        if m.id == key:
            return m
    if ":" not in key:
        for m in entries:
            if m.id == "auralis:" + key:
                return m
    hits = [m for m in entries if _norm(m.name) == _norm(key)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError("%d materials are named '%s': use an id (%s)"
                         % (len(hits), key, ", ".join(m.id for m in hits)))
    close = difflib.get_close_matches(_norm(key), [_norm(m.name) for m in entries], n=5)
    raise KeyError("no material '%s'%s" % (key, "; close names: " + ", ".join(
        next(m.name for m in entries if _norm(m.name) == c) for c in close) if close else
        " (search(text) lists materials by words)"))


def search(text="", category=None, library=None, include_local=True):
    """Materials whose id, name, category, description or source contain every word of
    `text` (case ignored). `category` and `library` filter exactly (case ignored). An
    unknown one raises a ValueError listing the known ones. include_local: also search the
    local libraries (see all)."""
    entries = _entries(include_local)
    if category is not None:
        cats = {m.category.casefold() for m in entries}
        if category.casefold() not in cats:
            raise ValueError("unknown category '%s'; known: %s"
                             % (category, ", ".join(categories(include_local))))
        entries = [m for m in entries if m.category.casefold() == category.casefold()]
    if library is not None:
        libs = {m.library for m in _entries(include_local)}
        if library not in libs:
            raise ValueError("unknown library '%s'; known: %s" % (library, ", ".join(sorted(libs))))
        entries = [m for m in entries if m.library == library]
    words = _norm(text).split()
    out = []
    for m in entries:
        hay = _norm(" ".join((m.id, m.name, m.category, m.description, m.source)))
        if builtins.all(w in hay for w in words):
            out.append(m)
    return out
