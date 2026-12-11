# -*- coding: utf-8 -*-
"""Source directivities: engine presets, BRAS sources, imported files, local Odeon patterns."""
from __future__ import annotations

import json
import os
import re

import numpy as np

from auralis.engine.bands import CENTERS, N_BANDS
from auralis.engine.directivity import (DIRECTIVITY_NAMES, Directivity,
                                        get_directivity)

N_THETA = 181
PRESET_LABELS = {"omni": "Omnidirectional", "speaker_2way": "Loudspeaker (2-way)",
                 "figure8": "Figure-of-eight"}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ODEON_ARCHIVES = os.path.join(REPO, "data_odeon", "anechoic", "raw")
ODEON_PREFIX = "odeon-"
ODEON_LICENSE = "Odeon A/S - research licence, local only, never redistributed"
BRAS_DIR = os.path.join(REPO, "BRAS")
BRAS_PREFIX = "bras-"
BRAS_LICENSE = ("CC BY-SA 4.0. Derived from BRAS, a Benchmark for Room Acoustical Simulation, "
                "TU Berlin (Brinkmann, Aspoeck, Ackermann, Lepa, Vorlaender and Weinzierl), "
                "published on DepositOnce. See BRAS/LICENSE.md.")
# The measured sources of the BRAS bench, shipped with the repository (BRAS/LICENSE.md):
# id -> (table under BRAS/, name, maker, category, method)
BRAS_BUILTINS = {
    "bras-genelec-8020": (
        "RS5/genelec8020_directivity.json", "Genelec 8020 (BRAS)", "Genelec", "loudspeaker",
        "BRAS measurement (MPS), mean over the azimuth, energy per octave, on-axis = 1"),
    "bras-ita-dodecahedron": (
        "CR2/ita_dodeca_directivity.json", "ITA dodecahedron (BRAS)", "ITA, RWTH Aachen",
        "dodecahedron",
        "BRAS measurement (MPS), sum of the three drivers, mean over the azimuth; the table "
        "carries the radiated spectrum (spherical mean at 1 kHz = 1)"),
    "bras-qsc-k8": (
        "CR2/qsc_k8_directivity.json", "QSC K8 (BRAS)", "QSC", "loudspeaker",
        "BRAS measurement (MPS), mean over the azimuth, energy per octave, on-axis = 1"),
}
CATEGORIES = ("loudspeaker", "voice", "instrument", "dodecahedron", "generic", "other")
PRESET_CATEGORIES = {"speaker_2way": "loudspeaker", "horn": "loudspeaker", "voice": "voice"}
FULL_RANGE_HZ = [float(CENTERS[0]), float(CENTERS[-1])]
# instrument of an ensemble track (lower-case name) -> Odeon pattern; strict: an
# instrument without its own pattern (double bass, tuba, harp, percussion) stays omni
ODEON_INSTRUMENTS = [
    (r"viola|^vla_|_alto$|^alto", "odeon-viola"),
    (r"violin|^vl_", "odeon-violin"),
    (r"cello|^vc_", "odeon-cello"),
    (r"flute|^fl_", "odeon-flute"),
    (r"oboe|^ob_", "odeon-oboe"),
    (r"clarinet|^cl_", "odeon-clarinet"),
    (r"bassoon|^bn_", "odeon-bassoon"),
    (r"horn|^hrn_", "odeon-french-horn"),
    (r"trumpet|^tp$|^trp_", "odeon-trumpet"),
    (r"trombone", "odeon-trombone"),
    (r"guitar|_git[lr]$", "odeon-guitar"),
    (r"sax", "odeon-alto-saxophone"),
    (r"_voc$|singer|tenor|soprano|motetus|triplum|choir", "odeon-singer"),
]


def _dir(root):
    d = os.path.join(root, "directivities")
    os.makedirs(d, exist_ok=True)
    return d


def _path(root, did):
    if not re.fullmatch(r"custom-[0-9a-f]{6,12}", did or ""):
        raise KeyError(did)
    return os.path.join(_dir(root), did + ".json")


def known(root, name):
    return name in DIRECTIVITY_NAMES or name in odeon_patterns() or name in bras_builtins() or (
        str(name).startswith("custom-") and os.path.exists(_path(root, name)))


def guess_category(name):
    """Category of a directivity from its name, for the library's filter (other when unsure)."""
    n = str(name).lower()
    if "dodeca" in n:
        return "dodecahedron"
    if re.search(r"voice|talker|speech|singer|mouth|male|female", n):
        return "voice"
    if re.search(r"speaker|genelec|qsc|monitor|woofer|tweeter|line ?array", n):
        return "loudspeaker"
    if re.search(r"violin|viola|cello|bass|flute|oboe|clarinet|bassoon|horn|trumpet|trombone|"
                 r"tuba|guitar|sax|piano|harp|drum|percussion|instrument", n):
        return "instrument"
    return "other"


def _json_table(d):
    """(NB, N_THETA) table of an engine JSON record: [S] or [NB][S] energy vs theta 0-180 deg,
    resampled to 1 degree."""
    t = np.asarray(d["table"], float)
    if t.ndim == 1:
        t = np.broadcast_to(t, (N_BANDS, len(t)))
    if t.shape[0] != N_BANDS:
        raise ValueError("table: %d bands expected (125 Hz - 8 kHz)" % N_BANDS)
    theta = np.linspace(0.0, 180.0, t.shape[1])
    return np.stack([np.interp(np.arange(N_THETA), theta, t[b]) for b in range(N_BANDS)])


def _valid_range(octaves):
    """[lowest, highest] valid octave (Hz) from a list of octave centres, else the full range."""
    try:
        v = sorted(float(x) for x in octaves)
    except (TypeError, ValueError):
        return list(FULL_RANGE_HZ)
    return [v[0], v[-1]] if v else list(FULL_RANGE_HZ)


_bras_cache = {}


def bras_builtins():
    """{id: record} of the BRAS bench sources, read from the repository's BRAS folder. They
    are distributable (CC BY-SA 4.0, with the credit). A missing file is skipped with a
    warning."""
    if "all" in _bras_cache:
        return _bras_cache["all"]
    out = {}
    for did, (rel, name, maker, cat, method) in BRAS_BUILTINS.items():
        p = os.path.join(BRAS_DIR, rel)
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            table = _json_table(d)
        except (OSError, ValueError, KeyError) as exc:
            print("[Auralis] WARNING: built-in directivity %s not available (%s): %s"
                  % (did, rel, exc), flush=True)
            continue
        notes = [str(d["note"])] if isinstance(d.get("note"), str) else []
        out[did] = {"id": did, "name": name, "maker": maker, "category": cat,
                    "source": "BRAS/" + rel, "method": method, "notes": notes,
                    "asymmetry_db": None, "license": BRAS_LICENSE,
                    "on_axis_spl_1m_db": None, "freq_range_hz": list(FULL_RANGE_HZ),
                    "table": np.round(np.maximum(table, 0.0), 6).tolist()}
    _bras_cache["all"] = out
    return out


def load(root, did):
    if str(did).startswith(BRAS_PREFIX):
        rec = bras_builtins().get(did)
        if rec is None:
            raise KeyError(did)
        return rec
    if str(did).startswith(ODEON_PREFIX):
        rec = odeon_patterns().get(did)
        if rec is None:
            raise KeyError(did)
        return rec
    p = _path(root, did)
    if not os.path.exists(p):
        raise KeyError(did)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def read_so8(data):
    """Read an Odeon .SO8 pattern: (table (NB, N_THETA) energy re on axis, asymmetry dB,
    on-axis SPL at 1 m per band or None).

    The layout was derived from the files themselves: power-normalised patterns integrate
    to 1 within 0.4 %, talkers radiate forward, the French horn backward. A 16-byte header,
    then 705 records of 8 octave levels (63 Hz to 8 kHz, dB): the total power level, a
    second record (not used), and a 37 x 19 grid. Rows are the roll angle about the source
    axis, 0 to 360 deg by 10 (360 = 0). Columns are the polar angle 180 - 10 j from the axis
    (j = 18 on axis). 63 Hz is dropped, as the engine starts at 125 Hz."""
    v = np.frombuffer(data[16:], dtype="<f4")
    if len(v) != 705 * 8:
        raise ValueError(".SO8: %d values, 5640 expected" % len(v))
    r = v.reshape(705, 8).astype(np.float64)
    grid = r[2:].reshape(37, 19, 8)[:36, :, 1:]               # (roll, j, 125 Hz-8 kHz)
    theta = np.broadcast_to(180.0 - 10.0 * np.arange(19), (36, 19)).reshape(-1)
    e = 10.0 ** ((grid - r[0, 1:]) / 10.0).reshape(-1, N_BANDS)
    table, asym = _ring_table(theta, e)
    # absolute files (talkers) carry levels: the total power level is far from 0 dB
    spl = grid[:, 18].mean(axis=0) if np.abs(r[0]).max() > 1.0 else None
    return table, asym, spl


_odeon_cache = {}


def odeon_patterns():
    """{id: record} of the distinct .SO8 patterns of the local Odeon archives, read in
    place (research licence: never copied into the store or a delivery). Empty when
    data_odeon is absent."""
    if "all" in _odeon_cache:
        return _odeon_cache["all"]
    out = {}
    if os.path.isdir(ODEON_ARCHIVES):
        import glob
        import zipfile
        for f in sorted(glob.glob(os.path.join(ODEON_ARCHIVES, "**", "*.OdeonZipArchive"),
                                  recursive=True)):
            try:
                z = zipfile.ZipFile(f)
            except zipfile.BadZipFile:
                print("[Auralis] WARNING: unreadable Odeon archive %s" % f, flush=True)
                continue
            for n in z.namelist():
                base = n.split("/")[-1]
                if not base.lower().endswith(".so8"):
                    continue
                stem = re.sub(r"_NATURAL$", "", base[:-4], flags=re.I)
                did = ODEON_PREFIX + stem.lower().replace("_", "-")
                if did in out:
                    continue
                try:
                    table, asym, spl = read_so8(z.read(n))
                except ValueError as exc:
                    print("[Auralis] WARNING: %s/%s skipped: %s" % (os.path.basename(f), base, exc),
                          flush=True)
                    continue
                notes = ["Odeon pattern, averaged in rings about the source axis; 63 Hz "
                         "not used (the engine starts at 125 Hz)"]
                if asym > 1.0:
                    notes.append("not axisymmetric: up to %.1f dB between directions at the "
                                 "same angle from the axis; the engine uses their mean" % asym)
                out[did] = {"id": did, "name": stem.replace("_", " ").capitalize() + " (Odeon)",
                            "source": "%s / %s" % (os.path.basename(f), base),
                            "method": "Odeon .SO8 (10 deg grid), averaged in rings about the axis",
                            "notes": notes, "asymmetry_db": round(asym, 2), "license": ODEON_LICENSE,
                            "on_axis_spl_1m_db": None if spl is None else [round(float(x), 2) for x in spl],
                            "table": np.round(np.maximum(table, 0.0), 6).tolist()}
    _odeon_cache["all"] = out
    return out


def instrument_pattern(track_name):
    """Odeon pattern id for an ensemble track, or None (no pattern of its own, or no data)."""
    t = str(track_name).lower()
    pats = odeon_patterns()
    for rx, did in ODEON_INSTRUMENTS:
        if re.search(rx, t):
            return did if did in pats else None
    return None


def engine_directivity(root, name):
    """None (omni), a preset name, or a Directivity for an imported one."""
    if not name or name == "omni":
        return None
    if name in DIRECTIVITY_NAMES:
        return name
    d = load(root, name)
    return Directivity(np.asarray(d["table"], float), name=d["name"])


def on_axis_spl(root, name, default=94.0):
    """Source level per band at 1 m on axis, when the imported data carries it."""
    if name and str(name).startswith(("custom-", ODEON_PREFIX, BRAS_PREFIX)):
        v = load(root, name).get("on_axis_spl_1m_db")
        if v:
            return np.asarray(v, float)
    return default


def summary(table):
    """Directivity index per band and a polar subsample (every 5 degrees, dB)."""
    d = Directivity(np.asarray(table, float))
    th = np.arange(0, 181, 5)
    q = d.energy(np.cos(np.radians(th)))                   # (37, NB)
    return {"di_db": np.round(d.directivity_index_db(), 2).tolist(),
            "polar": {"theta_deg": th.tolist(),
                      "db": np.round(10 * np.log10(np.maximum(q.T, 1e-6)), 2).tolist()}}


def listing(root):
    """Every directivity with its summary and the library's search fields: category
    (loudspeaker, voice, instrument, dodecahedron, generic, other), maker and the valid
    frequency range (octave centres, Hz)."""
    out = []
    for n in DIRECTIVITY_NAMES:
        out.append(dict({"id": n, "name": PRESET_LABELS.get(n, n.replace("_", " ").capitalize()),
                         "kind": "preset", "on_axis_spl_1m_db": None,
                         "category": PRESET_CATEGORIES.get(n, "generic"), "maker": None,
                         "freq_range_hz": list(FULL_RANGE_HZ)},
                        **summary(get_directivity(n).table)))
    for d in bras_builtins().values():
        out.append(dict({k: d.get(k) for k in ("id", "name", "source", "method", "notes",
                                                "on_axis_spl_1m_db", "asymmetry_db", "license",
                                                "maker", "category", "freq_range_hz")},
                        kind="builtin", **summary(d["table"])))
    for f in sorted(os.listdir(_dir(root))):
        if f.endswith(".json"):
            d = load(root, f[:-5])
            out.append(dict({k: d.get(k) for k in ("id", "name", "source", "method", "notes",
                                                    "on_axis_spl_1m_db", "asymmetry_db")},
                            kind="imported", maker=d.get("maker"),
                            category=d.get("category") or guess_category(d.get("name")),
                            freq_range_hz=d.get("freq_range_hz") or list(FULL_RANGE_HZ),
                            **summary(d["table"])))
    for d in odeon_patterns().values():
        out.append(dict({k: d.get(k) for k in ("id", "name", "source", "method", "notes",
                                                "on_axis_spl_1m_db", "asymmetry_db", "license")},
                        kind="odeon_local", maker="Odeon",
                        category="voice" if guess_category(d["name"]) == "voice" else "instrument",
                        freq_range_hz=list(FULL_RANGE_HZ), **summary(d["table"])))
    return out


def _ring_table(theta_deg, energy):
    """(NB, N_THETA) energy table from samples at angles theta (any order): mean per 1
    degree ring, linear interpolation across empty rings, on-axis normalised to 1."""
    t = np.clip(np.asarray(theta_deg, float), 0.0, 180.0)
    e = np.asarray(energy, float)                           # (M, NB)
    idx = np.round(t).astype(int)
    table = np.full((N_BANDS, N_THETA), np.nan)
    spread = []
    for k in np.unique(idx):
        sel = idx == k
        table[:, k] = e[sel].mean(axis=0)
        if sel.sum() > 1:
            db = 10 * np.log10(np.maximum(e[sel], 1e-12))
            spread.append(float(np.max(db.max(axis=0) - db.min(axis=0))))
    grid = np.arange(N_THETA)
    for b in range(N_BANDS):
        ok = np.isfinite(table[b])
        table[b] = np.interp(grid, grid[ok], table[b, ok])
    table /= np.maximum(table[:, :1], 1e-30)
    return table, (max(spread) if spread else 0.0)


def import_file(root, path, name, original_name, category=None, maker=None):
    """Import a directivity file into the store: engine JSON, CSV, AES69 SOFA or Odeon .SO8.

    The engine's model is axisymmetric, so the data are averaged in rings about the axis and
    the lost asymmetry is reported. CLF .CF2 has no public specification and is not read.
    `category` and `maker` (optional) feed the library's search. Without a category it is
    guessed from the name."""
    ext = os.path.splitext(original_name)[1].lower()
    notes = []
    spl = None
    asym = 0.0
    freq_range = list(FULL_RANGE_HZ)
    if category not in (None, "") and category not in CATEGORIES:
        raise ValueError("category must be one of %s" % ", ".join(CATEGORIES))
    if ext == ".json":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        table = _json_table(d)
        spl = d.get("on_axis_spl_1m_db")
        # a table computed from geometry says which octaves it is valid in
        if d.get("valid_octaves_hz"):
            freq_range = _valid_range(d["valid_octaves_hz"])
        method = "engine table (energy vs angle)"
        # a table computed from geometry carries its own method, notes and lost asymmetry
        if isinstance(d.get("method"), str):
            method += "; " + d["method"]
        notes += [str(n) for n in d.get("notes") or [] if isinstance(n, str)]
        asym = float(d.get("asymmetry_db") or 0.0)
    elif ext == ".csv":
        rows = [r for r in (line.strip() for line in open(path, encoding="utf-8-sig"))
                if r and not r.startswith("#")]
        head = [h.strip().lower() for h in rows[0].split(",")]
        if len(head) != N_BANDS + 1 or not head[0].startswith("theta"):
            raise ValueError("CSV header: theta_deg,125,250,500,1000,2000,4000,8000")
        data = np.array([[float(x) for x in r.split(",")] for r in rows[1:]])
        e = 10.0 ** (data[:, 1:] / 10.0)
        table, asym = _ring_table(data[:, 0], e)
        method = "CSV of octave levels (dB) vs angle from the axis"
    elif ext == ".sofa":
        table, asym, notes = _read_sofa(path)
        method = "AES69 SOFA FreeFieldDirectivityTF, averaged in rings about the axis"
    elif ext == ".so8":
        with open(path, "rb") as fh:
            table, asym, spl = read_so8(fh.read())
        notes.append("63 Hz not used (the engine starts at 125 Hz)")
        method = "Odeon .SO8 (10 deg grid), averaged in rings about the axis"
    else:
        raise ValueError("supported: .json (engine table), .csv, .sofa (AES69), .so8 (Odeon)")
    if asym > 1.0:
        notes.append("not axisymmetric: up to %.1f dB between directions at the same angle "
                     "from the axis; the engine uses their mean" % asym)
    did = "custom-" + os.urandom(4).hex()
    name = name or os.path.splitext(original_name)[0]
    rec = {"id": did, "name": name,
           "category": category or guess_category(name), "maker": (maker or "").strip() or None,
           "freq_range_hz": freq_range,
           "source": original_name, "method": method, "notes": notes,
           "asymmetry_db": round(asym, 2),
           "on_axis_spl_1m_db": [round(float(x), 2) for x in spl] if spl is not None else None,
           "table": np.round(np.maximum(table, 0.0), 6).tolist()}
    with open(_path(root, did), "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    return rec


def delete(root, did):
    os.remove(_path(root, did))


def _read_sofa(path):
    import h5py
    with h5py.File(path, "r") as f:
        conv = f.attrs.get("SOFAConventions", b"")
        conv = conv.decode() if isinstance(conv, bytes) else str(conv)
        if "Directivity" not in conv:
            raise ValueError("SOFA convention '%s': FreeFieldDirectivityTF expected" % conv)
        re_ = np.asarray(f["Data.Real"])
        im = np.asarray(f["Data.Imag"])
        freqs = np.asarray(f["N"]).reshape(-1)
        pos = np.asarray(f["ReceiverPosition"])
        ptype = f["ReceiverPosition"].attrs.get("Type", b"spherical")
        ptype = ptype.decode() if isinstance(ptype, bytes) else str(ptype)
        view = np.asarray(f["SourceView"]).reshape(-1, 3)[0] if "SourceView" in f else \
            np.array([0.0, 0.0, 1.0])
        vtype = f["SourceView"].attrs.get("Type", b"spherical") if "SourceView" in f else b"spherical"
        vtype = vtype.decode() if isinstance(vtype, bytes) else str(vtype)
    mag2 = re_ ** 2 + im ** 2                                # (M, R, N)
    if mag2.ndim == 3:
        mag2 = mag2.mean(axis=1)
    pos = pos.reshape(-1, pos.shape[-1])[:, :3]
    if pos.shape[0] != mag2.shape[0]:
        pos = np.broadcast_to(pos[0], (mag2.shape[0], 3))

    def cart(p, kind):
        if "spher" in kind:
            az, el = np.radians(p[..., 0]), np.radians(p[..., 1])
            return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
        v = np.asarray(p, float)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    d = cart(pos, ptype)
    ax = cart(view, vtype)
    theta = np.degrees(np.arccos(np.clip(d @ ax, -1.0, 1.0)))
    e = np.zeros((mag2.shape[0], N_BANDS))
    for b, fc in enumerate(CENTERS):
        sel = (freqs >= fc / np.sqrt(2)) & (freqs < fc * np.sqrt(2))
        if not sel.any():
            sel = np.array([np.argmin(np.abs(freqs - fc))])
        e[:, b] = mag2[:, sel].mean(axis=1)
    table, asym = _ring_table(theta, e)
    notes = ["%d directions, %d frequencies (%.0f-%.0f Hz)" % (len(theta), len(freqs),
                                                                freqs.min(), freqs.max())]
    return table, asym, notes
