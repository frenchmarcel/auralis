# -*- coding: utf-8 -*-
"""Materials from physical parameters (porous layers, panels, stacks, complex tables) and alpha files."""
from __future__ import annotations

import re

import numpy as np

from auralis.engine import poromat
from auralis.engine.bands import CENTERS

from .library import ALPHA_MAX


Z0 = 413.3      # rho0 c0 of air at 20 C (poromat.Z0 convention: normalised values)


def gamma_from_input(freqs, re, im, kind):
    """Normalised admittance gamma(f) from a complex normal-incidence quantity:
    kind "z" = surface impedance Z / (rho0 c0), "r" = reflection factor R."""
    f = np.asarray(freqs, dtype=float)
    q = np.asarray(re, dtype=float) + 1j * np.asarray(im, dtype=float)
    if len(f) < 3 or len(f) != len(q) or np.any(np.diff(f) <= 0) or f[0] <= 0:
        raise ValueError("need >= 3 increasing frequencies with one complex value each")
    if not np.all(np.isfinite(q)):
        raise ValueError("values must be finite")
    if kind == "z":
        if np.any(q.real <= 0):
            raise ValueError("a passive surface has Re(Z) > 0")
        g = 1.0 / q
    elif kind == "r":
        if np.any(np.abs(q) >= 1.0):
            raise ValueError("a passive surface has |R| < 1")
        g = (1.0 - q) / (1.0 + q)
    else:
        raise ValueError("kind must be 'z' (impedance / rho c) or 'r' (reflection factor)")
    return f, g


def table_alpha(f, g):
    """Random-incidence alpha per octave of a gamma table (Paris integral, band mean)."""
    from auralis.engine.reflection import alpha_random
    out = []
    lg = np.log(f)
    for fc in CENTERS:
        fb = np.geomspace(fc / 2 ** 0.5, fc * 2 ** 0.5, 9)
        gb = np.interp(np.log(fb), lg, g.real) + 1j * np.interp(np.log(fb), lg, g.imag)
        out.append(float(np.mean(alpha_random(gb))))
    return np.clip(out, 0.0, ALPHA_MAX)


def porous_spec(model, sigma, thickness_mm, air_gap_mm):
    """Builder parameters -> poromat spec (porous layer + optional air gap, rigid backing)."""
    model = str(model or "miki").lower()
    if model not in ("miki", "jca"):
        raise ValueError("model must be 'miki' or 'jca'")
    if not (200.0 <= float(sigma) <= 5e6):
        raise ValueError("flow resistivity must be within 200 - 5e6 Pa.s/m2")
    if not (0.1 <= float(thickness_mm) <= 2000.0) or not (0.0 <= float(air_gap_mm) <= 5000.0):
        raise ValueError("thickness must be 0.1-2000 mm and air gap 0-5000 mm")
    return poromat.spec_from_params(model, float(sigma), float(thickness_mm), float(air_gap_mm))


PANEL_KINDS = ("perforated", "slotted", "mpp")


def perforated_spec(kind, size_mm, t_mm, open_pct, plenum_mm, wool_mm=0.0, wool_sigma=10000.0,
                    fleece_rayl=0.0):
    """Builder parameters -> poromat stack: perforated / slotted / micro-perforated sheet
    (hole diameter or slot width size_mm, thickness t_mm, open area %), optional fleece
    (flow resistance, Pa.s/m), optional wool layer behind it, air for the rest of the
    plenum, rigid backing."""
    kind = str(kind or "perforated").lower()
    if kind not in PANEL_KINDS:
        raise ValueError("kind must be one of %s" % ", ".join(PANEL_KINDS))
    size, t, op = float(size_mm), float(t_mm), float(open_pct)
    plenum, wool = float(plenum_mm), float(wool_mm or 0.0)
    if not (0.05 <= size <= 50.0) or not (0.1 <= t <= 50.0):
        raise ValueError("hole / slot size must be 0.05-50 mm and the sheet 0.1-50 mm thick")
    if not (0.1 <= op <= 60.0):
        raise ValueError("open area must be 0.1-60 %")
    if not (5.0 <= plenum <= 1500.0) or not (0.0 <= wool <= plenum):
        raise ValueError("plenum must be 5-1500 mm and the wool no thicker than the plenum")
    if not (0.0 <= float(fleece_rayl or 0.0) <= 5000.0):
        raise ValueError("fleece flow resistance must be 0-5000 Pa.s/m")
    sheet = {"model": kind, "t": t * 1e-3, "phi": op / 100.0}
    sheet["w_slot" if kind == "slotted" else "d"] = size * 1e-3
    layers = [sheet]
    if fleece_rayl:
        layers.append({"model": "screen", "r": float(fleece_rayl), "m": 0.0})
    if wool > 0.0:
        if not (1000.0 <= float(wool_sigma) <= 1e6):
            raise ValueError("wool flow resistivity must be 1000-1e6 Pa.s/m2")
        layers.append({"model": "miki", "d": wool * 1e-3, "sigma": float(wool_sigma)})
    if plenum - wool > 0.05:
        layers.append({"model": "air", "d": (plenum - wool) * 1e-3})
    return {"layers": layers}


def perforated_alpha(**params):
    """Random-incidence alpha per octave (125 Hz-8 kHz) of ``perforated_spec(**params)``."""
    return poromat.alpha_bands(perforated_spec(**params)).tolist()


def porous_alpha(model, sigma, thickness_mm, air_gap_mm):
    """Random-incidence alpha per octave (125 Hz-8 kHz) of a porous layer on an air gap."""
    return poromat.alpha_bands(porous_spec(model, sigma, thickness_mm, air_gap_mm)).tolist()


# -- the engine's own physical descriptions (poromat specs) ----------------------------------
# Accepted ranges: wide enough for real constructions, narrow enough to keep the transfer
# matrices well conditioned.
_POROUS = ("miki", "delany_bazley", "jca")
_LAYER_KEYS = {
    "air": {"d": (1e-4, 5.0)},
    "miki": {"d": (1e-4, 2.0), "sigma": (200.0, 5e6)},
    "delany_bazley": {"d": (1e-4, 2.0), "sigma": (200.0, 5e6)},
    "jca": {"d": (1e-4, 2.0), "sigma": (200.0, 5e6), "phi": (0.05, 0.999),
            "alpha_inf": (1.0, 4.0), "lam_v": (5e-6, 2e-3), "lam_t": (5e-6, 4e-3)},
    "panel": {"m": (0.05, 500.0), "r": (0.0, 1e5), "k": (0.0, 1e9)},
    "screen": {"r": (0.0, 1e5), "m": (0.0, 10.0)},
    "perforated": {"d": (5e-5, 0.05), "t": (1e-4, 0.05), "phi": (0.001, 0.6)},
    "slotted": {"w_slot": (5e-5, 0.05), "t": (1e-4, 0.05), "phi": (0.001, 0.6)},
    "mpp": {"d": (5e-5, 0.05), "t": (1e-4, 0.05), "phi": (0.001, 0.6)},
}
_REQUIRED = {"air": ("d",), "miki": ("d", "sigma"), "delany_bazley": ("d", "sigma"),
             "jca": ("d", "sigma", "phi", "alpha_inf", "lam_v", "lam_t"), "panel": ("m",),
             "screen": ("r",), "perforated": ("d", "t", "phi"), "slotted": ("w_slot", "t", "phi"),
             "mpp": ("d", "t", "phi")}
_PARAMS_KEYS = {"model": None, "sigma": (200.0, 5e6), "thickness_mm": (0.1, 2000.0),
                "air_gap_mm": (0.0, 5000.0), "phi": (0.05, 0.999), "alpha_inf": (1.0, 4.0),
                "lam_v_um": (5.0, 2000.0), "lam_t_um": (5.0, 4000.0)}
_PANEL_KEYS = {"m": (0.05, 500.0), "cavity_mm": (1.0, 2000.0), "q": (0.2, 50.0),
               "r": (0.0, 1e5), "k": (0.0, 1e9), "fill_sigma": (0.0, 1e6), "fill_mm": (0.0, 2000.0)}
MAX_SPEC_LAYERS = 12


def _num(v, lo, hi, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number" % what)
    if not np.isfinite(x) or not lo <= x <= hi:
        raise ValueError("%s must be within %g - %g" % (what, lo, hi))
    return x


def _keys(d, allowed, what):
    extra = sorted(set(d) - set(allowed))
    if extra:
        raise ValueError("%s: unknown parameter(s) %s" % (what, ", ".join(extra)))


def clean_spec(spec):
    """A checked copy of a physical description in the engine's format (poromat): a porous
    layer {"model": "miki" | "delany_bazley" | "jca", "sigma", "thickness_mm", "air_gap_mm",
    JCA: "phi", "alpha_inf", "lam_v_um", "lam_t_um"}, a resonant panel {"panel": {"m",
    "cavity_mm", "q", "r", "k", "fill_sigma", "fill_mm"}} (poromat.panel_spec), or a stack
    {"layers": [{"model", ...}, ...]} front to back on a rigid backing, lengths in metres.
    Raises ValueError with the reason when a value is missing or out of range."""
    if not isinstance(spec, dict):
        raise ValueError("the physical model must be an object")
    forms = [k for k in ("model", "panel", "layers") if k in spec]
    if len(forms) != 1:
        raise ValueError("give exactly one of 'model' (porous layer), 'panel' (resonant panel) "
                         "or 'layers' (stack)")
    if forms[0] == "model":
        _keys(spec, _PARAMS_KEYS, "porous layer")
        model = str(spec["model"]).lower()
        if model not in _POROUS:
            raise ValueError("model must be one of %s" % ", ".join(_POROUS))
        out = {"model": model}
        for k in ("sigma", "thickness_mm"):
            if k not in spec:
                raise ValueError("porous layer: '%s' is missing" % k)
        for k, rng in _PARAMS_KEYS.items():
            if k == "model" or k not in spec:
                continue
            if model != "jca" and k in ("phi", "alpha_inf", "lam_v_um", "lam_t_um"):
                raise ValueError("'%s' is a JCA parameter (model %s)" % (k, model))
            out[k] = _num(spec[k], rng[0], rng[1], k)
        if model == "jca":
            missing = [k for k in ("phi", "alpha_inf", "lam_v_um", "lam_t_um") if k not in out]
            if missing:
                raise ValueError("JCA needs %s" % ", ".join(missing))
        return out
    if forms[0] == "panel":
        _keys(spec, ("panel",), "resonant panel")
        p = spec["panel"]
        if not isinstance(p, dict) or "m" not in p:
            raise ValueError("resonant panel: 'm' (surface mass, kg/m2) is missing")
        _keys(p, _PANEL_KEYS, "resonant panel")
        out = {k: _num(p[k], rng[0], rng[1], k) for k, rng in _PANEL_KEYS.items() if k in p}
        out.setdefault("cavity_mm", 50.0)
        if out.get("fill_mm", 0.0) > out["cavity_mm"]:
            raise ValueError("the fill is thicker than the cavity")
        if out.get("fill_mm", 0.0) > 0.0 and not 1000.0 <= out.get("fill_sigma", 0.0):
            raise ValueError("a cavity fill needs its flow resistivity fill_sigma (1000 - 1e6)")
        return {"panel": out}
    _keys(spec, ("layers",), "stack")
    layers = spec["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_SPEC_LAYERS:
        raise ValueError("a stack has 1 - %d layers" % MAX_SPEC_LAYERS)
    out = []
    for i, la in enumerate(layers):
        what = "layer %d" % (i + 1)
        if not isinstance(la, dict):
            raise ValueError("%s must be an object" % what)
        model = str(la.get("model", "")).lower()
        if model not in _LAYER_KEYS:
            raise ValueError("%s: model must be one of %s" % (what, ", ".join(_LAYER_KEYS)))
        _keys(la, ("model",) + tuple(_LAYER_KEYS[model]), "%s (%s)" % (what, model))
        missing = [k for k in _REQUIRED[model] if k not in la]
        if missing:
            raise ValueError("%s (%s): %s missing" % (what, model, ", ".join(missing)))
        c = {"model": model}
        for k, rng in _LAYER_KEYS[model].items():
            if k in la:
                c[k] = _num(la[k], rng[0], rng[1], "%s %s" % (what, k))
        out.append(c)
    if all(la["model"] == "air" for la in out):
        raise ValueError("a stack of air only is a rigid wall: add an absorbing layer")
    return {"layers": out}


def spec_family(spec):
    """'porous' | 'panel' | 'stack' of a clean spec."""
    return "porous" if "model" in spec else "panel" if "panel" in spec else "stack"


def spec_alpha(spec):
    """Random-incidence alpha per octave (125 Hz-8 kHz) of an engine spec."""
    return poromat.alpha_bands(poromat.normalize_spec(spec))


def spec_curve(spec, f_lo=50.0, f_hi=10000.0, per_octave=12):
    """(f, random-incidence alpha) on a log grid: the curve under the octave values."""
    n = int(round(np.log2(f_hi / f_lo) * per_octave)) + 1
    f = np.geomspace(f_lo, f_hi, n)
    return f, poromat.alpha_diffuse(poromat.normalize_spec(spec), f)


# -- alpha in third octaves ------------------------------------------------------------------
THIRD_TOL = 0.06        # nominal third-octave frequencies are within ~2 % of the exact ones
NOMINAL_THIRDS = (20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
                  1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000,
                  20000)


def octaves_from_thirds(f, alpha):
    """Octave alphas (125 Hz-8 kHz) of a third-octave table: each octave is the mean of its
    three third octaves, rounded to 3 decimals (as the BRAS bench manifests). Also the 63 Hz
    octave when 50, 63 and 80 Hz are given, else None. Raises when a third is missing."""
    f = np.asarray(f, dtype=float)
    a = np.asarray(alpha, dtype=float)
    if f.ndim != 1 or len(f) != len(a) or len(f) < 3:
        raise ValueError("a third-octave table needs one alpha per frequency")
    if np.any(np.diff(f) <= 0) or f[0] <= 0:
        raise ValueError("frequencies must be positive and increasing")
    if not np.all(np.isfinite(a)) or (a < 0).any():
        raise ValueError("alpha values must be finite and >= 0")

    def octave(c, required=True):
        vals = []
        for k in (-1, 0, 1):
            t = c * 2 ** (k / 3)
            j = int(np.argmin(np.abs(f - t)))
            if abs(f[j] / t - 1.0) > THIRD_TOL:
                if not required:
                    return None
                nominal = min(NOMINAL_THIRDS, key=lambda x: abs(x / t - 1.0))
                raise ValueError("the %g Hz third octave is missing (it is part of the %g Hz "
                                 "octave)" % (nominal, c))
            vals.append(a[j])
        return round(float(np.mean(vals)), 3)

    return [octave(c) for c in CENTERS], octave(63.0, required=False)


_OCTAVES_63 = (63.0,) + tuple(float(c) for c in CENTERS)


def _number(tok):
    s = tok.strip().lower().replace(",", ".")
    if s.endswith("hz"):
        s = s[:-2]
    mult = 1.0
    if s.endswith("k"):
        s, mult = s[:-1], 1000.0
    try:
        return float(s) * mult
    except ValueError:
        return None


def _split(line):
    """Tokens of one line: ';' or tab separated (commas are decimal marks), whitespace
    separated (same, trailing commas dropped), else comma separated with dot decimals."""
    if re.search(r"[;\t]", line):
        toks = re.split(r"[;\t\s]+", line)
    elif re.search(r"\s", line):
        toks = [t.rstrip(",") for t in line.split()]
    else:
        toks = line.split(",")
    return [t for t in toks if t.strip()]


def parse_alpha_text(text):
    """Alpha against frequency from a CSV or text file, in octaves or third octaves.

    Accepted layouts: one "frequency alpha" pair per line (a third column is read as the
    scattering), a row of frequencies followed by a row of alphas (and an optional row of
    scattering: the BRAS material CSVs), or one row of 7 octave values (125 Hz-8 kHz) or 8
    (63 Hz first). Header and comment (#) lines are skipped. Returns {"resolution": "octave" |
    "third", "f", "alpha", "scattering" or None, "absorption" (7 octaves, None when one is
    missing), "absorption_63" or None, "notes"}."""
    notes, rows = [], []
    for raw in str(text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = _split(line)
        nums = [_number(t) for t in toks]
        if any(n is None for n in nums):
            if not any(ch.isdigit() for ch in line):
                continue                        # a header line
            notes.append("Ignored line '%s': not numeric." % line[:60])
            continue
        rows.append(nums)
    if not rows:
        raise ValueError("no numbers found: give 'frequency alpha' lines, or a row of "
                         "frequencies and a row of alphas")
    scat = None
    if len(rows) in (2, 3) and len(rows[0]) >= 5 and all(len(r) == len(rows[0]) for r in rows) \
            and min(rows[0]) >= 10.0 and max(rows[1]) <= 1.5:
        f, a = rows[0], rows[1]                 # rows: frequencies, alphas (, scattering)
        scat = rows[2] if len(rows) == 3 else None
    elif len(rows) == 1 and len(rows[0]) in (7, 8):
        a = rows[0]
        f = list(_OCTAVES_63[-len(a):])
    else:
        bad = [r for r in rows if len(r) not in (2, 3)]
        if bad:
            raise ValueError("expected 'frequency alpha' on every line (found a line of %d "
                             "values)" % len(bad[0]))
        f, a = [r[0] for r in rows], [r[1] for r in rows]
        if all(len(r) == 3 for r in rows):
            scat = [r[2] for r in rows]
    order = np.argsort(f)
    f = np.asarray(f, float)[order]
    a = np.asarray(a, float)[order]
    scat = None if scat is None else np.asarray(scat, float)[order]
    if np.any(np.diff(f) <= 0):
        raise ValueError("a frequency is given twice")
    if a.max() > 1.5:
        if a.max() <= 150.0:
            a = a / 100.0
            notes.append("Values above 1.5 read as percent: divided by 100.")
        else:
            raise ValueError("alpha values must be fractions (0 - 1)")
    if (a < 0).any():
        raise ValueError("alpha values must be >= 0")
    on_octave = [any(abs(x / c - 1.0) < 0.04 for c in (31.5,) + _OCTAVES_63 + (16000.0,))
                 for x in f]
    if all(on_octave):
        absorption = []
        for c in CENTERS:
            j = int(np.argmin(np.abs(f / c - 1.0)))
            absorption.append(float(a[j]) if abs(f[j] / c - 1.0) < 0.04 else None)
        j = int(np.argmin(np.abs(f / 63.0 - 1.0)))
        a63 = float(a[j]) if abs(f[j] / 63.0 - 1.0) < 0.04 else None
        missing = [int(c) for c, v in zip(CENTERS, absorption) if v is None]
        if missing:
            notes.append("Missing octave(s): %s Hz." % ", ".join(str(m) for m in missing))
        dropped = [x for x in f if x > 9000.0 or x < 55.0]
        if dropped:
            notes.append("Ignored: %s Hz (outside 63 Hz - 8 kHz)."
                         % ", ".join("%g" % x for x in dropped))
        return {"resolution": "octave", "f": f.tolist(), "alpha": a.tolist(),
                "scattering": None if scat is None else scat.tolist(),
                "absorption": None if missing else absorption, "absorption_63": a63,
                "notes": notes}
    absorption, a63 = None, None
    try:
        absorption, a63 = octaves_from_thirds(f, a)
    except ValueError as exc:
        notes.append("Not reduced to octaves: %s." % exc)
    else:
        notes.append("Third octaves reduced to octaves: each octave is the mean of its three "
                     "third octaves.")
    return {"resolution": "third", "f": f.tolist(), "alpha": a.tolist(),
            "scattering": None if scat is None else scat.tolist(),
            "absorption": absorption, "absorption_63": a63, "notes": notes}
