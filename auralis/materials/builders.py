# -*- coding: utf-8 -*-
"""Materials from physical parameters: porous layers, perforated panels, complex impedance tables."""
from __future__ import annotations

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
