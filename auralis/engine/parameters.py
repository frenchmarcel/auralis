# -*- coding: utf-8 -*-
"""ISO 3382 parameters of a baked pair as the app reports them (omni IR, true octaves)."""
from __future__ import annotations

import numpy as np

from . import rirmetrics as rm
from . import speech
from .level import db_total, dba_total, dbc_total
from .metrics import lateral_metrics

OCTAVES_HZ = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
OCTAVE_LABELS = ("125", "250", "500", "1k", "2k", "4k", "8k")
ISO_KEYS = ("T20", "T30", "EDT", "C50", "C80", "D50")

#: Unit of each parameter key of pair_parameters (None: no unit).
UNITS = {"T20": "s", "T30": "s", "EDT": "s", "C50": "dB", "C80": "dB", "D50": None,
         "Ts_ms": "ms", "G_db": "dB", "SPL_db": "dB", "STI": None, "MTI": None,
         "STI_band": None,
         "STI_signal_db": "dB", "JLF": None, "LJ_db": "dB", "SPL_dbz": "dB(Z)",
         "SPL_dba": "dB(A)", "SPL_dbc": "dB(C)", "decay_range_db": "dB"}


def clean(v):
    """A JSON-safe number: None for None or a non-finite value, else rounded to 6 decimals."""
    if v is None:
        return None
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def iso3382(ir, fs):
    """ISO 3382 parameters of an impulse response in true octaves, 125 Hz - 8 kHz: T20, T30,
    EDT (s), C50, C80 (dB), D50 (0-1), Ts_ms (ms). One value or None per octave. The IR is
    taken in its own precision (float32 or float64)."""
    m = rm.band_metrics(ir, fs)
    out = {k: [clean(x) for x in m[k]] for k in ISO_KEYS}
    out["Ts_ms"] = [clean(x) for x in m["Ts"]]
    return out


def part_metrics(ir, fs, f_max=None, ref_ir=None, ref_g=None, ref_spl=None):
    """ISO 3382 parameters of one solver's omni IR; bands whose upper edge is above
    f_max (the wave band's transition) are None. G and SPL follow the hybrid's by the
    band-energy ratio of the two omni IRs (same scale, same source)."""
    ir = np.asarray(ir, dtype=np.float64)
    m = rm.band_metrics(ir, fs)
    out = {k: [clean(x) for x in m[k]] for k in ISO_KEYS}
    out["Ts_ms"] = [clean(x) for x in m["Ts"]]
    if ref_ir is not None and ref_g is not None:
        bands = OCTAVES_HZ                                    # true octaves, as G
        e = (rm.octave_split(ir, fs, bands) ** 2).sum(axis=1)
        e_ref = (rm.octave_split(np.asarray(ref_ir, dtype=np.float64), fs, bands) ** 2).sum(axis=1)
        delta = 10.0 * np.log10(np.maximum(e, 1e-300) / np.maximum(e_ref, 1e-300))
        out["G_db"] = [clean(g + d) for g, d in zip(ref_g, delta)]
        if ref_spl is not None:
            out["SPL_db"] = [clean(x + d) for x, d in zip(ref_spl, delta)]
    if f_max is not None:
        ok = [c * 2 ** 0.5 <= f_max for c in (125, 250, 500, 1000, 2000, 4000, 8000)]
        out = {k: [v if o else None for v, o in zip(vals, ok)] for k, vals in out.items()}
    return out


def band63_levels(omni, fs, g125, spl125):
    """(G, SPL) of the 63 Hz octave: the 125 Hz values shifted by the energy ratio of the two
    octaves in the omni IR, over that of a flat impulse through the same filters. The
    source's level at 63 Hz is taken as its 125 Hz one."""
    if g125 is None:
        return None, None
    # one second of silence in front: the zero-phase octave filters ring before the onset
    pad = int(fs)
    x = np.concatenate([np.zeros(pad), np.asarray(omni, dtype=np.float64)])
    d = np.zeros(len(x))
    d[pad] = 1.0
    e63 = float((rm.octave_split(x, fs, [63.0])[0] ** 2).sum())
    e125 = float((rm.octave_split(x, fs, [125.0])[0] ** 2).sum())
    r63 = float((rm.octave_split(d, fs, [63.0])[0] ** 2).sum())
    r125 = float((rm.octave_split(d, fs, [125.0])[0] ** 2).sum())
    if min(e63, e125, r63, r125) <= 0.0:
        return None, None
    shift = 10.0 * np.log10((e63 / r63) / (e125 / r125))
    return clean(g125 + shift), (None if spl125 is None else clean(spl125 + shift))


def decay_reached(res):
    """Per band: energy level (dB) reached at the end of the echogram of a BakeResult, re its
    early peak (50 ms averages)."""
    h = res.hist_total
    k = np.ones(50) / 50.0
    k0 = int(res.events[0].time / res.config.bin_dt) if res.events else 0
    out = []
    for b in range(h.shape[0]):
        sm = np.convolve(h[b], k, "same")
        peak = float(sm[k0:k0 + 100].max()) if len(sm) > k0 else 0.0
        tail = float(sm[-80:-30].mean()) if len(sm) > 80 else float(sm[-1])
        out.append(10.0 * np.log10(max(tail, 1e-30) / peak) if peak > 0 else None)
    return [None if v is None else max(v, -200.0) for v in out]


def ir_decay_reached(omni, fs):
    """decay_reached from the IR itself (dB, true octaves, 50 ms averages): for a wave-only
    result, which has no echogram of its own, or any measured IR."""
    x = np.asarray(omni, dtype=np.float64)
    bands = rm.octave_split(x, fs, OCTAVES_HZ) ** 2
    w = max(1, int(0.05 * fs))
    k = np.ones(w) / w
    out = []
    for e in bands:
        sm = np.convolve(e, k, "same")
        peak = float(sm.max())
        tail = float(sm[-int(0.08 * fs):-int(0.03 * fs)].mean()) if len(sm) > 0.08 * fs else 0.0
        out.append(max(10.0 * np.log10(max(tail, 1e-30) / peak), -200.0) if peak > 0 else None)
    return out


def extra_metrics(res, ir, src, rcv, settings):
    """STI (IEC 60268-16, MTF of the full-band IR; speech level at the listener from G and
    the vocal effort settings['speech_effort'], or from the source's own SPL when
    settings['sti_mode'] is "source"; background noise from settings['background_noise'])
    with its qualification band, J_LF / L_J from the geometrical solver's directional
    energy (ISO 3382-1), overall SPL in dB Z / A / C."""
    g = np.asarray(res.metrics["g_bands"], dtype=np.float64)
    signal = speech.signal_levels(settings.get("sti_mode") or "talker", g_db=g,
                                  spl_db=res.metrics.get("spl_bands"),
                                  effort=settings.get("speech_effort", "normal"))
    noise = speech.noise_levels(settings.get("background_noise", "none"))
    st = speech.sti(speech.mtf_from_ir(ir, res.fs), signal, noise)
    jlf, lj = lateral_metrics(res.hist, res.dirs, res.events, res.config.bin_dt,
                              src.position, rcv.position)
    spl = np.asarray(res.metrics["spl_bands"], dtype=np.float64)
    return {"STI": clean(st["sti"]), "STI_band": speech.qualification_band(st["sti"]),
            "MTI": [clean(x) for x in st["mti"]],
            "STI_signal_db": [clean(x) for x in signal],
            "JLF": [clean(x) for x in jlf], "LJ_db": [clean(x) for x in lj],
            "SPL_dbz": clean(db_total(spl)), "SPL_dba": clean(dba_total(spl)),
            "SPL_dbc": clean(dbc_total(spl))}


def mask_wave_only(met, fc):
    """A wave-only pair: its parameters in the octaves the wave band covers whole, None in
    the others; no STI, J_LF, L_J or overall level (they need every octave)."""
    from .pipeline import wave_bands
    ok = [bool(x) for x in wave_bands(fc)]
    out = {}
    for k, v in met.items():
        if k in ("STI", "STI_band", "SPL_dbz", "SPL_dba", "SPL_dbc"):
            out[k] = None
        elif k in ("MTI", "STI_signal_db", "JLF", "LJ_db"):
            out[k] = [None] * len(v)
        elif isinstance(v, list) and len(v) == len(ok):
            out[k] = [x if o else None for x, o in zip(v, ok)]
        else:
            out[k] = v
    out["wave_only"] = True
    return out


def omni_ir(res):
    """The omnidirectional response of a BakeResult the parameters are measured on: ambisonic
    W when present (the mean of the two ears is not a pressure: up to 10 % on T30, 2 dB on
    C80), else the mean of the ears of the float32 binaural IR."""
    if res.ambi is not None:
        return np.asarray(res.ambi[:, 0], dtype=np.float64)
    return np.asarray(res.ir, dtype=np.float32).mean(axis=1)


def pair_parameters(res, settings, src, rcv):
    """Every parameter the app reports for one baked pair (a BakeResult of bake_pair):
    ISO 3382 T20, T30, EDT (s), C50, C80 (dB), D50, Ts_ms (ms) on the omni IR in true
    octaves; G_db and SPL_db (dB, per octave); STI, STI_band, MTI, STI_signal_db; JLF, LJ_db;
    SPL_dbz, SPL_dba, SPL_dbc (overall dB); decay_range_db (dB reached at the end of the
    IR); by_solver (the same per solver, hybrid only) and band63 (the 63 Hz octave from the
    wave band, when the transition is at least 125 Hz). `settings`: speech_effort,
    background_noise and sti_mode (see extra_metrics)."""
    omni = omni_ir(res)
    parts = {}
    only_wave = bool(res.metrics.get("wave_only"))
    if res.omni_parts is not None and not only_wave:
        for part in ("geo", "wave"):
            parts[part] = part_metrics(res.omni_parts[part], res.fs,
                                       res.omni_parts["fc"] if part == "wave" else None,
                                       ref_ir=res.ambi[:, 0],
                                       ref_g=res.metrics.get("g_bands"),
                                       ref_spl=res.metrics.get("spl_bands"))
    met = iso3382(omni, res.fs)
    met["SPL_db"] = [clean(x) for x in res.metrics.get("spl_bands", [None] * 7)]
    met["G_db"] = [clean(x) for x in res.metrics.get("g_bands", [None] * 7)]
    met.update(extra_metrics(res, omni, src, rcv, settings))
    met["decay_range_db"] = [clean(x) for x in (
        ir_decay_reached(omni, res.fs) if only_wave else decay_reached(res))]
    if only_wave:
        met = mask_wave_only(met, res.stats.get("fdtd_fc") or 0.0)
    if parts:
        met["by_solver"] = parts
    fc_pair = res.stats.get("fdtd_fc") or 0.0
    if res.ambi is not None and fc_pair >= 125.0:
        # the 63 Hz octave (44-88 Hz) from the wave band alone,
        # when the whole octave lies below the transition
        m63 = rm.band_metrics_at(omni, res.fs, [63.0])
        met["band63"] = {k2: clean(m63[k2][0]) for k2 in ISO_KEYS}
        met["band63"]["Ts_ms"] = clean(m63["Ts"][0])
        met["band63"]["G_db"], met["band63"]["SPL_db"] = band63_levels(
            omni, res.fs, met["G_db"][0], met["SPL_db"][0])
    return met


def short_decay_bands(met, limit_db=-45.0):
    """Labels of the octaves whose IR ends before a decay of `limit_db` (T30 unreliable)."""
    return [lab for lab, x in zip(OCTAVE_LABELS, met.get("decay_range_db") or [])
            if x is not None and x > limit_db]
