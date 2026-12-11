# -*- coding: utf-8 -*-
"""Results of the public API: responses, parameters, tables, plots, files, auralization."""
from __future__ import annotations

import csv
import json
import os
import re

import numpy as np

BAND_COLUMNS = ("125", "250", "500", "1k", "2k", "4k", "8k")
BAND_KEYS = ("T20", "T30", "EDT", "C50", "C80", "D50", "Ts_ms", "G_db", "SPL_db", "JLF", "LJ_db",
             "STI_signal_db", "decay_range_db")
SINGLE_KEYS = ("STI", "STI_band", "SPL_dbz", "SPL_dba", "SPL_dbc")
FORMAT = "auralis-results"
PLAYBACK_PEAK = 0.9


def _units():
    from .engine.parameters import UNITS
    return UNITS


def _need_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError("plot() needs matplotlib: pip install matplotlib")
    return plt


def _frame(rows):
    """A pandas DataFrame of the rows when pandas is installed, else the list of dicts."""
    try:
        import pandas as pd
    except ImportError:
        return rows
    return pd.DataFrame(rows)


def _param_rows(params, keys=None, prefix=None):
    units = _units()
    b63 = params.get("band63") or {}
    rows = []
    for k in keys or (BAND_KEYS + SINGLE_KEYS):
        if k not in params:
            continue
        v = params[k]
        row = dict(prefix or {})
        row.update(parameter=k, unit=units.get(k))
        if isinstance(v, (list, tuple)):
            row["63"] = b63.get(k)
            row.update({c: x for c, x in zip(BAND_COLUMNS, v)})
            row["value"] = None
        else:
            row["63"] = None
            row.update({c: None for c in BAND_COLUMNS})
            row["value"] = v
        rows.append(row)
    return rows


def format_rows(rows):
    """A plain-text table of table() rows (for a terminal)."""
    if not rows:
        return "(empty)"
    cols = [c for c in rows[0] if any(r.get(c) is not None for r in rows)]

    def fmt(x):
        if x is None:
            return "-"
        if isinstance(x, float):
            return "%.3g" % x if abs(x) < 1e4 else "%.0f" % x
        return str(x)
    cells = [[fmt(r.get(c)) for c in cols] for r in rows]
    w = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    lines = ["  ".join(c.rjust(w[i]) for i, c in enumerate(cols))]
    lines += ["  ".join(x.rjust(w[i]) for i, x in enumerate(row)) for row in cells]
    return "\n".join(lines)


def _as_2d(x):
    x = np.asarray(x)
    return x[:, None] if x.ndim == 1 else x


class PairResult:
    """The responses and parameters of one source-receiver pair.

    ir: binaural impulse response (n, 2), left and right ear. omni: omnidirectional response
    (n,), the ambisonic W channel the parameters are measured on. ambisonic: (n, channels)
    ACN/SN3D, or None. fs: sample rate (Hz). parameters: the app's parameters, one value per
    octave 125 Hz - 8 kHz (None where undefined), or one overall value (SPL_dba ...). T20,
    T30 and EDT are in s, C50, C80, G_db, SPL_db and LJ_db in dB, Ts_ms in ms. D50, JLF and
    STI go from 0 to 1. solver_omni: {"geo", "wave"} omni response of each solver before the
    crossover (hybrid only)."""

    def __init__(self, source, receiver, ir, fs, parameters, ambisonic=None, omni=None,
                 solver_omni=None, transition_hz=None, engine_used=None, source_id=None,
                 receiver_id=None, bake_result=None):
        self.source, self.receiver = source, receiver
        self.source_id = source_id or source
        self.receiver_id = receiver_id or receiver
        self.ir = ir
        self.fs = int(fs)
        self.parameters = parameters
        self.ambisonic = ambisonic
        if omni is None:
            omni = (np.asarray(ambisonic[:, 0], dtype=np.float64) if ambisonic is not None
                    else np.asarray(ir, dtype=np.float64).mean(axis=1))
        self.omni = omni
        self.solver_omni = solver_omni
        self.transition_hz = transition_hz
        self.engine_used = engine_used
        self.bake_result = bake_result

    def __repr__(self):
        t30 = self.parameters.get("T30") or []
        mid = [x for x in t30[2:4] if x is not None]
        return "PairResult(%s -> %s, %.2f s%s)" % (
            self.source, self.receiver, len(self.omni) / self.fs,
            ", T30 500-1k %.2f s" % float(np.mean(mid)) if mid else "")

    def __getitem__(self, key):
        return self.parameters[key]

    def table(self, parameters=None):
        """Parameters as a table: one row per parameter, one column per octave ("63" from the
        wave band when available) or "value" for overall ones. A pandas DataFrame when pandas
        is installed, else a list of dicts."""
        return _frame(_param_rows(self.parameters, parameters))

    def response(self, which="binaural"):
        """One of the responses: "binaural" (n, 2), "omni" (n,) or "ambisonic" (n, ch)."""
        if which == "binaural":
            return self.ir
        if which == "omni":
            return self.omni
        if which == "ambisonic":
            if self.ambisonic is None:
                raise ValueError("no ambisonic response for this pair")
            return self.ambisonic
        raise ValueError("which: 'binaural', 'omni' or 'ambisonic'")

    def save_wav(self, path, which="binaural", scale=1.0):
        """Write a response to a 32-bit float WAV file. scale multiplies it (1 keeps the
        engine's level, comparable between pairs)."""
        from .engine.wavio import write_wav
        write_wav(path, _as_2d(np.asarray(self.response(which), dtype=np.float64)) * scale,
                  self.fs)
        return path

    def auralize(self, dry, path=None, which="binaural", dry_fs=None, normalize=True):
        """Convolve a dry mono recording (array, or WAV path) with this pair's response.

        path: also write the result there as a WAV. which: the response to use (see
        response). dry_fs: sample rate of a dry array (Hz). normalize: scale the peak to 0.9.
        Returns the wet signal (n, channels)."""
        return auralize(self.response(which), dry, self.fs, dry_fs=dry_fs, path=path,
                        normalize=normalize)

    def plot(self, kind="T30", ax=None):
        """Plot a per-octave parameter (T30, EDT, C80, G_db ...), "ir" (the omni response in
        dB) or "decay" (Schroeder curves per octave). Needs matplotlib. Returns the axes."""
        plt = _need_matplotlib()
        if ax is None:
            _fig, ax = plt.subplots()
        if kind == "ir":
            t = np.arange(len(self.omni)) / self.fs
            ax.plot(t, 20 * np.log10(np.abs(self.omni) / max(np.abs(self.omni).max(), 1e-30)
                                     + 1e-12), lw=0.6)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("level (dB re peak)")
            ax.set_ylim(-100, 3)
        elif kind == "decay":
            from .engine import rirmetrics as rm
            bands = rm.octave_split(np.asarray(self.omni, dtype=np.float64), self.fs,
                                    [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])
            t = np.arange(bands.shape[1]) / self.fs
            for lab, x in zip(BAND_COLUMNS, bands):
                ax.plot(t, rm.schroeder_db(x), lw=0.8, label=lab)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("decay (dB)")
            ax.set_ylim(-80, 3)
            ax.legend(title="octave (Hz)", fontsize="small")
        else:
            _plot_param(ax, [self], kind)
        ax.set_title("%s -> %s" % (self.source, self.receiver))
        return ax


def _plot_param(ax, pairs, key):
    units = _units()
    x = np.arange(len(BAND_COLUMNS))
    for p in pairs:
        v = p.parameters.get(key)
        if not isinstance(v, (list, tuple)):
            raise ValueError("'%s' is not a per-octave parameter (%s)"
                             % (key, ", ".join(k for k in BAND_KEYS)))
        y = np.array([np.nan if a is None else a for a in v], dtype=float)
        ax.plot(x, y, marker="o", label="%s -> %s" % (p.source, p.receiver))
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_COLUMNS)
    ax.set_xlabel("octave band (Hz)")
    ax.set_ylabel(key + (" (%s)" % units[key] if units.get(key) else ""))
    ax.grid(alpha=0.3)
    if len(pairs) > 1:
        ax.legend(fontsize="small")


class Results:
    """The results of a simulation: one PairResult per source-receiver pair.

    results["S1", "R1"] gives a pair (by name or id), results[0] the first one. Iterating
    gives every pair. meta: fs, mode, settings, transition_hz (Hz), engine_used, duration_s
    (s)."""

    def __init__(self, pairs, meta=None):
        self.pairs = list(pairs)
        self.meta = dict(meta or {})

    def __repr__(self):
        return "Results(%d pairs: %s)" % (len(self.pairs), ", ".join(
            "%s->%s" % (p.source, p.receiver) for p in self.pairs[:6])
            + (" ..." if len(self.pairs) > 6 else ""))

    def __len__(self):
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self.pairs[key]
        s, r = key
        for p in self.pairs:
            if (p.source, p.receiver) == (s, r) or (p.source_id, p.receiver_id) == (s, r):
                return p
        raise KeyError("no pair %s -> %s (pairs: %s)" % (s, r, ", ".join(
            "%s->%s" % (p.source, p.receiver) for p in self.pairs)))

    def keys(self):
        """(source, receiver) names of the pairs."""
        return [(p.source, p.receiver) for p in self.pairs]

    @property
    def fs(self):
        """Sample rate (Hz)."""
        return self.meta.get("fs") or (self.pairs[0].fs if self.pairs else None)

    @property
    def ir_scale(self):
        """Playback scale of the binaural responses: 0.9 over their largest peak (the same
        for every pair, so their levels stay comparable)."""
        peak = max((float(np.abs(p.ir).max()) for p in self.pairs), default=0.0)
        return PLAYBACK_PEAK / peak if peak > 0 else 1.0

    def table(self, parameters=None):
        """All pairs' parameters: one row per pair and parameter, one column per octave
        (see PairResult.table). A pandas DataFrame when pandas is installed, else a list of
        dicts."""
        rows = []
        for p in self.pairs:
            rows += _param_rows(p.parameters, parameters,
                                {"source": p.source, "receiver": p.receiver})
        return _frame(rows)

    def plot(self, parameter="T30", ax=None):
        """One per-octave parameter of every pair against frequency. Needs matplotlib.
        Returns the axes."""
        plt = _need_matplotlib()
        if ax is None:
            _fig, ax = plt.subplots()
        _plot_param(ax, self.pairs, parameter)
        return ax

    def save(self, folder, wav=True):
        """Write results.json (meta and every parameter), parameters.csv and, with wav, each
        pair's responses as 32-bit float WAV files (binaural, omni, ambisonic), at the
        engine's level. Returns the folder."""
        os.makedirs(folder, exist_ok=True)
        used, entries = set(), []
        for p in self.pairs:
            base = _safe("%s__%s" % (p.source, p.receiver))
            k, stem = 1, base
            while stem in used:
                k += 1
                stem = "%s_%d" % (base, k)
            used.add(stem)
            files = {}
            if wav:
                for which, suffix in (("binaural", ""), ("omni", "_omni"),
                                      ("ambisonic", "_ambi")):
                    if which == "ambisonic" and p.ambisonic is None:
                        continue
                    files[which] = stem + suffix + ".wav"
                    p.save_wav(os.path.join(folder, files[which]), which)
            entries.append({"source": p.source, "receiver": p.receiver,
                            "source_id": p.source_id, "receiver_id": p.receiver_id,
                            "fs": p.fs, "transition_hz": p.transition_hz,
                            "engine_used": p.engine_used, "files": files,
                            "parameters": p.parameters})
        doc = {"format": FORMAT, "version": 1, "meta": _jsonable(self.meta),
               "ir_scale": self.ir_scale if self.pairs else None, "pairs": entries}
        with open(os.path.join(folder, "results.json"), "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
        rows = []
        for p in self.pairs:
            rows += _param_rows(p.parameters, None, {"source": p.source, "receiver": p.receiver})
        write_csv(os.path.join(folder, "parameters.csv"), rows)
        return folder

    @classmethod
    def load(cls, folder):
        """Results written by save() (responses back in 32-bit float precision)."""
        from .engine.wavio import read_wav
        with open(os.path.join(folder, "results.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("format") != FORMAT:
            raise ValueError("%s is not an Auralis results folder" % folder)
        pairs = []
        for e in doc["pairs"]:
            arrays = {}
            for which, fn in e.get("files", {}).items():
                x, _fs = read_wav(os.path.join(folder, fn))
                arrays[which] = x[:, 0] if which == "omni" else x
            if not arrays:                 # saved with wav=False: parameters only
                arrays = {"binaural": np.zeros((0, 2)), "omni": np.zeros(0)}
            pairs.append(PairResult(e["source"], e["receiver"], arrays.get("binaural"), e["fs"],
                                    e["parameters"], ambisonic=arrays.get("ambisonic"),
                                    omni=arrays.get("omni"), transition_hz=e.get("transition_hz"),
                                    engine_used=e.get("engine_used"), source_id=e.get("source_id"),
                                    receiver_id=e.get("receiver_id")))
        return cls(pairs, doc.get("meta"))

    @classmethod
    def from_app(cls, simulation_id, store=None):
        """The finished run of a web-app simulation: its saved responses and parameters, read
        from the project store (default $AURALIS_PROJECTS or ~/AuralisProjects)."""
        from .simulation import _store_root
        root = _store_root(store)
        sdir = os.path.join(root, "simulations", simulation_id)
        try:
            with open(os.path.join(sdir, "simulation.json"), encoding="utf-8") as fh:
                sim = json.load(fh)
        except FileNotFoundError:
            raise ValueError("no simulation '%s' in the store %s" % (simulation_id, root))
        rdir = os.path.join(sdir, "results")
        try:
            with open(os.path.join(rdir, "meta.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
        except FileNotFoundError:
            raise ValueError("simulation '%s' has no finished run" % simulation_id)
        names = {x["id"]: x.get("name") or x["id"] for x in sim["sources"] + sim["receivers"]}
        snames = [names.get(p["source_id"], p["source_id"]) for p in meta["pairs"]]
        rnames = [names.get(p["receiver_id"], p["receiver_id"]) for p in meta["pairs"]]
        if len(set(zip(snames, rnames))) < len(snames):
            snames = [p["source_id"] for p in meta["pairs"]]
            rnames = [p["receiver_id"] for p in meta["pairs"]]
        pairs = []
        for p, sn, rn in zip(meta["pairs"], snames, rnames):
            stem = os.path.join(rdir, "irs", "%s__%s" % (p["source_id"], p["receiver_id"]))
            ir = np.load(stem + ".npy")
            ambi = np.load(stem + "_ambi.npy") if os.path.exists(stem + "_ambi.npy") else None
            parts = None
            if os.path.exists(stem + "_omni_geo.npy"):
                parts = {k: np.load("%s_omni_%s.npy" % (stem, k)) for k in ("geo", "wave")}
            pairs.append(PairResult(sn, rn, ir, meta["fs"], p["metrics"], ambisonic=ambi,
                                    solver_omni=parts, transition_hz=meta.get("transition_hz"),
                                    engine_used=meta.get("engine_used"),
                                    source_id=p["source_id"], receiver_id=p["receiver_id"]))
        meta = {k: v for k, v in meta.items() if k != "pairs"}
        meta.update(mode=meta.get("settings", {}).get("mode"), simulation_id=simulation_id)
        return cls(pairs, meta)


def _safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_") or "pair"


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist")
                                 else str(o)))


def write_csv(path, rows):
    """Write table() rows (a list of dicts) to a CSV file."""
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: "" if r.get(c) is None else r.get(c) for c in cols})
    return path


def _read_audio(x, fs, what):
    if isinstance(x, (str, os.PathLike)):
        from .engine.wavio import read_wav
        data, f = read_wav(os.fspath(x))
        return data, f
    if fs is None:
        raise ValueError("%s: give its sample rate (fs) with an array" % what)
    return np.asarray(x, dtype=np.float64), int(fs)


def parameters(ir, fs=None, channel=None):
    """ISO 3382 parameters of any impulse response, measured or simulated, in true octaves
    125 Hz - 8 kHz, as the app measures them: T20, T30, EDT (s), C50, C80 (dB), D50, Ts_ms (ms)
    and decay_range_db (dB reached at the end of the IR).

    ir: an array (n,) or (n, channels), or a WAV path. fs: sample rate (Hz), read from the
    file for a path. channel: the channel of a multichannel IR. By default, W (channel 0) of
    an ambisonic IR (4 channels or more), or the mean of a 2-channel one with a note (the
    mean of two ears is not a pressure)."""
    from .engine.parameters import iso3382, ir_decay_reached, clean
    x, fs = _read_audio(ir, fs, "ir")
    if x.ndim == 2:
        if channel is not None:
            x = x[:, int(channel)]
        elif x.shape[1] == 1:
            x = x[:, 0]
        elif x.shape[1] >= 4:
            x = x[:, 0]
        else:
            print("[Auralis] note: a %d-channel IR: measuring the mean of its channels (for a "
                  "binaural IR that is not a pressure; pass channel= to choose one)."
                  % x.shape[1], flush=True)
            x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float64)
    out = iso3382(x, fs)
    out["decay_range_db"] = [clean(v) for v in ir_decay_reached(x, fs)]
    return out


def auralize(ir, dry, fs=None, dry_fs=None, path=None, normalize=True):
    """Convolve a dry mono recording with an impulse response (binaural (n, 2), omni or
    ambisonic).

    ir, dry: arrays or WAV paths. fs: the IR's sample rate (Hz). dry_fs: the recording's
    (default fs). A recording at another rate is resampled, a multichannel one is mixed to
    mono with a note. path: also write the result there as a 32-bit float WAV. normalize:
    scale the peak to 0.9. Returns the wet signal (n, channels)."""
    from .engine.convolve import fft_convolve
    h, fs = _read_audio(ir, fs, "ir")
    x, fx = _read_audio(dry, dry_fs if dry_fs is not None else fs, "dry")
    if x.ndim == 2 and x.shape[1] > 1:
        print("[Auralis] note: the dry recording has %d channels: mixed to mono." % x.shape[1],
              flush=True)
        x = x.mean(axis=1)
    elif x.ndim == 2:
        x = x[:, 0]
    if fx != fs:
        try:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(fx), int(fs))
            x = resample_poly(x, int(fs) // g, int(fx) // g)
        except ImportError:
            from .engine.convolve import resample_linear
            print("[Auralis] WARNING: scipy is missing: the dry recording is resampled "
                  "%d -> %d Hz linearly (audible on high notes)." % (fx, fs), flush=True)
            x = resample_linear(x, fx, fs)
    wet = fft_convolve(x, h)
    if normalize:
        peak = float(np.abs(wet).max())
        if peak > 0:
            wet = wet * (PLAYBACK_PEAK / peak)
    if path is not None:
        from .engine.wavio import write_wav
        write_wav(os.fspath(path), wet, int(fs))
    return wet
