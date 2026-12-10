"""Solvers against exact solutions: python tools/verification_suite.py [case ...] [--out DIR] [--force]."""
import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, ROOT)
sys.path.insert(0, TOOLS)

from auralis.engine import fdtd as F  # noqa: E402

C = 343.0
FIG_DIR = os.path.join(ROOT, "docs", "figures", "verification")

# light theme, three categorical slots and a dark ink for the exact solutions
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"


def style():
    """Matplotlib with the docs' light theme (Agg backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 10.5, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 7, "savefig.dpi": 150})
    return plt


def save(fig, name, fig_dir, rect=None):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, name)
    fig.tight_layout(rect=rect)
    fig.savefig(path)
    print("figure: %s" % os.path.relpath(path, ROOT), flush=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod           # worker processes find its functions by name
    spec.loader.exec_module(mod)
    return mod


def _empty_grid(dx, half, order):
    """Empty cube of 2 half + 1 cells centred on the origin (rigid border, heard too late)."""
    n = 2 * half + 1
    vox = F.VoxelGrid(solid=np.zeros((n,) * 3, bool), mat=np.full((n,) * 3, -1, np.int32),
                      origin=np.array([-half * dx] * 3), dx=dx)
    vox.air = ~vox.solid
    return F.FdtdGrid(vox, np.zeros(1), C, order=order)


def _run(g, pulse, src, rcvs, n):
    fn, _ = F._pick_fdtd_backend("auto", g)
    return np.asarray(fn(g, pulse, g.source_taps(src), [g.taps(r) for r in rcvs], n),
                      np.float64)


JOBS = [1]                    # worker processes of the slow exact references (--jobs)
DIRS = {"axis": (1, 0, 0), "face diagonal": (1, 1, 0), "body diagonal": (1, 1, 1)}


# ---------------------------------------------------------------------------------------------
# 1. Wave solver: point source in free field
# ---------------------------------------------------------------------------------------------

def case_free_field(quick=False):
    """Empty grid at the engine's step for a 500 Hz transition, the engine's pulse and
    free-field calibration (Wiener filter fixed 12 cells away on an axis). Receivers on grid
    nodes along three directions: calibrated r h(t) against delta(t - r/c)."""
    fc = 500.0
    dx = F.wave_dx(fc, C)
    dists = [1.0, 4.0] if quick else [0.5, 1.0, 2.0, 4.0]
    pts, meta = [], []
    for name, u in DIRS.items():
        u = np.asarray(u, float)
        for r in dists:
            k = max(1, int(round(r / (dx * np.linalg.norm(u)))))
            p = k * dx * u
            pts.append(p)
            meta.append((name, r, float(np.linalg.norm(p))))
    g0 = _empty_grid(dx, 4, 4)
    n_probe = int(np.ceil(max(m[2] for m in meta) / C / g0.dt))
    pulse = F.source_pulse(g0.dt, 1.5 * fc / 3.2, 4 * n_probe)
    nz = np.nonzero(np.abs(pulse) > 1e-6)[0]
    t_need = (nz[-1] + 6) * g0.dt + max(m[2] for m in meta) / C
    half = int(np.ceil((C * t_need + max(m[2] for m in meta)) / (2 * dx))) + 3
    g = _empty_grid(dx, half, 4)
    n = int(np.ceil(t_need / g.dt)) + 4
    t0 = time.time()
    p = _run(g, pulse[:n], np.zeros(3), pts, n)
    Cal, n_fft, d_ref, band = F.free_field_calibration(dx, C, pulse, n, order=4)
    f = np.fft.rfftfreq(n_fft, g.dt)
    H = Cal[:, None] * np.fft.rfft(p, n_fft, axis=0)
    out = {"fc": fc, "dx": dx, "dt": g.dt, "cells": g.n_air, "d_ref": d_ref,
           "runtime_s": round(time.time() - t0, 1), "rows": []}
    sel = (f >= 20.0) & (f <= 1.6 * fc)
    out["f"] = f[sel].tolist()
    for j, (name, r, rr) in enumerate(meta):
        e = H[sel, j] * rr * np.exp(2j * np.pi * f[sel] * rr / C)
        lvl = 20 * np.log10(np.abs(e))
        # path error in mm: phase lag times c / omega (positive = arrives late)
        lag = -np.unwrap(np.angle(e)) / (2 * np.pi * f[sel]) * C * 1e3
        row = {"dir": name, "r": rr, "level_db": lvl.tolist(), "lag_mm": lag.tolist()}
        for fq in (125.0, 250.0, fc, 1.5 * fc):
            i = int(np.argmin(np.abs(f[sel] - fq)))
            row["at_%d" % fq] = [round(float(lvl[i]), 3), round(float(lag[i]), 2)]
        out["rows"].append(row)
    return out


def plot_free_field(res, plt, fig_dir):
    f = np.asarray(res["f"])
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    cols = {"axis": S1, "face diagonal": S2, "body diagonal": S3}
    r_far = max(r["r"] for r in res["rows"] if r["dir"] == "axis")
    for row in res["rows"]:
        if abs(row["r"] - r_far) > 0.2:
            continue
        lab = "%s, %.1f m" % (row["dir"], row["r"])
        ax[0].plot(f, row["level_db"], color=cols[row["dir"]], label=lab)
        ax[1].plot(f, row["lag_mm"], color=cols[row["dir"]], label=lab)
    for a in ax:
        for x, t in ((res["fc"], "fc"), (1.5 * res["fc"], "1.5 fc")):
            a.axvline(x, color=INK2, lw=1, ls=":")
            a.text(x, 1.0, " " + t, transform=a.get_xaxis_transform(), va="top", fontsize=8,
                   color=INK2)
        a.set_xlabel("Frequency (Hz)")
    ax[0].axhline(0, color=INK, lw=1)
    ax[1].axhline(0, color=INK, lw=1)
    ax[0].set_ylabel("Level re exact 1/r (dB)")
    ax[1].set_ylabel("Path error re r (mm)")
    ax[0].set_ylim(-1.0, 1.0)
    ax[0].legend(fontsize=8, loc="lower left")
    ax[0].set_title("Level of the calibrated response")
    ax[1].set_title("Delay of the calibrated response")
    save(fig, "free_field.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 2. Wave solver: modes of a rigid box
# ---------------------------------------------------------------------------------------------

BOX = (4.0, 3.0, 2.5)
CONF = {"default": dict(conformal=True, conformal_aniso=False),
        "anisotropic": dict(conformal=True, conformal_aniso=True),
        "staircase": dict(conformal=False)}


def box_modes_exact(f_max, size=BOX):
    out = []
    n = [int(2 * f_max * L / C) + 1 for L in size]
    for i in range(n[0] + 1):
        for j in range(n[1] + 1):
            for k in range(n[2] + 1):
                if i + j + k == 0:
                    continue
                fr = 0.5 * C * np.sqrt((i / size[0]) ** 2 + (j / size[1]) ** 2
                                       + (k / size[2]) ** 2)
                if fr <= f_max:
                    out.append((fr, (i, j, k)))
    return sorted(out)


def _peak(f, X, lo, hi):
    sel = np.nonzero((f > lo) & (f < hi))[0]
    k = sel[np.argmax(X[sel])]
    a, b, c = np.log(X[k - 1:k + 2] + 1e-300)
    return float(f[k] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))


def case_box_modes(quick=False):
    """Rigid 4 x 3 x 2.5 m box from triangles, engine wave band at fc = 250 Hz (dx 10.2 cm,
    22 points per wavelength at 150 Hz).
    1. Anisotropic correction: source and receiver near opposite corners excite every mode.
       Each mode at least 3 % from any other below 150 Hz is found within 1.2 % of its exact
       frequency (this correction shifts the modes by much less).
    2. All three corrections: the first three axial modes, one run per mode with the source on
       the nodal planes of the other low modes (conformal_convergence), so that a shift of
       several percent cannot be taken for a neighbouring mode."""
    from auralis.engine.geometry import make_shoebox
    CC = _load("conformal_convergence", os.path.join(TOOLS, "conformal_convergence.py"))
    mat = {"absorption": np.zeros(7), "scattering": np.zeros(7), "transmission": np.zeros(7)}
    sc = make_shoebox(BOX, wall_material=mat, floor_material=mat, ceiling_material=mat)
    fs, fc = 2000, 250.0
    ex = box_modes_exact(150.0)
    fr = np.array([m[0] for m in ex])
    iso = [(fx, m) for fx, m in ex
           if np.min(np.abs(np.delete(fr, np.where(fr == fx)[0]) / fx - 1.0)) > 0.03]
    out = {"fc": fc, "dx": F.wave_dx(fc, C), "modes": [[fx, list(m)] for fx, m in iso],
           "axial": [[f0, s] for s, _b, f0 in CC.MODES], "variants": {}}
    t0 = time.time()
    src, rcv = np.array([0.31, 0.27, 0.23]), np.array([3.66, 2.71, 2.18])
    ir, info = F.run_low_band(sc, src, rcv, fs=fs, duration=3.0 if quick else 6.0, f_cross=fc,
                              speed_of_sound=C, engine="auto", **CONF["anisotropic"])
    n = 1 << 21
    X = np.abs(np.fft.rfft(ir * np.hanning(len(ir)), n))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    keep = f < 155.0
    out["spectrum"] = {"f": f[keep][::8].tolist(),
                       "db": (20 * np.log10(X[keep][::8] / X[keep].max() + 1e-12)).tolist(),
                       "err_pct": [round(100.0 * (_peak(f, X, 0.988 * fx, 1.012 * fx) / fx - 1.0),
                                         3) for fx, _m in iso],
                       "runtime_s": round(time.time() - t0, 1)}
    print(json.dumps({"anisotropic, all modes": out["spectrum"]["err_pct"]}), flush=True)
    for name, kw in CONF.items():
        t0 = time.time()
        errs = []
        for s, (lo, hi), f0 in CC.MODES:
            ir, info = F.run_low_band(sc, np.array(s), [np.array(r) for r in CC.R_MODES], fs=fs,
                                      duration=1.6, f_cross=fc, speed_of_sound=C, engine="auto",
                                      **kw)
            errs.append(round(100 * (CC.peak(np.asarray(ir).sum(axis=1), 1.0 / fs, lo, hi)
                                     / f0 - 1), 3))
        out["variants"][name] = {"axial_err_pct": errs, "engine": info.engine,
                                 "runtime_s": round(time.time() - t0, 1)}
        print(json.dumps({name: errs}), flush=True)
    return out


def plot_box_modes(res, plt, fig_dir):
    fig, ax = plt.subplots(2, 1, figsize=(9.0, 5.6), gridspec_kw={"height_ratios": [1.3, 1]})
    for fx, _m in box_modes_exact(155.0):
        ax[0].axvline(fx, color=GRID, lw=1.2, zorder=0)
    for fx, _m in res["modes"]:
        ax[0].axvline(fx, color=INK2, lw=1, ls=":", zorder=0)
    sp = res["spectrum"]
    ax[0].plot(sp["f"], sp["db"], color=S1, lw=1.4, label="anisotropic correction")
    ax[0].set_xlim(20, 155)
    ax[0].set_ylim(-60, 3)
    ax[0].set_ylabel("Spectrum (dB)")
    ax[0].set_title("Rigid box 4 x 3 x 2.5 m, dx 10.2 cm: grey lines = exact eigenfrequencies "
                    "(dotted: the isolated ones)")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].plot([m[0] for m in res["modes"]], sp["err_pct"], "o", color=S1, ls="none",
               label="anisotropic, every isolated mode")
    cols = {"anisotropic": S1, "default": S2, "staircase": S3}
    mk = {"anisotropic": "D", "default": "s", "staircase": "^"}
    fa = [a[0] for a in res["axial"]]
    for name in ("default", "staircase", "anisotropic"):
        ax[1].plot(fa, res["variants"][name]["axial_err_pct"], mk[name], color=cols[name],
                   mfc="white", mew=1.6, ls="none", label="%s, axial modes" % name)
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].set_xlim(20, 155)
    ax[1].set_xlabel("Frequency (Hz)")
    ax[1].set_ylabel("Eigenfrequency error (%)")
    ax[1].legend(fontsize=7.5, ncol=2, loc="lower right")
    save(fig, "box_modes.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 3. Wave solver: locally reacting wall, point source (spherical-wave reflection)
# ---------------------------------------------------------------------------------------------

def case_wall_reflection(quick=False):
    """A plane of real normalised admittance beta on a grid face, a point source 1 m above
    it and a receiver 1.5 m above it, 4 m away (wall_order4_check.ground_runs, ground through
    the absorbing layer). The exact field is the free field plus the image source weighted by
    the spherical-wave coefficient Q of Weyl and Van der Pol. The exact response is built from
    the grid's own free-field run and cut by the same time gate as the runs."""
    from auralis.engine import ground as G
    W = _load("wall_order4_check", os.path.join(TOOLS, "wall_order4_check.py"))

    def run_auto(g, src, rcvs, n, f_peak, engine, threads=4):
        return _run(g, F.source_pulse(g.dt, f_peak, n), src, rcvs, n)
    W._run = run_auto                 # the native kernels run the wall closure too
    dx = F.wave_dx(500.0, C)
    d, hs, hr, gate_ms = 4.0, 1.0, 1.5, 25.0
    out = {"dx": dx, "d": d, "hs": hs, "hr": hr, "gate_ms": gate_ms, "betas": {}}
    for beta in ([0.2] if quick else [0.0, 0.2, 1.0]):
        t0 = time.time()
        r = W.ground_runs(dx, d, hs, hr, beta, 3.0, 2.0, 1.0, 14, gate_ms, "native")
        dt, n_fft = r["dt"], 1 << 18
        gate = r["r2"] / C + gate_ms / 1e3
        f = np.fft.rfftfreq(n_fft, dt)
        mu = (hs + hr) / r["r2"]
        Q = (np.ones(len(f), complex) if beta == 0.0 else
             G.spherical_reflection(np.maximum(f, 1.0), np.full(len(f), beta), mu, r["r2"], C))
        k = 2 * np.pi * f / C
        E = 1.0 + Q * r["r1"] / r["r2"] * np.exp(-1j * k * (r["r2"] - r["r1"]))
        n = len(r["free"])
        ex_t = np.fft.irfft(np.fft.rfft(r["free"][:, 0], n_fft) * E, n_fft)[:n]
        Ff = W._ffts(r["free"][:, 0], dt, n_fft, gate, 3e-3)
        Fe = W._ffts(ex_t, dt, n_fft, gate, 3e-3)
        sel = (f >= 50.0) & (f <= 800.0)
        step = max(1, int(np.sum(sel) / 400))
        row = {"f": f[sel][::step].tolist(),
               "exact_db": (20 * np.log10(np.abs(Fe / Ff)[sel][::step])).tolist(),
               "exact_ungated_db": (20 * np.log10(np.abs(E)[sel][::step])).tolist(),
               "R_plane_wave_normal": (1 - beta) / (1 + beta),
               "cells": [r["cells_ground"], r["cells_free"]]}
        for name in ("default", "w4"):
            Fg = W._ffts(r[name], dt, n_fft, gate, 3e-3)
            row[name + "_db"] = (20 * np.log10(np.abs(Fg / Ff)[sel][::step])).tolist()
            ratio = (Fg - Ff) / (Fe - Ff)          # reflected field, grid against exact
            stats = []
            for fq in (125, 250, 500, 750):
                m = (f >= fq * 2 ** (-1 / 6)) & (f < fq * 2 ** (1 / 6))
                wgt = np.abs(Fe[m] - Ff[m]) ** 2
                rr = np.sum(ratio[m] * wgt) / wgt.sum()
                db = 10 * np.log10(np.sum(np.abs(Fg[m]) ** 2) / np.sum(np.abs(Fe[m]) ** 2))
                stats.append({"f": fq, "ppw": round(C / fq / dx, 1),
                              "R_err_pct": round(100 * (abs(rr) - 1), 2),
                              "R_phase_deg": round(float(np.degrees(np.angle(rr))), 2),
                              "level_err_db": round(float(db), 3)})
            row[name] = stats
        row["runtime_s"] = round(time.time() - t0, 1)
        out["betas"][str(beta)] = row
        print(json.dumps({"beta": beta, "default": row["default"], "w4": row["w4"],
                          "s": row["runtime_s"]}), flush=True)
    return out


def plot_wall_reflection(res, plt, fig_dir):
    betas = list(res["betas"])
    fig, ax = plt.subplots(1, len(betas), figsize=(3.3 * len(betas) + 0.8, 3.4), sharey=True,
                           squeeze=False)
    for a, b in zip(ax[0], betas):
        row = res["betas"][b]
        a.plot(row["f"], row["exact_db"], color=INK, lw=2.4, label="exact (same time gate)")
        a.plot(row["f"], row["w4_db"], color=S1, lw=1.4, ls="--", label="grid, 4th order at walls")
        a.plot(row["f"], row["default_db"], color=S2, lw=1.4, ls=":",
               label="grid, 2nd order at walls")
        a.set_title("admittance beta = %s" % b)
        a.set_xlabel("Frequency (Hz)")
        a.set_xlim(50, 800)
    ax[0][0].set_ylabel("Level re free field (dB)")
    ax[0][0].legend(fontsize=8, loc="lower left")
    save(fig, "wall_reflection.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 4. Both solvers: ground effect over a porous ground (Weyl-Van der Pol)
# ---------------------------------------------------------------------------------------------

def case_ground_effect(quick=False):
    """Point source 1 m and receiver 1.5 m above a Nord2000 ground (ground_effect_check):
    image sources with plane-wave and spherical-wave reflection, and the wave solver behind
    a time gate, against the exact solution of a point source over an impedance plane."""
    from auralis.engine import ground
    from auralis.engine.air import config_speed_of_sound
    from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake
    GE = _load("ground_effect_check", os.path.join(TOOLS, "ground_effect_check.py"))
    hs, hr = 1.0, 1.5
    cases = [("D", 10.0, True), ("C", 50.0, False)]
    if quick:
        cases = [("D", 10.0, False)]
    out = {"thirds": GE.THIRDS.tolist(), "cases": []}
    for cls, d, with_wave in cases:
        spec = ground.ground_spec(cls)
        src, rcv = SourceDef("S", np.array([0.0, 0.0, hs])), ReceiverDef("R", np.array([d, 0.0, hr]))
        t_max = round(1.2 * np.hypot(d, hs + hr) / 340.0 + 0.1, 2)
        cfg = BakeConfig(fs=GE.FS, n_rays=2000, ism_order=1, diffraction=False, max_time=t_max,
                         normalize=False, ambisonic_order=1, rbs_scattering=False,
                         spherical_reflection=False)
        c = config_speed_of_sound(cfg)
        t0 = time.time()
        free = GE.omni(bake(GE.ground_scene(spec, d, -500.0), src, rcv, cfg))
        ga_p = GE.third_levels(GE.omni(bake(GE.ground_scene(spec, d, 0.0), src, rcv, cfg)), free)
        cfg_s = replace(cfg, spherical_reflection=True)
        free_s = GE.omni(bake(GE.ground_scene(spec, d, -500.0), src, rcv, cfg_s))
        ga_s = GE.third_levels(GE.omni(bake(GE.ground_scene(spec, d, 0.0), src, rcv, cfg_s)),
                               free_s)
        row = {"class": cls, "d": d, "sigma": spec["layers"][0]["sigma"],
               "rays_plane": ga_p.tolist(), "rays_spherical": ga_s.tolist(),
               "exact_plane_wave": GE.analytic(spec, hs, hr, d, c, False).tolist(),
               "exact": GE.analytic(spec, hs, hr, d, c, True).tolist()}
        if with_wave:
            w = GE.wave_rows(spec, hs, hr, d, c, 600.0)
            row["wave_fc"] = 600.0
            row["wave"] = [None if not np.isfinite(x) else float(x)
                           for x in w["waves, gated"]]
            row["wave_exact_gated"] = [None if not np.isfinite(x) else float(x)
                                       for x in w["exact, same gate"]]
        ex = np.asarray(row["exact"])
        row["max_err_spherical_db"] = round(float(np.max(np.abs(ga_s - ex))), 2)
        row["max_err_plane_db"] = round(float(np.max(np.abs(ga_p - ex))), 2)
        if with_wave:
            wv = np.array([np.nan if x is None else x for x in row["wave"]])
            wg = np.array([np.nan if x is None else x for x in row["wave_exact_gated"]])
            th = GE.THIRDS
            for lim in (400.0, 600.0):
                m = np.isfinite(wv) & (th <= lim * 1.01)
                row["max_err_wave_to_%d_db" % lim] = round(float(np.max(np.abs(wv[m] - wg[m]))), 2)
        row["runtime_s"] = round(time.time() - t0, 1)
        out["cases"].append(row)
        print(json.dumps({k: v for k, v in row.items() if not isinstance(v, list)}), flush=True)
    return out


def plot_ground_effect(res, plt, fig_dir):
    th = np.asarray(res["thirds"])
    cs = res["cases"]
    fig, ax = plt.subplots(1, len(cs), figsize=(4.6 * len(cs), 3.6), squeeze=False)
    for a, row in zip(ax[0], cs):
        a.semilogx(th, row["exact"], color=INK, lw=2.4, label="exact (Weyl-Van der Pol)")
        a.semilogx(th, row["rays_spherical"], "o", color=S1, ms=5,
                   label="image sources, spherical wave")
        a.semilogx(th, row["rays_plane"], color=S2, lw=1.4, ls="--",
                   label="image sources, plane wave")
        if "wave" in row:
            wv = np.array([np.nan if x is None else x for x in row["wave"]])
            wg = np.array([np.nan if x is None else x for x in row["wave_exact_gated"]])
            a.semilogx(th, wg, color=INK2, lw=1.0, ls=":", label="exact, same time gate")
            a.semilogx(th, wv, "s", color=S3, ms=5, label="wave solver (gated)")
        a.set_title("Ground class %s, %.0f m" % (row["class"], row["d"]))
        a.set_xlabel("Third octave (Hz)")
        a.set_xticks([63, 125, 250, 500, 1000, 2000, 4000])
        a.set_xticklabels(["63", "125", "250", "500", "1k", "2k", "4k"])
    ax[0][0].set_ylabel("Level re free field (dB)")
    ax[0][0].legend(fontsize=7.5, loc="lower left")
    save(fig, "ground_effect.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 5. Geometrical solver: edge diffraction against boundary elements
# ---------------------------------------------------------------------------------------------

def case_edge_bem(quick=False):
    """Long rigid screens 3 m high on a rigid ground (edge_bem_reference): a thin screen and a
    1 m thick one at 5 m, source 0.5 m high at 0 m, receiver 1.5 m high at 10 m. The exact
    field is a 2.5D boundary-element solution (2D BEM with the half-space Green function,
    integrated over the wavenumber along the screens)."""
    EB = _load("edge_bem_reference", os.path.join(TOOLS, "edge_bem_reference.py"))
    freqs = [63.0, 125.0] if quick else [63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0]
    s2, r2 = np.array([0.0, 0.5]), np.array([10.0, 1.5])
    src, rcv = np.array([0.0, 0.0, 0.5]), np.array([10.0, 0.0, 1.5])
    d = float(np.linalg.norm(rcv - src))
    out = {"freqs": freqs, "shapes": {}}
    for shape in ("thin", "thick"):
        t0 = time.time()
        rects = EB.shapes(shape, 3.0, 5.0, 1.0, 3.0)
        polys = [np.array([[x0, 0.0], [x1, 0.0], [x1, h], [x0, h]]) for x0, x1, h in rects]
        rng = np.random.default_rng(3)
        chief = np.concatenate([np.stack([rng.uniform(x0 + 0.1 * (x1 - x0),
                                                      x1 - 0.1 * (x1 - x0), 6),
                                          rng.uniform(0.1 * h, 0.9 * h, 6)], 1)
                                for x0, x1, h in rects])
        sc = EB.engine_scene(rects)
        e1, n1 = EB.engine_field(sc, src, rcv, freqs, C, order2=False)
        e2, n2 = EB.engine_field(sc, src, rcv, freqs, C)
        args = [(2 * np.pi * fq / C, polys, s2, r2, 0.0, chief) for fq in freqs]
        if JOBS[0] > 1:
            import concurrent.futures as cf
            import multiprocessing as mp
            with cf.ProcessPoolExecutor(min(JOBS[0], len(args)),
                                        mp_context=mp.get_context("fork")) as pool:
                fields = list(pool.map(EB.field_3d, *zip(*args)))
        else:
            fields = [EB.field_3d(*x) for x in args]
        exact = [float(20 * np.log10(abs(p / (np.exp(-1j * x[0] * d) / (4 * np.pi * d)))))
                 for p, x in zip(fields, args)]
        row = {"exact_db": exact,
               "first_order_db": [float(20 * np.log10(max(abs(x), 1e-30))) for x in e1],
               "two_edges_db": [float(20 * np.log10(max(abs(x), 1e-30))) for x in e2],
               "paths": [n1, n2], "runtime_s": round(time.time() - t0, 1)}
        ex = np.array(exact)
        row["max_err_first_db"] = round(float(np.max(np.abs(np.array(row["first_order_db"]) - ex))), 2)
        row["max_err_two_db"] = round(float(np.max(np.abs(np.array(row["two_edges_db"]) - ex))), 2)
        out["shapes"][shape] = row
        print(json.dumps({"shape": shape, "exact": np.round(ex, 2).tolist(),
                          "first": np.round(row["first_order_db"], 2).tolist(),
                          "two": np.round(row["two_edges_db"], 2).tolist(),
                          "s": row["runtime_s"]}), flush=True)
    return out


def plot_edge_bem(res, plt, fig_dir):
    f = res["freqs"]
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for a, shape, title in zip(ax, ("thin", "thick"), ("Thin screen", "Screen 1 m thick")):
        row = res["shapes"][shape]

        def db(v):                    # no path at all: nothing to draw
            v = np.asarray(v, float)
            return np.where(v < -100.0, np.nan, v)
        a.semilogx(f, row["exact_db"], color=INK, lw=2.4, label="exact (boundary elements)")
        a.semilogx(f, db(row["first_order_db"]), "o", color=S1, ls="none",
                   label="UTD, one edge (+ ground paths)")
        a.semilogx(f, db(row["two_edges_db"]), "s", color=S2, ls="none", mfc="none", mew=1.6,
                   label="UTD, also over two edges")
        a.set_title(title)
        a.set_xlabel("Frequency (Hz)")
        a.set_xticks(f)
        a.set_xticklabels(["%g" % x for x in f])
        a.minorticks_off()
    ax[0].set_ylabel("Level re free field (dB)")
    ax[1].legend(fontsize=8, loc="lower left")
    save(fig, "edge_bem.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 6. Wave solver: Helmholtz resonance through a slot thinner than a cell
# ---------------------------------------------------------------------------------------------

def case_helmholtz(quick=False):
    """Two closed rooms of 1 x 0.8 x 0.8 m joined by a full-height slot narrower than the
    10 cm cell (tests/test_subcell_openings.py). Exact: the Helmholtz frequency of two volumes
    joined by a neck, f = c / (2 pi) sqrt(G (1/V1 + 1/V2)), G = g H / (L + 2 d), with the end
    correction d of a slit (g / pi)(1 - ln(pi g / (2 W)))."""
    T = _load("test_subcell_openings", os.path.join(ROOT, "tests", "test_subcell_openings.py"))
    slots = [(0.03, 0.5)] if quick else [(0.03, 0.3), (0.03, 0.5), (0.05, 0.5)]
    W_, H, V = 0.8, 0.8, 0.64
    out = {"dx": T.DX, "slots": []}
    os.environ["AURALIS_FDTD_SUBSONIC_HZ"] = "0"
    try:
        for g, L in slots:
            t0 = time.time()
            sc = T._rooms(g, thick=L, alpha=0.02)
            rcv = np.array([1.0 + L + 0.5, 0.4, 0.4])
            fs = 2000
            ir, info = F.run_low_band(sc, T.SRC, rcv, fs=fs, duration=4.0, f_cross=T.FC,
                                      speed_of_sound=C, engine="auto")
            n = len(ir)
            spec = np.abs(np.fft.rfft(ir, 16 * n))
            f = np.fft.rfftfreq(16 * n, 1.0 / fs)
            k = (f > 5.0) & (f < 120.0)
            f_peak = float(f[k][np.argmax(spec[k])])
            d = (g / np.pi) * (1.0 - np.log(np.pi * g / (2.0 * W_)))
            f_h = C / (2.0 * np.pi) * np.sqrt(g * H / (L + 2.0 * d) * 2.0 / V)
            m = (f > 5.0) & (f < 60.0)
            out["slots"].append({"g": g, "L": L, "f_sim": round(f_peak, 2),
                                 "f_exact": round(f_h, 2),
                                 "err_pct": round(100 * (f_peak / f_h - 1), 2),
                                 "f": f[m][::4].tolist(),
                                 "spec_db": (20 * np.log10(spec[m][::4] / spec[m].max())).tolist(),
                                 "runtime_s": round(time.time() - t0, 1)})
            print(json.dumps({k2: v for k2, v in out["slots"][-1].items()
                              if not isinstance(v, list)}), flush=True)
    finally:
        os.environ.pop("AURALIS_FDTD_SUBSONIC_HZ", None)
    return out


def plot_helmholtz(res, plt, fig_dir):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    cols = [S1, S2, S3]
    for c_, s in zip(cols, res["slots"]):
        lab = "slot %.0f cm x %.1f m" % (100 * s["g"], s["L"])
        ax.plot(s["f"], s["spec_db"], color=c_, lw=1.4, label=lab)
        ax.axvline(s["f_exact"], color=c_, lw=1.0, ls=":")
    ax.set_xlim(5, 60)
    ax.set_ylim(-40, 3)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spectrum (dB)")
    ax.set_title("Two rooms joined by a slot thinner than the cell (dotted: exact)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "helmholtz.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 7. Geometrical solver: exact image sources and radiosity
# ---------------------------------------------------------------------------------------------

def case_ga_exact(quick=False):
    """Box 20 x 15 x 8 m at 1 kHz with air (ga_reference_box): specular walls against image
    sources of all orders, Lambertian walls against time-domain radiosity. Surfaces of
    infinite size: the estimator alone, without the finite-size scattering of the engine."""
    from auralis.engine import geometry
    from auralis.engine.air import air_attenuation_db_per_m, speed_of_sound
    GA = _load("ga_reference_box", os.path.join(TOOLS, "ga_reference_box.py"))
    geometry.surface_dims = GA.infinite_dims
    c = speed_of_sound(GA.T_C)
    air = float(air_attenuation_db_per_m(temperature_c=GA.T_C, humidity_percent=GA.HR)[GA.BAND])
    out = {"size": GA.SIZE, "cases": {}}
    t_max = 3.0 if quick else 6.0
    for name, alpha in GA.CASES.items():
        t0 = time.time()
        hists = {"image sources (exact)": GA.exact_hist(alpha, t_max, air, c),
                 "engine, scattering 0": GA.engine_hist(alpha, 0.0, t_max),
                 "radiosity (exact)": GA.radiosity_hist(alpha, t_max, air, c, h=1.34),
                 "engine, scattering 1": GA.engine_hist(alpha, 1.0, t_max)}
        row = {"alpha": alpha, "eyring": GA.eyring(alpha, air), "metrics": {}, "edc": {}}
        e_ref = hists["image sources (exact)"].sum()
        for k, h in hists.items():
            m = GA.metrics(h)
            m["E_db"] = 10 * np.log10(m.pop("E") / e_ref)
            row["metrics"][k] = {kk: (None if v is None else round(float(v), 3))
                                 for kk, v in m.items()}
            k0 = int(np.argmax(h > 0))
            e = h[k0:]
            edc = 10 * np.log10(np.maximum(np.cumsum(e[::-1])[::-1] / e.sum(), 1e-12))
            row["edc"][k] = edc[::10].tolist()
        row["runtime_s"] = round(time.time() - t0, 1)
        out["cases"][name] = row
        print(name, json.dumps(row["metrics"]), flush=True)
    return out


def plot_ga_exact(res, plt, fig_dir):
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
    sty = {"image sources (exact)": dict(color=INK, lw=2.4),
           "engine, scattering 0": dict(color=S1, lw=1.4, ls="--"),
           "radiosity (exact)": dict(color=INK2, lw=2.4),
           "engine, scattering 1": dict(color=S2, lw=1.4, ls="--")}
    for a, (name, row) in zip(ax, res["cases"].items()):
        for k, e in row["edc"].items():
            t = np.arange(len(e)) * 0.01
            a.plot(t, e, label=k, **sty[k])
        a.set_title("%s (floor %.2f, ceiling %.2f, walls %.2f)" % ((name,) + tuple(row["alpha"])),
                    fontsize=9)
        a.set_xlabel("Time (s)")
        a.set_ylim(-60, 1)
        a.set_xlim(0, 4)
    ax[0].set_ylabel("Energy decay curve, 1 kHz (dB)")
    ax[1].legend(fontsize=8, loc="upper right")
    save(fig, "ga_exact.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 8. Wave solver: reciprocity
# ---------------------------------------------------------------------------------------------

def case_reciprocity(quick=False):
    """Source and receiver swapped, both near walls, in a 5 x 4 x 2.7 m room with a box and
    lossy walls (wall_order4_check). The continuous problem is exactly reciprocal."""
    W = _load("wall_order4_check", os.path.join(TOOLS, "wall_order4_check.py"))
    fc, alpha, dur = 250.0, 0.1, 0.25
    out = {"fc": fc, "alpha": alpha, "rows": []}
    for deg in ([0.0] if quick else [0.0, 30.0]):
        sc, R = W._room(alpha, deg=deg)
        S, Rc = R @ np.array([0.35, 0.4, 0.3]), R @ np.array([4.6, 3.55, 2.35])
        dx = F.wave_dx(fc, C)
        vox = F.voxelize(sc, dx, S, include_points=[S, Rc])
        gam = F.gamma_from_alpha(np.full(1, alpha))
        # the engine's pairs: default correction without the wall closure, the two others with
        for kind, label, w4 in (("spread", "default", False), ("aniso", "anisotropic", True),
                                ("stair", "staircase", True), ("stair", "order 2", None)):
            t0 = time.time()
            if w4 is None:
                g = F.FdtdGrid(vox, gam, C, order=2)
            else:
                g = W._variant_grid(sc, vox, gam, kind, w4)
            n = int(dur / g.dt)
            pu = F.source_pulse(g.dt, 1.5 * fc / 3.2, n)
            sr = _run(g, pu, S, [Rc], n)[:, 0]
            rs = _run(g, pu, Rc, [S], n)[:, 0]
            err = float(np.linalg.norm(sr - rs) / np.linalg.norm(sr))
            row = {"deg": deg, "variant": label, "err_pct": round(100 * err, 3),
                   "runtime_s": round(time.time() - t0, 1)}
            if deg == 0.0 and label in ("default", "anisotropic"):
                k = slice(0, min(n, int(0.06 / g.dt)))
                row["t"] = (np.arange(n)[k] * g.dt).tolist()
                row["sr"], row["rs"] = sr[k].tolist(), rs[k].tolist()
            out["rows"].append(row)
            print(json.dumps({k2: v for k2, v in row.items() if not isinstance(v, list)}),
                  flush=True)
    return out


def plot_reciprocity(res, plt, fig_dir):
    rows = [r for r in res["rows"] if "t" in r]
    fig, ax = plt.subplots(1, len(rows), figsize=(4.5 * len(rows), 3.2), sharey=True,
                           squeeze=False)
    for a, r in zip(ax[0], rows):
        t = 1e3 * np.asarray(r["t"])
        sc_ = max(np.abs(r["sr"]))
        a.plot(t, np.asarray(r["sr"]) / sc_, color=S1, lw=1.6, label="source -> receiver")
        a.plot(t, np.asarray(r["rs"]) / sc_, color=S2, lw=1.2, ls="--",
               label="receiver -> source")
        a.set_title("%s correction: %.2f %% apart" % (r["variant"], r["err_pct"]))
        a.set_xlabel("Time (ms)")
    ax[0][0].set_ylabel("Pressure (normalised)")
    ax[0][0].legend(fontsize=8, loc="lower right")
    save(fig, "reciprocity.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 9. The joint: Waterhouse correction of the geometrical level against the wave band
# ---------------------------------------------------------------------------------------------

def case_waterhouse(quick=False, out_dir="verification_out"):
    """Strength G from the geometrical solver alone, without and with the Waterhouse
    correction, against the wave band (anisotropic correction, fc 800 Hz) in the same room
    (waterhouse_check). A bare box, with receivers in the interior and near its walls, edges
    and corners, and a room with moved corners and four boxes inside. Eight sources."""
    WH = _load("waterhouse_check", os.path.join(TOOLS, "waterhouse_check.py"))
    dims = [6.0, 5.0, 3.0]
    rooms = [("bare box", 0.0, 0, True)] + ([] if quick else [("irregular room", 0.4, 4, False)])
    out = {"dims": dims, "rooms": []}
    for name, perturb, furn, near in rooms:
        t0 = time.time()
        n_s, n_r, n_n = (2, 6, 2) if quick else (8, 16, 8)
        s = WH.run_room(os.path.join(out_dir, "waterhouse", name.replace(" ", "_")), dims,
                        perturb=perturb, furniture=furn, seed=5, near=near, n_src=n_s,
                        n_rcv=n_r, n_near=n_n, engine="auto")
        s["room"] = name
        s["runtime_s"] = round(time.time() - t0, 1)
        out["rooms"].append(s)
        print(json.dumps({k: s[k] for k in ("room", "V", "S", "waterhouse_db")}), flush=True)
    return out


def plot_waterhouse(res, plt, fig_dir):
    rooms = res["rooms"]
    box = rooms[0]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1, 1.5]})
    bands = ["125", "250", "500"]
    w = 0.2
    x = np.arange(3)
    for k, r in enumerate(rooms):
        a, b = r["interior"]["g"]["diff"], r["interior"]["g_wh"]["diff"]
        off = (k - (len(rooms) - 1) / 2) * 2.2 * w
        ax[0].bar(x + off - w / 2, a, w, color=S2, alpha=1.0 if k == 0 else 0.55,
                  label="alone, %s" % r["room"])
        ax[0].bar(x + off + w / 2, b, w, color=S1, alpha=1.0 if k == 0 else 0.55,
                  label="corrected, %s" % r["room"])
    ax[0].axhline(0, color=INK, lw=1)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f + " Hz" for f in bands])
    ax[0].set_ylabel("G minus wave band (dB)")
    ax[0].set_title("Receivers at least 1 m from the walls")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.35 * (hi - lo))
    ax[0].legend(fontsize=7, loc="upper right", ncol=2)
    ax[0].grid(axis="x", visible=False)
    near = box["near"]
    names = [g for g in near if not g.startswith("wall 0.80")]
    xi = np.arange(len(names))
    b = 1
    ax[1].plot(xi, [near[g]["theory"][b] for g in names], color=INK, ls="none", marker="_",
               ms=16, mew=2, label="Waterhouse (1955)")
    ax[1].plot(xi, [near[g]["wave"][b] for g in names], color=S3, ls="none", marker="o",
               label="wave band")
    ax[1].plot(xi, [near[g]["geo"][b] for g in names], color=S2, ls="none", marker="s",
               label="geometrical, alone")
    ax[1].plot(xi, [near[g]["geo_wh"][b] for g in names], color=S1, ls="none", marker="^",
               label="geometrical, corrected")
    ax[1].axhline(0, color=INK2, lw=0.8)
    ax[1].set_xticks(xi)
    ax[1].set_xticklabels([g.replace(" ", "\n") + " m" for g in names], fontsize=8)
    ax[1].set_ylabel("Level over the interior, 250 Hz (dB)")
    ax[1].set_title("Bare box: receivers near a wall, an edge, a corner")
    ax[1].legend(fontsize=7, loc="lower left")
    ax[1].grid(axis="x", visible=False)
    save(fig, "waterhouse.png", fig_dir)
    plt.close(fig)


CASES = ["free_field", "box_modes", "wall_reflection", "ground_effect", "edge_bem",
         "helmholtz", "ga_exact", "reciprocity", "waterhouse"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", default=CASES, help="cases to run (default: all): "
                    + ", ".join(CASES))
    ap.add_argument("--out", default="verification_out", help="folder of the JSON results")
    ap.add_argument("--fig-dir", default=FIG_DIR, help="folder of the figures")
    ap.add_argument("--force", action="store_true", help="recompute cases already saved")
    ap.add_argument("--quick", action="store_true", help="smaller runs, to test the chain")
    ap.add_argument("--plot-only", action="store_true", help="draw from saved results only")
    ap.add_argument("--jobs", type=int, default=1, help="processes for the boundary-element "
                    "reference (one per frequency; set OMP_NUM_THREADS=1 with it)")
    a = ap.parse_args()
    JOBS[0] = max(1, a.jobs)
    os.makedirs(a.out, exist_ok=True)
    plt = None
    for case in a.cases:
        if case not in CASES:
            raise SystemExit("unknown case '%s'" % case)
        path = os.path.join(a.out, case + ".json")
        if os.path.exists(path) and not a.force:
            res = json.load(open(path))
            print("[%s] from %s" % (case, path), flush=True)
        elif a.plot_only:
            print("[%s] no saved result, skipped" % case, flush=True)
            continue
        else:
            t0 = time.time()
            print("[%s] running" % case, flush=True)
            kw = {"out_dir": a.out} if case == "waterhouse" else {}
            res = globals()["case_" + case](quick=a.quick, **kw)
            res["wall_s"] = round(time.time() - t0, 1)
            json.dump(res, open(path, "w"))
            print("[%s] done in %.0f s" % (case, res["wall_s"]), flush=True)
        try:
            plt = plt or style()
        except ImportError:
            print("matplotlib missing: no figure for %s" % case, flush=True)
            continue
        globals()["plot_" + case](res, plt, a.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
