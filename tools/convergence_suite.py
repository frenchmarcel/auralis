"""Grid convergence and dispersion of the wave solver, ray convergence of the geometrical solver."""
import argparse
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
from verification_suite import (C, INK, INK2, S1, S2, S3, CONF, DIRS, _empty_grid,  # noqa: E402
                                _load, _run, save, style)

FIG_DIR = os.path.join(ROOT, "docs", "figures", "convergence")
LAM = {2: F._LAMBDA, 4: F._LAMBDA4}


# ---------------------------------------------------------------------------------------------
# 1. Numerical dispersion
# ---------------------------------------------------------------------------------------------

def symbol(q, order):
    """Fourier symbol (times dx^2) of the 1-D second difference of the scheme at q = k dx."""
    if order == 2:
        return 2.0 * np.cos(q) - 2.0
    return (-2.0 * np.cos(2.0 * q) + 32.0 * np.cos(q) - 30.0) / 12.0


def phase_speed(ppw, direction, order):
    """Phase speed / c of the scheme at the frequency f = c / (ppw dx), along `direction`:
    solves 2 cos(w dt) - 2 = lam^2 sum_i symbol(k u_i dx) for k by bisection. NaN where the
    grid does not propagate that frequency."""
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    lam = LAM[order]
    out = []
    for p in np.atleast_1d(ppw):
        wdt = 2.0 * np.pi * lam / p                  # omega dt = 2 pi f dt = 2 pi lam / ppw
        lhs = (2.0 * np.cos(wdt) - 2.0) / lam ** 2
        lo, hi = 0.0, np.pi / np.max(np.abs(u))
        if np.sum(symbol(hi * u, order)) > lhs:
            out.append(np.nan)
            continue
        for _ in range(80):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if np.sum(symbol(k * u, order)) > lhs else (lo, k)
        out.append((2.0 * np.pi / p) / (0.5 * (lo + hi)))
    return np.array(out)


def case_dispersion(quick=False):
    """Analytic phase speed of the two schemes against a pulse in an empty grid, measured
    between two grid nodes on the same line from the source (20 and 120 cells along the axis,
    the same distance along the diagonals)."""
    dx = 0.05
    ppw = np.geomspace(3.0, 40.0, 200)
    out = {"ppw": ppw.tolist(), "analytic": {}, "measured": {}, "table": []}
    for order in (2, 4):
        for name, u in DIRS.items():
            out["analytic"]["%d %s" % (order, name)] = (100 * (phase_speed(ppw, u, order) - 1)
                                                        ).tolist()
    r1, r2 = 20.0, (120.0 if not quick else 50.0)
    for order in (2, 4):
        g0 = _empty_grid(dx, 3, order)
        f_peak = C / (8.0 * dx)
        pulse = F.source_pulse(g0.dt, f_peak, 4000)
        nz = np.nonzero(np.abs(pulse) > 1e-7)[0]
        # room for the slow dispersive tail of the far receiver (order 2: -10 % at 3 ppw)
        t_need = (nz[-1] + 6) * g0.dt + 1.25 * r2 * dx / C
        half = int(np.ceil((C * t_need + r2 * dx) / (2 * dx))) + 3
        g = _empty_grid(dx, half, order)
        n = int(np.ceil(t_need / g.dt)) + 4
        pts, info = [], []
        for name, u in DIRS.items():
            u = np.asarray(u, float)
            for r in (r1, r2):
                kk = int(round(r / np.linalg.norm(u)))
                pts.append(kk * dx * u)
            info.append((name, np.linalg.norm(pts[-2]), np.linalg.norm(pts[-1])))
        t0 = time.time()
        p = _run(g, pulse[:n], np.zeros(3), pts, n)
        nf = 1 << 16
        Pf = np.fft.rfft(p, nf, axis=0)
        f = np.fft.rfftfreq(nf, g.dt)
        sel = (f > C / (40 * dx)) & (f < C / (3.0 * dx))
        for j, (name, d1, d2) in enumerate(info):
            # the phase left after the exact delay is small: unwrap that, then add it back
            k0 = 2 * np.pi * f[sel] / C
            ratio = Pf[sel, 2 * j + 1] / Pf[sel, 2 * j] * np.exp(1j * k0 * (d2 - d1))
            k = k0 - np.unwrap(np.angle(ratio)) / (d2 - d1)
            v = 2 * np.pi * f[sel] / k / C
            amp = np.abs(Pf[sel, 2 * j])
            ok = amp > 1e-3 * amp.max()
            pp = C / (f[sel] * dx)
            out["measured"]["%d %s" % (order, name)] = {"ppw": pp[ok][::6].tolist(),
                                                       "err_pct": (100 * (v[ok] - 1))[::6].tolist()}
            for target in (6.0, 9.0, 13.5, 20.0):
                i = int(np.argmin(np.abs(pp - target)))
                out["table"].append({"order": order, "dir": name, "ppw": target,
                                     "analytic_pct": round(float(100 * (phase_speed(
                                         [target], DIRS[name], order)[0] - 1)), 4),
                                     "measured_pct": round(float(100 * (v[i] - 1)), 4)})
        out["runtime_%d_s" % order] = round(time.time() - t0, 1)
        out["cells_%d" % order] = g.n_air
    for row in out["table"]:
        print(json.dumps(row), flush=True)
    return out


def plot_dispersion(res, plt, fig_dir):
    ppw = np.asarray(res["ppw"])
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.6))
    cols = {"axis": S1, "face diagonal": S2, "body diagonal": S3}
    marks = np.geomspace(4.0, 36.0, 16)
    for a, order in zip(ax, (2, 4)):
        for name in DIRS:
            key = "%d %s" % (order, name)
            a.semilogx(ppw, res["analytic"][key], color=cols[name], lw=1.8, label=name)
            m = res["measured"][key]
            mp = np.asarray(m["ppw"])
            idx = [int(np.argmin(np.abs(mp - x))) for x in marks]
            a.semilogx(mp[idx], np.asarray(m["err_pct"])[idx], "o", color=cols[name], ms=5,
                       mfc="white", mew=1.4)
        for x, t in ((13.5, "fc"), (9.0, "1.5 fc")):
            a.axvline(x, color=INK2, lw=1, ls=":")
            a.text(x, 1.0, " " + t, transform=a.get_xaxis_transform(), va="top", fontsize=8,
                   color=INK2)
        a.axhline(0, color=INK, lw=1)
        a.set_xlim(3, 40)
        a.set_ylim(*((-12, 1) if order == 2 else (-1.5, 2.5)))
        a.set_xticks([3, 4, 6, 9, 13.5, 20, 30, 40])
        a.set_xticklabels(["3", "4", "6", "9", "13.5", "20", "30", "40"])
        a.minorticks_off()
        a.set_xlabel("Points per wavelength, c / (f dx)")
        a.set_title("Order %d in space (Courant number %.3f)" % (order, LAM[order]))
    ax[0].set_ylabel("Phase speed error (%)")
    ax[0].legend(fontsize=8, loc="lower right", title="lines: analytic, circles: pulse",
                 title_fontsize=8)
    save(fig, "dispersion.png", fig_dir)
    plt.close(fig)
    settings_table()


def settings_table():
    """fdtd_ppw against the phase speed error of the 4th-order scheme at the transition and at
    the top of the grid band (worst of the three directions), the path error over 10 m and the
    cost against the default."""
    print("fdtd_ppw | ppw at fc | error at fc (%) | path error at fc, 10 m (mm) | "
          "error at 1.5 fc (%) | relative cost")
    for p in (6.0, 9.0, 12.0, 15.0):
        at_fc = max(abs(phase_speed([1.5 * p], u, 4)[0] - 1) for u in DIRS.values())
        at_top = max(abs(phase_speed([p], u, 4)[0] - 1) for u in DIRS.values())
        print("%5.1f | %5.1f | %.3f | %.0f | %.3f | %.2f"
              % (p, 1.5 * p, 100 * at_fc, 1e4 * at_fc, 100 * at_top, (p / 9.0) ** 4))


# ---------------------------------------------------------------------------------------------
# 2. Room modes of a rigid box against the grid step
# ---------------------------------------------------------------------------------------------

def _box(alpha, deg):
    CC = _load("conformal_convergence", os.path.join(TOOLS, "conformal_convergence.py"))
    from auralis.engine.geometry import make_shoebox
    mat = {"absorption": np.full(7, alpha), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    sc = make_shoebox(CC.L, wall_material=mat, floor_material=mat, ceiling_material=mat)
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    if deg:
        sc = replace(sc, tri_verts=(np.asarray(sc.tri_verts, np.float64) @ R.T)
                     .astype(np.float32))
    return CC, sc, R


DXS = [0.169, 0.0847, 0.0423]


def case_modes(quick=False):
    """The first three axial modes of the rigid 4 x 3 x 2.5 m box (conformal_convergence),
    through the engine's wave band (run_low_band) at three grid steps, aligned with the grid
    and turned by 30 degrees. One run per mode, the source on the nodal planes of the others."""
    out = {"rows": []}
    dxs = DXS[:2] if quick else DXS
    for dx in dxs:
        fc = C / (13.5 * dx)
        for deg in (0.0, 30.0):
            CC, sc, R = _box(0.0, deg)
            for name, kw in CONF.items():
                t0 = time.time()
                errs, info = [], None
                for s, (lo, hi), f0 in CC.MODES:
                    ir, info = F.run_low_band(sc, R @ np.array(s),
                                              [R @ np.array(r) for r in CC.R_MODES], fs=2000,
                                              duration=1.6, f_cross=fc, speed_of_sound=C,
                                              engine="auto", **kw)
                    fp = CC.peak(np.asarray(ir).sum(axis=1), 1.0 / 2000, lo, hi)
                    errs.append(round(100 * (fp / f0 - 1), 3))
                # the interior scheme alone: dispersion at the mode's points per wavelength
                disp = [round(100 * (phase_speed([C / (f0 * info.dx)], (1, 0, 0), 4)[0] - 1), 3)
                        for _s, _b, f0 in CC.MODES]
                row = {"dx": info.dx, "deg": deg, "variant": name, "err_pct": errs,
                       "dispersion_pct": disp, "n_air": info.n_air, "engine": info.engine,
                       "runtime_s": round(time.time() - t0, 1)}
                out["rows"].append(row)
                print(json.dumps(row), flush=True)
    return out


def plot_modes(res, plt, fig_dir):
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.5), sharey=True)
    cols = {"default": S2, "anisotropic": S1, "staircase": S3}
    mk = {"default": "s", "anisotropic": "o", "staircase": "^"}
    for a, deg in zip(ax, (0.0, 30.0)):
        for name in CONF:
            rows = sorted([r for r in res["rows"] if r["deg"] == deg and r["variant"] == name],
                          key=lambda r: -r["dx"])
            x = [100 * r["dx"] for r in rows]
            y = [np.mean(r["err_pct"][:2]) for r in rows]
            a.semilogx(x, y, marker=mk[name], color=cols[name], label=name)
        rows = sorted([r for r in res["rows"] if r["deg"] == deg and r["variant"] == "staircase"],
                      key=lambda r: -r["dx"])
        a.semilogx([100 * r["dx"] for r in rows], [np.mean(r["dispersion_pct"][:2]) for r in rows],
                   color=INK2, lw=1.0, ls=":", label="interior scheme alone")
        a.axhline(0, color=INK, lw=1)
        a.invert_xaxis()
        a.set_xticks([16.9, 8.47, 4.23])
        a.set_xticklabels(["16.9", "8.5", "4.2"])
        a.minorticks_off()
        a.set_xlabel("Grid step dx (cm)")
        a.set_title("Box %s" % ("aligned with the grid" if deg == 0 else "turned by 30 degrees"))
    ax[0].set_ylabel("Error of the first two axial modes (%)")
    ax[0].legend(fontsize=8, loc="lower right")
    save(fig, "modes.png", fig_dir)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 3. T20 per octave in an absorbing box against the grid step
# ---------------------------------------------------------------------------------------------

def case_decay(quick=False):
    """alpha = 0.12 on every wall of the same box (conformal_convergence.decay through the
    engine's wave band): T20 per octave below each grid's transition, mean of four receivers.
    The reference is the finest grid of the aligned box (decay_reference)."""
    out = {"rows": []}
    dxs = (DXS[:2] if quick else DXS + [0.0212])
    for dx in dxs:
        fc = C / (13.5 * dx)
        for deg in ((0.0,) if quick else (0.0, 30.0)):
            CC, sc, R = _box(0.12, deg)
            rc = [R @ np.array(r) for r in CC.R_ABS]
            src = R @ np.array(CC.S_ABS)
            for name, kw in CONF.items():
                t0 = time.time()
                fs = 4000
                ir, info = F.run_low_band(sc, src, rc, fs=fs, duration=1.1, f_cross=fc,
                                          speed_of_sound=C, engine="auto", **kw)
                ir = np.asarray(ir)
                t20 = {}
                for b, f1, f2 in CC.OCT:
                    if f2 <= fc * 1.01:
                        t20[str(b)] = round(float(np.mean([CC.t20(CC.bandpass(ir[:, k], 1.0 / fs,
                                                                             f1, f2), 1.0 / fs)
                                                           for k in range(ir.shape[1])])), 4)
                row = {"dx": info.dx, "deg": deg, "variant": name, "t20": t20,
                       "n_air": info.n_air, "engine": info.engine,
                       "runtime_s": round(time.time() - t0, 1)}
                out["rows"].append(row)
                print(json.dumps(row), flush=True)
    return out


def decay_reference(res):
    """T20 per octave of the reference: the finest grid of the box aligned with the grid, mean
    of the staircase and the anisotropic correction (they agree there within 2 %). The turned
    box is the same room, so it has the same reference."""
    dx = min(q["dx"] for q in res["rows"])
    rows = [q for q in res["rows"] if q["dx"] == dx and q["deg"] == 0.0
            and q["variant"] in ("staircase", "anisotropic")]
    return dx, {b: float(np.mean([q["t20"][b] for q in rows])) for b in rows[0]["t20"]}


def decay_errors(res):
    """Error (%) of each row against decay_reference, per octave."""
    dx, ref = decay_reference(res)
    return [dict(r, err={b: 100 * (v / ref[b] - 1) for b, v in r["t20"].items() if b in ref},
                 ref_dx=dx) for r in res["rows"]]


def plot_decay(res, plt, fig_dir):
    rows = decay_errors(res)
    degs = sorted({r["deg"] for r in rows})
    fig, ax = plt.subplots(1, len(degs), figsize=(4.6 * len(degs), 4.2), sharey=True,
                           squeeze=False)
    cols = {"default": S2, "anisotropic": S1, "staircase": S3}
    mk = {"default": "s", "anisotropic": "o", "staircase": "^"}
    for a, deg in zip(ax[0], degs):
        for name in CONF:
            rr = sorted([r for r in rows if r["deg"] == deg and r["variant"] == name],
                        key=lambda r: -r["dx"])
            for b, ls in (("125", "-"), ("250", "--")):
                pts = [(100 * r["dx"], r["err"][b]) for r in rr if b in r["err"]]
                if pts:
                    x, y = zip(*pts)
                    a.semilogx(x, y, marker=mk[name], color=cols[name], ls=ls,
                               label="%s, %s Hz" % (name, b))
        a.axhline(0, color=INK, lw=1)
        a.invert_xaxis()
        a.set_xticks([16.9, 8.47, 4.23, 2.12])
        a.set_xticklabels(["16.9", "8.5", "4.2", "2.1"])
        a.minorticks_off()
        a.set_xlabel("Grid step dx (cm)")
        a.set_title("Box %s" % ("aligned with the grid" if deg == 0 else "turned by 30 degrees"))
    ax[0][0].set_ylabel("T20 error re reference (%)")
    h, lab = ax[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, loc="lower center", ncol=3)
    save(fig, "decay.png", fig_dir, rect=(0, 0.13, 1, 1))
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# 4. Geometrical solver: rays and receiver size
# ---------------------------------------------------------------------------------------------

def case_rays(quick=False):
    """The box of ga_reference_box at 1 kHz, surfaces of infinite size, against its exact
    references: Lambertian walls (scattering 1, absorbing floor) against time-domain
    radiosity, and specular walls (scattering 0, alpha 0.15 everywhere) against image sources
    of all orders. T30, EDT and C50 for several numbers of rays (several seeds each); for the
    specular walls also several receiver radii (the scattered energy reaches the receiver by a
    diffuse rain that does not depend on its size)."""
    from auralis.engine import geometry
    from auralis.engine.air import air_attenuation_db_per_m, speed_of_sound
    from auralis.engine.geometry import make_shoebox
    from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake
    GA = _load("ga_reference_box", os.path.join(TOOLS, "ga_reference_box.py"))
    geometry.surface_dims = GA.infinite_dims
    c = speed_of_sound(GA.T_C)
    air = float(air_attenuation_db_per_m(temperature_c=GA.T_C, humidity_percent=GA.HR)[GA.BAND])
    t_max = 3.0
    setups = {"lambert": (GA.CASES["absorbing floor"], 1.0),
              "specular": (GA.CASES["uniform"], 0.0)}
    counts = [2000, 20000, 200000] if quick else [1000, 3000, 10000, 30000, 100000, 200000,
                                                   1000000]
    radii = [0.1, 0.3, 1.0] if quick else [0.1, 0.2, 0.3, 0.5, 1.0]
    seeds = 3 if quick else 8
    out = {"t_max": t_max, "setups": {}}
    for name, (alpha, scat) in setups.items():
        t0 = time.time()
        if scat > 0:
            h = GA.radiosity_hist(alpha, t_max, air, c, h=1.34)
        else:
            h = GA.exact_hist(alpha, t_max, air, c)
        ref = GA.metrics(h)
        mats = [{"absorption": np.full(7, a), "scattering": np.full(7, scat),
                 "transmission": np.zeros(7)} for a in alpha]
        sc = make_shoebox(GA.SIZE, wall_material=mats[2], floor_material=mats[0],
                          ceiling_material=mats[1])

        def one(n_rays, seed, radius):
            cfg = BakeConfig(n_rays=n_rays, max_time=t_max, temperature_c=GA.T_C,
                             humidity_percent=GA.HR, complex_reflection=False,
                             diffraction=False, normalize=False, seed=seed, max_bounces=1000,
                             rcv_radius=radius, fs=16000, output_layout="stereo")
            res = bake(sc, SourceDef(name="s", position=GA.SRC),
                       ReceiverDef(name="r", position=GA.RCV), cfg)
            m = GA.metrics(res.hist_total[GA.BAND])
            return {k: m[k] for k in ("T30", "EDT", "C50")}

        def stats(vals):
            row = {}
            for k in ("T30", "EDT", "C50"):
                v = np.array([x[k] for x in vals], float)
                row[k] = [round(float(v.mean()), 4), round(float(v.std(ddof=1)), 4)]
            return row
        st = {"alpha": alpha, "scattering": scat,
              "reference": {k: float(ref[k]) for k in ("T30", "EDT", "C50")},
              "reference_s": round(time.time() - t0, 1), "rays": [], "radius": []}
        for n in counts:
            t1 = time.time()
            row = dict(n_rays=n, seeds=seeds, **stats([one(n, 100 + s, 0.3)
                                                       for s in range(seeds)]))
            row["runtime_s"] = round(time.time() - t1, 1)
            st["rays"].append(row)
            print(name, json.dumps(row), flush=True)
        if scat == 0.0:
            for radius in radii:
                t1 = time.time()
                row = dict(radius=radius, seeds=seeds, **stats([one(200000, 100 + s, radius)
                                                                for s in range(seeds)]))
                row["runtime_s"] = round(time.time() - t1, 1)
                st["radius"].append(row)
                print(name, json.dumps(row), flush=True)
        out["setups"][name] = st
    return out


def plot_rays(res, plt, fig_dir):
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 5.8))
    titles = {"lambert": "Lambertian walls", "specular": "specular walls"}
    for i, (name, col) in enumerate((("lambert", S1), ("specular", S2))):
        st = res["setups"][name]
        for a, k in zip(ax[i], ("T30", "EDT", "C50")):
            n = [r["n_rays"] for r in st["rays"]]
            m = np.array([r[k][0] for r in st["rays"]])
            s = np.array([r[k][1] for r in st["rays"]])
            a.fill_between(n, m - s, m + s, color=col, alpha=0.18, lw=0)
            a.semilogx(n, m, "o-", color=col, label="engine, mean and one std. dev.")
            a.axhline(st["reference"][k], color=INK, lw=1.6, ls="--",
                      label="radiosity (exact)" if name == "lambert" else "image sources (exact)")
            a.axvline(200000, color=INK2, lw=1, ls=":")
            a.text(200000, 1.0, " default", transform=a.get_xaxis_transform(), va="top",
                   fontsize=8, color=INK2)
            a.set_title("%s (%s), %s" % (k, "dB" if k == "C50" else "s", titles[name]),
                        fontsize=9.5)
            if i == 1:
                a.set_xlabel("Rays")
        ax[i][0].legend(fontsize=7.5, loc="lower right")
    save(fig, "rays.png", fig_dir)
    plt.close(fig)

    st = res["setups"]["specular"]
    if not st["radius"]:
        return
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for a, k in zip(ax, ("T30", "EDT", "C50")):
        r = [x["radius"] for x in st["radius"]]
        m = np.array([x[k][0] for x in st["radius"]])
        s = np.array([x[k][1] for x in st["radius"]])
        a.errorbar(r, m, yerr=s, fmt="o-", color=S2, capsize=3, label="engine, 200 000 rays")
        a.axhline(st["reference"][k], color=INK, lw=1.6, ls="--", label="image sources (exact)")
        a.set_xlabel("Receiver radius (m)")
        a.set_title("%s (%s), specular walls" % (k, "dB" if k == "C50" else "s"), fontsize=9.5)
    ax[0].legend(fontsize=7.5, loc="best")
    save(fig, "receiver_radius.png", fig_dir)
    plt.close(fig)


CASES = ["dispersion", "modes", "decay", "rays"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", default=CASES, help="cases to run (default: all): "
                    + ", ".join(CASES))
    ap.add_argument("--out", default="convergence_out", help="folder of the JSON results")
    ap.add_argument("--fig-dir", default=FIG_DIR, help="folder of the figures")
    ap.add_argument("--force", action="store_true", help="recompute cases already saved")
    ap.add_argument("--quick", action="store_true", help="smaller runs, to test the chain")
    ap.add_argument("--plot-only", action="store_true", help="draw from saved results only")
    a = ap.parse_args()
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
            res = globals()["case_" + case](quick=a.quick)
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
