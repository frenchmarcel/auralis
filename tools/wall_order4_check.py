"""Fourth-order wall closure of the wave solver (wall_order4) against exact solutions."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine import ground as G  # noqa: E402

C = 343.0


def _ffts(x, dt, n_fft, gate_s, taper_s):
    t = np.arange(len(x)) * dt
    w = np.where(t < gate_s, 1.0, np.where(t < gate_s + taper_s,
                                           0.5 + 0.5 * np.cos(np.pi * (t - gate_s) / taper_s), 0.0))
    return np.fft.rfft(x * w[:, None] if x.ndim > 1 else x * w, n_fft, axis=0)


def _run(g, src, rcvs, n, f_peak, engine, threads=4):
    """engine 'native': the native CPU kernels (float32) for grids they can run, else python."""
    pu = F.source_pulse(g.dt, f_peak, n)
    st, rt = g.source_taps(src), [g.taps(r) for r in rcvs]
    if engine == "native" and not g.n_w4:
        from auralis.engine import native as nat
        lib = nat.load_library(nat.find_library())
        return np.asarray(F.run_grid_native(g, pu, st, rt, n, lib, n_threads=threads), np.float64)
    return np.asarray(F.run_grid_python(g, pu, st, rt, n), np.float64)


# ---- point source above a flat ground -------------------------------------------------------

def _plate_grid(dx, d, beta, top, half_y, margin, npml, zshift, kind):
    """Ground plate z = 0 from triangles, larger than the domain (it runs through the
    absorbing layer), cell centres at z = (k + zshift) dx; staircase or conformal."""
    from auralis.engine.conformal import conformal_corrections
    from auralis.engine.geometry import SceneData
    a, b, c, e = [-60.0, -60.0, 0.0], [d + 60.0, -60.0, 0.0], [d + 60.0, 60.0, 0.0], \
        [-60.0, 60.0, 0.0]
    sc = SceneData(np.array([[a, b, c], [a, c, e]], np.float64), np.zeros(2, np.int32),
                   np.zeros((1, 7)), np.zeros((1, 7)), np.zeros((1, 7)), mat_names=["ground"])
    mc = npml + 2
    kb = mc + 3
    lo = np.array([-margin - npml * dx + mc * dx, -half_y - npml * dx + mc * dx,
                   (zshift - kb) * dx + mc * dx])
    hi = np.array([d + margin, half_y, top])
    vox = F.voxelize(sc, dx, np.array([0.0, 0.0, 1.0]), margin_cells=mc, box=(lo, hi))
    kw = {}
    if kind != "stair":
        aniso = kind == "aniso"
        phi, fw, st = conformal_corrections(sc, vox, smooth_sweeps=0 if aniso else 8,
                                            per_axis=aniso)
        kw = dict(phi=phi, face_area_w=fw, excess_axis=st.get("excess_axis") if aniso else None)
    return vox, kw


def ground_runs(dx, d, hs, hr, beta, top, half_y, margin, npml, gate_ms, engine, kind="aligned",
                zshift=0.5):
    """Ground runs (default and wall_order4) and the free run of the mirrored domain, which
    holds the receiver and, for a ground on a grid face (kind 'aligned'), its image: the
    reflected field over an exact image plane is the free field at the image receiver,
    with the same grid dispersion."""
    r1, r2 = np.hypot(d, hr - hs), np.hypot(d, hr + hs)
    src, rcv, img = np.array([0.0, 0.0, hs]), np.array([d, 0.0, hr]), np.array([d, 0.0, -hr])
    pml = {"n": npml}
    out = {"r1": r1, "r2": r2}
    kw = {}
    if kind == "aligned":
        nx = int(np.ceil((d + 2 * margin) / dx)) + 2 * npml
        ny = int(np.ceil(2 * half_y / dx)) + 2 * npml
        nza = int(np.ceil(top / dx)) + npml
        x0, y0 = -margin - npml * dx, -half_y - npml * dx
        kg = npml + 2                    # solid below the ground face, deeper than the layer
        sol = np.zeros((nx, ny, kg + nza), bool)
        sol[:, :, :kg] = True
        vg = F.VoxelGrid(solid=sol, mat=np.where(sol, 0, -1).astype(np.int32),
                         origin=np.array([x0, y0, (0.5 - kg) * dx]), dx=dx)
        vg.air = ~sol
        zf0 = (0.5 - nza) * dx
    else:
        vg, kw = _plate_grid(dx, d, beta, top, half_y, margin, npml, zshift, kind)
        nx, ny = vg.shape[:2]
        x0, y0 = vg.origin[:2]
        nza = int(np.ceil(top / dx)) + npml + 2
        zf0 = (zshift - nza) * dx
    vf = F.VoxelGrid(solid=np.zeros((nx, ny, 2 * nza), bool),
                     mat=np.full((nx, ny, 2 * nza), -1, np.int32),
                     origin=np.array([x0, y0, zf0]), dx=dx)
    vf.air = ~vf.solid
    f_peak = C / (28.8 * dx)             # run_low_band: (1.5 fc) / 3.2, 9 points per wavelength
    # the closure changes nothing in an empty box with an absorbing layer (its border zone
    # stays as it is); without one, it makes the doubled box the exact mirror of the ground run
    gf = F.FdtdGrid(vf, np.zeros(1), C, gamma_border=1.0, order=4, pml=pml, wall_order4=True)
    n = int(np.ceil((r2 / C + (gate_ms + 4.0) / 1e3) / gf.dt))
    t0 = time.time()
    out["free"] = _run(gf, src, [rcv, img], n, f_peak, engine)
    out["cells_free"] = gf.n_air
    del gf
    for w4 in (False, True):
        gg = F.FdtdGrid(vg, np.array([beta]), C, gamma_border=1.0, order=4, pml=pml,
                        wall_order4=w4, **kw)
        out["w4" if w4 else "default"] = _run(gg, src, [rcv], n, f_peak, engine)[:, 0]
        out["cells_ground"] = gg.n_air
        out["classes_" + ("w4" if w4 else "default")] = [len(gg.i4), gg.n_w4, len(gg.i2)]
        del gg
    out.update(dt=F._LAMBDA4 * dx / C, n=n, t_run=time.time() - t0)
    return out


def ground(a):
    beta = float(a.beta)
    rows = []
    for dx in a.dx:
        for d in a.dist:
            r = ground_runs(dx, d, a.hs, a.hr, beta, a.top, a.half_y, a.margin, a.npml,
                            a.gate_ms, a.engine, a.kind, a.zshift)
            dt, n_fft = r["dt"], 1 << 18
            gate = r["r2"] / C + a.gate_ms / 1e3
            f = np.fft.rfftfreq(n_fft, dt)
            Ff = _ffts(r["free"], dt, n_fft, gate, 3e-3)
            mu = (a.hs + a.hr) / r["r2"]
            Q = (np.ones(len(f), complex) if beta == 0.0
                 else G.spherical_reflection(np.maximum(f, 1.0), np.full(len(f), beta),
                                                  mu, r["r2"], C))
            k = 2 * np.pi * f / C
            exact_ea = np.abs(1.0 + Q * r["r1"] / r["r2"] * np.exp(-1j * k * (r["r2"] - r["r1"])))
            res = {"kind": a.kind, "dx_cm": round(100 * dx, 2), "d": d, "beta": beta,
                   "cells": [r["cells_ground"], r["cells_free"]], "t_s": round(r["t_run"])}
            if a.kind != "aligned":
                res["zshift"] = a.zshift
            for name in ("default", "w4"):
                Fg = _ffts(r[name], dt, n_fft, gate, 3e-3)
                # image metric (aligned ground): reflection / exact, same grid dispersion
                Ri = (Fg - Ff[:, 0]) / Ff[:, 1] / Q
                # direct-normalised metric: the two paths differ by r2 - r1, so the grid
                # dispersion and the receiver interpolation cancel to first order
                Rr = ((Fg - Ff[:, 0]) / Ff[:, 0] * r["r2"] / r["r1"]
                      * np.exp(1j * k * (r["r2"] - r["r1"])) / Q)
                ea = np.abs(Fg / Ff[:, 0])
                vals = []
                for fq in a.freqs:
                    m = (f >= fq * 2 ** (-1 / 6)) & (f < fq * 2 ** (1 / 6))
                    wgt = np.abs(Ff[m, 0]) ** 2
                    ri = np.sum(Ri[m] * wgt) / wgt.sum()           # energy weighted
                    rr = np.sum(Rr[m] * wgt) / wgt.sum()
                    db = 10 * np.log10(np.sum((ea[m] * np.abs(Ff[m, 0])) ** 2)
                                       / np.sum((exact_ea[m] * np.abs(Ff[m, 0])) ** 2))
                    v = {"f": fq, "ppw": round(C / fq / dx, 1),
                         "Rrel_err_pct": round(100 * (abs(rr) - 1), 2),
                         "Rrel_phase_deg": round(float(np.degrees(np.angle(rr))), 2),
                         "level_err_db": round(float(db), 2)}
                    if a.kind == "aligned":
                        v.update(Rimg_err_pct=round(100 * (abs(ri) - 1), 2),
                                 Rimg_phase_deg=round(float(np.degrees(np.angle(ri))), 2))
                    vals.append(v)
                res[name] = vals
                res["classes_" + name] = r["classes_" + name]
            rows.append(res)
            print(json.dumps(res), flush=True)
    return rows


# ---- plane wave on a flat wall: discrete reflection coefficient -----------------------------

def _s4(th):
    return -2.5 + (8.0 / 3.0) * np.cos(th) - np.cos(2 * th) / 6.0


def plane_R(kxh, wdt, lam, beta, closure):
    """Discrete reflection coefficient at the face of a flat wall (normal z), tangential
    wavenumber kx along x, admittance beta on the first cell. closure: 'w4' (mirror rows)
    or 'default' (two rows at order 2). None when the wave is evanescent in the grid."""
    om = 2.0 * np.cos(wdt) - 2.0
    lam2 = lam * lam
    Lam = om / lam2 - _s4(kxh)
    disc = 9.0 - 3.0 * Lam
    c1, c2 = 4.0 - np.sqrt(disc), 4.0 + np.sqrt(disc)
    if abs(c1) > 1.0:
        return None
    z1 = np.exp(1j * np.arccos(c1))
    z2 = c2 - np.sqrt(c2 * c2 - 1.0)
    gam = 0.5 * lam * beta
    damp = gam * 2j * np.sin(wdt)
    J = np.arange(5)
    modes = [z1 ** J, z1 ** (-J), z2 ** J.astype(float)]   # incident, reflected, evanescent

    def rows(p):
        if closure in ("w4", "w4split"):
            # w4split: the flux spread 13/12, -1/12 over the first two cells (the ghosts of
            # the smooth continuation), from the wall value 13/12 p0 - 1/12 p1: symmetric
            # but implicit (couples the two cells' new values), analysis only
            v = (1.0, 0.0) if closure == "w4" else (13 / 12, -1 / 12)
            pw = v[0] * p[0] + v[1] * p[1]
            r0 = om * p[0] + damp * v[0] * pw - lam2 * (_s4(kxh) * p[0] - 7 / 6 * p[0]
                                                        + 1.25 * p[1] - p[2] / 12)
            r1 = om * p[1] + damp * v[1] * pw - lam2 * (_s4(kxh) * p[1] + 1.25 * p[0]
                                                        - 2.5 * p[1] + 4 / 3 * p[2] - p[3] / 12)
        else:
            s2 = 2.0 * np.cos(kxh) - 2.0
            r0 = (om + damp) * p[0] - lam2 * (s2 * p[0] + p[1] - p[0])
            r1 = om * p[1] - lam2 * (s2 * p[1] + p[0] - 2 * p[1] + p[2])
        return np.array([r0, r1])
    A = np.stack([rows(modes[1]), rows(modes[2])], axis=1)
    b, e = np.linalg.solve(A, -rows(modes[0]))
    return b * z1


def _rc(th, beta):
    c = np.cos(np.radians(th))
    return (c - beta) / (c + beta)


def plane(a):
    lam = F._LAMBDA4
    for beta in a.betas:
        print("beta = %.2f: |R_grid - R_exact| at the wall face (R_exact %s)"
              % (beta, ", ".join("%.0f deg %+.3f" % (th, _rc(th, beta)) for th in a.angles)))
        for ppw in a.ppw:
            kh = 2 * np.pi / ppw
            wdt = lam * kh                            # omega dt = lam k dx
            line = []
            for th in a.angles:
                kx = kh * np.sin(np.radians(th))
                kzc = np.sqrt(max(kh * kh - kx * kx, 0.0))
                Rc = (kzc / kh - beta) / (kzc / kh + beta)
                vals = []
                for cl in a.closures:
                    R = plane_R(kx, wdt, lam, beta, cl)
                    vals.append("%s %s" % (cl, "evanescent" if R is None
                                           else "%.4f" % abs(R - Rc)))
                line.append("%5.1f deg: %s" % (th, " | ".join(vals)))
            print("  ppw %5.1f\n    " % ppw + "\n    ".join(line))


# ---- rigid box with faces on the grid: axial modes ------------------------------------------

def modes(a):
    """Axial x modes of a rigid box whose walls are grid faces, started from the sampled
    continuum mode at rest: grazing along the four side walls."""
    nx, ny, nz = a.cells
    for w4 in (False, True):
        s = np.ones((nx + 2, ny + 2, nz + 2), bool)
        s[1:-1, 1:-1, 1:-1] = False
        v = F.VoxelGrid(solid=s, mat=np.where(s, 0, -1).astype(np.int32), origin=np.zeros(3),
                        dx=1.0)
        v.air = ~s
        g = F.FdtdGrid(v, np.zeros(1), 1.0, order=4, wall_order4=w4)
        xc = g.cells[:, 0] - 0.5                     # 0.5 .. nx - 0.5 inside [0, nx]
        out = []
        for l in a.orders:
            p1 = np.append(np.cos(np.pi * l * xc / nx), 0.0)
            p0 = p1.copy()
            probe = np.flatnonzero((g.cells[:, 1] == 1) & (g.cells[:, 2] == 1))[:3]
            rec = []
            for _ in range(a.steps):
                p2 = _step(g, p1, p0)
                rec.append(p2[probe].sum())
                p0, p1 = p1, p2
            x = np.asarray(rec) * np.hanning(len(rec))
            nf = 1 << 22
            X = np.abs(np.fft.rfft(x, nf))
            fr = np.fft.rfftfreq(nf, g.dt)
            f_c = l / (2.0 * nx)                     # c = dx = 1
            sel = np.nonzero((fr > 0.8 * f_c) & (fr < 1.2 * f_c))[0]
            kk = sel[np.argmax(X[sel])]
            y0, y1, y2 = np.log(X[kk - 1:kk + 2])
            fpk = fr[kk] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (fr[1] - fr[0])
            # exact eigenvalue of the interior scheme for that wavenumber (no wall effect)
            f_d = np.arcsin(0.5 * g.lam * np.sqrt(-_s4(np.pi * l / nx))) / (np.pi * g.dt)
            out.append({"l": l, "ppw": round(2.0 * nx / l, 1),
                        "err_pct": round(100 * (fpk / f_c - 1), 4),
                        "err_vs_interior_pct": round(100 * (fpk / f_d - 1), 4)})
        print(json.dumps({"wall_order4": w4, "box_cells": a.cells, "modes": out}), flush=True)


def _step(g, p1, p0):
    """One lossless step of the run_grid_python formulas (no faces, no absorbing layer)."""
    n = g.n_air
    p2 = np.empty(n + 1)
    nb, nb2 = g.nb, g.nb2
    if len(g.i4):
        i = g.i4
        p2[i] = (g.c4_c * p1[i] + g.c4_nb * sum(p1[nb[i, k]] for k in range(6))
                 + g.c4_nb2 * sum(p1[nb2[i, k]] for k in range(6)) - p0[i])
    if g.n_w4:
        i = g.i4w
        p2[i] = (g.c_now[i] * p1[i] + g.c_nb[i] * (F._C4_NB * sum(p1[nb[i, k]] for k in range(6))
                                                     + F._C4_NB2 * sum(p1[nb2[i, k]]
                                                                       for k in range(6)))
                 + g.c_old[i] * p0[i])
    i = g.i2
    p2[i] = g.c_now[i] * p1[i] + g.c_nb[i] * sum(p1[nb[i, k]] for k in range(6)) \
        + g.c_old[i] * p0[i]
    if g.n_links:
        np.add.at(p2, g.l_cell, g.l_k * (p1[g.l_nb] - p1[g.l_cell]))
    p2[n] = 0.0
    return p2


# ---- reciprocity in a closed room with an obstacle ------------------------------------------

def _room(alpha, obstacle=True, deg=0.0):
    from dataclasses import replace
    from auralis.engine.geometry import make_shoebox
    mat = {"absorption": np.full(7, alpha), "scattering": np.zeros(7),
           "transmission": np.zeros(7)}
    sc = make_shoebox((5.0, 4.0, 2.7), wall_material=mat, floor_material=mat,
                      ceiling_material=mat)
    tv = np.asarray(sc.tri_verts, np.float64)
    tm = np.asarray(sc.tri_mat)
    if obstacle:
        ob = make_shoebox((1.2, 0.8, 0.9), wall_material=mat, floor_material=mat,
                          ceiling_material=mat)
        tv = np.concatenate([tv, np.asarray(ob.tri_verts, np.float64) + [2.1, 1.5, 0.0]])
        tm = np.concatenate([tm, np.asarray(ob.tri_mat)])
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    return replace(sc, tri_verts=(tv @ R.T).astype(np.float32), tri_mat=tm.astype(np.int32)), R


def _variant_grid(sc, vox, gamma, kind, w4):
    from auralis.engine.conformal import conformal_corrections
    kw = {}
    if kind != "stair":
        aniso = kind == "aniso"
        phi, fw, st = conformal_corrections(sc, vox, smooth_sweeps=0 if aniso else 8,
                                            per_axis=aniso)
        kw = dict(phi=phi, face_area_w=fw, excess_axis=st.get("excess_axis") if aniso else None)
    return F.FdtdGrid(vox, gamma, C, order=4, wall_order4=w4, **kw)


def recip(a):
    """S -> R against R -> S, both near walls, in a closed room with a box (lossy walls)."""
    sc, R = _room(a.alpha, deg=a.deg)
    S, Rc = R @ np.array([0.35, 0.4, 0.3]), R @ np.array([4.6, 3.55, 2.35])
    dx = F.wave_dx(a.fc, C)
    vox = F.voxelize(sc, dx, S, include_points=[S, Rc])
    gam = F.gamma_from_alpha(np.full(1, a.alpha))
    for kind in a.kinds:
        for w4 in (False, True):
            g = _variant_grid(sc, vox, gam, kind, w4)
            n = int(a.dur / g.dt)
            pu = F.source_pulse(g.dt, 1.5 * a.fc / 3.2, n)
            sr = F.run_grid_python(g, pu, g.source_taps(S), [g.taps(Rc)], n)[:, 0]
            rs = F.run_grid_python(g, pu, g.source_taps(Rc), [g.taps(S)], n)[:, 0]
            print(json.dumps({"kind": kind, "wall_order4": w4, "dx_cm": round(100 * dx, 2),
                              "n_air": g.n_air, "i4": len(g.i4), "i4w": g.n_w4,
                              "i2": len(g.i2), "links": g.n_links,
                              "recip_err_pct": round(100 * np.linalg.norm(sr - rs)
                                                     / np.linalg.norm(sr), 4)}), flush=True)


# ---- true geometry: box modes with the conformal corrections ---------------------------------

def conformal(a):
    """Rigid 4 x 3 x 2.5 m box from triangles (aligned or turned): first axial modes."""
    from dataclasses import replace
    from auralis.engine.geometry import make_shoebox
    L = (4.0, 3.0, 2.5)
    MODES = [((0.5, 1.5, 1.25), (34.0, 52.0), C / (2 * L[0])),
             ((2.0, 0.5, 1.25), (46.0, 66.0), C / (2 * L[1])),
             ((2.0, 1.5, 0.4), (56.0, 79.0), C / (2 * L[2]))]
    R_MODES = [(3.3, 2.4, 1.9), (0.8, 2.3, 0.7)]
    mat = {"absorption": np.zeros(7), "scattering": np.zeros(7), "transmission": np.zeros(7)}
    for dx in a.dx:
        for deg in a.degs:
            sc = make_shoebox(L, wall_material=mat, floor_material=mat, ceiling_material=mat)
            th = np.radians(deg)
            Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            sc = replace(sc, tri_verts=(np.asarray(sc.tri_verts, np.float64) @ Rm.T)
                         .astype(np.float32))
            pts = [Rm @ np.array(p) for p in [m[0] for m in MODES] + R_MODES]
            vox = F.voxelize(sc, dx, Rm @ np.array([2.0, 1.5, 1.25]), include_points=pts)
            for kind in a.kinds:
                for w4 in (False, True):
                    g = _variant_grid(sc, vox, np.zeros(1), kind, w4)
                    errs = []
                    for s, (lo, hi), f0 in MODES:
                        n = int(a.dur / g.dt)
                        y = _run(g, Rm @ np.array(s), [Rm @ np.array(r) for r in R_MODES], n,
                                 60.0, a.engine)
                        x = y.sum(axis=1) * np.hanning(n)
                        nf = 1 << 20
                        X = np.abs(np.fft.rfft(x, nf))
                        fr = np.fft.rfftfreq(nf, g.dt)
                        sel = np.nonzero((fr > lo) & (fr < hi))[0]
                        k = sel[np.argmax(X[sel])]
                        y0, y1, y2 = np.log(X[k - 1:k + 2] + 1e-300)
                        fp = fr[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (fr[1] - fr[0])
                        errs.append(round(100 * (fp / f0 - 1), 2))
                    print(json.dumps({"dx": dx, "deg": deg, "kind": kind, "wall_order4": w4,
                                      "err_pct": errs, "i4": len(g.i4), "i4w": g.n_w4,
                                      "i2": len(g.i2)}), flush=True)


def growth(a):
    """Room 4 x 3 x 2.5 m with a box, turned by --deg: white field (a one-step source on
    every cell), rms of 64 probes per block; growth rate (1/s) fitted on the second half."""
    from dataclasses import replace
    from auralis.engine.geometry import make_shoebox
    from auralis.engine import native as nat
    lib = nat.load_library(nat.find_library())
    rng = np.random.default_rng(1)
    for dx in a.dx:
        for alpha in a.alphas:
            mat = {"absorption": np.full(7, alpha), "scattering": np.zeros(7),
                   "transmission": np.zeros(7)}
            sc = make_shoebox((4.0, 3.0, 2.5), wall_material=mat, floor_material=mat,
                              ceiling_material=mat)
            ob = make_shoebox((0.9, 0.5, 0.7), wall_material=mat, floor_material=mat,
                              ceiling_material=mat)
            tv = np.concatenate([np.asarray(sc.tri_verts, np.float64),
                                 np.asarray(ob.tri_verts, np.float64) + [1.3, 1.1, 0.13]])
            tm = np.concatenate([np.asarray(sc.tri_mat), np.asarray(ob.tri_mat)]).astype(np.int32)
            th = np.radians(a.deg)
            Rm = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            sc = replace(sc, tri_verts=(tv @ Rm.T).astype(np.float32), tri_mat=tm)
            src = Rm @ np.array([0.6, 0.7, 0.5])
            vox = F.voxelize(sc, dx, src, include_points=[src])
            gam = F.gamma_from_alpha(np.full(1, alpha))
            for w4 in (False, True):
                g = F.FdtdGrid(vox, gam, C, order=4, wall_order4=w4)
                n = int(a.seconds / g.dt)
                x = rng.standard_normal(g.n_air)
                st = (np.arange(g.n_air, dtype=np.int32), x - x.mean())
                probes = [(np.array([k], np.int32), np.ones(1))
                          for k in rng.choice(g.n_air, 64, replace=False)]
                pu = np.ones(1)                    # injected once, mean removed
                y = np.asarray(F.run_grid_native(g, pu, st, probes, n, lib), np.float64)
                nb = 20
                blk = np.sqrt(np.mean(y[: n // nb * nb].reshape(nb, -1, len(probes)) ** 2,
                                      axis=(1, 2)))
                t = (np.arange(nb) + 0.5) * (n // nb) * g.dt
                h = nb // 2
                rate = np.polyfit(t[h:], np.log(np.maximum(blk[h:], 1e-300)), 1)[0]
                print(json.dumps({"dx": dx, "alpha": alpha, "deg": a.deg, "wall_order4": w4,
                                  "n_air": g.n_air, "seconds": a.seconds,
                                  "rms_blocks": [float("%.3g" % v) for v in blk / blk[0]],
                                  "rate_per_s": round(float(rate), 3)}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("ground", help="point source above a rigid or resistive ground")
    p.add_argument("--dx", type=float, nargs="+", default=[0.0635])
    p.add_argument("--dist", type=float, nargs="+", default=[25.0])
    p.add_argument("--hs", type=float, default=1.0)
    p.add_argument("--hr", type=float, default=1.5)
    p.add_argument("--beta", type=float, default=0.0, help="real normalised admittance")
    p.add_argument("--top", type=float, default=3.0, help="air above the ground, m")
    p.add_argument("--half-y", type=float, default=0.8)
    p.add_argument("--margin", type=float, default=0.6)
    p.add_argument("--npml", type=int, default=14)
    p.add_argument("--gate-ms", type=float, default=8.0)
    p.add_argument("--freqs", type=float, nargs="+", default=[100, 200, 300, 400, 500, 600])
    p.add_argument("--engine", default="python", help="python, or native: the native CPU "
                   "kernels for the grids they can run")
    p.add_argument("--kind", default="aligned", help="aligned (ground on a grid face), or a "
                   "plate from triangles: stair, aniso, spread")
    p.add_argument("--zshift", type=float, default=0.5, help="plate: cell centres at "
                   "z = (k + zshift) dx")
    p = sub.add_parser("plane", help="discrete plane-wave reflection of a flat wall")
    p.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--ppw", type=float, nargs="+", default=[6.0, 9.0, 13.5, 20.0, 40.0])
    p.add_argument("--angles", type=float, nargs="+", default=[0.0, 45.0, 80.0, 85.0, 88.0])
    p.add_argument("--closures", nargs="+", default=["default", "w4"])
    p = sub.add_parser("modes", help="axial modes of a rigid box on grid faces")
    p.add_argument("--cells", type=int, nargs=3, default=[60, 21, 17])
    p.add_argument("--orders", type=int, nargs="+", default=[1, 4, 8, 12])
    p.add_argument("--steps", type=int, default=6000)
    p = sub.add_parser("recip", help="reciprocity near walls in a closed room")
    p.add_argument("--fc", type=float, default=250.0)
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--deg", type=float, default=0.0)
    p.add_argument("--dur", type=float, default=0.25)
    p.add_argument("--kinds", nargs="+", default=["stair", "spread", "aniso"])
    p = sub.add_parser("conformal", help="rigid box from triangles: first axial modes")
    p.add_argument("--dx", type=float, nargs="+", default=[0.169, 0.0847])
    p.add_argument("--degs", type=float, nargs="+", default=[0.0, 30.0])
    p.add_argument("--kinds", nargs="+", default=["stair", "spread", "aniso"])
    p.add_argument("--dur", type=float, default=1.6)
    p.add_argument("--engine", default="native")
    p = sub.add_parser("growth", help="long runs from a white field: growth or decay rate")
    p.add_argument("--dx", type=float, nargs="+", default=[0.17, 0.085])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.1])
    p.add_argument("--deg", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=15.0)
    a = ap.parse_args()
    {"ground": ground, "plane": plane, "modes": modes, "recip": recip,
     "conformal": conformal, "growth": growth}[a.what](a)


if __name__ == "__main__":
    main()
