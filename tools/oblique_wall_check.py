"""Walls oblique to the wave grid: python tools/oblique_wall_check.py CASE [options] (see --help)."""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine.conformal import conformal_corrections  # noqa: E402
from auralis.engine.geometry import make_shoebox  # noqa: E402

C = 343.0
L = (4.0, 3.0, 2.5)


def rot_z(deg):
    th = np.radians(deg)
    return np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])


def box(alpha, deg, size=L):
    """Shoebox with alpha on every wall, turned by deg about z."""
    mat = {"absorption": np.full(7, alpha), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    sc = make_shoebox(size, wall_material=mat, floor_material=mat, ceiling_material=mat)
    R = rot_z(deg)
    if deg:
        tv = np.asarray(sc.tri_verts, np.float64) @ R.T
        sc = replace(sc, tri_verts=tv.astype(np.float32))
    return sc, R


LAST_STATS = {}


def corrections(variant, sc, vox):
    """Conformal arrays of one wall treatment (empty for the staircase)."""
    if variant in ("stair", "stair_flat"):
        return {"face_weighting": variant == "stair"}
    aniso = variant == "aniso"
    phi, fw, st = conformal_corrections(sc, vox, smooth_sweeps=0 if aniso else 8, per_axis=aniso)
    LAST_STATS.clear()
    LAST_STATS.update({k: v for k, v in st.items() if k != "excess_axis"})
    return {"phi": phi, "face_area_w": fw, "excess_axis": st.get("excess_axis")}


def scene_area_case(manifest, dx, variants):
    """area_case for a room manifest: absorbing area per material and volume the grid sees."""
    from auralis.engine import project
    man = json.load(open(manifest))
    sc = project.build_scene(man, os.path.dirname(os.path.abspath(manifest)))
    tv = np.asarray(sc.tri_verts, np.float64)
    cr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    v_true = abs(float(np.sum(np.einsum("ij,ij->i", tv[:, 0], cr)) / 6.0))
    nm = sc.n_mats
    a_true = [float(area[sc.tri_mat == m].sum()) for m in range(nm)]
    src = np.asarray(man["pairs"][0]["source"], np.float64)
    vox = F.voxelize(sc, dx, src, include_points=[src])
    rows = []
    for v in variants:
        cf = corrections(v, sc, vox)
        a_eff = []
        for m in range(nm):
            g = build(v, sc, vox, np.eye(nm)[m], cf)
            a_eff.append(float((np.asarray(g.Gamma) / (0.5 * g.lam)).sum()) * dx * dx)
        v_eff = float(np.asarray(g.phi).sum()) * dx ** 3
        rows.append({"dx": dx, "variant": v, "mats": list(sc.mat_names),
                     "A_true": [round(a, 2) for a in a_true],
                     "A_eff": [round(a, 2) for a in a_eff],
                     "V_true": round(v_true, 2), "V_eff": round(v_eff, 2),
                     "stats": {k: (round(x, 3) if isinstance(x, float) else x)
                               for k, x in LAST_STATS.items()} if v not in ("stair",) else {}})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def build(variant, sc, vox, gamma, cf=None, **kw):
    """FdtdGrid of one wall treatment: stair (nrmq weights), stair_flat (no weights),
    default (conformal, spread volume) or aniso (conformal, cut layer and apertures)."""
    cf = corrections(variant, sc, vox) if cf is None else cf
    return F.FdtdGrid(vox, gamma, C, order=4, **cf, **kw)


def area_case(dx, deg, variants, size=L):
    """Absorbing area and volume the grid sees, against the true ones, per material
    (floor, ceiling, side walls: only the side walls turn)."""
    sc, R = box(0.1, deg, size)
    ctr = R @ (0.5 * np.asarray(size))
    vox = F.voxelize(sc, dx, ctr, include_points=[ctr])
    a_true = [size[0] * size[1], size[0] * size[1], 2 * (size[0] + size[1]) * size[2]]
    v_true = float(np.prod(size))
    rows = []
    for v in variants:
        cf = corrections(v, sc, vox)
        a_eff = []
        for m in range(3):
            g = build(v, sc, vox, np.eye(3)[m], cf)
            # Gamma = (lambda/2) sum_faces g w: with g = 1 on one material, its face weights
            a_eff.append(float((np.asarray(g.Gamma) / (0.5 * g.lam)).sum()) * dx * dx)
        v_eff = float(np.asarray(g.phi).sum()) * dx ** 3
        at, ae = sum(a_true), sum(a_eff)
        rows.append({"dx": dx, "deg": deg, "variant": v,
                     "A_err_pct": [round(100 * (e / t - 1), 2) for e, t in zip(a_eff, a_true)],
                     "A_err_tot_pct": round(100 * (ae / at - 1), 2),
                     "V_err_pct": round(100 * (v_eff / v_true - 1), 2),
                     "VoverA_err_pct": round(100 * ((v_eff / ae) / (v_true / at) - 1), 2)})
    return rows


def plane_scene(psi_deg, half):
    """One vertical wall through the origin, normal (cos psi, sin psi, 0), as a square of
    side 2 half (air on the side of the normal)."""
    from auralis.engine.geometry import SceneData
    n = rot_z(psi_deg) @ np.array([1.0, 0.0, 0.0])
    t = rot_z(psi_deg) @ np.array([0.0, 1.0, 0.0])
    z = np.array([0.0, 0.0, 1.0])
    q = [half * (a * t + b * z) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    tris = np.array([[q[0], q[1], q[2]], [q[0], q[2], q[3]]], dtype=np.float64)
    if np.dot(np.cross(tris[0, 1] - tris[0, 0], tris[0, 2] - tris[0, 0]), n) < 0:
        tris = tris[:, ::-1]
    mat = {"absorption": np.full(7, 0.1), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    return SceneData.from_materials(tris.astype(np.float32), np.zeros(2, np.int32), [mat]), n, t


# wall frame (u along the normal, v along the wall, z): one source, receivers whose specular
# reflections arrive at 0, 45 and 60 degrees from the normal
SRC_UVZ = (1.5, 0.0, 0.0)
RCV_UVZ = [(0.75, 0.0, 0.0), (1.0, 2.5, 0.0), (0.5, 2.0 * np.sqrt(3.0), 0.0)]
THETAS = (0.0, 45.0, 60.0)
BANDS = [100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000]


def wvdp(k, r2, cth, beta):
    """Spherical-wave reflection factor Q of a locally reacting plane of normalized admittance
    beta (Weyl-Van der Pol): Q = Rp + (1 - Rp) F(w), w = sqrt(i k r2 / 2) (cos theta + beta)."""
    from scipy.special import wofz
    rp = (cth - beta) / (cth + beta)
    w = np.sqrt(0.5j * np.maximum(k, 1e-9) * r2) * (cth + beta)
    return rp + (1.0 - rp) * (1.0 + 1j * np.sqrt(np.pi) * w * wofz(w))


def _frame_pts(n, t, uvz):
    return np.array([u * n + v * t + np.array([0.0, 0.0, w]) for u, v, w in uvz])


def absorb_case(dx, psi, variants, beta, u_src=1.5, rad=2.0, rad_in=0.0, dur=0.03,
                f_peak=300.0, pml=14):
    """Energy absorbed by one wall turned by psi (open domain, CPML), over a disc of radius rad
    around the foot of the source, per third octave, over the exact value.

    Grid: sum over the wall cells of the disc of (face area) |P_i(f)|^2 (the power of a face is
    beta p^2 area / rho c). Exact: beta |1 + Q(theta)|^2 / R^2 over the disc, Q of Weyl-Van der
    Pol (the wall pressure of a point source above a locally reacting plane). Both against the
    source spectrum of a free-field run on the same grid. A source close to the wall (u_src)
    and an annulus (rad_in) select grazing incidence."""
    sc, n, t = plane_scene(psi, 12.0)
    zax = np.array([0.0, 0.0, 1.0])
    src = u_src * n
    probe = src + 0.75 * t                    # free-field probe for the source spectrum
    m = rad + 0.5
    corners = np.array([u * n + v * t + w * zax for u in (-0.4, u_src + 1.0)
                        for v in (-m, m) for w in (-m, m)])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    vox = F.voxelize(sc, dx, src, margin_cells=pml + 2, include_points=[src, probe],
                     box=(lo, hi))
    pmlc = {"n": pml}
    fv = F.VoxelGrid(solid=np.zeros(vox.shape, bool), mat=np.full(vox.shape, -1, np.int32),
                     origin=vox.origin.copy(), dx=dx)
    fv.air = ~fv.solid
    t0 = time.time()
    g0 = F.FdtdGrid(fv, np.zeros(1), C, order=4, pml=pmlc, gamma_border=1.0, wall_order4=True)
    nst = int(np.ceil(dur / g0.dt))
    pulse = F.source_pulse(g0.dt, f_peak, nst)
    fn, _ = F._pick_fdtd_backend("auto", g0)
    y0 = np.asarray(fn(g0, pulse, g0.source_taps(src), [g0.taps(probe)], nst), np.float64)[:, 0]
    nf = 1 << int(np.ceil(np.log2(4 * nst)))
    f = np.fft.rfftfreq(nf, g0.dt)
    k = 2 * np.pi * f / C
    S2 = np.abs(np.fft.rfft(y0, nf) * 0.75) ** 2
    del g0
    fc_grid = C / (13.5 * dx)
    bands = [b for b in BANDS if b <= fc_grid]
    sels = [(f >= b * 2 ** (-1 / 6)) & (f < b * 2 ** (1 / 6)) for b in bands]
    # exact: the disc on a fine polar grid (area elements r dr dphi)
    nr = 400
    rr = rad_in + (np.arange(nr) + 0.5) * (rad - rad_in) / nr
    R = np.sqrt(rr ** 2 + u_src ** 2)
    dA = 2 * np.pi * rr * ((rad - rad_in) / nr)
    exact = []
    for s in sels:
        fb = f[s]
        q = wvdp(fb[:, None], R[None, :], (u_src / R)[None, :], beta)
        e = (np.abs(1 + q) ** 2 / R[None, :] ** 2 * dA[None, :]).sum(axis=1)
        exact.append(float(np.sum(S2[s] * e)))
    rows = []
    for v in variants:
        cf = corrections(v, sc, vox)
        g = F.FdtdGrid(vox, np.array([beta]), C, order=4, pml=pmlc, gamma_border=1.0,
                       wall_order4=(v != "default"), **cf)
        gam = np.asarray(g.Gamma)
        wall = np.flatnonzero(gam > 0)
        c = vox.origin + dx * np.asarray(g.cells)[wall].astype(np.float64)
        rel = c - src
        inplane = rel - np.outer(rel @ n, n)
        # the wall cells of the disc (the grid-border faces of the far side have Gamma too)
        dist = np.linalg.norm(inplane, axis=1)
        wall = wall[(dist <= rad) & (dist >= rad_in) & (c @ n < 3.0 * dx)]
        area = gam[wall] / (0.5 * g.lam * beta) * dx * dx
        taps = [(np.array([i], np.int32), np.ones(1)) for i in wall]
        fn, _ = F._pick_fdtd_backend("auto", g)
        y = np.asarray(fn(g, pulse, g.source_taps(src), taps, nst), np.float32)
        E = np.zeros(len(bands))
        for a in range(0, len(wall), 4096):
            P = np.fft.rfft(y[:, a:a + 4096].astype(np.float64), nf, axis=0)
            P2 = np.abs(P) ** 2 @ area[a:a + 4096]
            for j, s in enumerate(sels):
                E[j] += float(P2[s].sum())
        ratio = [round(float(E[j] / exact[j]), 4) for j in range(len(bands))]
        rows.append({"dx": dx, "psi": psi, "variant": v, "beta": beta, "u_src": u_src,
                     "bands": bands, "E_over_exact": ratio,
                     "area_m2": round(float(area.sum()), 3),
                     "area_disc_m2": round(np.pi * (rad * rad - rad_in * rad_in), 3),
                     "n_wall": len(wall), "s": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
        del g, y
    return rows


def reflect_case(dx, psi, variants, betas, margin=1.0, dur=0.03, f_peak=300.0, pml=14,
                 tail=0.015):
    """Reflected field of one absorbing wall turned by psi about z (open domain, CPML): the
    run with the wall minus the same grid without it, against the image source. Q is the
    reflected pressure times r2 e^{ik r2} over the source spectrum (the plane-wave R(theta)
    for a large k r2), its rms per third octave."""
    sc, n, t = plane_scene(psi, 12.0)
    src = _frame_pts(n, t, [SRC_UVZ])[0]
    rcv = _frame_pts(n, t, RCV_UVZ)
    # the domain in the wall frame, then its axis-aligned hull in the grid frame
    vs = [p[1] for p in RCV_UVZ] + [SRC_UVZ[1]]
    corners = np.array([u * n + v * t + np.array([0, 0, w])
                        for u in (-0.4, SRC_UVZ[0] + margin)
                        for v in (min(vs) - margin, max(vs) + margin) for w in (-1.5, 1.5)])
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    vox = F.voxelize(sc, dx, src, margin_cells=pml + 2, include_points=[src] + list(rcv),
                     box=(lo, hi))
    fv = F.VoxelGrid(solid=np.zeros(vox.shape, bool), mat=np.full(vox.shape, -1, np.int32),
                     origin=vox.origin.copy(), dx=dx)
    fv.air = ~fv.solid
    pmlc = {"n": pml}

    def run(g):
        nst = int(np.ceil(dur / g.dt))
        fn, _ = F._pick_fdtd_backend("auto", g)
        pulse = F.source_pulse(g.dt, f_peak, nst)
        y = fn(g, pulse, g.source_taps(src), [g.taps(r) for r in rcv], nst)
        return np.asarray(y, np.float64), g.dt

    t0 = time.time()
    y0, dt = run(F.FdtdGrid(fv, np.zeros(1), C, order=4, pml=pmlc, gamma_border=1.0,
                            wall_order4=True))
    nf = 1 << 16
    f = np.fft.rfftfreq(nf, dt)
    P0 = np.fft.rfft(y0, nf, axis=0)
    r1 = np.linalg.norm(rcv - src, axis=1)
    image = src - 2.0 * np.dot(src, n) * n
    r2 = np.linalg.norm(rcv - image, axis=1)
    k = 2 * np.pi * f / C
    # source spectrum from the nearest receiver (a delay tau is e^{-i 2 pi f tau} here)
    S = P0[:, 0] * r1[0] * np.exp(1j * k * r1[0])
    fc_grid = C / (13.5 * dx)
    # the reflection alone: a window that ends tail s after the specular arrival (cosine taper)
    tt = np.arange(len(y0)) * dt
    win = np.ones((len(y0), len(rcv)))
    if tail > 0:
        for j in range(len(rcv)):
            t_end = r2[j] / C + tail
            x = np.clip((tt - t_end) / 0.003, 0.0, 1.0)
            win[:, j] = 0.5 * (1 + np.cos(np.pi * x))
    sels = [(b, (f >= b * 2 ** (-1 / 6)) & (f < b * 2 ** (1 / 6)))
            for b in BANDS if b <= fc_grid]
    rows = []
    for v in variants:
        cf = corrections(v, sc, vox)
        ref = None
        for beta in [0.0] + [b for b in betas if b > 0]:
            g = F.FdtdGrid(vox, np.array([beta]), C, order=4, pml=pmlc, gamma_border=1.0,
                           wall_order4=(v != "default"), **cf)
            y, dtw = run(g)
            assert abs(dtw - dt) < 1e-15
            Pr = np.fft.rfft((y - y0) * win, nf, axis=0)
            if ref is None:
                ref = Pr                       # the rigid wall of the same grid
            Q = Pr * (r2 * np.exp(1j * np.outer(k, r2))) / S[:, None]
            out = {}
            for j, th in enumerate(THETAS):
                cth = np.cos(np.radians(th))
                rp = (cth - beta) / (cth + beta)
                q = [round(float(np.sqrt(np.mean(np.abs(Q[s, j]) ** 2))), 4) for _b, s in sels]
                # absorption: 1 - reflected band energy over that of the rigid wall
                a = [round(float(1.0 - np.sum(np.abs(Pr[s, j]) ** 2)
                                 / np.sum(np.abs(ref[s, j]) ** 2)), 4) for _b, s in sels]
                qx = np.abs(wvdp(k, r2[j], cth, beta)) ** 2
                ax = [round(float(1.0 - np.sum(np.abs(S[s]) ** 2 * qx[s])
                                  / np.sum(np.abs(S[s]) ** 2)), 4) for _b, s in sels]
                out[str(int(th))] = {"alpha_plane": round(1 - rp * rp, 4), "alpha_exact": ax,
                                     "alpha": a, "Q": q}
            rows.append({"dx": dx, "psi": psi, "variant": v, "beta": beta, "n_air": g.n_air,
                         "refl": out, "s": round(time.time() - t0, 1)})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def _cc():
    """tools/conformal_convergence.py: the box's source, receivers, octaves and T20."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import conformal_convergence
    return conformal_convergence


def _t20s(y, dt, fc):
    """T20 per octave below the grid's transition fc, mean over the columns of y."""
    CC = _cc()
    out = {}
    for b, f1, f2 in CC.OCT:
        if f2 <= fc * 1.01:
            out[str(b)] = round(float(np.mean([CC.t20(CC.bandpass(y[:, k], dt, f1, f2), dt)
                                               for k in range(y.shape[1])])), 4)
    return out


CONF = {"default": dict(conformal=True, conformal_aniso=False),
        "aniso": dict(conformal=True, conformal_aniso=True),
        "stair": dict(conformal=False)}


def decay_case(dx, deg, variants, alpha=0.12, n_obj=0):
    """T20 per octave of the absorbing box (tools/conformal_convergence.py) through the
    engine's wave band, mean of its four receivers. n_obj > 0: with that many objects at
    random orientations inside (scatter_box)."""
    CC = _cc()
    sc, R = scatter_box(alpha, deg, n_obj) if n_obj else box(alpha, deg)
    rc = [R @ np.array(r) for r in CC.R_ABS]
    src = R @ np.array(CC.S_ABS)
    fc = C / (13.5 * dx)
    rows = []
    for v in variants:
        t0 = time.time()
        fs = 4000
        ir, info = F.run_low_band(sc, src, rc, fs=fs, duration=1.1, f_cross=fc,
                                  speed_of_sound=C, engine="auto", **CONF[v])
        t20 = _t20s(np.asarray(ir), 1.0 / fs, fc)
        rows.append({"dx": info.dx, "deg": deg, "variant": v, "n_obj": n_obj, "t20": t20,
                     "n_air": info.n_air, "s": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def modal_ir(src, rcv, beta, fs, dur, f_max, size=L):
    """Pressure per unit volume acceleration (up to c^2/V) in the box with a small constant
    admittance beta on every wall: sum over the modes below f_max of
    psi(s) psi(r) / Lambda sin(w t) / w exp(-delta t), delta = c beta / V sum_a A_a (2 if
    n_a else 1) (first-order perturbation)."""
    Lx, Ly, Lz = size
    A = (Ly * Lz, Lx * Lz, Lx * Ly)
    V = Lx * Ly * Lz
    nmax = [int(2 * f_max * Ld / C) + 1 for Ld in size]
    n = np.stack(np.meshgrid(*[np.arange(m + 1) for m in nmax], indexing="ij"), -1)
    n = n.reshape(-1, 3)
    f = 0.5 * C * np.sqrt(((n / np.asarray(size)) ** 2).sum(axis=1))
    keep = (f > 0) & (f <= f_max)
    n, f = n[keep], f[keep]
    nz = n > 0
    lam = np.prod(np.where(nz, 0.5, 1.0), axis=1)
    delta = C * beta / V * (np.where(nz, 2.0, 1.0) * np.asarray(A)).sum(axis=1)
    k = np.pi * n / np.asarray(size)
    t = np.arange(int(dur * fs)) / fs
    out = []
    for r in rcv:
        a = (np.prod(np.cos(k * np.asarray(src)), axis=1) * np.prod(np.cos(k * np.asarray(r)),
                                                                    axis=1) / lam)
        w = 2 * np.pi * f
        h = np.zeros(len(t))
        for j in range(0, len(f), 256):
            sl = slice(j, j + 256)
            h += (a[sl, None] * np.sin(w[sl, None] * t[None, :]) / w[sl, None]
                  * np.exp(-delta[sl, None] * t[None, :])).sum(axis=0)
        out.append(h)
    return np.stack(out, axis=1), len(f)


def modal_case(dx, degs, variants, beta=0.032, dur=1.1, f_peak=None):
    """T20 per octave of the box with a constant admittance beta: the grid (aligned and turned,
    each wall treatment) against the exact modal sum (modal_ir) convolved with the same source
    signal."""
    CC = _cc()
    fc = C / (13.5 * dx)
    f_peak = f_peak or min(fc, 400.0)
    src0 = np.array(CC.S_ABS)
    rc0 = [np.array(r) for r in CC.R_ABS]
    fs = 8000
    h, n_modes = modal_ir(src0, rc0, beta, fs, dur, 1.6 * fc)
    s = F.source_pulse(1.0 / fs, f_peak, len(h))
    ds = np.gradient(s) * fs
    ex = np.stack([np.convolve(h[:, k], ds)[:len(h)] for k in range(h.shape[1])], axis=1)
    ref = _t20s(ex, 1.0 / fs, fc)
    print(json.dumps({"dx": dx, "exact": ref, "n_modes": n_modes, "beta": beta}), flush=True)
    rows = []
    for deg in degs:
        sc, R = box(0.1, deg)
        src = R @ src0
        rc = [R @ r for r in rc0]
        vox = F.voxelize(sc, dx, src, include_points=[src] + rc)
        for v in variants:
            t0 = time.time()
            cf = corrections(v, sc, vox)
            g = F.FdtdGrid(vox, np.full(3, beta), C, order=4, wall_order4=(v != "default"),
                           **cf)
            nst = int(dur / g.dt)
            fn, _ = F._pick_fdtd_backend("auto", g)
            y = np.asarray(fn(g, F.source_pulse(g.dt, f_peak, nst), g.source_taps(src),
                              [g.taps(r) for r in rc], nst), np.float64)
            t = _t20s(y, g.dt, fc)
            rows.append({"dx": dx, "deg": deg, "variant": v, "beta": beta, "t20": t,
                         "err_pct": {b: round(100 * (t[b] / ref[b] - 1), 2) for b in t},
                         "s": round(time.time() - t0, 1)})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def stability_case(dx, deg, variants, dur=3.0):
    """Rigid (lossless) turned box: the peak |p| per 0.5 s window must not grow."""
    sc, R = box(0.1, deg)
    src = R @ np.array([0.6, 0.7, 0.5])
    rc = [R @ np.array(r) for r in ((3.1, 2.2, 1.7), (2.6, 0.8, 1.3))]
    vox = F.voxelize(sc, dx, src, include_points=[src] + rc)
    for v in variants:
        cf = corrections(v, sc, vox)
        g = F.FdtdGrid(vox, np.zeros(3), C, order=4, wall_order4=(v != "default"), **cf)
        n = int(dur / g.dt)
        fn, _ = F._pick_fdtd_backend("auto", g)
        y = np.asarray(fn(g, F.source_pulse(g.dt, C / (13.5 * dx), n), g.source_taps(src),
                          [g.taps(r) for r in rc], n), np.float64)
        m = int(0.5 / g.dt)
        peaks = [float(np.abs(y[i:i + m]).max()) for i in range(0, n - m + 1, m)]
        print(json.dumps({"dx": dx, "deg": deg, "variant": v, "peak_per_0.5s":
                          [round(p_ / peaks[0], 4) for p_ in peaks]}), flush=True)


def mode_decay_case(dx, deg, variants, beta=0.01, dur=2.0):
    """Decay rate of the first three axial modes of the box with a constant admittance beta on
    every wall, against the perturbation result delta = c beta (2 A_a + A_b + A_c) / V
    (A_a: area of one wall normal to the mode's axis). One run per mode, the source on the
    nodal planes of the other low modes (conformal_convergence.MODES)."""
    CC = _cc()
    sc, R = box(0.1, deg)
    Lx, Ly, Lz = L
    A = (Ly * Lz, Lx * Lz, Lx * Ly)
    V = Lx * Ly * Lz
    pts = [R @ np.array(p) for p in [m[0] for m in CC.MODES] + CC.R_MODES]
    vox = F.voxelize(sc, dx, R @ (0.5 * np.array(L)), include_points=pts)
    rows = []
    for v in variants:
        t0 = time.time()
        cf = corrections(v, sc, vox)
        g = F.FdtdGrid(vox, np.full(3, beta), C, order=4, wall_order4=(v != "default"), **cf)
        n = int(dur / g.dt)
        fn, _ = F._pick_fdtd_backend("auto", g)
        out = []
        for a, (s, _band, f0) in enumerate(CC.MODES):
            y = np.asarray(fn(g, F.source_pulse(g.dt, 60.0, n), g.source_taps(R @ np.array(s)),
                              [g.taps(R @ np.array(r)) for r in CC.R_MODES], n), np.float64)
            exact = C * beta * (2 * A[a] + sum(A) - A[a]) / V
            d = []
            for k in range(y.shape[1]):
                x = CC.bandpass(y[:, k], g.dt, f0 - 6.0, f0 + 6.0)
                edc = np.cumsum((x ** 2)[::-1])[::-1]
                db = 10 * np.log10(np.maximum(edc / edc[0], 1e-30))
                tt = np.arange(len(db)) * g.dt
                msk = (db <= -5.0) & (db >= -35.0)
                slope = np.polyfit(tt[msk], db[msk], 1)[0]   # dB/s of the energy
                d.append(-slope * np.log(10) / 20.0)          # amplitude decay rate (1/s)
            out.append(round(100 * (float(np.mean(d)) / exact - 1), 2))
        rows.append({"dx": dx, "deg": deg, "variant": v, "beta": beta,
                     "decay_err_pct": out, "s": round(time.time() - t0, 1)})
        print(json.dumps(rows[-1]), flush=True)
    return rows


def scatter_box(alpha, deg, n_obj, seed=3):
    """The box with n_obj rigid-ish boxes (same alpha) at random orientations inside, which
    makes its field diffuse; the whole scene turned by deg."""
    from auralis.engine.geometry import box_triangles, SceneData
    rng = np.random.default_rng(seed)
    sc, R = box(alpha, 0.0)
    tv = [np.asarray(sc.tri_verts, np.float64)]
    tm = [np.asarray(sc.tri_mat)]
    CC = _cc()
    keep = [np.array(CC.S_ABS)] + [np.array(r) for r in CC.R_ABS]
    placed = 0
    while placed < n_obj:
        size = rng.uniform(0.3, 0.6, 3)
        ctr = rng.uniform([0.6, 0.6, 0.6], [L[0] - 0.6, L[1] - 0.6, L[2] - 0.6])
        if min(np.linalg.norm(ctr - p) for p in keep) < 0.9:
            continue
        tris, _ = box_triangles(size, -0.5 * size, inward=False)
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        tv.append(np.asarray(tris, np.float64) @ q.T + ctr)
        tm.append(np.full(len(tris), 2, np.int32))
        keep.append(ctr)
        placed += 1
    tv = np.concatenate(tv) @ rot_z(deg).T
    mat = {"absorption": np.full(7, alpha), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    out = SceneData.from_materials(tv.astype(np.float32), np.concatenate(tm), [mat] * 3)
    return out, rot_z(deg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["area", "modes", "modal", "absorb", "reflect", "decay",
                                     "stab"],
                    help="area: absorbing area and volume the grid sees (box, or --manifest); "
                         "modes: decay of the first axial modes against perturbation theory; "
                         "modal: box T20 against the exact modal sum; absorb: energy absorbed "
                         "by one turned wall against Weyl-Van der Pol (--usrc small and "
                         "--rad-in for grazing incidence); reflect: specular absorption of one "
                         "turned wall; decay: box T20 through run_low_band (--objects for a "
                         "diffuse box); stab: lossless turned box")
    ap.add_argument("--dx", default="0.169,0.0847,0.0423")
    ap.add_argument("--deg", default="0,30")
    ap.add_argument("--psi", default="0,15,30,45")
    ap.add_argument("--beta", default="0.2")
    ap.add_argument("--tail", type=float, default=0.015)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--dur", type=float, default=0.03)
    ap.add_argument("--variants", default="stair,default,aniso")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--objects", type=int, default=0)
    ap.add_argument("--usrc", type=float, default=1.5)
    ap.add_argument("--rad", type=float, default=2.0)
    ap.add_argument("--rad-in", type=float, default=0.0)
    a = ap.parse_args()
    if a.what == "area" and a.manifest:
        for dx in [float(v) for v in a.dx.split(",")]:
            scene_area_case(a.manifest, dx, a.variants.split(","))
        return
    if a.what == "absorb":
        for dx in [float(v) for v in a.dx.split(",")]:
            for psi in [float(v) for v in a.psi.split(",")]:
                for beta in [float(v) for v in a.beta.split(",")]:
                    absorb_case(dx, psi, a.variants.split(","), beta, dur=a.dur,
                                u_src=a.usrc, rad=a.rad, rad_in=a.rad_in)
        return
    if a.what == "decay":
        for dx in [float(v) for v in a.dx.split(",")]:
            for deg in [float(v) for v in a.deg.split(",")]:
                decay_case(dx, deg, a.variants.split(","), n_obj=a.objects)
        return
    if a.what == "stab":
        for dx in [float(v) for v in a.dx.split(",")]:
            for deg in [float(v) for v in a.deg.split(",")]:
                stability_case(dx, deg, a.variants.split(","), dur=a.dur)
        return
    if a.what == "modal":
        for dx in [float(v) for v in a.dx.split(",")]:
            for beta in [float(v) for v in a.beta.split(",")]:
                modal_case(dx, [float(v) for v in a.deg.split(",")], a.variants.split(","),
                           beta=beta)
        return
    if a.what == "modes":
        for dx in [float(v) for v in a.dx.split(",")]:
            for deg in [float(v) for v in a.deg.split(",")]:
                for beta in [float(v) for v in a.beta.split(",")]:
                    mode_decay_case(dx, deg, a.variants.split(","), beta=beta)
        return
    if a.what == "reflect":
        print(json.dumps({"bands": BANDS, "thetas": THETAS}))
        for dx in [float(v) for v in a.dx.split(",")]:
            for psi in [float(v) for v in a.psi.split(",")]:
                reflect_case(dx, psi, a.variants.split(","),
                             [float(v) for v in a.beta.split(",")], margin=a.margin,
                             dur=a.dur, tail=a.tail)
        return
    for dx in [float(v) for v in a.dx.split(",")]:
        for deg in [float(v) for v in a.deg.split(",")]:
            t0 = time.time()
            for r in area_case(dx, deg, a.variants.split(",")):
                r["s"] = round(time.time() - t0, 1)
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
