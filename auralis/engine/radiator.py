# -*- coding: utf-8 -*-
"""Source directivity computed from geometry: the wave solver in free field and a Kirchhoff far-field transform."""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import fdtd
from .bands import CENTERS, N_BANDS
from .directivity import Directivity

N_THETA = 181
# Kirchhoff surface: 4 probe layers at -1.5, -0.5, +0.5 and +1.5 cells along the outward
# normal, combined by 4th-order average and derivative weights.
_AVG4 = np.array([-1.0, 9.0, 9.0, -1.0]) / 16.0
_DER4 = np.array([1.0, -27.0, 27.0, -1.0]) / 24.0


@dataclass
class Driver:
    """A flat circular piston in the front baffle of a box cabinet (forward axis +x).

    diameter is the effective piston diameter in m. y and z place its centre on the baffle,
    from the baffle centre (m, z up). crossover holds the (low, high) acoustic crossover
    frequencies in Hz of its share of the signal, None on a side without one."""
    name: str
    diameter: float
    y: float = 0.0
    z: float = 0.0
    crossover: tuple = (None, None)


def _scene(tris, mats, names):
    return SimpleNamespace(tri_verts=np.asarray(tris, np.float32).reshape(-1, 3, 3),
                           tri_mat=np.asarray(mats, np.int32), mat_names=list(names))


def _cube_sphere(n):
    """Unit-sphere triangles from a cube whose faces are cut into n x n squares.

    n is even, so the coordinate planes run along edges and no triangle straddles them."""
    g = np.linspace(-1.0, 1.0, n + 1)
    U, V = np.meshgrid(g, g, indexing="ij")
    out = []
    for ax in range(3):
        t = [q for q in range(3) if q != ax]
        for s in (-1.0, 1.0):
            P = np.zeros((n + 1, n + 1, 3))
            P[..., ax], P[..., t[0]], P[..., t[1]] = s, U, V
            P /= np.linalg.norm(P, axis=-1, keepdims=True)
            a, b, c, d = P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]
            out += [np.stack([a, b, c], -2).reshape(-1, 3, 3),
                    np.stack([a, c, d], -2).reshape(-1, 3, 3)]
    return np.concatenate(out)


def box_scene(width, height, depth, edge_radius=0.0, arc_cells=12):
    """Closed rigid box with its front baffle in the plane x = 0, facing +x, centred on y = z = 0.

    edge_radius > 0 rounds every edge and corner. Each point n of a unit sphere moves to
    inner_corner * sign(n) + r n, so the flat faces stay exactly flat (spanned by the
    triangles that touch the coordinate planes). Each quarter arc has arc_cells segments."""
    r = float(edge_radius)
    if r > 0.0:
        half = np.array([depth, width, height], float) / 2.0 - r
        if (half <= 0.0).any():
            raise ValueError("edge radius larger than half a side")
        n = _cube_sphere(2 * int(arc_cells))
        tris = np.array([-depth / 2.0, 0.0, 0.0]) + half * np.sign(n) + r * n
        return _scene(tris, [0] * len(tris), ["cabinet"])
    x0, x1 = -float(depth), 0.0
    y0, y1, z0, z1 = -width / 2.0, width / 2.0, -height / 2.0, height / 2.0
    P = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    tris = []
    for a, b, c, d in ((0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7),
                       (4, 5, 6, 7), (0, 3, 2, 1)):
        tris += [[P[a], P[b], P[c]], [P[a], P[c], P[d]]]
    return _scene(tris, [0] * len(tris), ["cabinet"])


def sphere_scene(radius, cap_deg, subdivisions=5):
    """Rigid sphere centred on the origin.

    Its triangles within cap_deg of +x are material 1 ("cap"), the others material 0
    ("body")."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
         (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.asarray(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(int(subdivisions)):
        mid, nf = {}, []

        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = V[a] + V[b]
                V.append(p / np.linalg.norm(p))
                mid[key] = len(V) - 1
            return mid[key]
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    V = np.asarray(V) * float(radius)
    tris = V[np.asarray(f)]
    cen = tris.mean(axis=1)
    ang = np.degrees(np.arccos(np.clip(cen[:, 0] / np.linalg.norm(cen, axis=1), -1.0, 1.0)))
    return _scene(tris, (ang < cap_deg).astype(int), ["body", "cap"])


def disc_source(y, z, radius, x_plane=0.0, name="piston"):
    """Taps of a flat piston of the given radius centred on (x_plane, y, z), facing +x.

    The air faces of the staircase baffle in front of the plane x = x_plane each get the
    exact share of their dx^2 square that the disc covers (16 x 16 sub-samples), so the
    piston keeps its true area and centre whatever the cell size."""
    def taps(grid):
        cells, w = disc_cover(grid, y, z, radius, x_plane, name)
        area = float(w.sum()) * grid.dx * grid.dx
        print("[Auralis] radiator: piston '%s' on %d faces, area %.2f cm2 (disc %.2f cm2)"
              % (name, len(cells), 1e4 * area, 1e4 * np.pi * radius * radius))
        return cells, w / w.sum() / grid.volumes(cells)
    return taps


def disc_cover(grid, y, z, radius, x_plane=0.0, name="piston"):
    """Air cells under a disc on a baffle facing +x, and the covered fraction of their face."""
    vox = grid.vox
    dx = float(vox.dx)
    org = np.asarray(vox.origin, float)
    nx, ny, nz = vox.shape
    # The face between cell i-1 (solid) and i (air) sits at x = org + (i - 0.5) dx.
    ii = np.arange(1, nx)
    ii = ii[np.abs(org[0] + (ii - 0.5) * dx - x_plane) <= 1.5 * dx]
    jj = np.arange(max(int(np.floor((y - radius - org[1]) / dx)) - 1, 0),
                   min(int(np.ceil((y + radius - org[1]) / dx)) + 2, ny))
    kk = np.arange(max(int(np.floor((z - radius - org[2]) / dx)) - 1, 0),
                   min(int(np.ceil((z + radius - org[2]) / dx)) + 2, nz))
    s = (np.arange(16) + 0.5) / 16.0 - 0.5
    su, sv = np.meshgrid(s * dx, s * dx, indexing="ij")
    cells, cover = [], []
    for j in jj:
        for k in kk:
            yc, zc = org[1] + j * dx, org[2] + k * dx
            frac = float(np.mean((yc + su - y) ** 2 + (zc + sv - z) ** 2 <= radius * radius))
            if frac <= 0.0:
                continue
            hit = [i for i in ii if vox.air[i, j, k] and vox.solid[i - 1, j, k]]
            if not hit:
                raise ValueError("piston '%s': no baffle face at y = %.4f, z = %.4f"
                                 % (name, yc, zc))
            i = min(hit, key=lambda q: abs(org[0] + (q - 0.5) * dx - x_plane))
            cells.append(int(grid.cell_index[i, j, k]))
            cover.append(frac)
    return np.asarray(cells, np.int32), np.asarray(cover)


def layer_source(scene, mat_k):
    """Taps of a vibrating surface: all triangles of material mat_k share one normal velocity."""
    return lambda grid: fdtd.surface_taps(grid, scene, int(mat_k))


def point_source(pos):
    """Taps of a point monopole."""
    return lambda grid: grid.source_taps(np.asarray(pos, float))


def band_freqs(per_third=6):
    """Analysis frequencies: per_third log-spaced points in each third octave of the octaves.

    Returns (freqs, octave index of each)."""
    out, octv = [], []
    for b, fc in enumerate(CENTERS):
        for t in (-1, 0, 1):
            ft = fc * 2.0 ** (t / 3.0)
            e = (np.arange(per_third) + 0.5) / per_third - 0.5
            out.append(ft * 2.0 ** (e / 3.0))
            octv += [b] * per_third
    return np.concatenate(out), np.asarray(octv)


def directions(theta_step=1.0, phi_step=7.5):
    """Direction grid with its pole on the forward axis +x.

    theta is measured from +x and phi about it (0 is up +z, 90 is +y). Returns (theta_deg,
    phi_deg, unit vectors (n_theta, n_phi, 3))."""
    th = np.arange(0.0, 180.0 + 1e-9, theta_step)
    ph = np.arange(0.0, 360.0 - 1e-9, phi_step)
    T, P = np.meshgrid(np.radians(th), np.radians(ph), indexing="ij")
    u = np.stack([np.cos(T), np.sin(T) * np.sin(P), np.sin(T) * np.cos(P)], axis=-1)
    return th, ph, u


def _kirchhoff_faces(grid, lo, hi, npml):
    """Probe cells of the closed box surface around [lo, hi], 4 layers per face."""
    vox = grid.vox
    dx = float(vox.dx)
    org = np.asarray(vox.origin, float)
    shp = np.asarray(vox.shape)
    a = np.ceil((np.asarray(lo) - org) / dx).astype(int)
    b = np.floor((np.asarray(hi) - org) / dx).astype(int)
    if (a - 2 < npml + 2).any() or (b + 2 > shp - npml - 3).any():
        raise ValueError("the Kirchhoff surface reaches the absorbing layer")
    faces = []
    for ax in range(3):
        tb = [q for q in range(3) if q != ax]
        jr = np.arange(a[tb[0]], b[tb[0]] + 1)
        kr = np.arange(a[tb[1]], b[tb[1]] + 1)
        for sgn in (-1, 1):
            if sgn < 0:
                layers, plane = [a[ax] + 1, a[ax], a[ax] - 1, a[ax] - 2], org[ax] + (a[ax] - 0.5) * dx
            else:
                layers, plane = [b[ax] - 1, b[ax], b[ax] + 1, b[ax] + 2], org[ax] + (b[ax] + 0.5) * dx
            idx = np.empty((4, len(jr), len(kr)), np.int64)
            for q, il in enumerate(layers):
                sl = [None, None, None]
                sl[ax], sl[tb[0]], sl[tb[1]] = [il], jr, kr
                idx[q] = grid.cell_index[np.ix_(*sl)].reshape(len(jr), len(kr))
            if (idx < 0).any():
                raise ValueError("the Kirchhoff surface crosses a solid: widen its gap")
            faces.append({"axis": ax, "sign": sgn, "plane": plane, "t_axes": tb,
                          "t0": org[tb[0]] + jr * dx, "t1": org[tb[1]] + kr * dx, "idx": idx})
    return faces


def grid_wavenumber(f, dx, dt, c):
    """Wavenumber of the order-4 grid at frequency f, from the axial dispersion of the scheme.

    Solves (2 / (c dt))^2 sin^2(w dt / 2) = (16/3 sin^2(k dx / 2) - 1/3 sin^2(k dx)) / dx^2
    for k. The transform must use the wavenumber the grid's waves really have. At 10 cells per
    wavelength the phase speed is about 0.4 % off, a phase error of about 0.2 rad across a
    0.2 m surface, which spoils the cancellation that shapes the rear of a pattern."""
    lam = c * dt / dx
    s = 4.0 * np.sin(np.pi * np.asarray(f, float) * dt) ** 2 / lam ** 2
    x = (-4.0 + np.sqrt(16.0 + 16.0 * s / 3.0)) / (8.0 / 3.0)   # sin^2(k dx / 2)
    return 2.0 * np.arcsin(np.sqrt(np.clip(x, 0.0, 1.0))) / dx


def _phase_rows(kr, t):
    """exp(j kr t) for evenly spaced t, by a running product.

    Two complex exponentials per row instead of one per element: the far-field sum is
    otherwise bound by exp."""
    out = np.empty((len(kr), len(t)), complex)
    out[:, 0] = np.exp(1j * kr * t[0])
    if len(t) > 1:
        out[:, 1:] = np.exp(1j * kr * (t[1] - t[0]))[:, None]
        np.cumprod(out, axis=1, out=out)
    return out


def _far(faces, spec, k, u, dx):
    """Far-field Kirchhoff integral for wavenumber k over unit vectors u (n, 3).

    Integral of (jk (n . u) p - dp/dn) exp(jk u . y) dS. spec holds the (4, Nj, Nk) spectra
    of each face."""
    out = np.zeros(len(u), complex)
    for f, P in zip(faces, spec):
        ps = np.tensordot(_AVG4, P, axes=1)
        dpn = np.tensordot(_DER4, P, axes=1) / dx
        ra, rb, rc = u[:, f["axis"]], u[:, f["t_axes"][0]], u[:, f["t_axes"][1]]
        Eb = _phase_rows(k * rb, f["t0"])
        Ec = _phase_rows(k * rc, f["t1"])
        sp = np.einsum("nk,nk->n", Eb @ ps, Ec)
        sd = np.einsum("nk,nk->n", Eb @ dpn, Ec)
        out += np.exp(1j * k * ra * f["plane"]) * (1j * k * f["sign"] * ra * sp - sd) * dx * dx
    return out


def far_field(scene, sources, dx, f_max=None, freqs=None, theta_step=1.0, phi_step=7.5,
              speed_of_sound=343.0, gap_cells=4, pml_cells=14, conformal="off",
              engine="auto", tail_s=0.004, dispersion=True):
    """Complex far-field patterns of the sources of a rigid scene in free field.

    sources maps names to taps(grid) functions (disc_source, layer_source, point_source).
    Each source is one run of the wave solver with a CPML around the scene. The pressure is
    recorded on a closed box 4 cells thick, gap_cells outside the scene, and turned into the
    far field by the Kirchhoff integral (4th-order average and normal derivative across the
    layers). The probes stay close to the body, so the domain does not have to reach the far
    field (2 D^2 / lambda: 7 m for a 0.4 m cabinet at 8 kHz).

    conformal is "off" (staircase), "aniso" or "default". Against the closed form of a
    vibrating cap on a sphere, the staircase is the most accurate at every octave (the
    corrections overstate the rear of the pattern), so it is the default. With dispersion,
    the transform uses the grid's own wavenumber (grid_wavenumber) instead of 2 pi f / c.

    Returns a namespace with freqs, octave (index per frequency), per_octave (samples each
    octave needs), theta_deg, phi_deg, H {name: (n_freqs, n_theta, n_phi) complex}, dx,
    f_max (the frequency limit kept) and info."""
    t0 = time.time()
    c = float(speed_of_sound)
    if freqs is None:
        freqs, octv = band_freqs()
    else:
        freqs = np.asarray(freqs, float)
        octv = np.full(len(freqs), -1)
    per_octave = np.bincount(octv[octv >= 0], minlength=N_BANDS)
    if f_max is None:
        f_max = c / (10.0 * dx)                 # 10 cells per wavelength
    keep = freqs <= f_max * (1 + 1e-9)
    freqs, octv = freqs[keep], octv[keep]
    th, ph, u = directions(theta_step, phi_step)
    tv = np.asarray(scene.tri_verts, float).reshape(-1, 3)
    lo, hi = tv.min(axis=0) - gap_cells * dx, tv.max(axis=0) + gap_cells * dx
    margin = gap_cells + 2 + 3 + int(pml_cells) + 1
    anchor = tv.min(axis=0) - (gap_cells + 1) * dx
    vox = fdtd.voxelize(scene, dx, anchor, margin_cells=margin)
    phi = face_w = excess = None
    if conformal in ("aniso", "default"):
        aniso = conformal == "aniso"
        phi, face_w, cst, _ = fdtd.cached_conformal(scene, vox, per_axis=aniso,
                                                    smooth_sweeps=0 if aniso else 8)
        excess = cst.pop("excess_axis", None)
    elif conformal != "off":
        raise ValueError("conformal: 'aniso', 'default' or 'off'")
    nm = max(int(np.max(scene.tri_mat)) + 1, len(getattr(scene, "mat_names", [])), 1)
    grid = fdtd.FdtdGrid(vox, np.zeros(nm), c, gamma_border=1.0, order=4,
                         pml={"n": int(pml_cells)}, phi=phi, face_area_w=face_w,
                         excess_axis=excess)
    faces = _kirchhoff_faces(grid, lo, hi, int(pml_cells))
    probe = np.concatenate([f["idx"].reshape(-1) for f in faces])
    one = np.ones(1)
    rec = [(np.array([i], np.int32), one) for i in probe]
    f_peak = max(f_max / 3.2, 4.0 * float(CENTERS[0]))
    sig = 1.0 / (2.0 * np.pi * f_peak)
    span = float(np.linalg.norm(np.asarray(vox.shape) * dx))
    n_steps = int(np.ceil((10.0 * sig + span / c + tail_s) / grid.dt))
    pulse = fdtd.source_pulse(grid.dt, f_peak, n_steps)
    runner, eng = fdtd._pick_fdtd_backend(engine, grid)
    print("[Auralis] radiator: %d x %d x %d cells (dx %.2f mm, %.1f cells per wavelength at "
          "%.0f Hz), %d probes on the Kirchhoff surface, %d steps, backend %s"
          % (*vox.shape, 1e3 * dx, c / f_max / dx, f_max, len(probe), n_steps, eng), flush=True)
    t = np.arange(n_steps) * grid.dt
    w = 2.0 * np.pi * freqs
    Ec = np.cos(np.outer(t, w))
    Es = np.sin(np.outer(t, w))
    H, info = {}, {"tail_db": {}}
    for name, make in sources.items():
        ts = time.time()
        st = make(grid)
        t_taps = time.time()
        fdtd._ENGINE_USED[0] = None
        p = runner(grid, pulse, st, rec, n_steps)            # (n_steps, n_probe)
        t_run = time.time()
        used = fdtd._ENGINE_USED[0] or eng
        if used != eng:
            print("[Auralis] radiator: REAL backend '%s' (asked: '%s'): a fallback took place"
                  % (used, eng))
        info["engine_used"] = used
        # The record must hold the whole transient: its last tenth should carry almost no
        # energy.
        e_all = float(np.sum(np.square(p, dtype=np.float64)))
        e_tail = float(np.sum(np.square(p[-max(n_steps // 10, 1):], dtype=np.float64)))
        tail_db = 10.0 * np.log10(max(e_tail, 1e-300) / max(e_all, 1e-300))
        info["tail_db"][name] = tail_db
        if tail_db > -50.0:
            print("[Auralis] WARNING: radiator: source '%s' still rings at the end of the record "
                  "(last tenth %.1f dB of the total): lengthen tail_s" % (name, tail_db))
        spec = np.empty((len(probe), len(freqs)), complex)
        for s0 in range(0, len(probe), 20000):
            blk = p[:, s0:s0 + 20000].astype(np.float64).T
            spec[s0:s0 + 20000] = blk @ Ec - 1j * (blk @ Es)
        del p
        t_dft = time.time()
        per_face, q = [], 0
        for f in faces:
            n = f["idx"].size
            per_face.append(spec[q:q + n].reshape(*f["idx"].shape, len(freqs)))
            q += n
        out = np.empty((len(freqs), len(th) * len(ph)), complex)
        uu = u.reshape(-1, 3)
        kg = grid_wavenumber(freqs, dx, grid.dt, c) if dispersion else 2.0 * np.pi * freqs / c
        for m in range(len(freqs)):
            out[m] = _far(faces, [P[..., m] for P in per_face], kg[m], uu, dx)
        H[name] = out.reshape(len(freqs), len(th), len(ph))
        print("[Auralis] radiator: source '%s' done in %.1f s (taps %.1f, solver %.1f, spectra "
              "%.1f, far field %.1f; tail %.0f dB)"
              % (name, time.time() - ts, t_taps - ts, t_run - t_taps, t_dft - t_run,
                 time.time() - t_dft, tail_db), flush=True)
    info.update(shape=vox.shape, n_probes=len(probe), n_steps=n_steps, engine=eng,
                runtime_s=time.time() - t0)
    return SimpleNamespace(freqs=freqs, octave=octv, per_octave=per_octave, theta_deg=th,
                           phi_deg=ph, H=H, dx=dx, f_max=f_max, info=info)


def _lr4(f, fc, high):
    s = 1j * np.asarray(f, float) / float(fc)
    d = (s * s + np.sqrt(2.0) * s + 1.0) ** 2
    return s ** 4 / d if high else 1.0 / d


def crossover_sum(ff, drivers):
    """One complex pattern (n_freqs, n_theta, n_phi) for several drivers.

    Each driver is flattened on axis, then filtered by 4th-order Linkwitz-Riley crossovers at
    its frequencies. The low-pass and high-pass sum to an all-pass, so the on-axis response is
    flat, as a maker designs it. The off-axis path differences between drivers stay."""
    tot = 0.0
    for d in drivers:
        h = ff.H[d.name]
        g = h / h[:, :1, :1]
        lo, hi = d.crossover
        x = np.ones(len(ff.freqs), complex)
        if lo:
            x = x * _lr4(ff.freqs, lo, True)
        if hi:
            x = x * _lr4(ff.freqs, hi, False)
        tot = tot + x[:, None, None] * g
    return tot


def octave_table(H, ff, n_theta=N_THETA):
    """Engine table of a complex pattern H (n_freqs, n_theta, n_phi).

    The pattern is flattened on axis per frequency, as for a loudspeaker with a flat on-axis
    response. Its energy is averaged over the octave, then over each ring about the axis, and
    normalised on axis. Returns (table (N_BANDS, n_theta), spread_db (N_BANDS, n_theta), the
    max - min over a ring, and valid (N_BANDS,), the octaves the grid resolves)."""
    g = H / H[:, :1, :1]
    e = np.abs(g) ** 2
    table = np.ones((N_BANDS, len(ff.theta_deg)))
    spread = np.zeros_like(table)
    valid = np.zeros(N_BANDS, bool)
    for b in range(N_BANDS):
        sel = ff.octave == b
        if not sel.any() or sel.sum() < ff.per_octave[b]:
            continue
        eb = e[sel].mean(axis=0)                           # (n_theta, n_phi)
        ring = eb.mean(axis=1)
        table[b] = ring / ring[0]
        db = 10.0 * np.log10(np.maximum(eb, 1e-30))
        spread[b] = db.max(axis=1) - db.min(axis=1)
        valid[b] = True
    if len(ff.theta_deg) != n_theta:
        grid = np.linspace(0.0, 180.0, n_theta)
        table = np.stack([np.interp(grid, ff.theta_deg, r) for r in table])
        spread = np.stack([np.interp(grid, ff.theta_deg, r) for r in spread])
    return table, spread, valid


def fill_invalid(table, valid):
    """Copy the highest resolved octave into the octaves above it, with a warning."""
    t = np.array(table, float)
    ok = np.flatnonzero(valid)
    if not len(ok):
        raise ValueError("no octave resolved: lower the cell size")
    for b in range(N_BANDS):
        if not valid[b]:
            src = ok[ok < b][-1] if (ok < b).any() else ok[0]
            t[b] = t[src]
            print("[Auralis] WARNING: radiator: the %.0f Hz octave is beyond the grid; it takes "
                  "the %.0f Hz pattern" % (CENTERS[b], CENTERS[src]))
    return t


def to_directivity(table, name="computed"):
    """Directivity object of an engine table."""
    return Directivity(np.asarray(table, float), name=name)


def directivity_record(name, table, spread=None, valid=None, notes=(), geometry=None,
                       method="computed: wave solver in free field, Kirchhoff far field"):
    """JSON record in the app's import format: energy table against angle, 125 Hz to 8 kHz."""
    rec = {"name": name, "method": method, "notes": list(notes),
           "n_theta": int(np.asarray(table).shape[1]),
           "table": np.round(np.maximum(np.asarray(table, float), 0.0), 6).tolist(),
           "on_axis_spl_1m_db": None}
    if spread is not None:
        v = np.ones(N_BANDS, bool) if valid is None else np.asarray(valid, bool)
        rec["asymmetry_db"] = round(float(np.max(np.asarray(spread)[v])), 2) if v.any() else 0.0
        rec["asymmetry_db_per_octave"] = [round(float(np.max(s)), 2) for s in np.asarray(spread)]
    if valid is not None:
        rec["valid_octaves_hz"] = [float(f) for f, v in zip(CENTERS, valid) if v]
    if geometry is not None:
        rec["geometry"] = geometry
    return rec


def sphere_cap_far_field(ka, cap_deg, cos_theta, n_max=None):
    """Far-field pressure of a rigid sphere with a vibrating cap, by a Legendre series.

    The cap of half-angle cap_deg about the axis vibrates radially with a uniform velocity.
    The result is complex, on an arbitrary scale."""
    from scipy.special import eval_legendre, spherical_jn, spherical_yn
    N = int(n_max or (ka + 40))
    n = np.arange(N + 1)
    c = np.cos(np.radians(cap_deg))
    Pm = eval_legendre(np.maximum(n - 1, 0), c)
    Pp = eval_legendre(n + 1, c)
    U = 0.5 * (Pm - Pp)
    U[0] = 0.5 * (1.0 - c)
    dh = spherical_jn(n, ka, derivative=True) - 1j * spherical_yn(n, ka, derivative=True)
    coef = U * (1j) ** (n + 1) / dh
    x = np.asarray(cos_theta, float)
    return sum(coef[q] * eval_legendre(q, x) for q in range(N + 1))


def cabinet_directivity(width, height, depth, drivers, dx, f_max=None, name="loudspeaker",
                        notes=(), edge_radius=0.0, **kw):
    """Directivity of a rigid box cabinet whose drivers are flat pistons in its front baffle.

    width, height and depth are the outer dimensions in m, and edge_radius rounds the edges
    (m). drivers is a list of Driver, and a single driver needs no crossover. dx is the cell size
    in m, and f_max the highest frequency kept (10 cells per wavelength by default). Other
    keywords go to far_field. Returns (Directivity, JSON record, far field)."""
    for d in drivers:
        r = d.diameter / 2.0
        if (abs(d.y) + r > width / 2.0 - edge_radius + 1e-9
                or abs(d.z) + r > height / 2.0 - edge_radius + 1e-9):
            raise ValueError("driver '%s' does not fit on the flat part of the baffle" % d.name)
    scene = box_scene(width, height, depth, edge_radius)
    sources = {d.name: disc_source(d.y, d.z, d.diameter / 2.0, name=d.name) for d in drivers}
    ff = far_field(scene, sources, dx, f_max=f_max, **kw)
    table, spread, valid = octave_table(crossover_sum(ff, drivers), ff)
    full = fill_invalid(table, valid)
    geometry = {"cabinet_m": [float(width), float(height), float(depth)],
                "edge_radius_m": float(edge_radius),
                "drivers": [{"name": d.name, "diameter_m": float(d.diameter), "y_m": float(d.y),
                             "z_m": float(d.z), "crossover_hz": list(d.crossover)}
                            for d in drivers],
                "cell_m": float(dx), "f_max_hz": float(ff.f_max)}
    rec = directivity_record(name, full, spread, valid, notes, geometry)
    return to_directivity(full, name), rec, ff
