"""Edge paths over long screens on a rigid ground against an exact boundary-element solution."""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auralis.engine import reflection                                       # noqa: E402
from auralis.engine.bands import interp_band_gains                          # noqa: E402
from auralis.engine.diffraction import (compute_diffraction,                # noqa: E402
                                        compute_double_diffraction, extract_edges)
from auralis.engine.geometry import (NumpyRaycaster, SceneData,             # noqa: E402
                                     box_triangles, extract_planes)

_GL = {n: np.polynomial.legendre.leggauss(n) for n in (4, 8, 16)}


# ---------------------------------------------------------------------------
# 2D boundary elements: rigid polygons over a rigid ground, line source, e^{jwt}
# ---------------------------------------------------------------------------

def _dG(k, r):
    from scipy.special import hankel2
    return 0.25j * k * hankel2(1, k * r)


def _green(k, r):
    from scipy.special import hankel2
    return -0.25j * hankel2(0, k * r)


def _mesh(polys, k, per_wl=10.0, hmin=0.004):
    """Constant elements, finer toward the corners and no longer than 1.5 times the thinnest
    side (the two faces of a thin slab); sides on the ground are left out."""
    A, B = [], []
    for P in polys:
        P = np.asarray(P, float)
        sides = [float(np.linalg.norm(P[(i + 1) % len(P)] - P[i])) for i in range(len(P))]
        h = min(2.0 * np.pi / float(np.real(k)) / per_wl, 1.5 * min(sides))
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            if abs(a[1]) < 1e-9 and abs(b[1]) < 1e-9:
                continue
            L = float(np.linalg.norm(b - a))
            t = np.linspace(0.0, 1.0, max(int(np.ceil(L / h)), 2) + 1)
            s = 0.6 * t + 0.4 * (0.5 - 0.5 * np.cos(np.pi * t))
            ends = [min(hmin * 4 ** e, 0.25 * L) / L for e in range(3)]
            s = np.unique(np.concatenate([s, ends, [1.0 - x for x in ends]]))
            pts = a[None] + s[:, None] * (b - a)[None]
            A.append(pts[:-1])
            B.append(pts[1:])
    return np.concatenate(A), np.concatenate(B)


def _panel(k, x, a, b, image):
    """Integral over the segment a-b of dG(x, y)/dn_y (normal on the right of a -> b)."""
    t = b - a
    L = float(np.linalg.norm(t))
    nrm = np.array([t[1], -t[0]]) / L
    out = np.zeros(len(x), complex)
    d = np.linalg.norm(x - 0.5 * (a + b), axis=1)
    for lo, hi, ng in ((0.0, 2.0, 16), (2.0, 6.0, 8), (6.0, np.inf, 4)):
        m = (d >= lo * L) & (d < hi * L)
        if not m.any():
            continue
        u, w = _GL[ng]
        if lo == 0.0:
            sub = np.linspace(0.0, 1.0, 9)
            ss = np.concatenate([sub[i] + (sub[i + 1] - sub[i]) * (u + 1) / 2 for i in range(8)])
            ws = np.concatenate([w * (sub[i + 1] - sub[i]) / 2 for i in range(8)])
        else:
            ss, ws = (u + 1) / 2, w / 2
        y = a[None] + ss[:, None] * t[None]
        nn = nrm
        if image:
            y, nn = y * [1.0, -1.0], nrm * [1.0, -1.0]
        dv = y[None] - x[m][:, None]
        r = np.maximum(np.linalg.norm(dv, axis=2), 1e-12)
        dr = (dv @ nn) / r
        f = _dG(k, r) * dr
        if not image and lo == 0.0:
            f = np.where(np.abs(dr) < 1e-12, 0.0, f)       # flat self element
        out[m] = (f * ws[None]).sum(axis=1) * L
    return out


def _incident(k, X, src):
    X = np.atleast_2d(X)
    return (_green(k, np.linalg.norm(X - src, axis=1))
            + _green(k, np.linalg.norm(X - src * [1.0, -1.0], axis=1)))


def field_2d(k, kmesh, polys, src, rcv, chief):
    """Total 2D field at rcv (wavenumber k, may be complex; mesh sized for kmesh). The
    half-space Green function makes the ground exact; CHIEF points inside the polygons remove
    the interior resonances."""
    A, B = _mesh(polys, kmesh)
    X = np.concatenate([0.5 * (A + B), chief])
    n = len(A)
    K = np.zeros((len(X), n), complex)
    for j in range(n):
        K[:, j] = _panel(k, X, A[j], B[j], False) + _panel(k, X, A[j], B[j], True)
    M = -K
    M[np.arange(n), np.arange(n)] += 0.5
    p, *_ = np.linalg.lstsq(M, _incident(k, X, src), rcond=None)
    out = _incident(k, rcv[None], src)[0]
    for j in range(n):
        out += (_panel(k, rcv[None], A[j], B[j], False)[0]
                + _panel(k, rcv[None], A[j], B[j], True)[0]) * p[j]
    return out


def field_3d(k, polys, src, rcv, dy, chief, free=False):
    """Point source over screens infinitely long in y: (1/pi) int_0^inf p2D(kappa) cos(ky dy)
    dky, in units of e^{-jkr}/(4 pi r). Propagating part on ky = k sin t, evanescent part on
    ky = k cosh u."""
    L = float(np.linalg.norm(rcv - src)) + abs(dy) + 2.0 * max(src[1], rcv[1])
    u, w = np.polynomial.legendre.leggauss(int(max(96, 4 * k * L)))
    t, wt = (u + 1) * np.pi / 4, w * np.pi / 4
    tot = 0j
    for ti, wi in zip(t, wt):
        kap = k * np.cos(ti)
        p2 = _incident(kap, rcv[None], src)[0] if free else field_2d(kap, k, polys, src, rcv,
                                                                      chief)
        tot += wi * k * np.cos(ti) * p2 * np.cos(k * np.sin(ti) * dy)
    U = np.arcsinh(40.0 / k)
    u, w = np.polynomial.legendre.leggauss(40)
    for ui, wi in zip((u + 1) * U / 2, w * U / 2):
        kap = -1j * k * np.sinh(ui)
        p2 = _incident(kap, rcv[None], src)[0] if free else field_2d(kap, k, polys, src, rcv,
                                                                      chief)
        tot += wi * k * np.sinh(ui) * p2 * np.cos(k * np.cosh(ui) * dy)
    return tot / np.pi


# ---------------------------------------------------------------------------
# The same scene for the engine
# ---------------------------------------------------------------------------

def shapes(shape, H, xs, width, gap, H2=None):
    """Rectangles (x0, x1, height) of the screens; thin screens are 2 cm thick."""
    H2 = H if H2 is None else H2
    if shape == "thin":
        return [(xs - 0.01, xs + 0.01, H)]
    if shape == "thick":
        return [(xs - 0.5 * width, xs + 0.5 * width, H)]
    return [(xs - 0.5 * gap - 0.01, xs - 0.5 * gap + 0.01, H),
            (xs + 0.5 * gap - 0.01, xs + 0.5 * gap + 0.01, H2)]


def engine_scene(rects, half_len=100.0):
    """Rigid ground plate and rigid boxes, 2 half_len long along y."""
    g = np.array([[[-80, -200, 0], [90, -200, 0], [90, 200, 0]],
                  [[-80, -200, 0], [90, 200, 0], [-80, 200, 0]]], float)
    tv, tm = [g], [np.zeros(2, np.int32)]
    for x0, x1, h in rects:
        t, _ = box_triangles((x1 - x0, 2 * half_len, h), (x0, -half_len, 0.0), inward=False)
        tv.append(t)
        tm.append(np.ones(len(t), np.int32))
    al = np.zeros((2, 7))
    return SceneData(np.concatenate(tv), np.concatenate(tm), al, np.zeros_like(al),
                     np.zeros_like(al), mat_names=["ground", "screen"])


def engine_field(sc, src, rcv, freqs, c, order2=True, extra=12.0):
    """Coherent sum of the edge paths (first order with the ground paths, and over two edges)
    at freqs, re free field. Paths longer than the direct distance + extra are left out: they
    go around the far ends of the screens."""
    tr = NumpyRaycaster(sc)
    edges = extract_edges(sc)
    planes, tp = extract_planes(sc, 48)
    tab = reflection.build_admittance_table(sc.absorption, sc.mat_phys)
    kw = dict(refl_amp=np.sqrt(sc.reflectance()), planes=planes, tri_plane=tp, adm_table=tab,
              spherical=True)
    evs = compute_diffraction(sc, tr, edges, src, rcv, np.zeros(7), c, **kw)
    if order2:
        evs += compute_double_diffraction(sc, tr, edges, src, rcv, np.zeros(7), c, **kw)
    d = float(np.linalg.norm(rcv - src))
    evs = [e for e in evs if e.time * c < d + extra]
    f = np.asarray(freqs, float)
    out = np.zeros(len(f), complex)
    for e in evs:
        dd, dc = reflection._wedge_spectrum(f, e.wedge)
        mags = (reflection.band_R_mag(e.bounces, tab) if e.bounces else np.ones(7)) * dc
        q = reflection._bounce_product(f, e.bounces, tab) if e.bounces else 1.0
        out += interp_band_gains(f, e.amps / mags) * dd * q * np.exp(-2j * np.pi * f * e.time)
    return out * d, len(evs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shape", default="thick", choices=("thin", "thick", "double"))
    ap.add_argument("--width", type=float, default=1.0, help="thick screen width, m")
    ap.add_argument("--gap", type=float, default=3.0, help="distance between two screens, m")
    ap.add_argument("--height", type=float, default=3.0)
    ap.add_argument("--height2", type=float, default=None)
    ap.add_argument("--src", type=float, nargs=2, default=(0.0, 0.5), help="x z, m")
    ap.add_argument("--rcv", type=float, nargs=2, default=(10.0, 1.5), help="x z, m")
    ap.add_argument("--dy", type=float, default=0.0, help="receiver offset along the screens")
    ap.add_argument("--freqs", type=float, nargs="+", default=(63.0, 100.0, 160.0, 250.0))
    a = ap.parse_args()
    c = 343.0
    rects = shapes(a.shape, a.height, 5.0, a.width, a.gap, a.height2)
    polys = [np.array([[x0, 0.0], [x1, 0.0], [x1, h], [x0, h]]) for x0, x1, h in rects]
    rng = np.random.default_rng(3)
    chief = np.concatenate([np.stack([rng.uniform(x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0), 6),
                                      rng.uniform(0.1 * h, 0.9 * h, 6)], 1)
                            for x0, x1, h in rects])
    s2, r2 = np.array(a.src), np.array(a.rcv)
    src, rcv = np.array([s2[0], 0.0, s2[1]]), np.array([r2[0], a.dy, r2[1]])
    sc = engine_scene(rects)
    e2, n2 = engine_field(sc, src, rcv, a.freqs, c)
    e1, n1 = engine_field(sc, src, rcv, a.freqs, c, order2=False)
    d = float(np.linalg.norm(rcv - src))
    print("%s, source %s, receiver %s m, offset %.1f m along the screens; %d edge paths "
          "(%d first order)" % (a.shape, a.src, a.rcv, a.dy, n2, n1))
    print("%8s %10s %18s %18s" % ("Hz", "exact", "first order", "with two edges"))
    for f, p1, p2 in zip(a.freqs, e1, e2):
        k = 2.0 * np.pi * f / c
        t0 = time.time()
        pb = field_3d(k, polys, s2, r2, a.dy, chief) / (np.exp(-1j * k * d) / (4 * np.pi * d))
        lb = 20 * np.log10(abs(pb))
        cols = []
        for p in (p1, p2):
            lv = 20 * np.log10(max(abs(p), 1e-30))
            cols.append("%7.2f (%+6.2f)" % (lv, lv - lb) if abs(p) > 0 else "%18s" % "none")
        print("%8.0f %10.2f %s %s  [%.0f s]" % (f, lb, cols[0], cols[1], time.time() - t0),
              flush=True)


if __name__ == "__main__":
    main()
