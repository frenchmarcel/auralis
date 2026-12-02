# -*- coding: utf-8 -*-
"""Edge diffraction (UTD): convex edge extraction, per-band D coefficient, first-order and
two-edge diffracted events. Amplitude: |D| / sqrt(s' * s * (s' + s)), free field = 1/d."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .air import air_energy_factor
from .bands import CENTERS, N_BANDS
from .geometry import SceneData
from .ism import AcousticEvent

_EPS = 1e-4
_SQRT2PI = np.sqrt(2.0 * np.pi)
_EJP4 = np.exp(1j * np.pi / 4.0)          # e^{+j pi/4}
_EMJP4 = np.exp(-1j * np.pi / 4.0)


# ---------------------------------------------------------------------------
# Fresnel transition function F(X) = 2j sqrt(X) e^{jX} I(sqrt(X)),
# I(u) = int_u^inf e^{-j tau^2} d tau -- complex numerical table.
# ---------------------------------------------------------------------------

_F_X = None
_F_TAB = None


def _build_fresnel_table():
    global _F_X, _F_TAB
    xs = np.logspace(-6, np.log10(30.0), 1024)
    umax = np.sqrt(xs[-1])
    tau = np.linspace(0.0, umax, 20000)
    integ = np.exp(-1j * tau * tau)
    # cumulative primitive from 0 to u (trapezoid rule)
    cum = np.concatenate([[0.0 + 0.0j],
                          np.cumsum(0.5 * (integ[1:] + integ[:-1])
                                    * np.diff(tau))])
    I_inf = 0.5 * np.sqrt(np.pi) * _EMJP4        # int_0^inf e^{-j t^2} dt
    us = np.sqrt(xs)
    cum_u = np.interp(us, tau, cum.real) + 1j * np.interp(us, tau, cum.imag)
    I_u = I_inf - cum_u
    _F_X = xs
    _F_TAB = 2j * us * np.exp(1j * xs) * I_u


def fresnel_F(X):
    """Complex F(X), X >= 0 (scalar or array)."""
    if _F_TAB is None:
        _build_fresnel_table()
    X = np.asarray(X, dtype=np.float64)
    out = np.ones(X.shape, dtype=np.complex128)
    small = X < _F_X[-1]
    if np.any(small):
        xs = np.clip(X[small], _F_X[0], _F_X[-1])
        re = np.interp(np.log(xs), np.log(_F_X), _F_TAB.real)
        im = np.interp(np.log(xs), np.log(_F_X), _F_TAB.imag)
        out[small] = re + 1j * im
    return out


# ---------------------------------------------------------------------------
# UTD coefficient of a wedge
# ---------------------------------------------------------------------------

def _term(beta, sigma, n, kL):
    """One of the four cot * F terms, limit form near the boundaries.
    beta: phi -/+ phi0; sigma: +1/-1; kL: k * L (per band, array)."""
    A = np.pi + sigma * beta
    N = np.round(A / (2.0 * np.pi * n))
    eps = A - 2.0 * np.pi * n * N            # small near a boundary
    kL = np.asarray(kL, dtype=np.float64)
    if abs(eps) < 1e-3:
        sg = 1.0 if eps >= 0.0 else -1.0
        return n * _EJP4 * (np.sqrt(2.0 * np.pi * kL) * sg
                            - 2.0 * kL * eps * _EJP4)
    a = 2.0 * (np.sin(0.5 * eps) ** 2)
    return (1.0 / np.tan(eps / (2.0 * n))) * fresnel_F(kL * a)


def utd_coefficient(phi, phi0, n, k, L, R0=None, Rn=None):
    """Per-band diffraction coefficient D (complex). n = air angle / pi;
    R0, Rn: amplitude reflectances of the faces (None = rigid wedge). For rays oblique to the
    edge the callers divide it by sin(beta), and L carries sin(beta)^2."""
    k = np.asarray(k, dtype=np.float64)
    kL = k * max(L, 1e-9)
    one = np.ones(k.shape)
    R0 = one if R0 is None else np.asarray(R0, dtype=np.float64)
    Rn = one if Rn is None else np.asarray(Rn, dtype=np.float64)

    d = (_term(phi - phi0, +1.0, n, kL)
         + _term(phi - phi0, -1.0, n, kL)
         + Rn * _term(phi + phi0, +1.0, n, kL)
         + R0 * _term(phi + phi0, -1.0, n, kL))
    pref = -_EMJP4 / (2.0 * n * _SQRT2PI * np.sqrt(k))
    return pref * d


# ---------------------------------------------------------------------------
# Diffracting edge extraction
# ---------------------------------------------------------------------------

@dataclass
class DiffEdge:
    a: np.ndarray          # end points
    b: np.ndarray
    e: np.ndarray          # unit vector a -> b
    length: float
    t0: np.ndarray         # direction in face 0, perpendicular to e,
    w0: np.ndarray         # away from the edge; w0 = e x t0 (air side)
    theta: float           # air angle (rad), > pi (convex); 2*pi = screen
    n: float               # theta / pi
    mat0: int              # materials of the two faces
    mat1: int
    thick: float = 0.0     # merged thickness (thin-slab edges)
    tris: tuple = ()        # its faces' triangles


def _quant(v, q=1e-4):
    return (round(float(v[0]) / q), round(float(v[1]) / q),
            round(float(v[2]) / q))


def extract_edges(scene: SceneData, min_deviation_deg: float = 15.0,
                  min_length: float = 0.02,
                  thin_merge: float = 0.06,
                  max_edges: Optional[int] = None) -> List[DiffEdge]:
    """Convex edges (and free borders) of the triangle soup: air angle
    > pi + min_deviation; a single-face border becomes a half-plane."""
    tv = np.asarray(scene.tri_verts, dtype=np.float64)
    tm = np.asarray(scene.tri_mat)
    e1 = tv[:, 1] - tv[:, 0]
    e2 = tv[:, 2] - tv[:, 0]
    ng = np.cross(e1, e2)
    nl = np.linalg.norm(ng, axis=1, keepdims=True)
    nl[nl == 0] = 1.0
    ng = ng / nl
    cen = tv.mean(axis=1)

    emap = {}
    for ti in range(len(tv)):
        for i in range(3):
            va = tv[ti, i]
            vb = tv[ti, (i + 1) % 3]
            ka, kb = _quant(va), _quant(vb)
            if ka == kb:
                continue
            key = (ka, kb) if ka < kb else (kb, ka)
            emap.setdefault(key, []).append(ti)

    min_dev = np.radians(min_deviation_deg)
    edges: List[DiffEdge] = []
    for key, tris in emap.items():
        if len(tris) > 2:
            continue                        # non-manifold edge: skipped
        a = np.array(key[0], dtype=np.float64) * 1e-4
        b = np.array(key[1], dtype=np.float64) * 1e-4
        length = float(np.linalg.norm(b - a))
        if length < min_length:
            continue
        e = (b - a) / length

        def face_frame(ti):
            n0 = ng[ti]
            t = cen[ti] - 0.5 * (a + b)
            t = t - e * np.dot(t, e)
            tn = np.linalg.norm(t)
            if tn < 1e-9:
                return None
            return t / tn, n0

        f0 = face_frame(tris[0])
        if f0 is None:
            continue
        t0, n0 = f0
        # orient e so that e x t0 = +n0 (w0 points to the air side of face 0)
        w0 = np.cross(e, t0)
        if np.dot(w0, n0) < 0.0:
            e = -e
            a, b = b, a
            w0 = -w0

        if len(tris) == 1:                  # free border -> half-plane
            theta = 2.0 * np.pi
            m0 = m1 = int(tm[tris[0]])
        else:
            f1 = face_frame(tris[1])
            if f1 is None:
                continue
            t1, n1 = f1
            # Starting from t0 and turning toward +w0 (= n0, air side of
            # face 0), we stay in the air until we meet face 1:
            # Theta_air = angle of t1 in that direction, directly.
            phi1 = np.arctan2(np.dot(t1, w0), np.dot(t1, t0))
            theta = phi1 if phi1 > 0.0 else phi1 + 2.0 * np.pi
            # Orientation check: n1 must face the air arc, that is
            # phi(n1) = theta - pi/2 (mod 2 pi). Otherwise the geometry
            # is badly oriented for this edge: skip it.
            phin1 = np.arctan2(np.dot(n1, w0), np.dot(n1, t0))
            dchk = (phin1 - (theta - 0.5 * np.pi)) % (2.0 * np.pi)
            if min(dchk, 2.0 * np.pi - dchk) > 0.15:
                continue
            m0, m1 = int(tm[tris[0]]), int(tm[tris[1]])

        if theta <= np.pi + min_dev or theta > 2.0 * np.pi + 1e-6:
            continue
        edges.append(DiffEdge(a=a, b=b, e=e, length=length, t0=t0, w0=w0,
                              theta=float(theta), n=float(theta / np.pi),
                              mat0=m0, mat1=m1, tris=tuple(tris)))
    edges = _merge_thin_pairs(edges, thin_merge)
    edges = _drop_embedded(edges, tv, ng)
    edges.sort(key=lambda d: -d.length)
    if max_edges is not None:
        edges = edges[:max_edges]
    return edges


def _drop_embedded(edges: List[DiffEdge], tv, ng) -> List[DiffEdge]:
    """Leave out the edges that lie on another surface: the foot of a box or a thin screen
    standing on a ground or a floor, a box set against a wall. Their faces meet that surface in
    concave corners, so they do not diffract. Kept, they let a ray graze the surface to reach
    them: behind a 2 cm screen on a ground the foot gave the strongest path, about 10 dB too
    much. An edge is embedded when at least two of three points along it lie on a triangle
    that is not one of its own faces."""
    if not edges:
        return edges
    d_tri = np.einsum("ij,ij->i", ng, tv[:, 0])
    a0, v1, v2 = tv[:, 0], tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]
    d11 = np.einsum("ij,ij->i", v1, v1)
    d12 = np.einsum("ij,ij->i", v1, v2)
    d22 = np.einsum("ij,ij->i", v2, v2)
    den = d11 * d22 - d12 * d12
    keep = []
    for ed in edges:
        cand = np.flatnonzero((np.abs(ng @ ed.e) < 1e-3) & (den > 1e-12))
        cand = cand[~np.isin(cand, np.asarray(ed.tris, dtype=np.int64))]
        hits = 0
        for f in (0.25, 0.5, 0.75):
            P = ed.a + ed.e * (f * ed.length)
            c = cand[np.abs(ng[cand] @ P - d_tri[cand]) < 1e-3]
            if len(c) == 0:
                continue
            w = P - a0[c]
            p1 = np.einsum("ij,ij->i", w, v1[c])
            p2 = np.einsum("ij,ij->i", w, v2[c])
            u = (d22[c] * p1 - d12[c] * p2) / den[c]
            v = (d11[c] * p2 - d12[c] * p1) / den[c]
            if np.any((u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)):
                hits += 1
        if hits < 2:
            keep.append(ed)
    return keep


def _merge_thin_pairs(edges: List[DiffEdge], tol: float) -> List[DiffEdge]:
    """Merge the parallel edge pairs of a THIN slab (wall, screen, door)
    into a single half-plane edge (n = 2) on the mid-line."""
    if tol <= 0.0 or len(edges) < 2:
        return edges
    used = [False] * len(edges)
    out: List[DiffEdge] = []
    for i, ei in enumerate(edges):
        if used[i]:
            continue
        best = -1
        for j in range(i + 1, len(edges)):
            if used[j]:
                continue
            ej = edges[j]
            if abs(abs(float(np.dot(ei.e, ej.e))) - 1.0) > 2e-3:
                continue
            if abs(ei.length - ej.length) > 0.25 * ei.length + 1e-6:
                continue
            mi = 0.5 * (ei.a + ei.b)
            mj = 0.5 * (ej.a + ej.b)
            gap = mj - mi
            if float(np.linalg.norm(gap - ei.e * np.dot(gap, ei.e))) > tol                or float(np.linalg.norm(gap)) > tol + 0.5 * abs(
                       float(np.dot(gap, ei.e))) + tol:
                continue
            if not (1.1 < ei.n < 1.9 and 1.1 < ej.n < 1.9):
                continue
            best = j
            break
        if best < 0:
            out.append(ei)
            continue
        ej = edges[best]
        used[i] = used[best] = True
        a2, b2 = ej.a, ej.b
        if float(np.dot(ej.e, ei.e)) < 0.0:
            a2, b2 = b2, a2
        a = 0.5 * (ei.a + a2)
        b = 0.5 * (ei.b + b2)
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            continue
        e = (b - a) / length
        slab = (0.5 * (ej.a + ej.b)) - (0.5 * (ei.a + ei.b))
        slab = slab - e * np.dot(slab, e)
        sn = float(np.linalg.norm(slab))
        slab = slab / sn if sn > 1e-9 else ei.w0
        # screen-plane direction, away from the edge: among the t0 of the
        # two original wedges, the one running along the LARGE face
        # (largest projection off the thickness axis) points into the
        # slab material -- that is the t0 of the equivalent half-plane.
        # candidates: the t0 (in-face directions, already turned toward
        # the material when the face is the large one) and the FLIPPED
        # w0 (the air normal of a small face -- jamb, lintel -- points to
        # the opening; its opposite points into the slab).
        cands = []
        for tc in (ei.t0, ej.t0, -ei.w0, -ej.w0):
            p = tc - slab * np.dot(tc, slab)
            p = p - e * np.dot(p, e)
            cands.append((float(np.linalg.norm(p)), p))
        ln, t0 = max(cands, key=lambda c: c[0])
        if ln < 1e-6:
            continue
        t0 = t0 / ln
        w0 = np.cross(e, t0)
        out.append(DiffEdge(a=a, b=b, e=e, length=length, t0=t0, w0=w0,
                            theta=2.0 * np.pi, n=2.0,
                            mat0=ei.mat0, mat1=ej.mat0, thick=sn, tris=ei.tris + ej.tris))
    return out


# ---------------------------------------------------------------------------
# First-order diffraction events
# ---------------------------------------------------------------------------

def _angle_in_wedge(v, edge: DiffEdge):
    """(angle from face 0 through the air, perpendicular radius)."""
    vp = v - edge.e * np.dot(v, edge.e)
    r = float(np.linalg.norm(vp))
    if r < 1e-9:
        return None, 0.0
    u = vp / r
    phi = float(np.arctan2(np.dot(u, edge.w0), np.dot(u, edge.t0)))
    if phi < 0.0:
        phi += 2.0 * np.pi
    return phi, r


def compute_diffraction(scene: SceneData, tracer, edges: List[DiffEdge],
                        src, rcv, air_db_per_m, speed_of_sound: float,
                        min_amp: float = 1e-5,
                        refl_amp: Optional[np.ndarray] = None,
                        planes=None, tri_plane=None, adm_table=None,
                        spherical: bool = False) -> List[AcousticEvent]:
    """Source -> edge -> receiver paths (first order), ray-validated.
    refl_amp: (n_mats, N_BANDS) in AMPLITUDE; None = rigid wedge.
    planes, tri_plane: also the paths with one reflection on a plane before and/or after the
    edge, through the image of the source and/or the receiver (a screen on a ground: the
    four-path model). spherical: exact events, with the complex UTD coefficient and the
    spherical-wave coefficient of the reflections."""
    src = np.asarray(src, dtype=np.float64)
    rcv = np.asarray(rcv, dtype=np.float64)
    k = 2.0 * np.pi * np.asarray(CENTERS, dtype=np.float64) / speed_of_sound
    events: List[AcousticEvent] = []

    for ed in edges:
        # Fermat point on the edge line (equal angles with e)
        zs = float(np.dot(src - ed.a, ed.e))
        zr = float(np.dot(rcv - ed.a, ed.e))
        rs = float(np.linalg.norm((src - ed.a) - ed.e * zs))
        rr = float(np.linalg.norm((rcv - ed.a) - ed.e * zr))
        if rs < 1e-6 or rr < 1e-6:
            continue
        z = zs + rs * (zr - zs) / (rs + rr)
        margin = min(0.01, 0.05 * ed.length)
        if z < margin or z > ed.length - margin:
            continue                         # point off the finite edge
        D = ed.a + ed.e * z

        vs = src - D
        vr = rcv - D
        sp = float(np.linalg.norm(vs))       # s'
        s = float(np.linalg.norm(vr))
        if sp < 1e-4 or s < 1e-4:
            continue

        phi0, _ = _angle_in_wedge(vs, ed)
        phi, _ = _angle_in_wedge(vr, ed)
        if phi0 is None or phi is None:
            continue
        eps_a = 1e-4
        if not (eps_a < phi0 < ed.theta - eps_a):
            continue                         # source outside the wedge air
        if not (eps_a < phi < ed.theta - eps_a):
            continue

        sinb = float(np.clip(np.sqrt(max(0.0, 1.0 -
                     (np.dot(vs, ed.e) / sp) ** 2)), 1e-4, 1.0))
        L = (s * sp / (s + sp)) * sinb * sinb

        R0 = Rn = None
        if refl_amp is not None:
            R0 = refl_amp[min(ed.mat0, len(refl_amp) - 1)]
            Rn = refl_amp[min(ed.mat1, len(refl_amp) - 1)]
        Dc = utd_coefficient(phi, phi0, ed.n, k, L, R0=R0, Rn=Rn)
        geo = 1.0 / np.sqrt(sp * s * (sp + s))
        amps = np.abs(Dc) * geo / sinb        # 1/sin(beta): oblique rays (Kouyoumjian, Pathak)
        amps *= np.sqrt(air_energy_factor(sp + s, air_db_per_m))
        if float(amps.max()) < min_amp:
            continue

        # ray-casting validation: both segments must be clear (target
        # nudged into the air along the bisector)
        half = 0.5 * ed.theta
        bis = ed.t0 * np.cos(half) + ed.w0 * np.sin(half)
        Doff = D + bis * (_EPS * 8.0)
        # margin on the D side: at least half the merged thickness -- the
        # slab an equivalent edge stands for must not occlude itself
        pull = 0.75 * ed.thick + _EPS * 12.0
        ds = Doff - src
        ls = float(np.linalg.norm(ds))
        if ls <= pull + _EPS * 8.0:
            continue
        tri, _t, _n = tracer.cast(src + (ds / ls) * (_EPS * 4.0), ds / ls,
                                  ls - pull)
        if tri >= 0:
            continue
        dr = rcv - Doff
        lr = float(np.linalg.norm(dr))
        if lr <= pull + _EPS * 8.0:
            continue
        tri, _t, _n = tracer.cast(Doff + (dr / lr) * pull, dr / lr,
                                  lr - pull - _EPS * 4.0)
        if tri >= 0:
            continue

        events.append(AcousticEvent(
            time=(sp + s) / speed_of_sound,
            amps=amps.astype(np.float64),
            direction=(D - rcv) / max(s, 1e-9),
            order=1, kind="diffracted",
            emit_dir=(D - src) / max(sp, 1e-9), points=[np.asarray(D, float).copy()],
            exact=bool(spherical),
            wedge=(phi, phi0, ed.n, L, R0, Rn, float(speed_of_sound))))
    if planes:
        events += _reflected_diffraction(scene, tracer, edges, src, rcv, air_db_per_m,
                                         speed_of_sound, min_amp, refl_amp, planes, tri_plane,
                                         adm_table, spherical)
    return events


def _mirror_point(p, pl):
    return p - 2.0 * (float(np.dot(pl.normal, p)) - pl.d) * pl.normal


def _hits_patch(tracer, start, point, pid, tri_plane):
    """True when the segment start -> point first meets patch pid, at point."""
    d = point - start
    dist = float(np.linalg.norm(d))
    if dist < 1e-6:
        return False
    d = d / dist
    tri, t_hit, _n = tracer.cast(start, d, dist + 0.05)
    return tri >= 0 and int(tri_plane[tri]) == pid and abs(t_hit - dist) <= 5e-3


def _clear(tracer, a, b, pull_b):
    """True when nothing blocks a -> b, stopping pull_b short of b."""
    d = b - a
    dist = float(np.linalg.norm(d))
    if dist <= pull_b + _EPS * 12.0:
        return False
    d = d / dist
    tri, _t, _n = tracer.cast(a + d * (_EPS * 4.0), d, dist - pull_b - _EPS * 4.0)
    return tri < 0


def _reflected_diffraction(scene, tracer, edges, src, rcv, air_db_per_m, c, min_amp,
                           refl_amp, planes, tri_plane, adm_table, spherical):
    """Edge paths with one reflection on a plane before the edge (image source), after it
    (image receiver) or both, on the same plane. A reflection point must lie on its patch and
    every leg must be clear."""
    from .reflection import band_R_mag
    k = 2.0 * np.pi * np.asarray(CENTERS, dtype=np.float64) / c
    refl = np.sqrt(scene.reflectance())
    out = []
    for pid, pl in enumerate(planes):
        ds = float(np.dot(pl.normal, src) - pl.d)
        dr = float(np.dot(pl.normal, rcv) - pl.d)
        if ds <= 1e-6 or dr <= 1e-6:
            continue                     # the plane must face both
        s_img, r_img = _mirror_point(src, pl), _mirror_point(rcv, pl)
        for ed in edges:
            # an edge lying on the plane (the foot of a screen, the rim of the ground) has
            # no image path
            if (abs(float(np.dot(pl.normal, ed.a)) - pl.d) < 1e-3
                    or abs(float(np.dot(pl.normal, ed.b)) - pl.d) < 1e-3):
                continue
            for img_s, img_r in ((True, False), (False, True), (True, True)):
                sv = s_img if img_s else src
                rv = r_img if img_r else rcv
                ev = _one_path(ed, sv, rv, src, rcv, img_s, img_r, pid, pl, k, tracer,
                               tri_plane, air_db_per_m, c, min_amp, refl_amp, refl, adm_table,
                               spherical, band_R_mag)
                if ev is not None:
                    out.append(ev)
    return out


def _one_path(ed, sv, rv, src, rcv, img_s, img_r, pid, pl, k, tracer, tri_plane,
              air_db_per_m, c, min_amp, refl_amp, refl, adm_table, spherical, band_R_mag):
    """One edge path between a (virtual) source sv and a (virtual) receiver rv."""
    zs = float(np.dot(sv - ed.a, ed.e))
    zr = float(np.dot(rv - ed.a, ed.e))
    rs = float(np.linalg.norm((sv - ed.a) - ed.e * zs))
    rr = float(np.linalg.norm((rv - ed.a) - ed.e * zr))
    if rs < 1e-6 or rr < 1e-6:
        return None
    z = zs + rs * (zr - zs) / (rs + rr)
    margin = min(0.01, 0.05 * ed.length)
    if z < margin or z > ed.length - margin:
        return None
    D = ed.a + ed.e * z
    vs, vr = sv - D, rv - D
    sp, s = float(np.linalg.norm(vs)), float(np.linalg.norm(vr))
    if sp < 1e-4 or s < 1e-4:
        return None
    phi0, _ = _angle_in_wedge(vs, ed)
    phi, _ = _angle_in_wedge(vr, ed)
    eps_a = 1e-4
    if phi0 is None or phi is None or not (eps_a < phi0 < ed.theta - eps_a) \
            or not (eps_a < phi < ed.theta - eps_a):
        return None
    nrm = pl.normal
    half = 0.5 * ed.theta
    bis = ed.t0 * np.cos(half) + ed.w0 * np.sin(half)
    Doff = D + bis * (_EPS * 8.0)
    pull = 0.75 * ed.thick + _EPS * 12.0
    bounces, pts = [], [np.asarray(D, float).copy()]
    mat = pl.material
    # source side: src -> (P on the plane) -> D
    if img_s:
        den = float(np.dot(nrm, D - sv))
        if abs(den) < 1e-9:
            return None
        t = (pl.d - float(np.dot(nrm, sv))) / den
        if not (0.0 < t < 1.0):
            return None
        P = sv + t * (D - sv)
        if not _hits_patch(tracer, src, P, pid, tri_plane) \
                or not _clear(tracer, P + nrm * (_EPS * 4.0), Doff, pull):
            return None
        bounces.append((mat, abs(den) / sp, sp, c) if spherical else (mat, abs(den) / sp))
        emit = (P - src) / max(float(np.linalg.norm(P - src)), 1e-9)
        pts.insert(0, P)
    else:
        if not _clear(tracer, src, Doff, pull):
            return None
        emit = (D - src) / sp
    # receiver side: D -> (Q on the plane) -> rcv
    if img_r:
        den = float(np.dot(nrm, rv - D))
        if abs(den) < 1e-9:
            return None
        t = (pl.d - float(np.dot(nrm, D))) / den
        if not (0.0 < t < 1.0):
            return None
        Q = D + t * (rv - D)
        if not _hits_patch(tracer, rcv, Q, pid, tri_plane) \
                or not _clear(tracer, Q + nrm * (_EPS * 4.0), Doff, pull):
            return None
        bounces.append((mat, abs(den) / s, s, c) if spherical else (mat, abs(den) / s))
        arrive = (Q - rcv) / max(float(np.linalg.norm(Q - rcv)), 1e-9)
        pts.append(Q)
    else:
        if not _clear(tracer, rcv, Doff, pull):
            return None
        arrive = (D - rcv) / s
    sinb = float(np.clip(np.sqrt(max(0.0, 1.0 - (np.dot(vs, ed.e) / sp) ** 2)), 1e-4, 1.0))
    L = (s * sp / (s + sp)) * sinb * sinb
    R0 = Rn = None
    if refl_amp is not None:
        R0 = refl_amp[min(ed.mat0, len(refl_amp) - 1)]
        Rn = refl_amp[min(ed.mat1, len(refl_amp) - 1)]
    Dc = utd_coefficient(phi, phi0, ed.n, k, L, R0=R0, Rn=Rn)
    amps = np.abs(Dc) / np.sqrt(sp * s * (sp + s)) / sinb   # 1/sin(beta): oblique rays
    amps *= np.sqrt(air_energy_factor(sp + s, air_db_per_m))
    inc = None
    if adm_table is not None:
        if spherical:
            from .reflection import incoherent_energy
            inc = incoherent_energy(bounces, adm_table)
            if inc is not None:
                inc = inc * amps ** 2
        amps = amps * band_R_mag(bounces, adm_table)
    else:
        amps = amps * refl[mat] ** len(bounces)
    if float(amps.max()) < min_amp:
        return None
    return AcousticEvent(time=(sp + s) / c, amps=amps.astype(np.float64), direction=arrive,
                         order=1 + len(bounces), kind="diffracted", emit_dir=emit,
                         bounces=bounces if adm_table is not None else None, points=pts,
                         exact=bool(spherical and adm_table is not None),
                         wedge=(phi, phi0, ed.n, L, R0, Rn, float(c)), incoherent=inc)


# ---------------------------------------------------------------------------
# Second order: paths over two edges (thick screens, double barriers)
# ---------------------------------------------------------------------------
# The coefficient is the uniform double-diffraction solution of Albani, Capolino, Maci and
# Tiberio (IEEE Trans. Antennas Propag. 45(2), 1997, eqs. 14-23, hard faces), extended to
# edges that do not share a face. A plain product of two UTD coefficients fails when the
# second edge lies in the transition zone of the first: over a screen 10 cm thick it is
# 7 dB too low, and it goes to zero instead of the half-plane as the thickness vanishes.

_GU, _GW = np.polynomial.legendre.leggauss(16)
_GFI_PANELS = 3
_PRODUCT_ABOVE = 4.0       # min(a, b) above which T(a, b, w) = F(a^2) F(b^2) within 2e-3
_PARALLEL = 1.0 - 1e-4     # |e1 . e2| of two edges taken as parallel


def gen_fresnel(x, y):
    """Generalized Fresnel integral G(x, y) = y/(2 pi) e^{jx^2} int_x^inf e^{-jt^2}/(t^2+y^2) dt,
    x >= 0, any real y (arrays broadcast).

    Gauss quadrature on the ray t = x + s e^{-j pi/4}, where the integrand decays without
    oscillating. The substitution s = eps sinh(u) resolves the pole near t = 0 when x and y are
    both small. Absolute error below 1e-7."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64),
                               np.asarray(y, dtype=np.float64))
    xs, ys = x[..., None], y[..., None]
    smax = np.minimum(6.5, 40.0 / (np.sqrt(2.0) * xs + 6.0))
    eps = np.minimum(np.clip(np.sqrt(xs * xs + ys * ys), 1e-12, None), 0.25 * smax)
    umax = np.arcsinh(smax / eps)
    acc = np.zeros(x.shape, dtype=np.complex128)
    for i in range(_GFI_PANELS):
        u = (i + 0.5 * (_GU + 1.0)) / _GFI_PANELS * umax
        s = eps * np.sinh(u)
        f = np.exp(-s * s - 2.0 * xs * s * _EJP4) / ((xs + s * _EMJP4) ** 2 + ys * ys)
        acc += np.sum(f * (eps * np.cosh(u)) * _GW, axis=-1) * (0.5 / _GFI_PANELS) * umax[..., 0]
    return y / (2.0 * np.pi) * _EMJP4 * acc


def _fresnel_F_full(X):
    """F(X) over the whole range: the table, its asymptotic series above it (where fresnel_F
    returns 1) and its two-term expansion near zero (where the table is clipped)."""
    X = np.asarray(X, dtype=np.float64)
    out = fresnel_F(X)
    big = X >= 30.0
    if np.any(big):
        xb = X[big]
        out[big] = (1.0 + 0.5j / xb - 0.75 / xb ** 2 - 1.875j / xb ** 3
                    + 6.5625 / xb ** 4)
    tiny = X < 1e-5
    if np.any(tiny):
        xt = X[tiny]
        out[tiny] = np.sqrt(np.pi * xt) * _EJP4 - 2j * xt
    return out


def double_transition(a, b, w):
    """Transition function T(a, b, w) of two coupled edges (Albani et al. 1997, eq. 19).

    a, b >= 0 are the distance parameters of the two edges on the shadow side, w in [0, 1) their
    coupling. T = F(a^2) F(b^2) at w = 0 (the UTD product), and stays within 2e-3 of it once
    min(a, b) >= 4, where the product is used."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64),
                               np.asarray(b, dtype=np.float64))
    out = _fresnel_F_full(a * a) * _fresnel_F_full(b * b)
    m = np.minimum(a, b) < _PRODUCT_ABOVE
    if w > 1e-9 and np.any(m):
        am, bm = a[m], b[m]
        q = np.sqrt(max(1.0 - w * w, 1e-12))
        g = (gen_fresnel(am, (bm + w * am) / q) + gen_fresnel(bm, (am + w * bm) / q)
             + gen_fresnel(am, (bm - w * am) / q) + gen_fresnel(bm, (am - w * bm) / q))
        out[m] = 2j * np.pi * am * bm / q * g
    return out


def _utd_terms(phi, phi0, n):
    """The four UTD terms of a wedge: cot((pi + s beta)/2n), the distance factor
    sqrt(2) |sin(eps/2)| (its square is the a of Kouyoumjian and Pathak) and the face whose
    reflectance weighs the term (0 none, 1 face n, 2 face 0). Same terms as utd_coefficient."""
    out = []
    for beta, sigma, face in ((phi - phi0, 1.0, 0), (phi - phi0, -1.0, 0),
                              (phi + phi0, 1.0, 1), (phi + phi0, -1.0, 2)):
        A = np.pi + sigma * beta
        eps = A - 2.0 * np.pi * n * np.round(A / (2.0 * np.pi * n))
        if abs(eps) < 1e-7:              # on a boundary: the side the field comes from
            eps = 1e-7 if eps >= 0.0 else -1e-7
        out.append((1.0 / np.tan(eps / (2.0 * n)), np.sqrt(2.0) * abs(np.sin(0.5 * eps)), face))
    return out


def double_coefficient(first, second, k, L1, L2, w, half):
    """Complex coefficient D12 of a path over two edges, per wavenumber k (array).

    first = (phi, phi0, n, R0, Rn) of the edge on the source side, phi toward the second edge;
    second = (phi, phi0, n, R0, Rn) of the other one, phi0 toward the first edge. R0, Rn are
    face reflectances (None = rigid). L1, L2: distance parameters of the two edges, w their
    coupling, half: the connecting ray runs along a face of both (a thick screen's top). The
    field of a unit point source is D12 e^{-jks} / sqrt(s' s12 s2 (s' + s12 + s2))."""
    k = np.asarray(k, dtype=np.float64)
    one = np.ones(k.shape)

    def weights(wedge):
        R0 = one if wedge[3] is None else np.asarray(wedge[3], dtype=np.float64)
        Rn = one if wedge[4] is None else np.asarray(wedge[4], dtype=np.float64)
        return (one, Rn, R0)

    t1, t2 = _utd_terms(*first[:3]), _utd_terms(*second[:3])
    w1, w2 = weights(first), weights(second)
    s1, s2 = np.sqrt(k * max(L1, 1e-12)), np.sqrt(k * max(L2, 1e-12))
    # the 16 term pairs in one call: (16, n_k)
    a = np.array([s1 * a1 for _c1, a1, _f1 in t1 for _t in t2])
    b = np.array([s2 * a2 for _t in t1 for _c2, a2, _f2 in t2])
    wt = np.array([(c1 * c2) * w1[f1] * w2[f2] for c1, _a1, f1 in t1 for c2, _a2, f2 in t2])
    tot = np.sum(wt * double_transition(a, b, w), axis=0)
    pref = 1.0 / (8j * np.pi * first[2] * second[2] * k)
    return (0.5 if half else 1.0) * pref * tot


@dataclass
class EdgePairWedge:
    """Diffraction data of a path over two edges, for its exact (long) filter."""
    first: tuple            # (phi, phi0, n, R0, Rn), phi toward the second edge
    second: tuple           # (phi, phi0, n, R0, Rn), phi0 toward the first edge
    L1: float
    L2: float
    w: float
    half: bool
    c: float
    sinb: float = 1.0       # sine of the angle between the rays and the edges
    between: bool = False   # one of its reflections lies between the two edges

    def coefficient(self, k, R=None):
        """D12 at wavenumbers k for oblique rays: each edge's coefficient has a 1/sin(beta)
        (Kouyoumjian and Pathak), checked against the exact solution of a point source along
        a long thick screen. R maps a per-band reflectance to the k grid (None = as is)."""
        f, s = self.first, self.second
        if R is not None:
            f = f[:3] + tuple(None if r is None else R(r) for r in f[3:])
            s = s[:3] + tuple(None if r is None else R(r) for r in s[3:])
        return (double_coefficient(f, s, k, self.L1, self.L2, self.w, self.half)
                / (self.sinb * self.sinb))

    def spectrum(self, fq, interp):
        """(D12 on the frequency grid fq, |D12| at the band centres). D12 k is evaluated once,
        on a grid of 16 points per octave from 1 Hz to 32 kHz, and interpolated: the
        generalized Fresnel integral is too slow for the thousands of bins of a long filter,
        which asks for several grids."""
        grid = getattr(self, "_grid", None)
        if grid is None:
            fg = np.geomspace(1.0, 32768.0, 16 * 15 + 1)
            kg = 2.0 * np.pi * fg / self.c
            dg = self.coefficient(kg, R=(lambda r: interp(fg, r))) * kg
            dc = np.abs(self.coefficient(2.0 * np.pi * np.asarray(CENTERS) / self.c))
            grid = self._grid = (np.log(fg), dg, dc)
        lg, dg, dc = grid
        fq = np.asarray(fq, dtype=np.float64)
        lf = np.log(np.clip(fq, 1.0, 32768.0))
        out = (np.interp(lf, lg, dg.real) + 1j * np.interp(lf, lg, dg.imag)) \
            / (2.0 * np.pi * np.maximum(fq, 1e-9) / self.c)
        return out, dc


def _edge_pairs(edges: List[DiffEdge], graze: float = 0.01):
    """Ordered pairs (i, j) of distinct parallel edges, each in the air of the other.

    A pair whose connecting ray passes within graze (m) of a third parallel edge is left out:
    that path grazes the third edge, which diffracts it too, so it is of higher order. Rows of
    seats or beams at one height would otherwise pair every edge with every other one."""
    if not edges:
        return []
    A = np.array([e.a for e in edges])
    B = np.array([e.b for e in edges])
    E = np.array([e.e for e in edges])
    pairs = []
    for i, e1 in enumerate(edges):
        for j, e2 in enumerate(edges):
            if i == j or abs(float(np.dot(e1.e, e2.e))) < _PARALLEL:
                continue
            d = e2.a - e1.a
            gap = d - e1.e * float(np.dot(d, e1.e))
            if float(np.linalg.norm(gap)) < 1e-3:
                continue                      # same line
            p12, _ = _angle_in_wedge(gap, e1)
            p21, _ = _angle_in_wedge(-gap, e2)
            if p12 is None or p21 is None or _along_sheet(p12, e1) or _along_sheet(p21, e2):
                continue
            if _face_snap(p12, e1.theta)[0] > e1.theta or _face_snap(p21, e2.theta)[0] > e2.theta:
                continue
            if _grazes_another(A, B, E, e1, i, j, gap, graze):
                continue
            pairs.append((i, j))
    return pairs


def _grazes_another(A, B, E, e1, i, j, gap, graze):
    """True when a third edge parallel to e1, overlapping both along it, lies within graze of
    the segment from edge i to edge j in the plane across them."""
    za, zb = A @ e1.e, B @ e1.e
    lo, hi = np.minimum(za, zb), np.maximum(za, zb)
    par = (np.abs(E @ e1.e) >= _PARALLEL) & (lo < min(hi[i], hi[j])) & (hi > max(lo[i], lo[j]))
    par[[i, j]] = False
    if not np.any(par):
        return False
    v = A[par] - e1.a
    v = v - np.outer(v @ e1.e, e1.e)
    g2 = float(gap @ gap)
    t = (v @ gap) / g2
    d = np.linalg.norm(v - np.outer(t, gap), axis=1)
    return bool(np.any((t > 0.02) & (t < 0.98) & (d < graze)))


def edge_pairs(scene: SceneData, max_edges: Optional[int] = None):
    """Edge pairs of extract_edges(scene, max_edges) that paths over two edges may use."""
    return _edge_pairs(extract_edges(scene, max_edges=max_edges))


def _along_sheet(phi, ed: DiffEdge, tol=1e-4):
    """True when phi runs along the face of a half-plane edge: on the sheet itself, or inside
    the thin slab the edge stands for. Ray casts cannot see such a leg (it never crosses a
    face): it would join the borders of a ground plate, or the ends of a slab, through it."""
    return ed.n > 2.0 - 1e-6 and (phi <= tol or phi >= ed.theta - tol)


def _face_snap(phi, theta, tol=1e-4):
    """phi on a face (0 or theta) within tol: (snapped angle, True)."""
    if phi <= tol or phi >= 2.0 * np.pi - tol:
        return 0.0, True
    if abs(phi - theta) <= tol:
        return theta, True
    return phi, False


def _mirror_line(ed: DiffEdge, pl):
    """Mirror image of an edge's points in a plane: (a, b)."""
    return _mirror_point(ed.a, pl), _mirror_point(ed.b, pl)


def _pair_path(e1, e2, sv, rv, img2=None):
    """Points of the stationary path sv -> edge 1 -> edge 2 -> rv over two parallel edges, in
    the unfolded frame where edge 2 may be mirrored (img2 = its (a, b)): (q1, q2, sin beta, the
    perpendicular distances r1, ell, r2), or None when a point falls off its edge."""
    a2 = e2.a if img2 is None else img2[0]
    b2 = e2.b if img2 is None else img2[1]
    e = e1.e

    def perp(p):
        return p - e * float(np.dot(p, e))

    r1 = float(np.linalg.norm(perp(sv) - perp(e1.a)))
    ell = float(np.linalg.norm(perp(e1.a) - perp(a2)))
    r2 = float(np.linalg.norm(perp(a2) - perp(rv)))
    if min(r1, ell, r2) < 1e-6:
        return None
    u = r1 + ell + r2
    zs, zr = float(np.dot(sv, e)), float(np.dot(rv, e))
    # the unfolded path is straight: along the edges, z grows in proportion to the distance
    z1 = zs + (zr - zs) * r1 / u
    z2 = zs + (zr - zs) * (r1 + ell) / u
    l2 = float(np.linalg.norm(b2 - a2))
    e2v = (b2 - a2) / max(l2, 1e-12)
    t1 = z1 - float(np.dot(e1.a, e))
    t2 = (z2 - float(np.dot(a2, e))) / float(np.dot(e2v, e))
    m1, m2 = min(0.01, 0.05 * e1.length), min(0.01, 0.05 * l2)
    if not (m1 < t1 < e1.length - m1 and m2 < t2 < l2 - m2):
        return None
    return e1.a + e * t1, a2 + e2v * t2, u / float(np.hypot(u, zr - zs)), (r1, ell, r2)


def _leg_clear(tracer, a, b, ed_a=None, ed_b=None):
    """True when nothing blocks a -> b. An end may be just off an edge (ed_a, ed_b): a hit on
    that edge's own faces is the edge itself, a leg grazing its face or the slab a merged edge
    stands for (the angle tests keep out the legs from behind a face). A fixed margin along
    the ray would both hide a crossing near the edge and block a steep leg that clips the
    slab corner."""
    d = b - a
    dist = float(np.linalg.norm(d))
    if dist <= _EPS * 12.0:
        return False
    d = d / dist
    t0 = _EPS * 4.0
    for _ in range(4):
        tri, t_hit, _n = tracer.cast(a + d * t0, d, dist - t0 - _EPS * 4.0)
        if tri < 0:
            return True
        own = None
        for ed in (ed_a, ed_b):
            if ed is not None and int(tri) in ed.tris:
                own = ed
        if own is None:
            return False
        if own is ed_b and own is not ed_a:
            return True              # the far end itself: nothing before it
        t0 += t_hit + _EPS           # past the near end's own slab
    return False


def _on_patch(tracer, P, nrm, pid, tri_plane):
    """True when P lies on patch pid (nrm: the plane normal on the air side)."""
    tri, t_hit, _n = tracer.cast(P + nrm * 0.01, -nrm, 0.02)
    return tri >= 0 and int(tri_plane[tri]) == pid and abs(t_hit - 0.01) <= 5e-3


def _edge_offset(ed: DiffEdge, q):
    """A point just off the edge into its air, and the free length a ray must keep near it."""
    half = 0.5 * ed.theta
    bis = ed.t0 * np.cos(half) + ed.w0 * np.sin(half)
    return q + bis * (_EPS * 8.0), 0.75 * ed.thick + _EPS * 12.0


def _inside_air(edges: List[DiffEdge], pts: np.ndarray) -> np.ndarray:
    """inside[e, p]: point p lies strictly inside the air wedge of edge e."""
    A = np.array([e.a for e in edges])
    E = np.array([e.e for e in edges])
    v = pts[None, :, :] - A[:, None, :]
    v = v - E[:, None, :] * np.einsum("epk,ek->ep", v, E)[..., None]
    phi = np.arctan2(np.einsum("epk,ek->ep", v, np.array([e.w0 for e in edges])),
                     np.einsum("epk,ek->ep", v, np.array([e.t0 for e in edges])))
    phi = np.where(phi < 0.0, phi + 2.0 * np.pi, phi)
    th = np.array([e.theta for e in edges])[:, None]
    return (phi > 1e-4) & (phi < th - 1e-4)


def compute_double_diffraction(scene: SceneData, tracer, edges: List[DiffEdge], src, rcv,
                               air_db_per_m, speed_of_sound: float, min_amp: float = 1e-5,
                               refl_amp: Optional[np.ndarray] = None, planes=None,
                               tri_plane=None, adm_table=None, spherical: bool = False,
                               pairs=None, between: bool = True) -> List[AcousticEvent]:
    """Paths over two parallel edges (source -> edge 1 -> edge 2 -> receiver), ray-validated:
    over a thick screen, a wall top or two screens in a row.

    With planes and tri_plane, also the paths with one reflection on a plane before the first
    edge, after the second, or both (four paths on a ground), and with between, on the ground
    between two screens too (eight). Over five cases of two screens against exact and wave
    solutions, the eight paths gave a mean error of 1.5 dB (worst 5.2 dB), the four 1.6 dB
    (worst 5.7 dB). spherical: exact events with the complex coefficient and the
    spherical-wave reflection coefficient. pairs: the result of _edge_pairs(edges), to reuse
    between calls."""
    src = np.asarray(src, dtype=np.float64)
    rcv = np.asarray(rcv, dtype=np.float64)
    c = float(speed_of_sound)
    k = 2.0 * np.pi * np.asarray(CENTERS, dtype=np.float64) / c
    if pairs is None:
        pairs = _edge_pairs(edges)
    if not pairs:
        return []
    refl = np.sqrt(scene.reflectance())
    planes = planes or []
    n_pl = len(planes)
    # cheap necessary conditions first, for every edge and every (image) end point: a path
    # needs its source in the air of its first edge and its receiver in that of its second
    pts = [src, rcv] + [_mirror_point(src, pl) for pl in planes] \
        + [_mirror_point(rcv, pl) for pl in planes]
    inside = _inside_air(edges, np.array(pts))
    usable = []
    if n_pl:
        nrm = np.array([pl.normal for pl in planes])
        dd = np.array([pl.d for pl in planes])
        ds, dr = nrm @ src - dd, nrm @ rcv - dd
        side = np.where(ds > 0.0, 1.0, -1.0)
        da = np.array([e.a for e in edges]) @ nrm.T - dd
        db = np.array([e.b for e in edges]) @ nrm.T - dd
        # an edge on the plane has no image path; both edges stand on the air side
        ok_e = (np.abs(da) >= 1e-3) & (np.abs(db) >= 1e-3) & (side * da > 0.0)
        par = np.abs(np.array([e.e for e in edges]) @ nrm.T) < 1e-3
        usable = [p for p in range(n_pl) if ds[p] * dr[p] > 0.0
                  and min(abs(ds[p]), abs(dr[p])) >= 1e-6]
    cand = []                                  # (i, j, plane, before, between, after)
    for i, j in pairs:
        if inside[i, 0] and inside[j, 1]:
            cand.append((i, j, -1, 0, 0, 0))
        for p in usable:
            if not (ok_e[i, p] and ok_e[j, p]):
                continue
            mids = (0, 1) if (between and par[i, p]) else (0,)
            for s_ in (0, 1):
                if not inside[i, 2 + p if s_ else 0]:
                    continue
                for r_ in (0, 1):
                    if not inside[j, 2 + n_pl + p if r_ else 1]:
                        continue
                    for m_ in mids:
                        if s_ or m_ or r_:
                            cand.append((i, j, p, s_, m_, r_))
    if not cand:
        return []
    cand = np.array(cand)
    ok, Q1, Q2, SB = _on_both_edges(edges, cand, np.array(pts), planes)
    out = []
    for n in np.flatnonzero(ok):
        i, j, p, s_, m_, r_ = cand[n]
        var = (None if p < 0 else int(p), bool(s_), bool(m_), bool(r_))
        ev = _pair_event(scene, tracer, edges[i], edges[j], src, rcv, var, planes, tri_plane,
                         k, c, air_db_per_m, min_amp, refl_amp, refl, adm_table, spherical,
                         geo=None if m_ else (Q1[n], Q2[n], float(SB[n])))
        if ev is not None:
            out.append(ev)
    return out


def _on_both_edges(edges, cand, pts, planes):
    """The stationary points of the candidate paths, for all of them at once (as _pair_path
    does for one): (mask of those whose two points fall on their finite edges, q1, q2,
    sin beta). Candidates reflected between the edges are kept for _pair_path."""
    n_pl = len(planes)
    i, j, p, s_, m_, r_ = cand.T
    A = np.array([e.a for e in edges])
    Bp = np.array([e.b for e in edges])
    E = np.array([e.e for e in edges])
    L = np.array([e.length for e in edges])
    sv = pts[np.where(s_ > 0, 2 + p, 0)]
    rv = pts[np.where(r_ > 0, 2 + n_pl + p, 1)]
    e = E[i]
    a1, a2, b2 = A[i], A[j], Bp[j]

    def perp(x):
        return x - e * np.einsum("ck,ck->c", x, e)[:, None]

    r1 = np.linalg.norm(perp(sv) - perp(a1), axis=1)
    ell = np.linalg.norm(perp(a1) - perp(a2), axis=1)
    r2 = np.linalg.norm(perp(a2) - perp(rv), axis=1)
    u = np.maximum(r1 + ell + r2, 1e-12)
    zs, zr = np.einsum("ck,ck->c", sv, e), np.einsum("ck,ck->c", rv, e)
    z1 = zs + (zr - zs) * r1 / u
    z2 = zs + (zr - zs) * (r1 + ell) / u
    e2v = (b2 - a2) / L[j][:, None]
    t1 = z1 - np.einsum("ck,ck->c", a1, e)
    t2 = (z2 - np.einsum("ck,ck->c", a2, e)) / np.einsum("ck,ck->c", e2v, e)
    m1, m2 = np.minimum(0.01, 0.05 * L[i]), np.minimum(0.01, 0.05 * L[j])
    ok = ((m1 < t1) & (t1 < L[i] - m1) & (m2 < t2) & (t2 < L[j] - m2)
          & (np.minimum(np.minimum(r1, ell), r2) >= 1e-6))
    q1 = a1 + e * t1[:, None]
    q2 = a2 + e2v * t2[:, None]
    return ok | (m_ > 0), q1, q2, u / np.hypot(u, zr - zs)


def _pair_event(scene, tracer, e1, e2, src, rcv, var, planes, tri_plane, k, c, air_db_per_m,
                min_amp, refl_amp, refl, adm_table, spherical, geo=None):
    """One path over the edge pair (e1, e2); var = (plane id, reflection before e1, between
    the edges, after e2) on that plane; geo = (q1, q2, sin beta) when already known. The ray
    tests come first: most candidates fail there."""
    pid, img_s, img_m, img_r = var
    pl = planes[pid] if pid is not None else None
    mir = (lambda p: _mirror_point(p, pl)) if pl is not None else (lambda p: p)
    sv = mir(src) if img_s else src
    rv_real = mir(rcv) if img_r else rcv
    rv = mir(rv_real) if img_m else rv_real          # in the frame unfolded at the middle
    if geo is None:
        res = _pair_path(e1, e2, sv, rv, _mirror_line(e2, pl) if img_m else None)
        if res is None:
            return None
        q1, q2u, sinb = res[:3]
    else:
        q1, q2u, sinb = geo
    q2 = mir(q2u) if img_m else q2u
    s1 = float(np.linalg.norm(sv - q1))
    s12 = float(np.linalg.norm(q2u - q1))
    s2 = float(np.linalg.norm(rv - q2u))
    if min(s1, s12, s2) < 1e-4:
        return None

    o1, _p1 = _edge_offset(e1, q1)
    o2, _p2 = _edge_offset(e2, q2)
    nrm = None
    if pl is not None:
        nrm = pl.normal * (1.0 if float(np.dot(pl.normal, src)) > pl.d else -1.0)
    bounces, pts = [], [np.asarray(q1, float).copy(), np.asarray(q2, float).copy()]
    mat = pl.material if pl is not None else 0

    def cross(a, b):
        den = float(np.dot(pl.normal, b - a))
        if abs(den) < 1e-12:
            return None, 0.0
        t = (pl.d - float(np.dot(pl.normal, a))) / den
        return (a + t * (b - a) if 0.0 < t < 1.0 else None), abs(den) / float(np.linalg.norm(b - a))

    # source side
    if img_s:
        P, cs = cross(sv, q1)
        if P is None or not _hits_patch(tracer, src, P, pid, tri_plane) \
                or not _leg_clear(tracer, P, o1, None, e1):
            return None
        bounces.append((mat, cs, s1, c) if spherical else (mat, cs))
        pts.insert(0, P)
        emit = P - src
    else:
        if not _leg_clear(tracer, src, o1, None, e1):
            return None
        emit = q1 - src
    # between the edges
    if img_m:
        P, cs = cross(q1, q2u)
        if P is None or not _on_patch(tracer, P, nrm, pid, tri_plane) \
                or not _leg_clear(tracer, P, o1, None, e1) \
                or not _leg_clear(tracer, P, o2, None, e2):
            return None
        bounces.append((mat, cs, s12, c) if spherical else (mat, cs))
        pts.insert(len(pts) - 1, P)
    elif not _leg_clear(tracer, o1, o2, e1, e2):
        return None
    # receiver side
    if img_r:
        P, cs = cross(q2, rv_real)
        if P is None or not _hits_patch(tracer, rcv, P, pid, tri_plane) \
                or not _leg_clear(tracer, P, o2, None, e2):
            return None
        bounces.append((mat, cs, s2, c) if spherical else (mat, cs))
        pts.append(P)
        arrive = P - rcv
    else:
        if not _leg_clear(tracer, rcv, o2, None, e2):
            return None
        arrive = q2 - rcv

    d12 = q2u - q1
    d21 = (mir(q1) - q2) if img_m else (q1 - q2)
    phi10, _ = _angle_in_wedge(sv - q1, e1)
    phi12, _ = _angle_in_wedge(d12, e1)
    phi21, _ = _angle_in_wedge(d21, e2)
    phi2, _ = _angle_in_wedge(rv_real - q2, e2)
    if None in (phi10, phi12, phi21, phi2):
        return None
    eps_a = 1e-4
    if not (eps_a < phi10 < e1.theta - eps_a and eps_a < phi2 < e2.theta - eps_a):
        return None
    if _along_sheet(phi12, e1) or _along_sheet(phi21, e2):
        return None
    phi12, on1 = _face_snap(phi12, e1.theta)
    phi21, on2 = _face_snap(phi21, e2.theta)
    if phi12 > e1.theta or phi21 > e2.theta:
        return None

    L1 = s1 * s12 / (s1 + s12) * sinb * sinb
    L2 = s12 * s2 / (s12 + s2) * sinb * sinb
    w = float(np.sqrt(s1 * s2 / ((s1 + s12) * (s12 + s2))))
    R1 = R2 = (None, None)
    if refl_amp is not None:
        nm = len(refl_amp) - 1
        R1 = (refl_amp[min(e1.mat0, nm)], refl_amp[min(e1.mat1, nm)])
        R2 = (refl_amp[min(e2.mat0, nm)], refl_amp[min(e2.mat1, nm)])
    half = on1 and on2
    wedge = EdgePairWedge(first=(phi12, phi10, e1.n) + R1, second=(phi2, phi21, e2.n) + R2,
                          L1=L1, L2=L2, w=w, half=half, c=c, sinb=float(sinb),
                          between=bool(img_m))
    total = s1 + s12 + s2
    amps = np.abs(wedge.coefficient(k)) / np.sqrt(s1 * s12 * s2 * total)
    amps = amps * np.sqrt(air_energy_factor(total, air_db_per_m))
    inc = None
    if bounces:
        if adm_table is not None:
            from .reflection import band_R_mag
            if spherical:
                from .reflection import incoherent_energy
                inc = incoherent_energy(bounces, adm_table)
                if inc is not None:
                    inc = inc * amps ** 2
            amps = amps * band_R_mag(bounces, adm_table)
        else:
            amps = amps * refl[mat] ** len(bounces)
    if float(amps.max()) < min_amp:
        return None
    return AcousticEvent(time=total / c, amps=amps.astype(np.float64),
                         direction=arrive / max(float(np.linalg.norm(arrive)), 1e-9),
                         order=2 + len(bounces), kind="diffracted",
                         emit_dir=emit / max(float(np.linalg.norm(emit)), 1e-9),
                         bounces=(bounces if (bounces and adm_table is not None) else None),
                         points=pts, exact=bool(spherical and (adm_table is not None
                                                               or not bounces)),
                         wedge=wedge, incoherent=inc)
