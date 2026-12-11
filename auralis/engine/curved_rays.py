"""Sound rays in a linear sound speed profile over a flat ground: circular arcs and eigenrays."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .ground import spherical_reflection

_NP_PER_DB = np.log(10.0) / 20.0


@dataclass
class Eigenray:
    """One ray from the source to the receiver.

    Angles are elevations in rad (positive upwards), at the source, at the receiver and at the
    ground. amplitude is the pressure magnitude of a unit source (1 at 1 m) from the ray tube
    alone, without ground or air loss. caustics counts the caustics the ray touched (each one
    turns the phase by a quarter period)."""
    bounces: int
    launch_angle: float
    arrival_angle: float
    grazing_angle: float
    travel_time: float
    length: float
    amplitude: float
    caustics: int
    bounce_ranges: tuple


class _Frame:
    """Coordinates where c = abs(g) y: every ray is a circle centred on the line y = 0."""

    def __init__(self, c0: float, g: float):
        self.g = abs(float(g))
        self.sig = 1.0 if g > 0.0 else -1.0       # +1 downward refraction, -1 upward
        self.yg = float(c0) / self.g

    def y(self, z):
        return self.yg + self.sig * np.asarray(z, dtype=np.float64)

    def z(self, y):
        return self.sig * (np.asarray(y, dtype=np.float64) - self.yg)


def _h(rho, y):
    return np.sqrt(np.maximum(rho * rho - y * y, 0.0))


def _seg_time(g, x1, y1, x2, y2):
    """Travel time along the circular ray between two points (hyperbolic distance / g)."""
    d2 = (x2 - x1) ** 2 + (y2 - y1) ** 2
    return float(np.arccosh(1.0 + d2 / (2.0 * y1 * y2))) / g


def _seg_len(rho, xc, x1, y1, x2, y2):
    a1 = np.arctan2(y1, x1 - xc)
    a2 = np.arctan2(y2, x2 - xc)
    return float(rho * abs(a2 - a1))


def _chain(fr: _Frame, theta_y: float, ys: float, n_max: int):
    """Circle chain of the ray leaving the source at elevation theta_y in the y frame.

    Returns the radius, the centres of the arcs and the ground hits."""
    xc1 = ys * np.tan(theta_y)
    rho = ys / np.cos(theta_y)
    hg = _h(rho, fr.yg)
    hits = []
    if fr.sig > 0.0:
        hits = [xc1 + (2 * k - 1) * hg for k in range(1, n_max + 1)]
    elif rho > fr.yg and xc1 > 0.0:
        hits = [xc1 - hg]
    centres = [xc1 + 2.0 * fr.sig * k * hg for k in range(len(hits) + 1)]
    return rho, centres, hits


def ray_heights(x, theta_s: float, zs: float, c0: float, gradient: float, n_max: int = 200,
                unfolded: bool = False):
    """Height of the ray launched at elevation theta_s (rad), at horizontal ranges x.

    NaN where the ray never gets, beyond its turning point in upward refraction. unfolded
    mirrors the ray below the ground after each bounce, which keeps it smooth across
    reflections."""
    fr = _Frame(c0, gradient)
    x = np.asarray(x, dtype=np.float64)
    ys = float(fr.y(zs))
    rho, centres, hits = _chain(fr, fr.sig * theta_s, ys, n_max)
    m = np.searchsorted(np.asarray(hits), x) if hits else np.zeros(x.shape, dtype=np.int64)
    xc = np.asarray(centres)[m]
    with np.errstate(invalid="ignore"):
        y = np.sqrt(rho * rho - (x - xc) ** 2)
    z = fr.z(y)
    if unfolded:
        z = np.where(m % 2 == 1, -z, z)
    return z


def _count_caustics(theta_s, zs, r, c0, g, n_bounce, samples=400):
    """Sign changes of d(height)/d(launch angle) along the unfolded ray tube."""
    x = np.linspace(r / samples, r, samples)
    d = 1e-7 * max(1.0, abs(theta_s))
    za = ray_heights(x, theta_s + d, zs, c0, g, n_bounce + 2, unfolded=True)
    zb = ray_heights(x, theta_s - d, zs, c0, g, n_bounce + 2, unfolded=True)
    j = za - zb
    j = j[np.isfinite(j) & (np.abs(j) > 1e-12 * np.abs(x).max())]
    return int(np.sum(np.diff(np.sign(j)) != 0))


def _straight(r, zs, zr, c0, max_bounces):
    out = []
    r1 = float(np.hypot(r, zr - zs))
    out.append(Eigenray(0, np.arctan2(zr - zs, r), np.arctan2(zr - zs, r), 0.0, r1 / c0, r1,
                        1.0 / r1, 0, ()))
    if max_bounces is None or max_bounces >= 1:
        r2 = float(np.hypot(r, zr + zs))
        psi = float(np.arctan2(zr + zs, r))
        out.append(Eigenray(1, -psi, psi, psi, r2 / c0, r2, 1.0 / r2, 0,
                            (r * zs / (zs + zr),)))
    return out


def _make_ray(fr, rho, xc1, n, s2, r, zs, zr, c0, g):
    ys, yr = float(fr.y(zs)), float(fr.y(zr))
    hs, hr, hg = _h(rho, ys), _h(rho, yr), _h(rho, fr.yg)
    s1 = 1.0 if xc1 >= 0.0 else -1.0
    hits = [xc1 + fr.sig * (2 * k - 1) * hg for k in range(1, n + 1)]
    xcl = xc1 + 2.0 * fr.sig * n * hg
    pts = [(0.0, ys)] + [(x, fr.yg) for x in hits] + [(r, yr)]
    ctr = [xc1 + 2.0 * fr.sig * k * hg for k in range(n + 1)]
    t = sum(_seg_time(fr.g, *pts[i], *pts[i + 1]) for i in range(len(pts) - 1))
    length = sum(_seg_len(rho, ctr[i], *pts[i], *pts[i + 1]) for i in range(len(pts) - 1))
    jac = rho * (s1 * hr + s2 * hs + (2.0 * fr.sig * n * hs * hr / hg if n else 0.0))
    amp = float(np.sqrt(ys * yr / (rho * r * abs(jac)))) if abs(jac) > 0.0 else np.inf
    th_s = fr.sig * float(np.arctan2(xc1, ys))
    th_r = fr.sig * float(np.arctan2(-(r - xcl), yr))
    psi = float(np.arccos(min(fr.yg / rho, 1.0))) if n else 0.0
    caus = _count_caustics(th_s, zs, r, c0, g, n)
    return Eigenray(n, th_s, th_r, psi, t, length, amp, caus, tuple(hits))


def eigenrays(r: float, zs: float, zr: float, c0: float, gradient: float,
              max_bounces: Optional[int] = None) -> List[Eigenray]:
    """All rays from a source at height zs to a receiver at height zr, at horizontal range r.

    The profile is c(z) = c0 + gradient z over a flat reflecting ground. In a linear profile
    the rays are arcs of circles centred where c would vanish (Salomons, Computational
    Atmospheric Acoustics, 2001; Attenborough, Li and Horoshenkov, Predicting Outdoor Sound,
    2007, ch. 11). The direct ray is the circle through both points, and reflected rays chain
    equal arcs at mirrored angles. In upward refraction (gradient < 0) there is at most one
    reflection, and no direct ray in the shadow zone. In downward refraction rays may bounce
    many times.

    Travel times are closed forms. Amplitudes come from the ray tube, with
    p^2 = c_r cos(theta_s) / (c_s r abs(dr/dtheta_s) sin(theta_r)) for a unit source. Rays at
    a caustic have infinite amplitude, since ray theory does not hold there."""
    r, zs, zr, c0, g = float(r), float(zs), float(zr), float(c0), float(gradient)
    if r <= 0.0 or zs < 0.0 or zr < 0.0:
        raise ValueError("range must be positive and heights above the ground")
    if g == 0.0:
        return _straight(r, zs, zr, c0, max_bounces)
    fr = _Frame(c0, g)
    ys, yr = float(fr.y(zs)), float(fr.y(zr))
    rays = []
    # Direct ray: the circle through both points with its centre on y = 0.
    xc = (r * r + yr * yr - ys * ys) / (2.0 * r)
    rho = float(np.hypot(xc, ys))
    top = rho if 0.0 < xc < r else max(ys, yr)
    if fr.sig > 0.0 or top <= fr.yg:
        s2 = 1.0 if r - xc >= 0.0 else -1.0
        rays.append(_make_ray(fr, rho, xc, 0, s2, r, zs, zr, c0, g))
    nmax = 1 if fr.sig < 0.0 else (10 ** 6 if max_bounces is None else int(max_bounces))
    if max_bounces is not None:
        nmax = min(nmax, int(max_bounces))
    lo = max(ys, yr) if fr.sig > 0.0 else fr.yg
    rho_grid = lo * (1.0 + np.geomspace(1e-12, 1e4, 6000))
    hs, hr, hg = _h(rho_grid, ys), _h(rho_grid, yr), _h(rho_grid, fr.yg)
    n = 1
    while n <= nmax:
        found = False
        combos = ((1.0, 1.0),) if fr.sig < 0.0 else ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0),
                                                      (-1.0, -1.0))
        for s1, s2 in combos:
            fun = s1 * hs + 2.0 * fr.sig * n * hg + s2 * hr - r
            idx = np.where(np.sign(fun[:-1]) * np.sign(fun[1:]) < 0.0)[0]
            for i in idx:
                a, b = rho_grid[i], rho_grid[i + 1]
                fa = fun[i]
                for _ in range(100):
                    m = 0.5 * (a + b)
                    fm = s1 * _h(m, ys) + 2.0 * fr.sig * n * _h(m, fr.yg) + s2 * _h(m, yr) - r
                    if np.sign(fm) == np.sign(fa):
                        a, fa = m, fm
                    else:
                        b = m
                    if b - a <= 1e-13 * b:
                        break
                rr = 0.5 * (a + b)
                rays.append(_make_ray(fr, rr, s1 * _h(rr, ys), n, s2, r, zs, zr, c0, g))
                found = True
        # With n bounces the shortest skip is 2 h(y_max). No root once n of them exceed r.
        if fr.sig > 0.0 and 2.0 * (n - 1) * _h(lo, fr.yg) > r:
            break
        if fr.sig < 0.0 and not found:
            break
        n += 1
    rays.sort(key=lambda e: e.travel_time)
    return rays


def pressure(rays: List[Eigenray], frequencies, ground=None, air_db_per_m=0.0,
             c0: float = 343.0, spherical: bool = True):
    """Complex pressure at the receiver of a unit point source (1/R in free field), summed
    over the eigenrays, in the engine convention exp(+j w t).

    Each bounce multiplies by the ground's reflection coefficient at the ray's grazing angle:
    the spherical-wave coefficient over the ray's whole length (spherical=True), or the
    plane-wave one. Each caustic turns the phase by a quarter period. ground is as in
    pe.ground_admittance. air_db_per_m is a number or one value per frequency."""
    from .pe import ground_admittance
    f = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    beta = ground_admittance(ground, f)
    air = np.broadcast_to(np.asarray(air_db_per_m, dtype=np.float64), f.shape) * _NP_PER_DB
    w = 2.0 * np.pi * f
    p = np.zeros(f.shape, dtype=np.complex128)
    for ray in rays:
        term = ray.amplitude * np.exp(-1j * w * ray.travel_time - air * ray.length)
        term = term * (1j ** ray.caustics)
        if ray.bounces:
            mu = float(np.sin(ray.grazing_angle))
            if spherical:
                q = spherical_reflection(f, beta, mu, ray.length, c0)
            else:
                q = (mu - beta) / (mu + beta)
            term = term * q ** ray.bounces
        p += term
    return p
