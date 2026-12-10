# -*- coding: utf-8 -*-
"""Directional distribution of the late field from the tracer's moments: interaural coherence and ambisonic covariance."""

from __future__ import annotations

import numpy as np

from .bands import CENTERS
from .metrics import DIR_WINDOW_BINS
from .stochastic import moments4

MAX_DEGREE = 4          # harmonics known per bin: degrees 0, 1 (mean), 2 and 4 (moments)
N_COEF = (MAX_DEGREE + 1) ** 2


def sh_orthonormal(units, order: int = MAX_DEGREE):
    """Real orthonormal spherical harmonics (m, (order + 1)^2), ACN, of unit directions."""
    from .ir_synthesis import sh_sn3d
    y = sh_sn3d(units, order)
    deg = np.floor(np.sqrt(np.arange(y.shape[1]))).astype(int)
    return y * np.sqrt((2 * deg + 1) / (4.0 * np.pi))


def _fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    ph = np.pi * (1.0 + 5 ** 0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), z], axis=1)


_EVEN = None


def _even_map():
    """(25, 15) matrix: orthonormal harmonics of degree 0, 2 and 4 as combinations of the
    degree-4 monomials on the unit sphere (they span exactly these 15 harmonics)."""
    global _EVEN
    if _EVEN is None:
        u = _fibonacci(400)
        y = sh_orthonormal(u)
        deg = np.floor(np.sqrt(np.arange(N_COEF))).astype(int)
        even = (deg % 2) == 0
        a, *_ = np.linalg.lstsq(moments4(u), y[:, even], rcond=None)
        out = np.zeros((N_COEF, 15))
        out[even] = a.T
        _EVEN = out
    return _EVEN


def _smooth(x, win):
    k = np.ones(max(1, min(int(win), len(x))))
    if x.ndim == 1:
        return np.convolve(x, k, "same")
    return np.stack([np.convolve(x[:, i], k, "same") for i in range(x.shape[1])], axis=1)


def moment_coefficients(hist, dirs, dirs4, win: int = DIR_WINDOW_BINS):
    """Harmonic coefficients (n_bins, 25), orthonormal, ACN, world axes, of the arrival density
    of each bin, normalised to a unit integral.

    Degree 1 comes from the mean direction (dirs over the echogram's energy, as
    metrics.smoothed_directions), degrees 2 and 4 from the degree-4 moments over their own
    energy; degree 3 is unknown and set to zero. Each sum is smoothed over `win` bins first:
    the moments are linear in the deposits, so the smoothing does not bias them. A bin without
    energy is isotropic."""
    n_bins = hist.shape[1]
    coef = np.zeros((n_bins, N_COEF))
    coef[:, 0] = 1.0 / np.sqrt(4.0 * np.pi)
    es = _smooth(hist.sum(axis=0), win)
    if dirs is not None:
        ds = _smooth(np.asarray(dirs, dtype=np.float64), win)
        mean = np.where(es[:, None] > 1e-300, ds / np.maximum(es, 1e-300)[:, None], 0.0)
        # degree 1, ACN order (y, z, x)
        coef[:, 1:4] = np.sqrt(3.0 / (4.0 * np.pi)) * mean[:, [1, 2, 0]]
    m4 = _smooth(np.asarray(dirs4, dtype=np.float64), win)
    e4 = m4[:, :3].sum(axis=1) + 2.0 * m4[:, 9:12].sum(axis=1)     # |u|^4 = 1: the energy
    ok = e4 > 1e-300
    even = (m4[ok] / e4[ok, None]) @ _even_map().T
    deg = np.floor(np.sqrt(np.arange(N_COEF))).astype(int)
    sel = (deg == 2) | (deg == 4)
    coef[np.ix_(ok, sel)] = even[:, sel]
    return coef


def _legendre_cos(order, x):
    """g_l(x) = (1/2) int_{-1}^{1} P_l(mu) cos(x mu) dmu = (-1)^(l/2) j_l(x), even l <= order."""
    mu, wmu = np.polynomial.legendre.leggauss(64)
    out = {}
    for l in range(0, order + 1, 2):
        pl = np.polynomial.legendre.legval(mu, np.eye(l + 1)[l])
        out[l] = 0.5 * (np.cos(np.outer(np.atleast_1d(x), mu)) * pl * wmu).sum(axis=1)
    return out


def binaural_coherence(coef, basis, rho_iso, hrtf_set=None, speed_of_sound: float = 343.0):
    """Interaural coherence per band and bin (NB, n_bins) of a field of uncorrelated plane
    waves with the density of each bin (moment_coefficients).

    With a measured set: Re(S_LR) / sqrt(S_LL S_RR), each the band kernel of the set
    (HrtfSet.direction_kernels) integrated over the density. With the parametric head: two
    points 2 HEAD_RADIUS apart on the ear axis. An isotropic density gives back rho_iso, the
    diffuse-field coherence (to rounding with a measured set, exactly otherwise)."""
    from .hrtf import HEAD_RADIUS
    f, u, r = (np.asarray(v, dtype=np.float64) for v in basis)
    coef = np.asarray(coef, dtype=np.float64)
    rho_iso = np.asarray(rho_iso, dtype=np.float64)
    if hrtf_set is None:
        x = 2.0 * np.pi * np.asarray(CENTERS, dtype=np.float64) * 2.0 * HEAD_RADIUS \
            / speed_of_sound
        g = _legendre_cos(MAX_DEGREE, x)
        y_axis = sh_orthonormal(r[None, :])[0]
        deg = np.floor(np.sqrt(np.arange(N_COEF))).astype(int)
        delta = np.zeros((len(CENTERS), coef.shape[0]))
        for l in (2, 4):
            s = 4.0 * np.pi * (coef[:, deg == l] @ y_axis[deg == l])      # (n_bins,)
            delta += np.outer(g[l], s)
        return np.clip(rho_iso[:, None] + delta, -0.95, 0.95)
    kern, units, w = hrtf_set.direction_kernels()           # (3, M, NB), head frame
    world = units[:, :1] * f + units[:, 1:2] * (-r) + units[:, 2:3] * u
    proj = (4.0 * np.pi) * np.einsum("m,xmb,mj->xbj", w, kern, sh_orthonormal(world))
    val = np.einsum("xbj,tj->xbt", proj, coef)              # (3, NB, n_bins)
    good = (val[1] > 0.0) & (val[2] > 0.0)
    rho = np.where(good, val[0] / np.sqrt(np.where(good, val[1] * val[2], 1.0)),
                   rho_iso[:, None])
    return np.clip(rho, -0.999, 0.999)


_QUAD = None


def _quadrature():
    """Points and weights (sum 4 pi) exact for polynomials of degree <= 15 on the sphere."""
    global _QUAD
    if _QUAD is None:
        z, wz = np.polynomial.legendre.leggauss(8)
        ph = 2.0 * np.pi * np.arange(18) / 18
        zz, pp = np.meshgrid(z, ph, indexing="ij")
        rr = np.sqrt(1.0 - zz ** 2)
        pts = np.stack([rr * np.cos(pp), rr * np.sin(pp), zz], axis=-1).reshape(-1, 3)
        wts = (wz[:, None] * np.full(18, 2.0 * np.pi / 18)[None, :]).reshape(-1)
        _QUAD = (pts, wts)
    return _QUAD


def ambisonic_covariance(coef, order: int = 2):
    """Covariance (n_bins, n, n), n = (order + 1)^2 <= 9, of the SN3D channels of the late
    field: the integral of the density times the products of the harmonics. W's entry is 1.
    The density is the degree <= 4 expansion, exact for these products."""
    from .ir_synthesis import sh_sn3d
    order = min(int(order), 2)
    pts, wts = _quadrature()
    y = sh_sn3d(pts, order)                                  # (K, n)
    dens = np.asarray(coef, dtype=np.float64) @ sh_orthonormal(pts).T   # (n_bins, K)
    return np.einsum("tk,ki,kj->tij", dens * wts[None, :], y, y)


def conditional_mix(cov):
    """For a covariance whose first channel (W) is given: (b, L) with channel i = b_i W +
    sum_j L_ij z_j for unit independent noises z, (n_bins, n - 1) and (n_bins, n - 1, n - 1).
    L is the symmetric square root of the Schur complement, its negative eigenvalues (from the
    truncated expansion) set to zero."""
    b = cov[:, 1:, 0] / np.maximum(cov[:, :1, 0], 1e-30)
    s = cov[:, 1:, 1:] - b[:, :, None] * b[:, None, :] * cov[:, :1, :1]
    lam, v = np.linalg.eigh(0.5 * (s + np.swapaxes(s, 1, 2)))
    lam = np.sqrt(np.maximum(lam, 0.0))
    return b, np.einsum("tik,tk,tjk->tij", v, lam, v)
