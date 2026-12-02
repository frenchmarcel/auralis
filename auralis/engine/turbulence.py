"""Atmospheric turbulence outdoors: coherence loss between paths, scattering into shadow zones, time fluctuations."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .bands import CENTERS, N_BANDS, interp_band_gains

SPECTRA = ("gaussian", "von_karman")
# Strong scattering: the intensity becomes exponentially distributed, whose level has a
# standard deviation of 5.57 dB. The log-amplitude of the time fluctuations saturates there.
CHI_SATURATION = 5.57 / (20.0 / math.log(10.0))
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
_GL_X = 0.5 * (_GL_X + 1.0)           # nodes and weights on [0, 1]
_GL_W = 0.5 * _GL_W
_TOLD = set()
# The scattered floor of upward refraction starts at this multiple of the shadow-boundary range.
SHADOW_FLOOR_RANGE = 2.0


def _say(key, msg):
    if key not in _TOLD:
        _TOLD.add(key)
        print("[Auralis] " + msg, flush=True)


def _special():
    try:
        from scipy import special
    except ImportError as exc:               # pragma: no cover - scipy is a test dependency
        raise ImportError("the von Karman spectrum needs scipy (Bessel functions)") from exc
    return special


@dataclass
class Turbulence:
    """Statistics of the fluctuating index of refraction mu along a path.

    mu2: variance of its scalar part, from temperature: sigma_T^2 / (4 T0^2).
    mu2_wind: variance of the wind part, (sigma_u / c0)^2 with sigma_u the standard deviation of
    the wind component along the path. Its correlations are those of a solenoidal field.
    scale: the length of the spectrum, in m. Gaussian: L0 of the correlation exp(-r^2 / L0^2),
    the outer scale of Clifford and Lataitis. Von Karman: its length l_K.
    half_separation: halve the path separation, which Daigle found closer to measurements.
    cn2, cv2: structure parameters of the index (m^-2/3) and of the wind (m^4/3 s^-2) for the
    scattering into shadow zones. None: from mu2, mu2_wind and scale through the inertial range
    of a von Karman spectrum (C^2 = 1.91 sigma^2 scale^(-2/3)), whatever the spectrum above.
    shadow_floor: add the energy scattered into the shadow of a screen or of upward refraction.
    With the von Karman spectrum its cross-section stops growing at eddies larger than scale.
    ground_image_energy: energy reflection of the ground for the scattered paths (1: rigid).
    """
    mu2: float = 0.0
    mu2_wind: float = 0.0
    scale: float = 1.0
    spectrum: str = "gaussian"
    half_separation: bool = False
    cn2: Optional[float] = None
    cv2: Optional[float] = None
    shadow_floor: bool = False
    ground_image_energy: float = 1.0

    def __post_init__(self):
        self.spectrum = str(self.spectrum).strip().lower().replace("-", "_").replace(" ", "_")
        if self.spectrum not in SPECTRA:
            raise ValueError("turbulence spectrum must be one of %s" % (SPECTRA,))
        if self.mu2 < 0.0 or self.mu2_wind < 0.0:
            raise ValueError("turbulence variances must be >= 0")
        if not self.scale > 0.0:
            raise ValueError("turbulence scale must be positive")
        if not 0.0 <= self.ground_image_energy <= 1.0:
            raise ValueError("ground_image_energy must lie in [0, 1]")

    @property
    def mu2_total(self) -> float:
        return float(self.mu2 + self.mu2_wind)

    def integral_scale(self) -> float:
        """Integral length of the correlation along the path, L = int_0^inf B(r) dr / B(0)."""
        if self.spectrum == "gaussian":
            return self.scale * math.sqrt(math.pi) / 2.0
        return self.scale * math.sqrt(math.pi) * math.gamma(5.0 / 6.0) / math.gamma(1.0 / 3.0)

    def structure_parameters(self, c: float):
        """(C_n^2, C_v^2): given, or from the von Karman inertial range."""
        k = 2.0 ** (1.0 / 3.0) * (-math.gamma(-1.0 / 3.0)) / math.gamma(1.0 / 3.0)   # 1.9106
        lm = self.scale ** (-2.0 / 3.0)
        cn2 = self.cn2 if self.cn2 is not None else k * self.mu2 * lm
        cv2 = self.cv2 if self.cv2 is not None else k * self.mu2_wind * c * c * lm
        return float(cn2), float(cv2)


_KEYS = ("mu2", "mu2_wind", "scale", "spectrum", "half_separation", "cn2", "cv2",
         "shadow_floor", "ground_image_energy", "sigma_t", "sigma_wind")


def parse(spec, temperature_c: float = 20.0, c: float = 343.0) -> Turbulence:
    """BakeConfig.turbulence as a Turbulence. A dict may give sigma_t (K) and sigma_wind (m/s,
    the component along the path) instead of mu2 and mu2_wind."""
    if isinstance(spec, Turbulence):
        return spec
    if not isinstance(spec, dict):
        raise ValueError("turbulence must be a Turbulence or a dict")
    bad = set(spec) - set(_KEYS)
    if bad:
        raise ValueError("unknown turbulence keys %s (known: %s)" % (sorted(bad), _KEYS))
    kw = {k: spec[k] for k in _KEYS[:9] if k in spec}
    t0 = float(temperature_c) + 273.15
    if "sigma_t" in spec:
        kw["mu2"] = kw.get("mu2", 0.0) + float(spec["sigma_t"]) ** 2 / (4.0 * t0 * t0)
    if "sigma_wind" in spec:
        kw["mu2_wind"] = kw.get("mu2_wind", 0.0) + (float(spec["sigma_wind"]) / c) ** 2
    return Turbulence(**kw)


# ---------------------------------------------------------------------------
# Phase structure of two paths
# ---------------------------------------------------------------------------

def plane_correlation(x, spectrum: str, wind: bool = False):
    """Correlation of the phase of two parallel straight paths at a transverse separation
    d = x * scale: the line integrals of the index, normalised. Scalar Gaussian: exp(-x^2).
    Wind (solenoidal) Gaussian: (1 - x^2) exp(-x^2). Von Karman: through Bessel K functions."""
    x = np.abs(np.asarray(x, dtype=np.float64))
    if spectrum == "gaussian":
        e = np.exp(-x * x)
        return (1.0 - x * x) * e if wind else e
    sp = _special()
    xs = np.maximum(x, 1e-12)

    def xk(nu):                                # x^nu K_nu(x), its limit 2^(nu-1) Gamma(nu) at 0
        v = xs ** nu * sp.kv(nu, xs)
        return np.where(x < 1e-12, 2.0 ** (nu - 1.0) * math.gamma(nu), v)
    a = 3.0 / 5.0 - xk(5.0 / 6.0) / (2.0 ** (5.0 / 6.0) * math.gamma(11.0 / 6.0))
    if not wind:
        return 1.0 - a / (3.0 / 5.0)
    b = 3.0 / 11.0 - xk(11.0 / 6.0) / (2.0 ** (11.0 / 6.0) * math.gamma(17.0 / 6.0))
    return 1.0 - (a - b) / (18.0 / 55.0)


def spherical_correlation(h, scale: float, spectrum: str, wind: bool = False, shift=0.0):
    """Phase correlation of two paths from one point source that part linearly to a largest
    separation h (m) at the receiver end: the mean of plane_correlation over the path. shift:
    an extra transverse offset the same all along (frozen eddies carried by the wind).
    For the scalar Gaussian without shift this is Eq. 10.20 of Attenborough, Li and
    Horoshenkov, Predicting Outdoor Sound (2007): sqrt(pi)/2 (L0/h) erf(h/L0)."""
    h = np.asarray(h, dtype=np.float64)
    shift = np.asarray(shift, dtype=np.float64)
    if spectrum == "gaussian" and not np.any(shift):
        D = np.maximum(h / scale, 1e-12)
        erf = np.vectorize(math.erf)(D)
        rho = np.sqrt(np.pi) / (2.0 * D) * erf
        if wind:
            rho = np.sqrt(np.pi) / (4.0 * D) * erf + 0.5 * np.exp(-D * D)
        return np.where(h / scale < 1e-12, 1.0, rho)
    hb, sb = np.broadcast_arrays(h, shift)
    d = np.hypot(hb[..., None] * _GL_X, sb[..., None]) / scale
    return np.sum(plane_correlation(d, spectrum, wind) * _GL_W, axis=-1)


def a_factor(f, R: float, scale: float, c: float):
    """The coefficient A of Eq. 10.19: 0.5 when R > k L0^2 (half the fluctuation goes into the
    amplitude), 1.0 below."""
    k = 2.0 * np.pi * np.asarray(f, dtype=np.float64) / c
    return np.where(R > k * scale * scale, 0.5, 1.0)


def phase_variance(f, R: float, turb: Turbulence, c: float):
    """Variance of the phase along a path of length R, 2 k^2 R <mu^2> L (L the integral scale),
    without the coefficient A. It is Eq. 10.18 for a Gaussian spectrum (sqrt(pi) k^2 R L0)."""
    k = 2.0 * np.pi * np.asarray(f, dtype=np.float64) / c
    return 2.0 * k * k * float(R) * turb.mu2_total * turb.integral_scale()


def decorrelation(h, turb: Turbulence, shift=0.0):
    """1 - rho of two paths, the scalar and wind parts weighted by their variances."""
    tot = turb.mu2_total
    if tot <= 0.0:
        return np.zeros(np.broadcast(np.asarray(h), np.asarray(shift)).shape)
    out = 0.0
    if turb.mu2 > 0.0:
        out = out + turb.mu2 * (1.0 - spherical_correlation(h, turb.scale, turb.spectrum,
                                                            False, shift))
    if turb.mu2_wind > 0.0:
        out = out + turb.mu2_wind * (1.0 - spherical_correlation(h, turb.scale, turb.spectrum,
                                                                 True, shift))
    return out / tot


def coherence(f, R: float, h: float, turb: Turbulence, c: float):
    """Coherence factor T of the cross term of two paths, Eq. 10.17: exp(-sigma^2 (1 - rho)),
    with sigma^2 = A phase_variance. f in Hz, R the range, h the largest path separation (m,
    halved here if turb.half_separation)."""
    if turb.half_separation:
        h = 0.5 * h
    sig2 = a_factor(f, R, turb.scale, c) * phase_variance(f, R, turb, c)
    return np.exp(-sig2 * float(decorrelation(h, turb)))


def separation_two_path(hs: float, hr: float) -> float:
    """Largest separation of the direct and ground-reflected paths, Eq. 10.22:
    1/h = (1/hs + 1/hr) / 2."""
    return 2.0 * hs * hr / (hs + hr)


def mean_square_two_path(f, hs: float, hr: float, d: float, Q, T, c: float):
    """Mean-square pressure of a direct and a ground-reflected wave, Eq. 10.15 (unit source,
    1/R spreading): ``1/R1^2 + |Q|^2/R2^2 + 2 |Q|/(R1 R2) cos(k (R2 - R1) - theta) T``, with
    ``Q = |Q| exp(i theta)`` in the engine convention exp(+j w t) (the book's theta with the
    sign of its exp(-i w t))."""
    k = 2.0 * np.pi * np.asarray(f, dtype=np.float64) / c
    r1 = math.hypot(d, hs - hr)
    r2 = math.hypot(d, hs + hr)
    Q = np.asarray(Q, dtype=np.complex128)
    return (1.0 / r1 ** 2 + np.abs(Q) ** 2 / r2 ** 2
            + 2.0 * np.abs(Q) / (r1 * r2) * np.cos(k * (r2 - r1) - np.angle(Q)) * T)


def path_separation(p1, p2) -> float:
    """Largest distance between two polylines from the same source to the same receiver, at
    equal fractions of their lengths. Between vertices the distance is convex, so the vertices
    of both give the exact maximum. For a straight path and its ground reflection this is the
    height difference of Eq. 10.22."""
    def frac(p):
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        return s / max(s[-1], 1e-300)
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    fa, fb = frac(a), frac(b)
    u = np.union1d(fa, fb)
    pa = np.stack([np.interp(u, fa, a[:, i]) for i in range(3)], axis=1)
    pb = np.stack([np.interp(u, fb, b[:, i]) for i in range(3)], axis=1)
    return float(np.max(np.linalg.norm(pa - pb, axis=1)))


def _length(p) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


# ---------------------------------------------------------------------------
# Coherence in the bake
# ---------------------------------------------------------------------------

def _polyline(ev, src, rcv):
    pts = [np.asarray(src, dtype=np.float64)]
    for p in (getattr(ev, "points", None) or []):
        pts.append(np.asarray(p, dtype=np.float64))
    pts.append(np.asarray(rcv, dtype=np.float64))
    return np.array(pts)


def _times(spec, factor):
    def f(x):
        return spec(x) * factor(x)
    return f


def apply_coherence(events, turb: Turbulence, src, rcv, c: float) -> int:
    """Split every exact event other than the reference into a coherent part, scaled by the
    coherence factor T(f) against the reference path, and an incoherent part of energy
    (1 - T^2) times its own, stored per band in ev.turbulent and rendered as noise.

    The reference is the direct sound, or in its shadow the strongest exact event. Its
    partner's separation is the largest distance between the two polylines (source, bounce or
    edge points, receiver), so curved rays count as their chords. Between two events other
    than the reference the cross term is taken as T1 T2. The parabolic-equation event holds
    the direct and ground waves together and is left coherent. Returns the events changed."""
    if turb.mu2_total <= 0.0 or not events:
        return 0
    exact = [i for i, ev in enumerate(events) if getattr(ev, "exact", False)]
    if not exact:
        return 0
    ref = 0 if (events[0].kind == "direct" and float(np.max(events[0].amps)) > 0.0) else \
        max(exact, key=lambda i: float(np.sum(np.asarray(events[i].amps) ** 2)))
    ref_poly = _polyline(events[ref], src, rcv)
    R = float(np.linalg.norm(np.asarray(rcv, float) - np.asarray(src, float)))
    if any(events[i].kind == "pe" for i in exact):
        _say("pe", "turbulence: the parabolic-equation band holds the direct and ground waves "
             "together and stays coherent; the coherence loss acts on the ray part only")
    n = 0
    for i in exact:
        ev = events[i]
        if i == ref or ev.kind == "pe" or float(np.max(ev.amps)) <= 0.0:
            continue
        h = path_separation(ref_poly, _polyline(ev, src, rcv))
        if turb.half_separation:
            h = 0.5 * h
        sig = turb.mu2_total * 2.0 * turb.integral_scale() * R * float(decorrelation(h, turb))

        def T(f, sig=sig):
            f = np.asarray(f, dtype=np.float64)
            k = 2.0 * np.pi * f / c
            return np.exp(-a_factor(f, R, turb.scale, c) * k * k * sig)
        tc = T(CENTERS)
        old = np.asarray(ev.amps, dtype=np.float64)
        ev.amps = old * tc
        ev.turbulent = (1.0 - tc * tc) * old * old
        ev.spectrum = T if ev.spectrum is None else _times(ev.spectrum, T)
        n += 1
    return n


def incoherent_fir(band_energy, fs: float, seed: int, spread: float = 0.010):
    """FIR of the incoherent share of a path and the tap of its arrival: noise with the band
    energies interpolated in frequency, spread over `spread` s after the arrival (a short burst
    would stay coherent with the other paths over a narrow band and beat with them). Same
    layout as the diffuse share of a rough ground. Deterministic for a given seed."""
    pre = int(round(0.012 * fs))
    n_s = max(int(round(spread * fs)), 8)
    nfft = 1 << int(np.ceil(np.log2(4 * (pre + n_s))))
    fq = np.maximum(np.fft.rfftfreq(nfft, 1.0 / fs), 1.0)
    x = np.zeros(nfft)
    burst = np.random.default_rng(int(seed) & 0x7FFFFFFF).standard_normal(n_s) \
        * np.hanning(n_s + 2)[1:-1]
    x[pre:pre + n_s] = burst / np.sqrt(np.sum(burst ** 2))
    g = interp_band_gains(fq, np.sqrt(np.maximum(np.asarray(band_energy, float), 0.0)))
    h = np.fft.irfft(np.fft.rfft(x) * g, nfft)[:2 * pre + n_s]
    rise = pre // 2
    w = np.ones(len(h))
    w[:rise] = 0.5 - 0.5 * np.cos(np.pi * np.arange(rise) / rise)
    nt = len(h) // 5
    w[len(h) - nt:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(nt) / nt)
    return h * w, pre


# ---------------------------------------------------------------------------
# Scattering into shadow zones
# ---------------------------------------------------------------------------

def cross_section(theta, f, cn2: float, cv2: float, c: float, outer: Optional[float] = None):
    """Scattering cross-section per unit volume and solid angle (1/m) of a Kolmogorov
    turbulence, Eq. 10.30 of Predicting Outdoor Sound:
    1.52 k^(1/3) cos^2(theta) [0.13 C_n^2 + C_v^2 / (4 c^2) cos^2(theta/2)] (2 sin(theta/2))^(-11/3).
    outer: the length of a von Karman spectrum, whose eddies stop growing beyond it. The Bragg
    wavenumber q = 2 k sin(theta/2) then sees (q^2 + 1/outer^2)^(-11/6) instead of q^(-11/3),
    which bounds the forward lobe."""
    th = np.asarray(theta, dtype=np.float64)
    k = 2.0 * np.pi * np.asarray(f, dtype=np.float64) / c
    s = np.maximum(2.0 * np.sin(0.5 * th), 1e-6)
    out = 1.52 * k ** (1.0 / 3.0) * np.cos(th) ** 2 * \
        (0.13 * cn2 + cv2 / (4.0 * c * c) * np.cos(0.5 * th) ** 2) * s ** (-11.0 / 3.0)
    if outer is not None:
        out = out * (1.0 + 1.0 / (k * s * float(outer)) ** 2) ** (-11.0 / 6.0)
    return out


def _stretched(lo, hi, n, beta, centre=None):
    """Midpoint nodes and widths on [lo, hi], denser near `centre` (sinh map)."""
    centre = 0.5 * (lo + hi) if centre is None else centre
    a = math.asinh((lo - centre) / (hi - lo) * math.sinh(beta)) / beta
    b = math.asinh((hi - centre) / (hi - lo) * math.sinh(beta)) / beta
    e = np.linspace(a, b, n + 1)
    x = centre + (hi - lo) * np.sinh(beta * e) / math.sinh(beta)
    return 0.5 * (x[1:] + x[:-1]), np.diff(x)


def screen_visibility(x_e: float, z_e: float):
    """Visibility test of a thin screen across the whole width at x = x_e, top at height z_e:
    vis(origin, pts) for an origin (x, z) on either side; an image origin (negative z) stands
    for the path reflected by the ground, which must pass the screen and its mirror image."""
    def vis(ox, oz, px, pz):
        same = (px - x_e) * (ox - x_e) > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (x_e - ox) / (px - ox)
            zc = oz + t * (pz - oz)
        return same | (np.abs(zc) >= z_e)
    return vis


def refraction_visibility(c0: float, gradient: float):
    """Visibility in upward refraction (gradient < 0): beyond the range where the ray from the
    origin grazes the ground, only heights above that limiting ray are lit. Parabolic arcs of
    radius c0 / |g|. Image origins use the height of the real one."""
    rc = c0 / abs(gradient)

    def vis(ox, oz, rho, pz):
        xt = np.sqrt(2.0 * rc * abs(oz))
        return (rho <= xt) | (pz >= (rho - xt) ** 2 / (2.0 * rc))
    return vis


def scattered_floor(zs: float, zr: float, d: float, turb: Turbulence, c: float, air_db_per_m,
                    bin_dt: float, n_bins: int, screen=None, refraction=None,
                    n=(150, 110, 110), extent: float = 4.0, freqs=CENTERS, info=None):
    """Energy scattered by turbulence from a unit point source (free field 1/r^2) to a receiver,
    per band and time bin, and its mean arrival direction per bin.

    Single scattering in the common volume that both ends see (bistatic form):
    <p^2> = sum over source and image, receiver and image of int sigma(theta) / (r1^2 r2^2) dV,
    with the cross-section of Eq. 10.30, straight paths, air absorption over r1 + r2, and the
    ground taken with an energy reflection ground_image_energy for the paths that bounce on it.
    Source at (0, 0, zs), receiver at (d, 0, zr), ground z = 0. screen=(x_e, z_e) or
    refraction=(c0, gradient) decides the visibility; with neither, everything is lit and the
    result diverges near the direct line (forward scattering belongs to the coherence model).
    The volume spans `extent` times the range around the pair. info: a dict that receives the
    smallest scattering angle met ("theta_min_deg"). Small angles mean forward scattering near
    the edge of the lit zone, where single scattering overestimates (no extinction, and the
    Kolmogorov cross-section grows without bound).
    With the von Karman spectrum the cross-section has its outer length (cross_section).
    Returns (hist (len(freqs), n_bins), dirs (n_bins, 3) local energy-weighted directions)."""
    cn2, cv2 = turb.structure_parameters(c)
    air = np.asarray(air_db_per_m, dtype=np.float64) * (math.log(10.0) / 10.0)
    freqs = np.asarray(freqs, dtype=np.float64)
    L = extent * max(d, zs, zr, 1.0)
    xc = screen[0] if screen is not None else 0.5 * d
    xs, wx = _stretched(-L + 0.5 * d, L + 0.5 * d, n[0], 4.0, xc)
    ys, wy = _stretched(-L, L, n[1], 5.0, 0.0)
    zt = screen[1] if screen is not None else 0.0
    zz, wz = _stretched(0.0, L, n[2], 5.0, min(zt, 0.5 * L))
    Y, Z = np.meshgrid(ys, zz, indexing="ij")
    WYZ = np.outer(wy, wz)
    hist = np.zeros((len(freqs), n_bins))
    dirs = np.zeros((n_bins, 3))
    th_min = np.pi
    outer = turb.scale if turb.spectrum == "von_karman" else None
    k13 = (2.0 * np.pi * freqs / c) ** (1.0 / 3.0)
    ge = float(turb.ground_image_energy)
    vis = screen_visibility(*screen) if screen is not None else None
    rvis = refraction_visibility(*refraction) if refraction is not None else None
    ends_s = [(zs, 1.0)] + ([(-zs, ge)] if ge > 0.0 else [])
    ends_r = [(zr, 1.0)] + ([(-zr, ge)] if ge > 0.0 else [])
    for x, w_x in zip(xs, wx):
        dV = WYZ * w_x
        for oz, gs in ends_s:
            v1 = np.array([np.full_like(Y, x), Y, Z - oz])
            r1 = np.linalg.norm(v1, axis=0)
            if vis is not None:
                ok1 = vis(0.0, oz, x, Z)
            elif rvis is not None:
                ok1 = rvis(0.0, zs, np.hypot(x, Y), Z)
            else:
                ok1 = np.ones_like(Y, dtype=bool)
            for rz, gr in ends_r:
                v2 = np.array([np.full_like(Y, d - x), -Y, rz - Z])   # scatterer -> receiver end
                r2 = np.linalg.norm(v2, axis=0)
                if vis is not None:
                    ok = ok1 & vis(d, rz, x, Z)
                elif rvis is not None:
                    ok = ok1 & rvis(d, zr, np.hypot(d - x, Y), Z)
                else:
                    ok = ok1
                if not np.any(ok):
                    continue
                cth = np.sum(v1 * v2, axis=0) / np.maximum(r1 * r2, 1e-12)
                th = np.arccos(np.clip(cth, -1.0, 1.0))
                base = cross_section(th, 1.0, cn2, cv2, c) / (2.0 * np.pi / c) ** (1.0 / 3.0)
                e = np.where(ok, gs * gr * base * dV / np.maximum(r1 * r1 * r2 * r2, 1e-12), 0.0)
                path = r1 + r2
                kb = (path / c / bin_dt).astype(np.int64)
                m = ok & (kb < n_bins) & (e > 0.0)
                if not np.any(m):
                    continue
                em, pm, km = e[m], path[m], kb[m]
                th_min = min(th_min, float(np.min(th[m])))
                att = np.exp(-np.multiply.outer(air, pm))            # (bands, points)
                for b in range(len(freqs)):
                    w = em * att[b] * k13[b]
                    if outer is not None:
                        q = 2.0 * np.pi * freqs[b] / c * 2.0 * np.sin(0.5 * th[m])
                        w = w * (1.0 + 1.0 / (np.maximum(q, 1e-12) * outer) ** 2) ** (-11.0 / 6.0)
                    hist[b] += np.bincount(km, weights=w, minlength=n_bins)
                # arrival direction at the receiver: towards the scatterer, mirrored for the
                # receiver image (the path then comes up from the ground)
                u = -v2[:, m] / r2[m]
                if rz < 0.0:
                    u[2] = -u[2]
                for j in range(3):
                    dirs[:, j] += np.bincount(km, weights=em * u[j], minlength=n_bins)
    if info is not None:
        info["theta_min_deg"] = math.degrees(th_min)
    return hist, dirs


def add_shadow_floor(events, scene, tracer, turb: Turbulence, src, rcv, air, c: float,
                     weather_stats: dict, hist, dirs, bin_dt: float) -> dict:
    """Turbulent scattering into the shadow zone of one pair, added to the echogram: behind a
    screen when the direct sound is blocked and an edge diffracts, or beyond the shadow
    boundary of upward refraction. Nothing elsewhere. Returns stats."""
    from .refraction import _Frame, find_ground
    g = float(weather_stats.get("weather_gradient", 0.0))
    r_s = float(weather_stats.get("weather_shadow_range", 0.0))
    direct_dark = bool(events) and events[0].kind == "direct" and \
        float(np.max(events[0].amps)) <= 0.0
    rng = float(weather_stats.get("weather_range", 0.0))
    upward = g < 0.0 and r_s > 0.0 and rng > r_s
    if upward and rng < SHADOW_FLOOR_RANGE * r_s:
        _say(("near-boundary", round(rng / r_s, 2)), "turbulence: no scattered floor at %.1f times "
             "the shadow-boundary range (it starts at %.0f times): so close to the boundary the "
             "common volume reaches the direct line, where single scattering is not valid"
             % (rng / r_s, SHADOW_FLOOR_RANGE))
        return {}
    diffr = [ev for ev in events if ev.kind == "diffracted" and ev.points]
    if not upward and not (direct_dark and diffr):
        _say("not-shadow", "turbulence: a receiver outside any shadow zone gets no scattered "
             "floor (its level is set by the direct and reflected paths)")
        return {}
    try:
        ground = find_ground(scene, tracer, src, rcv)
    except ValueError as exc:
        _say(("no-ground", str(exc)), "turbulence: no scattered floor, it needs a flat ground "
             "(%s)" % exc)
        return {}
    fr = _Frame(ground, src, rcv)
    yv = np.cross(fr.n, fr.h)
    n_bins = hist.shape[1]
    if upward:
        h, dl = scattered_floor(fr.zs, fr.zr, fr.r, turb, c, air, bin_dt, n_bins,
                                refraction=(float(weather_stats.get("weather_c0", c)), g))
        kind = "refraction"
    else:
        best = max(diffr, key=lambda ev: float(np.sum(np.asarray(ev.amps) ** 2)))
        # the edge is the highest point of the path (others are ground bounces)
        p = max((np.asarray(q, dtype=np.float64) - fr.foot for q in best.points),
                key=lambda v: float(np.dot(v, fr.n)))
        x_e, z_e = float(np.dot(p, fr.h)), float(np.dot(p, fr.n))
        _say("screen-model", "turbulence: the scattered floor takes the blocking obstacle as a "
             "thin screen across the whole width, its top at the strongest diffracting edge")
        h, dl = scattered_floor(fr.zs, fr.zr, fr.r, turb, c, air, bin_dt, n_bins,
                                screen=(x_e, z_e))
        kind = "screen"
    hist += h
    _say(("floor", kind), "turbulence: scattered floor added (%s shadow)" % kind)
    if dirs is not None:
        dirs += dl[:, :1] * fr.h + dl[:, 1:2] * yv + dl[:, 2:3] * fr.n
    return {"turbulence_floor": 1.0 if kind == "screen" else 2.0,
            "turbulence_floor_energy": float(np.sum(h[3]))}


# ---------------------------------------------------------------------------
# Time fluctuations
# ---------------------------------------------------------------------------

@dataclass
class Fluctuations:
    """Seeded time series of the turbulent fluctuations of a set of paths.

    t: control times (s). delay: (paths, times) travel-time fluctuation of each path (s).
    gain: (times,) common amplitude factor exp(chi - sigma_chi^2), of unit mean energy.
    sigma_delay: (paths,) standard deviation of each delay. sigma_chi: log-amplitude std."""
    t: np.ndarray
    delay: np.ndarray
    gain: np.ndarray
    sigma_delay: np.ndarray
    sigma_chi: float


def fluctuation_series(paths: Sequence, turb: Turbulence, duration: float, c: float,
                       advection: float = 1.0, rate: float = 200.0, ref_hz: float = 1000.0,
                       seed: int = 0) -> Fluctuations:
    """Gaussian time series of the travel time of each path and of a common log-amplitude.

    The phase of a path is k times the line integral of the index of refraction, so its
    fluctuation is a travel-time fluctuation of variance A 2 R <mu^2> L / c^2, the same at
    every frequency (A of Eq. 10.19 at ref_hz). Frozen eddies carried across the paths at
    `advection` m/s give the time correlation: two paths at separation h and a time lag tau
    have the correlation of spherical_correlation(h, shift=advection * tau). At zero lag the
    ensemble mean of the cross term of two paths is then exactly the coherence factor of
    Eq. 10.17. The log-amplitude chi is common to all paths, so it leaves that factor intact:
    its variance is the share 1 - A of the phase variance at ref_hz (the diffraction regime
    splits it equally), capped at the saturation of strong scattering. Circulant embedding of
    the space-time covariance, so the statistics are exact on the sampled grid."""
    paths = [np.asarray(p, dtype=np.float64) for p in paths]
    n_p = len(paths)
    if n_p == 0:
        raise ValueError("fluctuation_series needs at least one path")
    if not advection > 0.0:
        raise ValueError("advection speed must be positive")
    n_t = int(np.ceil(duration * rate)) + 1
    n_f = 1 << int(np.ceil(np.log2(2 * n_t)))
    lag = np.minimum(np.arange(n_f), n_f - np.arange(n_f)) / rate
    R = np.array([_length(p) for p in paths])
    Rd = float(np.min(R))
    A = float(a_factor(ref_hz, Rd, turb.scale, c))
    L = turb.integral_scale()
    sig_tau = np.sqrt(A * 2.0 * R * turb.mu2_total * L) / c
    # correlation of every pair at every lag, then its spectrum (symmetric in lag)
    C = np.zeros((n_f, n_p, n_p))
    for i in range(n_p):
        for j in range(i, n_p):
            h = 0.0 if i == j else path_separation(paths[i], paths[j])
            if turb.half_separation:
                h = 0.5 * h
            rho = 1.0 - decorrelation(np.full(n_f, h), turb, advection * lag)
            C[:, i, j] = C[:, j, i] = rho
    S = np.fft.fft(C, axis=0).real                                # (n_f, n_p, n_p)
    w, V = np.linalg.eigh(S)
    if np.min(w) < -1e-6 * np.max(w):
        _say("embed", "turbulence: the circulant embedding of the time series was not positive "
             "(min %.2e of max %.2e); negative parts dropped" % (np.min(w), np.max(w)))
    Ak = V * np.sqrt(np.maximum(w, 0.0) / n_f)[:, None, :]
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    xi = rng.standard_normal((n_f, n_p)) + 1j * rng.standard_normal((n_f, n_p))
    Z = np.fft.fft(np.einsum("kij,kj->ki", Ak, xi), axis=0).real[:n_t]     # (n_t, n_p)
    delay = (Z * sig_tau[None, :]).T
    # common log-amplitude, correlated in time like the shortest path with itself
    sig_chi = min(math.sqrt(max(1.0 - A, 0.0) * float(phase_variance(ref_hz, Rd, turb, c))),
                  CHI_SATURATION)
    if sig_chi >= CHI_SATURATION:
        _say("chi-sat", "turbulence: the level fluctuation is saturated (strong scattering, "
             "5.6 dB standard deviation)")
    i0 = int(np.argmin(R))
    s = np.fft.fft(C[:, i0, i0]).real
    zc = np.fft.fft(np.sqrt(np.maximum(s, 0.0) / n_f)
                    * (rng.standard_normal(n_f) + 1j * rng.standard_normal(n_f))).real[:n_t]
    chi = sig_chi * zc
    gain = np.exp(chi - sig_chi ** 2)
    return Fluctuations(t=np.arange(n_t) / rate, delay=delay, gain=gain, sigma_delay=sig_tau,
                        sigma_chi=sig_chi)


def event_paths(events, src, rcv) -> List[np.ndarray]:
    """Polylines of events (source, bounce or edge points, receiver) for fluctuation_series."""
    return [_polyline(ev, src, rcv) for ev in events]


def render_fluctuating(dry, fs: int, events, adm_table, fl: Fluctuations, tail=None,
                       seed: int = 0):
    """Mono render of a dry signal through the deterministic events of a static bake, each one
    read through a variable delay line that follows its fluctuating travel time, all scaled by
    the common gain. tail: an IR of the late field added unmodulated. Events must not carry the
    mean coherence loss (BakeConfig.turbulence off): the fluctuations produce it."""
    from .ir_synthesis import synthesize_mono
    from .motion import _vdelay
    if any(getattr(ev, "turbulent", None) is not None for ev in events):
        _say("double", "turbulence: these events already carry the mean coherence loss; the "
             "time fluctuations would count it twice. Bake without BakeConfig.turbulence")
    dry = np.asarray(dry, dtype=np.float64)
    if len(events) != fl.delay.shape[0]:
        raise ValueError("one fluctuating path per event (%d events, %d paths)"
                         % (len(events), fl.delay.shape[0]))
    nb = int(np.ceil((max(ev.time for ev in events) + 0.5) / 1e-3)) + 1
    hist0 = np.zeros((N_BANDS, nb))
    irs = [synthesize_mono([ev], hist0, 1e-3, fs, seed=seed, adm_table=adm_table)
           for ev in events]
    n_ir = max(len(h) for h in irs)
    n = len(dry) + n_ir + int(0.1 * fs)
    t = np.arange(n) / fs
    g = np.interp(t, fl.t, fl.gain, right=fl.gain[-1])
    out = np.zeros(n)
    nf = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.rfft(dry, nf)
    for i, h in enumerate(irs):
        if not np.any(h):
            continue
        y = np.fft.irfft(X * np.fft.rfft(h, nf), nf)[:n]
        d = np.interp(t, fl.t, fl.delay[i], right=fl.delay[i, -1]) * fs
        out += _vdelay(y, d)
    out *= g
    if tail is not None:
        tail = np.asarray(tail, dtype=np.float64)
        out += np.fft.irfft(X * np.fft.rfft(tail, nf), nf)[:n]
    return out
