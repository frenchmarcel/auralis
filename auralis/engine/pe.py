"""Green's function parabolic equation for long-range sound in a refracting atmosphere."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import warnings

import numpy as np

from . import poromat
from .ground import ground_spec
from .weather import SoundSpeedProfile, homogeneous

_NP_PER_DB = np.log(10.0) / 20.0
_POLE_DECAYS = 10.0
_MAX_FFT = 1 << 22


def ground_admittance(ground, f):
    """Normalised admittance beta = rho c / Zs of a locally reacting ground at frequencies f,
    engine convention exp(+j w t).

    ground: None or "rigid"; a Nord2000 class letter or an effective flow resistivity
    (Pa.s/m2, Delany-Bazley on a semi-infinite ground); a material spec dict (poromat); a
    complex admittance; or a callable of f."""
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    if ground is None or (isinstance(ground, str) and ground.strip().lower() == "rigid"):
        return np.zeros(f.shape, dtype=np.complex128)
    if callable(ground):
        return np.broadcast_to(np.asarray(ground(f), dtype=np.complex128), f.shape).copy()
    if isinstance(ground, (complex, np.complexfloating)):
        return np.full(f.shape, complex(ground), dtype=np.complex128)
    if isinstance(ground, dict):
        spec = poromat.normalize_spec(ground)
    else:
        spec = ground_spec(ground)
    return poromat.gamma_normal(spec, f)


def _fast_len(n: int) -> int:
    """Smallest 2^a 3^b 5^c >= n."""
    best = 1 << max(0, int(np.ceil(np.log2(max(n, 1)))))
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


def _interp_weights(heights, dz: float, n: int):
    """Four-point Lagrange weights of the grid z_j = j dz for each height (exact on nodes)."""
    idx = np.zeros((len(heights), 4), dtype=np.int64)
    wts = np.zeros((len(heights), 4))
    for i, h in enumerate(heights):
        t = h / dz
        j = int(np.floor(t + 1e-9))
        if abs(t - round(t)) < 1e-9:
            idx[i] = [int(round(t))] * 4
            wts[i] = [1.0, 0.0, 0.0, 0.0]
            continue
        j0 = min(max(j - 1, 0), n - 4)
        nodes = np.arange(j0, j0 + 4)
        for a in range(4):
            others = [b for b in range(4) if b != a]
            wts[i, a] = np.prod([(t - nodes[b]) / (nodes[a] - nodes[b]) for b in others])
        idx[i] = nodes
    return idx, wts


@dataclass
class PEResult:
    """Pressure of a unit point source (1/R in free field), engine convention exp(+j w t), at
    each range (axis 0) and height (axis 1)."""
    frequency: float
    source_height: float
    ranges: np.ndarray
    heights: np.ndarray
    pressure: np.ndarray
    c_ref: float

    def distance(self):
        """Straight source-receiver distance for each (range, height)."""
        return np.hypot(self.ranges[:, None], self.heights[None, :] - self.source_height)

    def level_re_free_field(self):
        """Level relative to the free field of a uniform still atmosphere, dB."""
        return 20.0 * np.log10(np.maximum(np.abs(self.pressure) * self.distance(), 1e-300))

    def level_re_1m(self):
        """Level relative to the free field at 1 m from the source, dB (the negative of the
        transmission loss)."""
        return 20.0 * np.log10(np.maximum(np.abs(self.pressure), 1e-300))


def gfpe(frequency: float, source_height: float, max_range: float, heights,
         profile: Optional[SoundSpeedProfile] = None, ground=None, *,
         air_db_per_m: float = 0.0, c_ref: Optional[float] = None,
         dz: Optional[float] = None, dr: Optional[float] = None, z_top: Optional[float] = None,
         layer_wavelengths: float = 50.0, layer_strength: float = 1.0,
         starter: str = "wide", screen: str = "linear",
         record_every: int = 1) -> PEResult:
    """Sound field of a point source above a flat, locally reacting ground in a vertically
    stratified atmosphere, by the Green's function parabolic equation.

    Two-dimensional in range and height, one frequency, axisymmetric about the source. Each
    range step propagates the field exactly in a uniform atmosphere above the impedance plane
    (direct and reflected plane waves through FFTs, plus the surface wave pole), then applies
    the sound speed profile as a phase screen, split half before and half after (Gilbert and Di,
    "A fast Green's function method for one-way sound propagation in the atmosphere", JASA 94,
    1993; Salomons, "Computational Atmospheric Acoustics", Kluwer, 2001). The homogeneous step
    is exact at all angles. The phase screen holds for angles within about 30 degrees of the
    horizontal. screen="linear" advances each height by k(z) - k_a, exact for a wave that runs
    horizontally there (turning points); "quadratic" uses (k^2 - k_a^2) / (2 k_a), the
    classical form, which drifts when the sound speed changes by tens of percent.

    frequency (Hz); source_height (m); max_range (m); heights: output heights (m), the first
    one lies on the grid exactly. profile: effective sound speed (uniform 343 m/s by default).
    ground: see ground_admittance. air_db_per_m: atmospheric absorption. c_ref: reference
    sound speed (the ground value by default). dz, dr: grid steps (lambda / 10 and 5 lambda by
    default). z_top: height where the absorbing layer starts (default: 30 wavelengths, at
    least 200 m and three times the highest point); the layer is layer_wavelengths thick and
    adds up to layer_strength Np/m of loss, growing as the square of the depth into it.
    starter: "wide" (Salomons' wide-angle Gaussian) or "gaussian"; both add an image source
    with the normal-incidence plane-wave reflection factor, which is off when the source is
    within a fraction of a wavelength of a soft ground (0.4 dB over snow at 100 Hz with the
    source at 1 m, 0.06 dB at 2 m). Results hold from about three wavelengths of range.
    record_every: keep every n-th range step (the last one is always kept)."""
    f = float(frequency)
    zs = float(source_height)
    prof = profile if profile is not None else homogeneous(343.0)
    heights = np.atleast_1d(np.asarray(heights, dtype=np.float64))
    if np.any(heights < 0.0) or zs < 0.0:
        raise ValueError("heights must be above the ground")
    cr = float(c_ref) if c_ref is not None else prof.c0
    lam = cr / f
    ka = 2.0 * np.pi * f / cr
    w = 2.0 * np.pi * f

    dz0 = float(dz) if dz is not None else lam / 10.0
    h0 = float(heights[0])
    dz = h0 / np.ceil(h0 / dz0 - 1e-9) if h0 > 0.0 else dz0
    top = float(z_top) if z_top is not None else max(200.0, 30.0 * lam,
                                                     3.0 * max(zs, float(heights.max())))
    if heights.max() >= top or zs >= top:
        raise ValueError("z_top must lie above the source and every output height")
    depth = float(layer_wavelengths) * lam
    n = int(np.ceil((top + depth) / dz)) + 1
    z = np.arange(n) * dz
    # ground, in the exp(-i w t) convention of the literature
    beta = complex(np.conj(ground_admittance(ground, f)[0]))
    bs = ka * beta
    # The reflected wave carries the kernel 2 i b exp(-i b z) of the pole of R(k_z); the FFT
    # period must outlast its decay, or it wraps around (a nearly rigid ground at low
    # frequency decays over kilometres).
    period = 2.0 * n
    if beta != 0.0:
        period = max(period, _POLE_DECAYS / max(abs(bs.imag), 1e-300) / dz)
    if period > _MAX_FFT:
        warnings.warn("gfpe: the ground pole needs an FFT of %.3g points, capped at %d: "
                      "expect errors near grazing" % (period, _MAX_FFT), RuntimeWarning)
        period = _MAX_FFT
    m = _fast_len(int(np.ceil(period)))

    nsteps = max(1, int(np.ceil(float(max_range) / (float(dr) if dr is not None else 5.0 * lam))))
    dr = float(max_range) / nsteps

    # medium: k(z) with air absorption and the absorbing layer as imaginary parts
    alpha = float(air_db_per_m) * _NP_PER_DB
    absorb = np.where(z > top, float(layer_strength) * ((z - top) / depth) ** 2, 0.0)
    cz = prof(z)
    if not np.all(np.isfinite(cz)) or np.any(cz <= 0.0):
        raise ValueError("the sound speed profile must stay positive up to z_top + the layer "
                         "(%.0f m)" % z[-1])
    k = w / cz + 1j * (alpha + absorb)
    if screen == "quadratic":
        dk = (k * k - ka * ka) / (2.0 * ka)
    elif screen == "linear":
        dk = k - ka
    else:
        raise ValueError("screen must be 'quadratic' or 'linear'")
    half = np.exp(1j * 0.5 * dr * dk)

    kz = 2.0 * np.pi * np.fft.fftfreq(m, dz)
    prop = np.exp(1j * dr * (np.sqrt(ka * ka - kz * kz + 0j) - ka))
    if beta == 0.0:
        refl = np.ones(m, dtype=np.complex128)
    else:
        refl = (kz - ka * beta) / (kz + ka * beta)
    wq = np.full(n, dz)
    wq[0] = 0.5 * dz                 # trapezoidal rule from the ground
    # Euler-Maclaurin end correction of the trapezoidal transforms: the field obeys
    # psi'(0) = -i b psi(0), so the h^2 / 12 term is known. Without it the error grows with
    # the number of range steps over an impedance ground. Kept to |k_z| < 2 k_a, where the
    # series holds; the evanescent rest dies out anyway.
    em = -(1j * dz * dz / 12.0) * ((kz + bs) + refl * (bs - kz))
    em[np.abs(kz) > 2.0 * ka] = 0.0
    em_b = -(1j * dz * dz / 6.0) * bs
    surface = bool(bs.imag < 0.0)
    if surface:
        e_b = np.exp(-1j * bs * z)
        prop_b = np.exp(1j * dr * (np.sqrt(ka * ka - bs * bs) - ka))

    # starter
    def gauss(u):
        if starter == "gaussian":
            return np.sqrt(1j * ka) * np.exp(-0.5 * (ka * u) ** 2)
        if starter == "wide":
            return np.sqrt(1j * ka) * (1.3717 - 0.3701 * (ka * u) ** 2) * np.exp(-(ka * u) ** 2 / 3.0)
        raise ValueError("starter must be 'wide' or 'gaussian'")

    r0 = (1.0 - beta) / (1.0 + beta)
    psi = (gauss(z - zs) + r0 * gauss(z + zs)) * half

    idx, wts = _interp_weights(heights, dz, n)
    rec = max(1, int(record_every))
    keep = np.zeros(nsteps + 1, dtype=np.int64) - 1
    steps = [s for s in range(1, nsteps + 1) if s % rec == 0 or s == nsteps]
    keep[steps] = np.arange(len(steps))
    out = np.zeros((len(steps), len(heights)), dtype=np.complex128)
    ranges = np.array(steps, dtype=np.float64) * dr
    buf = np.zeros(m, dtype=np.complex128)
    rev = (-np.arange(m)) % m
    for step in range(1, nsteps + 1):
        buf[:n] = psi * wq
        buf[n:] = 0.0
        spec = np.fft.fft(buf)
        p0 = psi[0]
        new = np.fft.ifft((spec + refl * spec[rev] + em * p0) * prop)[:n] / dz
        if surface:
            new += 2j * bs * (np.dot(buf[:n], e_b) + em_b * p0) * prop_b * e_b
        new *= half
        if keep[step] >= 0:
            r = step * dr
            val = np.sum(new[idx] * wts, axis=1)
            out[keep[step]] = np.conj(val * np.exp(1j * ka * r) / np.sqrt(r))
        psi = new * half
    return PEResult(f, zs, ranges, heights, out, cr)


def transfer_function(frequencies, source_height: float, receiver_range: float,
                      receiver_height: float, profile: Optional[SoundSpeedProfile] = None,
                      ground=None, air_db_per_m=0.0, **kw):
    """Pressure of a unit point source at one receiver for each frequency (engine convention,
    1/R in free field), by gfpe. air_db_per_m: a number or one value per frequency. Extra
    keywords go to gfpe; dr is adjusted so that the receiver range is a step end."""
    fr = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    air = np.broadcast_to(np.asarray(air_db_per_m, dtype=np.float64), fr.shape)
    out = np.zeros(fr.shape, dtype=np.complex128)
    for i, f in enumerate(fr):
        res = gfpe(f, source_height, receiver_range, [receiver_height], profile, ground,
                   air_db_per_m=float(air[i]), **kw)
        out[i] = res.pressure[-1, 0]
    return out
