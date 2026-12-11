# -*- coding: utf-8 -*-
"""Air absorption (ISO 9613-1), speed of sound, and their use on impulse responses."""

from __future__ import annotations

import numpy as np

from .bands import CENTERS

_T0 = 293.15    # reference temperature (K)
_T01 = 273.16   # triple point of water (K)
_PR = 101.325   # reference static pressure (kPa)


def air_attenuation_db_per_m(
    frequencies=None,
    temperature_c: float = 20.0,
    humidity_percent: float = 50.0,
    pressure_kpa: float = 101.325,
) -> np.ndarray:
    """ISO 9613-1 attenuation coefficient in dB/m at the given frequencies in Hz.

    Band centres by default. Humidity is relative, in percent."""
    f = np.asarray(CENTERS if frequencies is None else frequencies, dtype=np.float64)
    T = float(temperature_c) + 273.15
    pa = float(pressure_kpa)
    hr = float(np.clip(humidity_percent, 0.0, 100.0))

    # Saturation vapour pressure ratio (ISO 9613-1, eq. B.3)
    C = -6.8346 * (_T01 / T) ** 1.261 + 4.6151
    psat_over_pr = 10.0 ** C
    # Molar concentration of water vapour (%)
    h = hr * psat_over_pr / (pa / _PR)

    # Relaxation frequencies of oxygen and nitrogen (eq. 3 & 4)
    fr_o = (pa / _PR) * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = (pa / _PR) * (T / _T0) ** -0.5 * (
        9.0 + 280.0 * h * np.exp(-4.170 * ((T / _T0) ** (-1.0 / 3.0) - 1.0))
    )

    f2 = f * f
    # Attenuation coefficient in dB/m (eq. 5)
    alpha = 8.686 * f2 * (
        1.84e-11 * (pa / _PR) ** -1.0 * (T / _T0) ** 0.5
        + (T / _T0) ** -2.5 * (
            0.01275 * np.exp(-2239.1 / T) / (fr_o + f2 / fr_o)
            + 0.1068 * np.exp(-3352.0 / T) / (fr_n + f2 / fr_n)
        )
    )
    return alpha


def air_energy_factor(distance_m, air_db_per_m) -> np.ndarray:
    """Energy attenuation factor per band over a straight path, 10 ** (-db_per_m * d / 10)."""
    d = np.asarray(distance_m, dtype=np.float64)
    k = (np.log(10.0) / 10.0) * np.asarray(air_db_per_m, dtype=np.float64)
    if d.ndim == 0:
        return np.exp(-k * float(d))
    return np.exp(-np.multiply.outer(d, k))


def speed_of_sound(temperature_c: float = 20.0) -> float:
    """Approximate speed of sound in air (m/s)."""
    return 331.3 + 0.606 * float(temperature_c)


_CRAMER = (331.5024, 0.603055, -0.000528, 51.471935, 0.1495874, -0.000782, -1.82e-7, 3.73e-8,
           -2.93e-10, -85.20931, -0.228525, 5.91e-5, -2.835149, -2.15e-13, 29.179762, 0.000486)


def speed_of_sound_cramer(temperature_c: float = 20.0, humidity_percent: float = 50.0,
                          pressure_kpa: float = 101.325, co2_fraction: float = 0.0004) -> float:
    """Speed of sound in humid air in m/s (Cramer, JASA 93, 1993).

    The water-vapour mole fraction uses Davis's saturation pressure and enhancement factor
    (1992). At 19.9 C and 40.1 % it gives 343.80 m/s, against 343.36 for the dry formula."""
    a = _CRAMER
    T = float(temperature_c)
    TK = T + 273.15
    p = float(pressure_kpa) * 1e3
    psv = np.exp(1.2378847e-5 * TK ** 2 - 1.9121316e-2 * TK + 33.93711047 - 6.3431645e3 / TK)
    f = 1.00062 + 3.14e-8 * p + 5.6e-7 * T ** 2
    xw = float(np.clip(humidity_percent, 0.0, 100.0)) / 100.0 * f * psv / p
    xc = float(co2_fraction)
    return float(a[0] + a[1] * T + a[2] * T ** 2 + (a[3] + a[4] * T + a[5] * T ** 2) * xw
                 + (a[6] + a[7] * T + a[8] * T ** 2) * p + (a[9] + a[10] * T + a[11] * T ** 2) * xc
                 + a[12] * xw ** 2 + a[13] * p ** 2 + a[14] * xc ** 2 + a[15] * xw * p * xc)


def config_speed_of_sound(cfg) -> float:
    """Speed of sound of a BakeConfig.

    Cramer's humid-air value when cfg.air_cramer is set (the default), else the dry
    331.3 + 0.606 T."""
    if getattr(cfg, "air_cramer", False):
        return speed_of_sound_cramer(cfg.temperature_c, getattr(cfg, "humidity_percent", 50.0))
    return speed_of_sound(cfg.temperature_c)


def apply_air_to_ir(ir, fs: int, speed_of_sound_ms: float, temperature_c: float = 20.0,
                    humidity_percent: float = 50.0, pressure_kpa: float = 101.325,
                    frame: int = 1024) -> np.ndarray:
    """Apply air absorption to an impulse response that has none, such as the wave band.

    Sound arriving at time t has travelled c t, so it is attenuated by
    10 ** (-a(f) c t / 20), with a(f) the ISO 9613-1 coefficient in dB/m. The zero-phase
    filter of time t is applied to Hann frames with 50 % overlap, whose sum is 1. The frames
    are added back with linear convolution, so nothing wraps around. Time 0 is the emission.
    ir is (n,) or (n, channels), and the same shape is returned."""
    x = np.asarray(ir, dtype=np.float64)
    one = x.ndim == 1
    x2 = x[:, None] if one else x
    n = x2.shape[0]
    N = int(frame)
    hop = N // 2
    n_fft = 2 * N
    f = np.fft.rfftfreq(n_fft, 1.0 / float(fs))
    a_db = air_attenuation_db_per_m(np.maximum(f, 1.0), temperature_c, humidity_percent,
                                    pressure_kpa)
    k_amp = (np.log(10.0) / 20.0) * a_db * float(speed_of_sound_ms)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N) / N)        # periodic Hann
    pad = 2 * N
    xp = np.zeros((n + 2 * pad, x2.shape[1]))
    xp[pad:pad + n] = x2
    yp = np.zeros_like(xp)
    # a frame covers padded samples [s, s + N), centred on original time (s + N/2 - pad) / fs
    for s in range(0, pad + n + 1, hop):
        seg = xp[s:s + N]
        if not seg.any():
            continue
        t = (s + N // 2 - pad) / float(fs)
        buf = np.zeros((n_fft, x2.shape[1]))
        buf[N // 2:N // 2 + N] = seg * w[:, None]
        spec = np.fft.rfft(buf, axis=0) * np.exp(-k_amp * max(t, 0.0))[:, None]
        out = np.fft.irfft(spec, n_fft, axis=0)
        lo = s - N // 2
        a0 = max(lo, 0)
        yp[a0:lo + n_fft] += out[a0 - lo:]
    y = yp[pad:pad + n]
    return y[:, 0] if one else y


#: Sub-bands per octave of the in-band air correction.
AIR_SUBBANDS_PER_OCTAVE = 12


def air_subbands(freqs, mask, center_hz: float, air_model: dict, t_max: float):
    """In-band air absorption of a late-tail noise band, as [(bins, amplitude rate 1/s), ...].

    The echogram carries the air absorption of the band centre only. Within the 8 kHz
    octave the absorption still changes about threefold. The bins near a band edge also
    belong to two synthesis bands with different decays, so the octave of a measured
    response decays at the pace of its slowest frequencies. Each twelfth octave of the band
    mask therefore gets exp(-(m(f) - m(fc)) c t / 2) on top of the band envelope.

    air_model holds temperature_c, humidity_percent, pressure_kpa, speed_of_sound and an
    optional tail_from_hz. With tail_from_hz, only the bins at or above it get their own
    decay, and the rest keeps the band envelope (one sub-band of rate 0). This serves the top
    band above its centre: the echogram has no band above 8 kHz, so that band would otherwise
    decay with the 8 kHz air up to Nyquist. Returns None when the correction stays below
    0.1 dB of energy over t_max, or when no bin reaches tail_from_hz."""
    freqs = np.asarray(freqs, dtype=np.float64)
    support = np.asarray(mask) > 0.0
    if not support.any():
        return None
    above = air_model.get("tail_from_hz")
    rest = None
    if above is not None:
        rest = support & (freqs < float(above))
        support = support & (freqs >= float(above))
        if not support.any():
            return None
    k = np.full(len(freqs), -10 ** 6, dtype=np.int64)
    pos = freqs > 0.0
    k[pos] = np.floor(AIR_SUBBANDS_PER_OCTAVE * np.log2(freqs[pos] / 1000.0)).astype(np.int64)
    ks = np.unique(k[support])
    fk = 1000.0 * 2.0 ** ((ks + 0.5) / AIR_SUBBANDS_PER_OCTAVE)
    db = air_attenuation_db_per_m(np.append(fk, center_hz), air_model["temperature_c"],
                                  air_model["humidity_percent"],
                                  air_model.get("pressure_kpa", 101.325))
    rate = 0.5 * (np.log(10.0) / 10.0) * (db[:-1] - db[-1]) * float(air_model["speed_of_sound"])
    if float(np.abs(rate).max()) * float(t_max) < 0.0115:      # 0.1 dB of energy at the end
        return None
    out = [(support & (k == kk), float(r)) for kk, r in zip(ks, rate)]
    if rest is not None and rest.any():
        out.insert(0, (rest, 0.0))
    return out


def event_air_db_per_s(freqs, air_model: dict):
    """Extra air absorption, in dB per second of travel, above air_model['events_above_hz'].

    An event carries the air absorption of its path at the band centres, and its spectrum is
    held flat above the top centre. Above it, each frequency loses a(f) - a(events_above_hz)
    more dB/m over the path c t, so the amplitude factor is 10 ** (-rate t / 20). Zero at and
    below events_above_hz. Returns None when the key is not set."""
    above = air_model.get("events_above_hz") if air_model is not None else None
    if above is None:
        return None
    f = np.asarray(freqs, dtype=np.float64)
    out = np.zeros(len(f))
    hi = f > float(above)
    if hi.any():
        db = air_attenuation_db_per_m(np.append(f[hi], float(above)), air_model["temperature_c"],
                                      air_model["humidity_percent"],
                                      air_model.get("pressure_kpa", 101.325))
        out[hi] = (db[:-1] - db[-1]) * float(air_model["speed_of_sound"])
    return out


def event_air_factor(rate_db_per_s, t: float):
    """Amplitude factor of event_air_db_per_s for an arrival at time t (emission at 0)."""
    if rate_db_per_s is None:
        return None
    return 10.0 ** (-np.asarray(rate_db_per_s) * max(float(t), 0.0) / 20.0)


def masked_noise(spec, nfft: int, n: int, fs: float, subbands=None):
    """Time signals (plain, with in-band air) of a masked noise spectrum.

    Inverse rFFT on the last axis, first n samples. Without subbands both are the same array."""
    if subbands is None:
        x = np.fft.irfft(spec, nfft, axis=-1)[..., :n]
        return x, x
    t = np.arange(n) / float(fs)
    plain = np.zeros(spec.shape[:-1] + (n,))
    air = np.zeros_like(plain)
    for sel, rate in subbands:
        x = np.fft.irfft(np.where(sel, spec, 0.0), nfft, axis=-1)[..., :n]
        plain += x
        air += x * np.exp(-rate * t)
    return plain, air
