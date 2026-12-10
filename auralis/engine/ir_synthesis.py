# -*- coding: utf-8 -*-
"""Impulse-response synthesis: deterministic events as fractional-delay
band FIRs (binaural or mono), stochastic echogram as a shaped noise tail."""

from __future__ import annotations

import numpy as np

from .air import air_subbands, event_air_db_per_s, event_air_factor, masked_noise
from .bands import CENTERS, band_masks, interp_band_gains, band_energy_fraction
from .reflection import event_reflection_spectrum, long_event_fir, scattered_event_fir
from .hrtf import (FIR_TAPS, NOISE_NORM_BINS, _FIR_NFFT, event_fir_pair, event_fir_stereo,
                   expected_power, late_tail_binaural, late_tail_stereo,
                   place_fir, receiver_basis)


def _n_samples(n_bins, bin_dt, fs):
    return int(np.ceil(n_bins * bin_dt * fs)) + FIR_TAPS + 8


def event_correction(ev, adm_table, freqs, fs, air_rate=None):
    """Reflection correction of an event: (band amplitudes for its short FIR, spectrum on
    the short FIR grid or None, long FIR and centre or None).

    An exact event (spherical-wave reflection, diffracted path with its complex UTD
    coefficient, or the direct sound beside them) moves its whole spectrum to the long FIR:
    its short FIR is then flat and carries only the direction (head, panning).
    air_rate: air.event_air_db_per_s on freqs (the air above the top band centre over the
    event's path), applied on the short FIR grid; None = off."""
    amps = np.asarray(ev.amps, dtype=np.float64)
    bounces = getattr(ev, "bounces", None)
    air = event_air_factor(air_rate, ev.time)
    if getattr(ev, "exact", False):
        return (np.ones_like(amps), air,
                long_event_fir(amps, bounces if adm_table is not None else None,
                               adm_table, fs, wedge=getattr(ev, "wedge", None),
                               spectrum=getattr(ev, "spectrum", None)))
    if adm_table is None or not bounces:
        return amps, air, None
    spec = event_reflection_spectrum(freqs, bounces, adm_table)
    return amps, (spec if air is None else spec * air), None


def air_fir(air_rate, t: float, fs):
    """Linear-phase FIR (FIR_TAPS, centre FIR_TAPS // 2) of the event air factor at time t,
    for the parts placed without a short FIR of their own; None when air_rate is None."""
    if air_rate is None:
        return None
    center = FIR_TAPS // 2
    h = np.fft.irfft(event_air_factor(air_rate, t), _FIR_NFFT)
    return np.roll(h, center)[:FIR_TAPS] * np.hanning(FIR_TAPS)


def scattered_part(ev, adm_table, fs, seed):
    """FIR and arrival tap of the diffuse share of a rough-ground event and of the share that
    turbulence takes from a coherent path, or None."""
    turb = getattr(ev, "turbulent", None)
    rough = (adm_table is not None and getattr(ev, "incoherent", None) is not None
             and ev.bounces)
    if turb is None and not rough:
        return None
    key = (int(seed) * 1000003 + int(round(ev.time * 1e6)) * 31 + int(ev.order)) & 0x7FFFFFFF
    out = None
    if rough:
        out = scattered_event_fir(ev.incoherent, ev.bounces, adm_table, fs, key)
    if turb is None:
        return out
    from .turbulence import incoherent_fir
    h, pre = incoherent_fir(turb, fs, key ^ 0x7B5C3A1)
    if out is None:
        return h, pre
    h0, p0 = out
    lead = max(pre, p0)
    n = max(len(h) - pre, len(h0) - p0) + lead
    acc = np.zeros(n)
    acc[lead - p0:lead - p0 + len(h0)] += h0
    acc[lead - pre:lead - pre + len(h)] += h
    return acc, lead


def lengthen(fir, extra):
    """Convolve an event FIR with its long correction; returns (fir, added centre)."""
    if extra is None:
        return fir, 0
    return np.convolve(fir, extra[0]), extra[1]


def _event_signs(events, seed):
    """Per-event +/-1 polarity: +1 for the direct path, order 1 and exact events (their
    phase is in their spectrum), random draw (seed-deterministic) beyond."""
    rng = np.random.default_rng((int(seed) ^ 0x5EED) & 0x7FFFFFFF)
    out = []
    for ev in events:
        keep = (getattr(ev, "kind", "") == "direct"
                or getattr(ev, "order", 99) <= 1 or getattr(ev, "exact", False))
        out.append(1.0 if keep else float(rng.choice((-1.0, 1.0))))
    return out


def synthesize_binaural(events, hist, dirs, bin_dt, fs, speed_of_sound,
                        forward=(0.0, 1.0, 0.0), up=(0.0, 0.0, 1.0),
                        seed: int = 0, normalize: bool = True,
                        adm_table=None, hrtf_set=None, match: str = "window",
                        air_model=None, late_coef=None):
    """Full binaural impulse response; returns (ir (n, 2), info). With
    normalize, peak at 0.985 and info['scale'] = applied factor. match: energy match of
    the late noise (hrtf.expected_power). late_coef: the late field's directional density per
    bin (late_field.moment_coefficients); its interaural coherence then follows the density
    instead of the diffuse field's."""
    nb, n_bins = hist.shape
    n = _n_samples(n_bins, bin_dt, fs)
    L = np.zeros(n)
    R = np.zeros(n)
    _f, _u, right = receiver_basis(forward, up)
    n_taps_ev = (FIR_TAPS if hrtf_set is None
                 else min(2 * int(hrtf_set.n_taps) + 1, 449))
    center = n_taps_ev // 2
    basis = (np.asarray(_f, dtype=np.float64),
             np.asarray(_u, dtype=np.float64),
             np.asarray(right, dtype=np.float64))

    _fir_freqs = np.fft.rfftfreq(_FIR_NFFT, 1.0 / fs)
    air_rate = event_air_db_per_s(_fir_freqs, air_model)
    sgn = _event_signs(events, seed)
    for ie, ev in enumerate(events):
        if float(np.max(ev.amps)) <= 0.0:
            continue
        amps, spec, extra = event_correction(ev, adm_table, _fir_freqs, fs, air_rate)
        firL, firR, dL, dR = event_fir_pair(amps, ev.direction, right,
                                            fs, speed_of_sound,
                                            n_taps=n_taps_ev, spec_mul=spec,
                                            hrtf_set=hrtf_set, basis=basis)
        firL, c2 = lengthen(firL, extra)
        firR, _c2 = lengthen(firR, extra)
        place_fir(L, sgn[ie] * firL, (ev.time + dL) * fs - center - c2)
        place_fir(R, sgn[ie] * firR, (ev.time + dR) * fs - center - c2)
        sc = scattered_part(ev, adm_table, fs, seed)
        if sc is not None:
            uL, uR, dL, dR = event_fir_pair(np.ones_like(amps), ev.direction, right, fs,
                                            speed_of_sound, n_taps=n_taps_ev,
                                            spec_mul=event_air_factor(air_rate, ev.time),
                                            hrtf_set=hrtf_set, basis=basis)
            place_fir(L, np.convolve(uL, sc[0]), (ev.time + dL) * fs - center - sc[1])
            place_fir(R, np.convolve(uR, sc[0]), (ev.time + dR) * fs - center - sc[1])

    rng = np.random.default_rng(seed)
    rho = None if hrtf_set is None else hrtf_set.band_coherence()
    rho_bins = None
    if late_coef is not None:
        from .hrtf import interaural_coherence
        from .late_field import binaural_coherence
        rho_bins = binaural_coherence(late_coef, basis,
                                      interaural_coherence(speed_of_sound) if rho is None
                                      else rho, hrtf_set, speed_of_sound)
    tL, tR = late_tail_binaural(hist, dirs, bin_dt, fs, n, right,
                                speed_of_sound, rng, rho=rho,
                                match=match, air_model=air_model, rho_bins=rho_bins)
    if hrtf_set is not None:
        # the events carry the full measured HRTFs; the diffuse tail gets the
        # set's diffuse-field colour and coherence
        dfl, dfr = hrtf_set.diffuse_field_firs()
        tL = np.convolve(tL, dfl)[:n]
        tR = np.convolve(tR, dfr)[:n]
    L += tL
    R += tR

    ir = np.stack([L, R], axis=1)
    scale = 1.0
    peak = float(np.abs(ir).max())
    if normalize and peak > 0.0:
        scale = 0.985 / peak
        ir *= scale
    return ir, {"scale": scale, "peak": peak, "n_samples": n}


def synthesize_stereo(events, hist, dirs, bin_dt, fs, speed_of_sound,
                      forward=(0.0, 1.0, 0.0), up=(0.0, 0.0, 1.0),
                      seed: int = 0, normalize: bool = False,
                      adm_table=None, base_deg: float = 30.0, match: str = "window",
                      air_model=None):
    """LOUDSPEAKER STEREO impulse response: constant-power amplitude
    panning (base +/-base_deg), no ITD. Returns (ir, info)."""
    nb, n_bins = hist.shape
    n = _n_samples(n_bins, bin_dt, fs)
    L = np.zeros(n)
    R = np.zeros(n)
    _f, _u, right = receiver_basis(forward, up)
    center = FIR_TAPS // 2
    _fir_freqs = np.fft.rfftfreq(_FIR_NFFT, 1.0 / fs)
    air_rate = event_air_db_per_s(_fir_freqs, air_model)

    sgn = _event_signs(events, seed)
    for ie, ev in enumerate(events):
        if float(np.max(ev.amps)) <= 0.0:
            continue
        amps, spec, extra = event_correction(ev, adm_table, _fir_freqs, fs, air_rate)
        fl, fr, _dl, _dr = event_fir_stereo(amps, ev.direction, right,
                                            fs, base_deg,
                                            spec_mul=spec)
        fl, c2 = lengthen(fl, extra)
        fr, _c2 = lengthen(fr, extra)
        place_fir(L, sgn[ie] * fl, ev.time * fs - center - c2)
        place_fir(R, sgn[ie] * fr, ev.time * fs - center - c2)
        sc = scattered_part(ev, adm_table, fs, seed)
        if sc is not None:
            ul, ur, _dl, _dr = event_fir_stereo(np.ones_like(amps), ev.direction, right, fs,
                                                base_deg,
                                                spec_mul=event_air_factor(air_rate, ev.time))
            place_fir(L, np.convolve(ul, sc[0]), ev.time * fs - center - sc[1])
            place_fir(R, np.convolve(ur, sc[0]), ev.time * fs - center - sc[1])

    rng = np.random.default_rng(seed)
    tL, tR = late_tail_stereo(hist, dirs, bin_dt, fs, n, right, base_deg,
                              rng, match=match, air_model=air_model)
    L += tL
    R += tR

    ir = np.stack([L, R], axis=1)
    scale = 1.0
    peak = float(np.abs(ir).max())
    if normalize and peak > 0.0:
        scale = 0.985 / peak
        ir *= scale
    return ir, {"scale": scale, "peak": peak, "n_samples": n}


def synthesize_mono(events, hist, bin_dt, fs, seed: int = 0,
                    normalize: bool = False,
                    adm_table=None, match: str = "window", air_model=None):
    """Omnidirectional IR (no head model). Handy for tests and metrics. match: energy match
    of the late noise (hrtf.expected_power). air_model: in-band air absorption of the late
    noise (air.air_subbands) and, with its events_above_hz, of the events above the top band
    centre (air.event_air_db_per_s); None = off."""
    nb, n_bins = hist.shape
    n = _n_samples(n_bins, bin_dt, fs)
    out = np.zeros(n)
    center = FIR_TAPS // 2
    freqs = np.fft.rfftfreq(_FIR_NFFT, 1.0 / fs)
    win = np.hanning(FIR_TAPS)
    air_rate = event_air_db_per_s(freqs, air_model)

    sgn = _event_signs(events, seed)
    for ie, ev in enumerate(events):
        if float(np.max(ev.amps)) <= 0.0:
            continue
        amps, spec, extra = event_correction(ev, adm_table, freqs, fs, air_rate)
        mag = interp_band_gains(freqs, amps)
        if spec is not None:
            mag = mag * spec
        h = np.fft.irfft(mag, _FIR_NFFT)
        h, c2 = lengthen(np.roll(h, center)[:FIR_TAPS] * win, extra)
        place_fir(out, sgn[ie] * h, ev.time * fs - center - c2)
        sc = scattered_part(ev, adm_table, fs, seed)
        if sc is not None:
            ha = air_fir(air_rate, ev.time, fs)
            if ha is None:
                place_fir(out, sc[0], ev.time * fs - sc[1])
            else:
                place_fir(out, np.convolve(ha, sc[0]), ev.time * fs - center - sc[1])

    rng = np.random.default_rng(seed)
    freqs_n = np.fft.rfftfreq(n, 1.0 / fs)
    masks = band_masks(freqs_n, fs)
    spb = bin_dt * fs
    edges = np.minimum((np.arange(n_bins + 1) * spb).astype(np.int64), n)
    centers = (np.arange(n_bins) + 0.5) * spb
    for b in range(nb):
        if hist[b].max() <= 0.0:
            continue
        x = rng.standard_normal(n)
        sub = (air_subbands(freqs_n, masks[b], CENTERS[b], air_model, n / fs)
               if air_model is not None else None)
        if sub is None:
            nx = np.fft.irfft(np.fft.rfft(x) * masks[b], n)
            nx_out = nx
        else:
            nx, nx_out = masked_noise(np.fft.rfft(x) * masks[b], n, n, fs, sub)
        p = nx * nx
        fac_b = float(band_energy_fraction(n, fs)[b])
        p_mean = expected_power(p, edges, match)
        gain = np.zeros(n_bins)
        for k in range(n_bins):
            a, bb = edges[k], edges[k + 1]
            if bb <= a:
                continue
            pk = float(p[a:bb].sum()) if p_mean is None else p_mean * (bb - a)
            if pk > 1e-30 and hist[b, k] > 0.0:
                gain[k] = np.sqrt(hist[b, k] * fac_b / pk)
        g = np.interp(np.arange(n), centers, gain,
                      left=gain[0] if n_bins else 0.0,
                      right=gain[-1] if n_bins else 0.0)
        out += nx_out * g

    if normalize:
        peak = float(np.abs(out).max())
        if peak > 0:
            out *= 0.985 / peak
    return out


def sh_sn3d(directions, order: int = 2):
    """Real spherical harmonics, ACN order, SN3D (AmbiX) for unit directions (m, 3)
    (x front, y left, z up): (m, (order + 1)^2)."""
    d = np.atleast_2d(np.asarray(directions, dtype=np.float64))
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    cols = [np.ones_like(x)]
    if order >= 1:
        cols += [y, z, x]
    if order >= 2:
        s3 = np.sqrt(3.0)
        cols += [s3 * x * y, s3 * y * z, 0.5 * (3.0 * z * z - 1.0), s3 * x * z,
                 0.5 * s3 * (x * x - y * y)]
    if order > MAX_AMBI_ORDER:
        raise ValueError("ambisonic order is limited to %d" % MAX_AMBI_ORDER)
    if order > 2:
        cols += _sh_sn3d_high(x, y, z, order)
    return np.stack(cols, axis=1)


MAX_AMBI_ORDER = 5
BASE_NOISE_ORDER = 2       # synthesize_ambisonic: degrees whose late noise does not depend on the order


def _sh_sn3d_high(x, y, z, order):
    """Columns of degrees 3..order (ACN, SN3D, no Condon-Shortley phase): N_lm Q_lm(z)
    Re/Im (x + i y)^|m|, with Q the associated Legendre function divided by
    (1 - z^2)^(|m|/2) (exact at the poles: no division)."""
    from math import factorial
    xy = x + 1j * y
    pw = [np.ones_like(xy)]
    for _m in range(order):
        pw.append(pw[-1] * xy)
    q = {}
    for m in range(order + 1):
        dfact = float(np.prod(np.arange(2 * m - 1, 0, -2))) if m > 0 else 1.0
        q[(m, m)] = np.full_like(z, dfact)
        if m + 1 <= order:
            q[(m + 1, m)] = z * (2 * m + 1) * q[(m, m)]
        for l in range(m + 2, order + 1):
            q[(l, m)] = ((2 * l - 1) * z * q[(l - 1, m)] - (l + m - 1) * q[(l - 2, m)]) / (l - m)
    cols = []
    for l in range(3, order + 1):
        for m in range(-l, l + 1):
            a = abs(m)
            nrm = np.sqrt((2.0 - (a == 0)) * factorial(l - a) / factorial(l + a))
            trig = pw[a].imag if m < 0 else pw[a].real
            cols.append(nrm * q[(l, a)] * trig)
    return cols


def _sh_degree(n_ch):
    return np.floor(np.sqrt(np.arange(n_ch))).astype(int)


def synthesize_ambisonic(events, hist, dirs, bin_dt, fs, order: int = 2,
                         seed: int = 0, adm_table=None, match: str = "window",
                         air_model=None, late_coef=None):
    """Ambisonic IR (n, (order+1)^2), ACN / SN3D, world axes.

    Events: their mono band FIR times the harmonics of their arrival direction.
    Late field, per bin: the fraction a = |mean direction| (smoothed over 21 bins,
    metrics.smoothed_directions) arrives as one plane wave from the mean direction.
    The rest is isotropic (each degree-l channel carries 1/(2l+1) of W's energy).
    W is energy-matched to the echogram over 41-bin windows (match 'window'), or in
    expectation only (match 'expected', hrtf.expected_power).
    air_model: in-band air absorption of the late noise (air.air_subbands) and, with its
    events_above_hz, of the events above the top band centre (air.event_air_db_per_s);
    None = off.
    late_coef: the late field's directional density per bin (late_field.moment_coefficients).
    W is then unchanged, and the channels of degrees 1 and 2 get the covariance of that
    density, with W and between themselves (late_field.ambisonic_covariance); higher degrees
    keep the plane wave plus isotropic rest."""
    nb, n_bins = hist.shape
    n = _n_samples(n_bins, bin_dt, fs)
    n_ch = (order + 1) ** 2
    out = np.zeros((n, n_ch))
    center = FIR_TAPS // 2
    freqs = np.fft.rfftfreq(_FIR_NFFT, 1.0 / fs)
    win = np.hanning(FIR_TAPS)
    air_rate = event_air_db_per_s(freqs, air_model)
    sgn = _event_signs(events, seed)
    for ie, ev in enumerate(events):
        if float(np.max(ev.amps)) <= 0.0:
            continue
        amps, spec, extra = event_correction(ev, adm_table, freqs, fs, air_rate)
        mag = interp_band_gains(freqs, amps)
        if spec is not None:
            mag = mag * spec
        h = np.fft.irfft(mag, _FIR_NFFT)
        h, c2 = lengthen(np.roll(h, center)[:FIR_TAPS] * win, extra)
        y = sh_sn3d(ev.direction, order)[0]
        sc = scattered_part(ev, adm_table, fs, seed)
        if sc is not None:
            ha = air_fir(air_rate, ev.time, fs)
            if ha is not None:
                sc = (np.convolve(ha, sc[0]), sc[1] + center)
        for ch in range(n_ch):
            if y[ch] != 0.0:
                place_fir(out[:, ch], sgn[ie] * y[ch] * h, ev.time * fs - center - c2)
                if sc is not None:
                    place_fir(out[:, ch], y[ch] * sc[0], ev.time * fs - sc[1])

    from .metrics import smoothed_directions
    a_bin, unit = smoothed_directions(hist, dirs)
    spb = bin_dt * fs
    sample_bin = np.clip((np.arange(n) / spb).astype(np.int64), 0, n_bins - 1)
    sa = np.sqrt(a_bin)[sample_bin]
    sd = np.sqrt(1.0 - a_bin)[sample_bin]
    y_pw = sh_sn3d(unit, order)[sample_bin]                       # (n, n_ch)
    diff_gain = 1.0 / np.sqrt(2.0 * _sh_degree(n_ch) + 1.0)
    n_aniso = 0
    if late_coef is not None and n_ch > 1:
        from .late_field import ambisonic_covariance, conditional_mix
        mix_b, mix_l = conditional_mix(ambisonic_covariance(late_coef, min(order, 2)))
        n_aniso = mix_b.shape[1]                  # channels 1 .. n_aniso
    rng = np.random.default_rng(seed)
    # above order 2, degrees 0-2 are drawn exactly as at order 2 and each higher degree
    # from a stream of its own: W (so the room parameters) and the lower degrees do not
    # change with the order, and an order-N response is the first (N + 1)^2 channels of
    # a higher one. One draw for all the channels gave another realisation per order:
    # up to 35 % on EDT and 3 dB on C50 at 125-250 Hz.
    n_lo = min(n_ch, (BASE_NOISE_ORDER + 1) ** 2)
    rng_hi = [np.random.default_rng(s) for s in
              np.random.SeedSequence(seed).spawn(max(order - BASE_NOISE_ORDER, 0))]
    # band noises drawn in the frequency domain at a power-of-two length, all the
    # channels of a band in one inverse FFT: the IR length can have large prime
    # factors, which makes FFTs at that length slow
    nfft = 1 << int(np.ceil(np.log2(n)))
    n_f = nfft // 2 + 1
    freqs_n = np.fft.rfftfreq(nfft, 1.0 / fs)
    masks = band_masks(freqs_n, fs)
    edges = np.minimum((np.arange(n_bins + 1) * spb).astype(np.int64), n)
    centers = (np.arange(n_bins) + 0.5) * spb
    fac = band_energy_fraction(n, fs)

    for b in range(nb):
        if hist[b].max() <= 0.0:
            continue
        sub = (air_subbands(freqs_n, masks[b], CENTERS[b], air_model, n / fs)
               if air_model is not None else None)
        spec = (rng.standard_normal((n_lo + 1, n_f))
                + 1j * rng.standard_normal((n_lo + 1, n_f))) * masks[b]
        pl, ai = masked_noise(spec, nfft, n, fs, sub)
        noises, noises_air = [pl], [ai]
        for deg, r_hi in enumerate(rng_hi, BASE_NOISE_ORDER + 1):
            spec = (r_hi.standard_normal((2 * deg + 1, n_f))
                    + 1j * r_hi.standard_normal((2 * deg + 1, n_f))) * masks[b]
            pl, ai = masked_noise(spec, nfft, n, fs, sub)
            noises.append(pl)
            noises_air.append(ai)
        noises = np.concatenate(noises) if len(noises) > 1 else noises[0]
        n_p, n_d = noises[0], noises[1]
        w = sa * n_p + sd * n_d
        if sub is not None:
            # the energy match above uses the band noise as drawn; the output carries the
            # in-band air decay on top of the matched envelope
            noises = np.concatenate(noises_air) if len(noises_air) > 1 else noises_air[0]
            n_p, n_d = noises[0], noises[1]
            w_out = sa * n_p + sd * n_d
        p = np.add.reduceat(w * w, np.minimum(edges[:-1], n - 1)) * (edges[1:] > edges[:-1])
        # the noise's energy per bin is smoothed before the match: matching every
        # 1 ms bin to its own (narrow-band, strongly fluctuating) realisation
        # inflates the other channels by E[1/p] > 1/E[p] (measured: order 1 at
        # 0.52 of W instead of 1/3)
        p_mean = None if match == "window" else expected_power(w * w, edges, match)
        if p_mean is None:
            win_k = np.ones(max(1, min(NOISE_NORM_BINS, n_bins)))   # 'same' keeps n_bins
            p_s = np.convolve(p, win_k, "same") / np.maximum(
                np.convolve((edges[1:] > edges[:-1]).astype(float), win_k, "same"), 1e-12)
        else:
            p_s = p_mean * (edges[1:] - edges[:-1])
        gain = np.where((p_s > 1e-30) & (hist[b] > 0.0),
                        np.sqrt(hist[b] * float(fac[b]) / np.maximum(p_s, 1e-30)), 0.0)
        g = np.interp(np.arange(n), centers, gain,
                      left=gain[0] if n_bins else 0.0,
                      right=gain[-1] if n_bins else 0.0)
        w_used = w if sub is None else w_out
        out[:, 0] += g * w_used
        # the band noises have the power of W: the mix keeps the covariance relative to W
        for ch in range(1, n_aniso + 1):
            acc = mix_b[sample_bin, ch - 1] * w_used
            for j in range(n_aniso):
                acc += mix_l[sample_bin, ch - 1, j] * noises[j + 2]
            out[:, ch] += g * acc
        for ch in range(n_aniso + 1, n_ch):
            out[:, ch] += g * (sa * n_p * y_pw[:, ch] + sd * noises[ch + 1] * diff_gain[ch])
    return out
