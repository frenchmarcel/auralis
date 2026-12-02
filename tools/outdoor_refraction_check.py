"""Refraction by weather: the parabolic equation and the curved rays against references.

Parts (--part): "homogeneous" (PE against the exact spherical-wave ground reflection),
"modes" (PE against the exact normal modes and residue series of a linear k^2 profile; needs
scipy), "benchmark" (PE against the digitised curves of the 1995 benchmark paper), "rays"
(eigenrays against the ray equations and against the PE).
Usage: python tools/outdoor_refraction_check.py [--part all|homogeneous|modes|benchmark|rays]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auralis.engine import curved_rays, ground, pe, weather      # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m           # noqa: E402

C0 = 343.0
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "data", "attenborough1995_curves.json")


def exact_level(f, beta, zs, zr, r, c=C0):
    """Level re free field of a point source over an impedance plane (Weyl-Van der Pol)."""
    k = 2.0 * np.pi * f / c
    r1, r2 = np.hypot(r, zr - zs), np.hypot(r, zr + zs)
    q = np.array([ground.spherical_reflection(np.array([f]), np.array([beta]), (zs + zr) / x, x, c)[0]
                  for x in r2])
    p = np.exp(-1j * k * r1) / r1 + q * np.exp(-1j * k * r2) / r2
    return 20.0 * np.log10(np.abs(p) * r1)


def window_means(r, level, ref_r, ref_level, width=1000.0):
    """Energy-mean differences over consecutive range windows."""
    out = []
    lo = max(r.min(), ref_r.min())
    while lo < min(r.max(), ref_r.max()):
        a = (r >= lo) & (r < lo + width)
        b = (ref_r >= lo) & (ref_r < lo + width)
        if a.any() and b.sum() > 2:
            e1 = 10.0 * np.log10(np.mean(10.0 ** (level[a] / 10.0)))
            e2 = 10.0 * np.log10(np.mean(10.0 ** (ref_level[b] / 10.0)))
            out.append(e1 - e2)
        lo += width
    return np.array(out)


def part_homogeneous():
    print("== PE against the exact spherical-wave reflection (uniform still air) ==")
    print("ground  f (Hz)  geometry        ranges (m)   max |dL| (dB)  mean (dB)")
    bench = {10: 38.79 + 38.41j, 100: 12.81 + 11.62j, 1000: 5.96 + 2.46j}
    for gname in ("rigid", "A", "C", "D", "G", "bench"):
        for f in (10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2000.0):
            if gname == "bench":
                if int(f) not in bench:
                    continue
                g = np.conj(1.0 / bench[int(f)])
            else:
                g = gname
            for zs, zr, rmax in ((5.0, 1.0, 1000.0), (1.0, 1.5, 300.0)):
                lam = C0 / f
                res = pe.gfpe(f, zs, rmax, [zr], None, g, dr=min(5.0 * lam, 2.0))
                beta = pe.ground_admittance(g, f)[0]
                sel = res.ranges >= max(20.0, 3.0 * lam)
                d = res.level_re_free_field()[sel, 0] - exact_level(f, beta, zs, zr, res.ranges[sel])
                print("%-6s %7.0f  hs %.0f hr %.1f   %4.0f-%5.0f   %6.3f        %+6.3f" % (
                    gname, f, zs, zr, res.ranges[sel][0], rmax, np.abs(d).max(), d.mean()))


def _modes(f, a, beta_lit, zs, zr, r, upward):
    from scipy.special import ai_zeros, airy, hankel1
    k0 = 2.0 * np.pi * f / C0
    l = (2.0 * a * k0 * k0) ** (-1.0 / 3.0)
    e = np.exp(2j * np.pi / 3.0)
    if upward:
        n, cfac = 60, 1j * k0 * l * beta_lit / e
    else:
        n, cfac = int(2.0 / (3.0 * np.pi) * (k0 * l) ** 3) + 21, -1j * k0 * l * beta_lit
    t = ai_zeros(n)[1].astype(complex)
    for s in np.linspace(0.0, 1.0, 81)[1:]:
        for _ in range(30):
            ai, aip, _, _ = airy(t)
            step = (aip - cfac * s * ai) / (t * ai - cfac * s * aip)
            t = t - step
            if np.abs(step).max() < 1e-12:
                break
    ai, aip, _, _ = airy(t)
    if upward:
        kk = np.sqrt(k0 * k0 + t / e / l ** 2)
        num = airy(t - zs / l * e)[0] * airy(t - zr / l * e)[0]
        pref = np.pi * np.exp(1j * np.pi / 6.0) / l
    else:
        kk = np.sqrt(k0 * k0 + t / l ** 2 + 0j)
        num = airy(t + zs / l)[0] * airy(t + zr / l)[0]
        pref = 1j * np.pi / l
    kk = np.where(kk.imag < 0.0, -kk, kk)
    terms = hankel1(0, np.outer(r, kk)) * (num / (aip ** 2 - t * ai ** 2))[None, :]
    return pref * terms.sum(axis=1), n


def part_modes():
    print("== PE against exact modes, k^2 = k0^2 (1 -/+ 2 a z), a = 0.1 / c0 (benchmark ground) ==")
    a = 0.1 / C0
    bench = {10: 38.79 + 38.41j, 100: 12.81 + 11.62j}
    for upward in (False, True):
        for f in (10, 100):
            bl = 1.0 / bench[f]
            rr = np.arange(200.0, 3001.0, 10.0)
            p, n = _modes(f, a, bl, 5.0, 1.0, rr, upward)
            lm = 20.0 * np.log10(np.abs(p))
            sign = 1.0 if upward else -1.0
            prof = weather.SoundSpeedProfile(
                lambda z, s=sign: C0 / np.sqrt(np.maximum(1.0 + s * 2.0 * a * z, 0.05)))
            ok = lm > -80.0
            for screen in ("linear", "quadratic"):
                res = pe.gfpe(f, 5.0, rr[-1], [1.0], prof, np.conj(bl), z_top=1200.0 if not upward else 1500.0,
                              dr=min(5.0 * C0 / f, 10.0), screen=screen)
                lp = np.interp(rr, res.ranges, res.level_re_1m()[:, 0])
                d = (lp - lm)[ok]
                wm = window_means(rr[ok], lp[ok], rr[ok], lm[ok])
                print("%-8s %4d Hz %3d modes  screen %-9s: points %3d, dB rms %.2f, 1 km energy means %s" % (
                    "upward" if upward else "downward", f, n, screen, ok.sum(), np.sqrt(np.mean(d * d)),
                    " ".join("%+.2f" % v for v in wm)))


def part_benchmark():
    with open(REF) as fh:
        ref = json.load(fh)
    zlit = {int(k): complex(*v) for k, v in ref["impedance"].items()}
    prof = {1: weather.homogeneous(C0), 2: weather.linear(C0, 0.1), 3: weather.linear(C0, -0.1),
            4: weather.piecewise_linear([0.0, 100.0, 300.0], [C0, C0 + 10.0, C0 - 10.0])}
    print("== PE against the 1995 benchmark curves (digitised; reading error ~0.3-0.5 dB) ==")
    print("air absorption, ISO 9613-1 at 20 C, 70 %% RH: %s dB/km" % {
        f: round(1e3 * float(air_attenuation_db_per_m([f], 20.0, 70.0)[0]), 2) for f in (10, 100, 1000)})
    print("panel          points  mean   rms    max  (dB, PE - reference)   1 km energy means")
    for key, pan in sorted(ref["panels"].items()):
        case, f = int(key[1]), int(key.split("_")[1][1:])
        rr = np.asarray(pan["range_m"])
        lr = np.asarray(pan["level_db"])
        lam = C0 / f
        short = key.endswith("_200")
        sel = rr >= (max(20.0, 3.0 * lam) if short else 300.0)
        if f == 1000 and short:
            sel &= rr >= 40.0
        if sel.sum() < 5:
            continue
        rmax = float(rr[sel].max()) + 10.0
        air = float(air_attenuation_db_per_m([f], 20.0, 70.0)[0])
        top = 200.0 if short else (1500.0 if f < 1000 else 400.0)
        t = time.time()
        res = pe.gfpe(f, 5.0, rmax, [1.0], prof[case], np.conj(1.0 / zlit[f]), air_db_per_m=air,
                      dr=min(5.0 * lam, 0.5 if short else 10.0), z_top=top)
        lp = np.interp(rr[sel], res.ranges, res.level_re_1m()[:, 0])
        d = lp - lr[sel]
        line = "%-14s %4d  %+5.2f  %5.2f  %5.2f" % (key, sel.sum(), d.mean(), np.sqrt(np.mean(d * d)),
                                                   np.abs(d).max())
        if not short:
            wm = window_means(rr[sel], lp, rr[sel], lr[sel])
            line += "   " + " ".join("%+.1f" % v for v in wm)
        if case == 1:
            k = 2.0 * np.pi * f / C0
            ex = exact_level(f, np.conj(1.0 / zlit[f]), 5.0, 1.0, rr[sel]) - 20.0 * np.log10(
                np.hypot(rr[sel], 4.0)) - air * np.hypot(rr[sel], 4.0)
            de = ex - lr[sel]
            line += "   | exact - reference: mean %+.2f rms %.2f" % (de.mean(), np.sqrt(np.mean(de * de)))
        print(line + "  (%.0f s)" % (time.time() - t))


def _rk4_ray(theta, zs, g, xr, ds=0.01):
    def der(s):
        c = C0 + g * s[1]
        return np.array([np.cos(s[2]), np.sin(s[2]), -g * np.cos(s[2]) / c, 1.0 / c])
    s = np.array([0.0, zs, theta, 0.0])
    while True:
        k1 = der(s); k2 = der(s + 0.5 * ds * k1); k3 = der(s + 0.5 * ds * k2); k4 = der(s + ds * k3)
        sn = s + ds / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if sn[1] < 0.0:
            h = ds * s[1] / (s[1] - sn[1])
            for _ in range(8):
                k1 = der(s); k2 = der(s + 0.5 * h * k1); k3 = der(s + 0.5 * h * k2); k4 = der(s + h * k3)
                sh = s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
                h -= sh[1] / np.sin(sh[2])
            sn = sh.copy(); sn[1] = 0.0; sn[2] = -sn[2]
        if sn[0] >= xr:
            fr = (xr - s[0]) / (sn[0] - s[0])
            return s[1] + fr * (sn[1] - s[1]), s[3] + fr * (sn[3] - s[3])
        s = sn


def part_rays():
    print("== eigenrays against the ray equations (RK4, exact bounces) ==")
    worst = [0.0, 0.0, 0.0]
    for g, r in ((0.1, 200.0), (0.1, 1000.0), (-0.1, 150.0), (-0.1, 250.0)):
        for e in curved_rays.eigenrays(r, 5.0, 1.0, C0, g):
            zf, tf = _rk4_ray(e.launch_angle, 5.0, g, r)
            d = 1e-6
            dz = (_rk4_ray(e.launch_angle + d, 5.0, g, r)[0] - _rk4_ray(e.launch_angle - d, 5.0, g, r)[0]) / (2 * d)
            amp = np.sqrt((C0 + g) * np.cos(e.launch_angle) / ((C0 + 5 * g) * r * abs(dz) * np.cos(e.arrival_angle)))
            worst = [max(worst[0], abs(zf - 1.0)), max(worst[1], abs(tf - e.travel_time)),
                     max(worst[2], abs(e.amplitude / amp - 1.0))]
            print("g %+.1f r %5.0f  bounces %d  launch %+6.2f deg  caustics %d  end %.1e m  time %.1e s  amplitude %.1e" % (
                g, r, e.bounces, np.degrees(e.launch_angle), e.caustics, zf - 1.0, tf - e.travel_time,
                e.amplitude / amp - 1.0))
    print("worst: end point %.1e m, time %.1e s, amplitude %.1e" % tuple(worst))
    print("== rays against the PE, 1 kHz, benchmark ground, source 5 m, receiver 1 m ==")
    beta = np.conj(1.0 / (5.96 + 2.46j))
    for g, lo, hi, step in ((0.1, 40.0, 200.0, 2.0), (0.1, 200.0, 1500.0, 5.0), (-0.1, 40.0, 150.0, 2.0),
                            (-0.1, 150.0, 240.0, 2.0)):
        rr = np.arange(lo, hi + 0.1, step)
        res = pe.gfpe(1000.0, 5.0, hi, [1.0], weather.linear(C0, g), beta, dr=0.5, z_top=200.0)
        lpe = np.interp(rr, res.ranges, res.level_re_free_field()[:, 0])
        for caus in (True, False):
            lray = []
            for r in rr:
                rays = curved_rays.eigenrays(r, 5.0, 1.0, C0, g)
                if not caus:
                    for e in rays:
                        e.caustics = 0
                lray.append(20.0 * np.log10(abs(curved_rays.pressure(rays, [1000.0], beta)[0]) * np.hypot(r, 4.0)))
            d = np.array(lray) - lpe
            e1 = 10.0 * np.log10(np.mean(10.0 ** (np.array(lray) / 10.0)))
            e2 = 10.0 * np.log10(np.mean(10.0 ** (lpe / 10.0)))
            print("g %+.1f r %4.0f-%4.0f m  caustic phases %-3s: dB mean %+.2f rms %.2f, energy mean %+.2f" % (
                g, lo, hi, "on" if caus else "off", d.mean(), np.sqrt(np.mean(d * d)), e1 - e2))
    for g in (-0.1,):
        fr = C0 / abs(g)
        rs = np.sqrt(2 * fr * 5.0 - 25.0) + np.sqrt(2 * fr * 1.0 - 1.0)
        print("upward shadow boundary (closed form) %.1f m; eigenrays at %.0f m: %d, at %.0f m: %d" % (
            rs, rs - 1, len(curved_rays.eigenrays(rs - 1, 5.0, 1.0, C0, g)), rs + 1,
            len(curved_rays.eigenrays(rs + 1, 5.0, 1.0, C0, g))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", default="all", choices=("all", "homogeneous", "modes", "benchmark", "rays"))
    a = ap.parse_args()
    for name, fn in (("homogeneous", part_homogeneous), ("modes", part_modes), ("benchmark", part_benchmark),
                     ("rays", part_rays)):
        if a.part in ("all", name):
            fn()
