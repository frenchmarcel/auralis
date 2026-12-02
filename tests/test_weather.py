"""Refraction by weather: profiles, the parabolic equation and curved rays against references."""

import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import curved_rays, ground, pe, poromat, weather      # noqa: E402

C0 = 343.0
# Normalised ground impedance of the benchmark paper (exp(-i w t)), Attenborough et al., JASA 97,
# 1995, after Eq. 2.
BENCH_Z = {10: 38.79 + 38.41j, 100: 12.81 + 11.62j, 1000: 5.96 + 2.46j}


def _beta(f):
    """Engine-convention admittance of the benchmark ground."""
    return np.conj(1.0 / BENCH_Z[f])


def _exact_level(f, beta, zs, zr, r):
    k = 2.0 * np.pi * f / C0
    r1, r2 = np.hypot(r, zr - zs), np.hypot(r, zr + zs)
    q = np.array([ground.spherical_reflection(np.array([f]), np.array([beta]), (zs + zr) / x, x, C0)[0]
                  for x in r2])
    return 20.0 * np.log10(np.abs(np.exp(-1j * k * r1) / r1 + q * np.exp(-1j * k * r2) / r2) * r1)


def _reference(key):
    with open(os.path.join(ROOT, "tools", "data", "attenborough1995_curves.json")) as fh:
        pan = json.load(fh)["panels"][key]
    return np.asarray(pan["range_m"]), np.asarray(pan["level_db"])


def test_profiles():
    lin = weather.linear(340.0, 0.1)
    assert lin(100.0) == pytest.approx(350.0) and lin.gradient == 0.1
    log = weather.logarithmic(340.0, 2.0, 0.1)
    assert log(0.1 * (math.e - 1.0)) == pytest.approx(342.0)
    pw = weather.piecewise_linear([0.0, 100.0, 300.0], [343.0, 353.0, 333.0])
    assert pw(200.0) == pytest.approx(343.0) and pw(500.0) == pytest.approx(333.0)
    down = weather.effective(343.0, 20.0, lapse_rate=0.0, wind_ref=5.0, wind_angle_deg=0.0)
    up = weather.effective(343.0, 20.0, lapse_rate=0.0, wind_ref=5.0, wind_angle_deg=180.0)
    cross = weather.effective(343.0, 20.0, lapse_rate=0.0, wind_ref=5.0, wind_angle_deg=90.0)
    assert down(10.0) == pytest.approx(348.0) and up(10.0) == pytest.approx(338.0)
    assert cross(10.0) == pytest.approx(343.0, abs=1e-9) and down(0.0) == pytest.approx(343.0)
    lapse = weather.effective(343.0, 20.0, lapse_rate=-0.0098)
    assert lapse(100.0) == pytest.approx(343.0 * math.sqrt((293.15 - 0.98) / 293.15))
    assert weather.linear_fit(lin, 200.0).gradient == pytest.approx(0.1)


def _series_ratio(x):
    j0 = sum((-1) ** m * (x / 2) ** (2 * m) / math.factorial(m) ** 2 for m in range(60))
    j1 = sum((-1) ** m * (x / 2) ** (2 * m + 1) / (math.factorial(m) * math.factorial(m + 1)) for m in range(60))
    return j1 / j0


def test_four_parameter_ground():
    for x in (1.0, 2.0 * np.exp(0.25j * np.pi), 6.0 * np.exp(0.25j * np.pi), 0.3 + 2.0j):
        assert abs(poromat._j1_over_j0(np.array([x]))[0] - _series_ratio(complex(x))) < 1e-10
    spec = {"layers": [{"model": "four_parameter", "sigma": 366e3, "porosity": 0.27, "sp": 0.25,
                        "n_prime": 0.5, "semi_infinite": True}]}
    f = np.array([10.0, 100.0, 1000.0])
    z = np.conj(poromat.surface_impedance(spec, f) / poromat.Z0)
    # The paper's own table sits 1 to 6 % below its printed formula (measured 3.6 % in |Z| at
    # 10 Hz); the model is checked to that level, the benchmark runs use the table.
    for zi, fi in zip(z, (10, 100, 1000)):
        ref = BENCH_Z[fi]
        assert abs(zi.real / ref.real - 1.0) < 0.07 and abs(zi.imag / ref.imag - 1.0) < 0.07


@pytest.mark.parametrize("g,f", [("D", 100.0), ("bench", 100.0), ("rigid", 100.0), ("C", 10.0)])
def test_pe_matches_spherical_reflection_in_still_air(g, f):
    gr = _beta(int(f)) if g == "bench" else g
    res = pe.gfpe(f, 5.0, 1000.0, [1.0], None, gr, dr=2.0)
    beta = pe.ground_admittance(gr, f)[0]
    sel = res.ranges >= max(20.0, 3.0 * C0 / f)
    d = res.level_re_free_field()[sel, 0] - _exact_level(f, beta, 5.0, 1.0, res.ranges[sel])
    assert np.abs(d).max() < 0.1


def test_pe_matches_spherical_reflection_at_1khz():
    res = pe.gfpe(1000.0, 1.0, 200.0, [1.5], None, "C", dr=0.5)
    sel = res.ranges >= 20.0
    beta = pe.ground_admittance("C", 1000.0)[0]
    d = res.level_re_free_field()[sel, 0] - _exact_level(1000.0, beta, 1.0, 1.5, res.ranges[sel])
    assert np.abs(d).max() < 0.4 and abs(d.mean()) < 0.05


def test_pe_benchmark_case_4_at_10_hz():
    rr, lr = _reference("c4_f10_10k")
    prof = weather.piecewise_linear([0.0, 100.0, 300.0], [C0, C0 + 10.0, C0 - 10.0])
    res = pe.gfpe(10.0, 5.0, 10000.0, [1.0], prof, _beta(10), dr=10.0, z_top=1500.0)
    sel = rr >= 300.0
    d = np.interp(rr[sel], res.ranges, res.level_re_1m()[:, 0]) - lr[sel]
    # measured: rms 0.22 dB, max 0.46 dB; the digitising error is about 0.3-0.5 dB
    assert np.sqrt(np.mean(d * d)) < 0.5 and np.abs(d).max() < 1.0


def test_pe_benchmark_case_2_at_100_hz():
    rr, lr = _reference("c2_f100_200")
    res = pe.gfpe(100.0, 5.0, 200.0, [1.0], weather.linear(C0, 0.1), _beta(100), dr=0.5,
                  air_db_per_m=2.2e-4)
    sel = rr >= 20.0
    d = np.interp(rr[sel], res.ranges, res.level_re_1m()[:, 0]) - lr[sel]
    # measured: rms 0.09 dB, max 0.30 dB
    assert np.sqrt(np.mean(d * d)) < 0.3 and np.abs(d).max() < 0.6


def test_pe_matches_normal_modes_in_downward_refraction():
    special = pytest.importorskip("scipy.special")
    f, a, zs, zr = 10.0, 0.1 / C0, 5.0, 1.0
    k0 = 2.0 * np.pi * f / C0
    l = (2.0 * a * k0 * k0) ** (-1.0 / 3.0)
    beta = 1.0 / BENCH_Z[10]
    n = int(2.0 / (3.0 * np.pi) * (k0 * l) ** 3) + 21
    t = special.ai_zeros(n)[1].astype(complex)
    c = -1j * k0 * l * beta
    for s in np.linspace(0.0, 1.0, 81)[1:]:
        for _ in range(30):
            ai, aip, _, _ = special.airy(t)
            t = t - (aip - c * s * ai) / (t * ai - c * s * aip)
    ai, aip, _, _ = special.airy(t)
    kn = np.sqrt(k0 * k0 + t / l ** 2 + 0j)
    kn = np.where(kn.imag < 0.0, -kn, kn)
    r = np.arange(200.0, 3001.0, 10.0)
    num = special.airy(t + zs / l)[0] * special.airy(t + zr / l)[0]
    p = 1j * np.pi / l * (special.hankel1(0, np.outer(r, kn)) * (num / (aip ** 2 - t * ai ** 2))).sum(axis=1)
    lm = 20.0 * np.log10(np.abs(p))
    prof = weather.SoundSpeedProfile(lambda z: C0 / np.sqrt(np.maximum(1.0 - 2.0 * a * z, 0.05)))
    res = pe.gfpe(f, zs, 3000.0, [zr], prof, np.conj(beta), dr=10.0, z_top=1200.0)
    lp = np.interp(r, res.ranges, res.level_re_1m()[:, 0])
    for lo in (200.0, 1000.0, 2000.0):
        w = (r >= lo) & (r < lo + 1000.0)
        e = 10.0 * np.log10(np.mean(10.0 ** (lp[w] / 10.0)) / np.mean(10.0 ** (lm[w] / 10.0)))
        assert abs(e) < 0.4           # measured up to 0.27 dB (2 to 3 km)


def _rk4_ray(theta, zs, g, xr, ds=0.02):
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
            sn = sh.copy()
            sn[1], sn[2] = 0.0, -sn[2]
        if sn[0] >= xr:
            fr = (xr - s[0]) / (sn[0] - s[0])
            return s[1] + fr * (sn[1] - s[1]), s[3] + fr * (sn[3] - s[3])
        s = sn


@pytest.mark.parametrize("g,r", [(0.1, 600.0), (-0.1, 150.0)])
def test_ray_arcs_match_the_ray_equations(g, r):
    rays = curved_rays.eigenrays(r, 5.0, 1.0, C0, g)
    assert len(rays) == (2 if g < 0 else 6)
    for e in rays:
        zf, tf = _rk4_ray(e.launch_angle, 5.0, g, r)
        assert abs(zf - 1.0) < 1e-6 and abs(tf - e.travel_time) < 1e-9
        d = 1e-5
        dz = (_rk4_ray(e.launch_angle + d, 5.0, g, r)[0] - _rk4_ray(e.launch_angle - d, 5.0, g, r)[0]) / (2 * d)
        amp = math.sqrt((C0 + g) * math.cos(e.launch_angle)
                        / ((C0 + 5.0 * g) * r * abs(dz) * math.cos(e.arrival_angle)))
        assert abs(e.amplitude / amp - 1.0) < 1e-5
        # Snell: cos(theta) / c is the same at the source, the receiver and the ground
        inv = math.cos(e.launch_angle) / (C0 + 5.0 * g)
        assert math.cos(e.arrival_angle) / (C0 + g) == pytest.approx(inv, rel=1e-9)
        if e.bounces:
            assert math.cos(e.grazing_angle) / C0 == pytest.approx(inv, rel=1e-9)


def test_ray_closed_forms():
    # the circle geometry puts every eigenray on the receiver, and its arcs on the closed forms
    for g, r in ((0.1, 2000.0), (-0.1, 200.0)):
        for e in curved_rays.eigenrays(r, 5.0, 1.0, C0, g):
            z = curved_rays.ray_heights([r], e.launch_angle, 5.0, C0, g)[0]
            assert abs(z - 1.0) < 1e-6
    # weak gradient: straight rays, 1/R spreading and R/c delays
    for g in (1e-4, -1e-4):
        bent = curved_rays.eigenrays(100.0, 5.0, 1.0, C0, g)
        straight = curved_rays.eigenrays(100.0, 5.0, 1.0, C0, 0.0)
        for a, b in zip(bent, straight):
            assert a.amplitude == pytest.approx(b.amplitude, rel=2e-4)
            assert a.travel_time == pytest.approx(b.travel_time, rel=1e-5)
    # upward refraction: the shadow boundary sqrt(2 Rc zs - zs^2) + sqrt(2 Rc zr - zr^2)
    rc = C0 / 0.1
    rs = math.sqrt(2 * rc * 5.0 - 25.0) + math.sqrt(2 * rc * 1.0 - 1.0)
    assert len(curved_rays.eigenrays(rs - 0.5, 5.0, 1.0, C0, -0.1)) == 2
    assert len(curved_rays.eigenrays(rs + 0.5, 5.0, 1.0, C0, -0.1)) == 0


def test_rays_match_the_pe_at_high_frequency():
    f, g = 1000.0, 0.1
    rr = np.arange(40.0, 201.0, 4.0)
    res = pe.gfpe(f, 5.0, 200.0, [1.0], weather.linear(C0, g), _beta(1000), dr=0.5, z_top=200.0)
    lpe = np.interp(rr, res.ranges, res.level_re_free_field()[:, 0])
    lray = np.array([20.0 * np.log10(abs(curved_rays.pressure(curved_rays.eigenrays(r, 5.0, 1.0, C0, g),
                                                               [f], _beta(1000))[0]) * np.hypot(r, 4.0))
                     for r in rr])
    d = lray - lpe
    assert np.sqrt(np.mean(d * d)) < 0.2       # measured 0.07 dB
