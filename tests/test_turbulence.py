"""Turbulence: coherence factor, correlations, time series, scattered floor, bake plumbing."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auralis.engine import reflection, turbulence as tb                      # noqa: E402
from auralis.engine.bands import CENTERS                                     # noqa: E402
from auralis.engine.geometry import SceneData                                # noqa: E402
from auralis.engine.ground import ground_spec                                # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402

special = pytest.importorskip("scipy.special")
integrate = pytest.importorskip("scipy.integrate")

C = 343.0
FS = 48000


def _scene(half=800.0, extra=()):
    spec = ground_spec("D")
    q = [[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]]
    tv = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] + [t for t in extra]
    mats = [0, 0] + [1] * len(extra)
    al = np.vstack([reflection.alpha_random(reflection.exact_gamma(spec, CENTERS)),
                    np.full(7, 0.05)])
    return SceneData(np.array(tv, float), np.array(mats, np.int32), al, np.zeros_like(al),
                     np.zeros_like(al), mat_phys=[spec, None])


def _cfg(**kw):
    base = dict(fs=FS, n_rays=200, ism_order=1, diffraction=False, normalize=False,
                ambisonic_order=1, rbs_scattering=False, n_threads=2, engine="python")
    base.update(kw)
    return BakeConfig(**base)


def _vk_point(r, ell):
    """Point correlation of a von Karman scalar field."""
    x = np.maximum(np.abs(r) / ell, 1e-12)
    return 2.0 ** (2.0 / 3.0) / math.gamma(1.0 / 3.0) * x ** (1.0 / 3.0) * special.kv(1.0 / 3.0, x)


def _line_corr(point, d, ell, wind=False):
    """Correlation of the line integrals of a field along two parallel lines at distance d."""
    def b(s, dd):
        r = math.hypot(s, dd)
        if not wind:
            return point(r)
        # along-path component of a solenoidal field: g + (f - g) s^2 / r^2, g = f + r f' / 2
        h = 1e-5 * ell
        f = point(r)
        fp = (point(r + h) - point(max(r - h, 0.0))) / (r + h - max(r - h, 0.0))
        g = f + 0.5 * r * fp
        return g + (f - g) * (s * s / (r * r) if r > 0 else 1.0)
    num = integrate.quad(lambda s: b(s, d), 0.0, np.inf, limit=400)[0]
    den = integrate.quad(lambda s: b(s, 0.0), 0.0, np.inf, limit=400)[0]
    return num / den


def test_gaussian_closed_forms_equal_quadrature():
    h = np.array([0.05, 0.3, 1.0, 2.5, 7.0])
    for wind in (False, True):
        closed = tb.spherical_correlation(h, 1.3, "gaussian", wind)
        quad = tb.spherical_correlation(h, 1.3, "gaussian", wind, shift=1e-12)
        assert np.max(np.abs(closed - quad)) < 1e-9


def test_book_formula_for_gaussian():
    # Eqs. 10.17 to 10.20 written out
    mu2, L0, R, h = 3e-6, 1.1, 400.0, 1.2
    t = tb.Turbulence(mu2=mu2, scale=L0)
    f = np.array([100.0, 1000.0, 4000.0])
    k = 2 * np.pi * f / C
    A = np.where(R > k * L0 ** 2, 0.5, 1.0)
    sig2 = A * math.sqrt(math.pi) * mu2 * k ** 2 * R * L0
    rho = math.sqrt(math.pi) / 2 * L0 / h * math.erf(h / L0)
    assert np.allclose(tb.coherence(f, R, h, t, C), np.exp(-sig2 * (1 - rho)), rtol=1e-12)


def test_book_limits():
    f = 2000.0
    t = tb.Turbulence(mu2=1e-5, scale=1.0)
    assert abs(float(tb.coherence(f, 500.0, 1e-9, t, C)) - 1.0) < 1e-9      # h -> 0
    assert float(tb.coherence(f, 500.0, 1.0, tb.Turbulence(mu2=0.0), C)) == 1.0
    big = tb.Turbulence(mu2=1e-5, scale=1e5)
    assert float(tb.coherence(f, 500.0, 1.0, big, C)) > 0.999               # L0 -> infinity
    small = tb.Turbulence(mu2=1e-5, scale=1e-6)
    assert float(tb.coherence(f, 500.0, 1.0, small, C)) > 0.999             # L0 -> 0
    # larger separation, less coherence
    assert float(tb.coherence(f, 500.0, 3.0, t, C)) < float(tb.coherence(f, 500.0, 1.0, t, C))


@pytest.mark.parametrize("wind", [False, True])
def test_von_karman_line_correlation_against_quadrature(wind):
    ell = 1.0
    for d in (0.1, 0.5, 1.0, 3.0):
        ref = _line_corr(lambda r: _vk_point(r, ell), d, ell, wind)
        got = float(tb.plane_correlation(d / ell, "von_karman", wind))
        assert abs(got - ref) < 2e-4, (d, got, ref)


def test_gaussian_wind_line_correlation_against_quadrature():
    for d in (0.3, 1.0, 2.0):
        ref = _line_corr(lambda r: math.exp(-r * r), d, 1.0, True)
        assert abs(float(tb.plane_correlation(d, "gaussian", True)) - ref) < 1e-6


def test_integral_scale_and_structure_parameter():
    t = tb.Turbulence(mu2=1.0, scale=1.7, spectrum="von_karman")
    num = integrate.quad(lambda r: _vk_point(r, 1.7), 0.0, np.inf, limit=400)[0]
    assert abs(t.integral_scale() - num) < 1e-6 * num
    g = tb.Turbulence(mu2=1.0, scale=1.7)
    assert abs(g.integral_scale() - integrate.quad(lambda r: math.exp(-(r / 1.7) ** 2), 0,
                                                   np.inf)[0]) < 1e-9
    # C_n^2 = D(r) / r^(2/3) in the inertial range of the von Karman field
    r = 1e-4
    cn2, _ = t.structure_parameters(C)
    assert abs(2 * (1 - _vk_point(r, 1.7)) / r ** (2 / 3) - cn2) < 2e-3 * cn2


def test_cross_section_value():
    th, f = 0.4, 1000.0
    k = 2 * np.pi * f / C
    want = 1.52 * k ** (1 / 3) * math.cos(th) ** 2 * (0.13 * 2e-6 + 0.3 / (4 * C * C)
                                                      * math.cos(th / 2) ** 2) \
        * (2 * math.sin(th / 2)) ** (-11 / 3)
    assert abs(float(tb.cross_section(th, f, 2e-6, 0.3, C)) - want) < 1e-12 * want


def test_two_path_separation_matches_eq_10_22():
    hs, hr, d = 2.0, 0.7, 50.0
    g = np.array([d * hs / (hs + hr), 0, 0])
    sep = tb.path_separation([[0, 0, hs], [d, 0, hr]], [[0, 0, hs], g, [d, 0, hr]])
    assert abs(sep - tb.separation_two_path(hs, hr)) < 1e-12


def test_parse():
    t = tb.parse({"sigma_t": 0.5, "sigma_wind": 1.0, "scale": 2.0}, 20.0, C)
    assert abs(t.mu2 - 0.25 / (4 * 293.15 ** 2)) < 1e-15
    assert abs(t.mu2_wind - 1.0 / C ** 2) < 1e-15
    with pytest.raises(ValueError):
        tb.parse({"mu": 1.0})
    with pytest.raises(ValueError):
        tb.Turbulence(spectrum="kolmogorov")


def test_options_off_and_closed_room_are_bit_identical():
    scene = _scene()
    s, r = SourceDef("S", np.array([0.0, 0.0, 2.0])), ReceiverDef("R", np.array([60.0, 5.0, 1.5]))
    a = bake(scene, s, r, _cfg(max_time=0.5))
    b = bake(scene, s, r, _cfg(max_time=0.5, turbulence={"mu2": 0.0}))
    assert np.array_equal(a.ir, b.ir) and np.array_equal(a.ambi, b.ambi)
    # a closed box: ignored
    L = 6.0
    v = [[0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0], [0, 0, 3], [L, 0, 3], [L, L, 3], [0, L, 3]]
    tris = []
    for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        p = [v[i] for i in f]
        tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
    al = np.full((1, 7), 0.2)
    room = SceneData(np.array(tris, float), np.zeros(len(tris), np.int32), al, np.zeros_like(al),
                     np.zeros_like(al))
    s2, r2 = SourceDef("S", np.array([1.0, 1.0, 1.5])), ReceiverDef("R", np.array([4.0, 5.0, 1.2]))
    a = bake(room, s2, r2, _cfg(max_time=0.3))
    b = bake(room, s2, r2, _cfg(max_time=0.3, turbulence={"mu2": 1e-5, "shadow_floor": True}))
    assert np.array_equal(a.ir, b.ir)


def test_bake_splits_ground_reflection_and_keeps_energy():
    scene = _scene()
    hs, hr, d = 2.0, 1.5, 200.0
    s, r = SourceDef("S", np.array([0.0, 0.0, hs])), ReceiverDef("R", np.array([d, 0.0, hr]))
    a = bake(scene, s, r, _cfg(max_time=d / C + 0.2))
    turb = {"mu2": 1e-5, "scale": 1.0}
    b = bake(scene, s, r, _cfg(max_time=d / C + 0.2, turbulence=turb))
    ga = [ev for ev in a.events if ev.kind == "specular" and ev.order == 1][0]
    gb = [ev for ev in b.events if ev.kind == "specular" and ev.order == 1][0]
    assert np.array_equal(a.events[0].amps, b.events[0].amps)
    assert b.events[0].turbulent is None
    from auralis.engine.air import config_speed_of_sound
    T = tb.coherence(CENTERS, np.hypot(d, hs - hr), tb.separation_two_path(hs, hr),
                     tb.parse(turb), config_speed_of_sound(b.config))
    assert np.allclose(gb.amps, ga.amps * T, rtol=1e-12)
    assert np.allclose(gb.amps ** 2 + gb.turbulent, ga.amps ** 2, rtol=1e-12)
    assert np.all(T[-3:] < T[0])


def test_series_statistics_reproduce_the_coherence():
    hs, hr, d = 1.8, 1.5, 600.0
    src, rcv = np.array([0.0, 0.0, hs]), np.array([d, 0.0, hr])
    g = np.array([d * hs / (hs + hr), 0.0, 0.0])
    paths = [np.array([src, rcv]), np.array([src, g, rcv])]
    t = tb.Turbulence(mu2=1e-6, scale=1.0)
    fl = tb.fluctuation_series(paths, t, 1500.0, C, advection=2.0, rate=10.0, seed=5)
    fl2 = tb.fluctuation_series(paths, t, 1500.0, C, advection=2.0, rate=10.0, seed=5)
    assert np.array_equal(fl.delay, fl2.delay)
    assert abs(np.std(fl.delay[0]) / fl.sigma_delay[0] - 1.0) < 0.1
    h = tb.separation_two_path(hs, hr)
    rho = 1.0 - float(tb.decorrelation(h, t))
    assert abs(np.corrcoef(fl.delay)[0, 1] - rho) < 0.03
    dt = fl.delay[0] - fl.delay[1]
    for f in (1000.0, 2000.0, 4000.0):
        A = float(tb.a_factor(1000.0, d, t.scale, C))
        T = float(np.exp(-A * tb.phase_variance(f, d, t, C) * (1 - rho)))
        assert abs(np.mean(np.cos(2 * np.pi * f * dt)) - T) < 0.03
    assert abs(np.mean(fl.gain ** 2) - 1.0) < 0.05


def test_floor_scaling_and_zero():
    t = tb.Turbulence(cn2=1e-5, cv2=0.0, ground_image_energy=1.0)
    t2 = tb.Turbulence(cn2=2e-5, cv2=0.0, ground_image_energy=1.0)
    air = np.zeros(7)
    kw = dict(screen=(10.0, 4.0), n=(60, 40, 40))
    h1, _ = tb.scattered_floor(0.5, 1.5, 50.0, t, C, air, 0.002, 400, **kw)
    h2, _ = tb.scattered_floor(0.5, 1.5, 50.0, t2, C, air, 0.002, 400, **kw)
    e1, e2 = h1.sum(axis=1), h2.sum(axis=1)
    assert np.all(e1 > 0) and np.allclose(e2, 2 * e1, rtol=1e-12)
    # no air: the bands differ by k^(1/3) only
    assert np.allclose(e1 / e1[0], (CENTERS / CENTERS[0]) ** (1 / 3), rtol=1e-12)
    h0, _ = tb.scattered_floor(0.5, 1.5, 50.0, tb.Turbulence(), C, air, 0.002, 400, **kw)
    assert not np.any(h0)


def test_floor_is_reciprocal():
    t = tb.Turbulence(cn2=1e-5, cv2=0.1)
    air = np.zeros(7)
    a, _ = tb.scattered_floor(0.5, 2.0, 60.0, t, C, air, 0.002, 500, screen=(15.0, 4.0),
                              n=(160, 110, 110))
    b, _ = tb.scattered_floor(2.0, 0.5, 60.0, t, C, air, 0.002, 500, screen=(45.0, 4.0),
                              n=(160, 110, 110))
    assert abs(a.sum() / b.sum() - 1.0) < 0.03


def test_render_without_fluctuation_is_the_static_response():
    from auralis.engine.ir_synthesis import synthesize_mono
    scene = _scene()
    s, r = SourceDef("S", np.array([0.0, 0.0, 2.0])), ReceiverDef("R", np.array([50.0, 0.0, 1.5]))
    res = bake(scene, s, r, _cfg(max_time=0.3))
    adm = reflection.build_admittance_table(scene.absorption, scene.mat_phys)
    evs = [ev for ev in res.events if float(np.max(ev.amps)) > 0][:2]
    fl = tb.Fluctuations(t=np.array([0.0, 10.0]), delay=np.zeros((len(evs), 2)), gain=np.ones(2),
                         sigma_delay=np.zeros(len(evs)), sigma_chi=0.0)
    dry = np.zeros(4000)
    dry[10] = 1.0
    y = tb.render_fluctuating(dry, FS, evs, adm, fl, seed=0)
    nb = int(np.ceil((max(ev.time for ev in evs) + 0.5) / 1e-3)) + 1
    ref = sum(synthesize_mono([ev], np.zeros((7, nb)), 1e-3, FS, seed=0, adm_table=adm)
              for ev in evs)
    n = min(len(ref), len(y) - 10)
    assert np.max(np.abs(y[10:10 + n] - ref[:n])) < 1e-9 * np.max(np.abs(ref))


def test_screen_shadow_gets_the_scattered_floor():
    screen = [[[20.0, -100.0, 0.0], [20.0, 100.0, 0.0], [20.0, 100.0, 4.0]],
              [[20.0, -100.0, 0.0], [20.0, 100.0, 4.0], [20.0, -100.0, 4.0]]]
    scene = _scene(extra=screen)
    s, r = SourceDef("S", np.array([0.0, 0.0, 0.5])), ReceiverDef("R", np.array([60.0, 0.0, 1.5]))
    cfg = dict(max_time=0.6, diffraction=True)
    a = bake(scene, s, r, _cfg(**cfg))
    b = bake(scene, s, r, _cfg(turbulence={"cv2": 1.0, "shadow_floor": True}, **cfg))
    assert float(np.max(a.events[0].amps)) == 0.0          # the direct sound is blocked
    assert b.stats.get("turbulence_floor") == 1.0
    added = b.hist - a.hist
    assert np.all(added >= -1e-15) and np.all(added.sum(axis=1) > 0)
    # same floor as the standalone integral, the screen top at 4 m, 20 m from the source
    from auralis.engine.air import air_attenuation_db_per_m, config_speed_of_sound
    c = config_speed_of_sound(b.config)
    air = air_attenuation_db_per_m(temperature_c=b.config.temperature_c,
                                   humidity_percent=b.config.humidity_percent,
                                   pressure_kpa=b.config.pressure_kpa)
    h, _ = tb.scattered_floor(0.5, 1.5, 60.0, tb.Turbulence(cv2=1.0), c, air, b.config.bin_dt,
                              a.hist.shape[1], screen=(20.0, 4.0))
    assert np.allclose(added.sum(axis=1), h.sum(axis=1), rtol=1e-6)


def test_no_floor_next_to_the_shadow_boundary():
    st = {"weather_gradient": -0.1, "weather_shadow_range": 268.0, "weather_range": 400.0}
    hist = np.zeros((7, 10))
    out = tb.add_shadow_floor([], None, None, tb.Turbulence(mu2=1e-6), np.zeros(3), np.zeros(3),
                              np.zeros(7), C, st, hist, None, 0.001)
    assert out == {} and not np.any(hist)


def test_von_karman_floor_bounds_the_forward_lobe():
    air = np.zeros(7)
    kw = dict(refraction=(343.0, -0.1), n=(80, 60, 60))
    k = tb.scattered_floor(5.0, 1.0, 1000.0, tb.Turbulence(cn2=1e-5, cv2=0.0), C, air, 0.004,
                           2000, **kw)[0].sum(axis=1)
    v = tb.scattered_floor(5.0, 1.0, 1000.0, tb.Turbulence(cn2=1e-5, cv2=0.0, scale=2.0,
                                                           spectrum="von_karman"),
                           C, air, 0.004, 2000, **kw)[0].sum(axis=1)
    big = tb.scattered_floor(5.0, 1.0, 1000.0, tb.Turbulence(cn2=1e-5, cv2=0.0, scale=1e6,
                                                             spectrum="von_karman"),
                             C, air, 0.004, 2000, **kw)[0].sum(axis=1)
    assert np.all(v < k) and np.allclose(big, k, rtol=1e-6)
    assert v[0] / k[0] < v[-1] / k[-1]          # the cut bites at low frequencies


@pytest.mark.slow   # tens of seconds: left out of the CI run
def test_upward_refraction_shadow_gets_the_floor():
    scene = _scene(half=1500.0)
    s, r = SourceDef("S", np.array([0.0, 0.0, 5.0])), ReceiverDef("R", np.array([700.0, 0.0, 1.0]))
    cfg = dict(max_time=700.0 / C + 0.5, weather={"gradient": -0.1})
    a = bake(scene, s, r, _cfg(**cfg))
    b = bake(scene, s, r, _cfg(turbulence={"mu2": 1e-6, "shadow_floor": True}, **cfg))
    assert a.stats["weather_range"] > 2.0 * a.stats["weather_shadow_range"]
    assert b.stats.get("turbulence_floor") == 2.0
    added = (b.hist - a.hist).sum(axis=1)
    assert np.all(added > 0)
    # the floor stands far above the deterministic shadow at 1 kHz
    assert 10 * np.log10(added[3] * 700.0 ** 2) > -25.0
