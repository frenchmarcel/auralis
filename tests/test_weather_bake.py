"""Weather refraction inside the bake: curved paths, the parabolic-equation low band, limits."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import pe, reflection, refraction, weather              # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m                      # noqa: E402
from auralis.engine.bands import CENTERS                                     # noqa: E402
from auralis.engine.geometry import NumpyRaycaster, SceneData                # noqa: E402
from auralis.engine.ground import ground_spec                                # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402

FS = 48000


def _quad(p, q, r, s):
    return [[p, q, r], [p, r, s]]


def _scene(half=1500.0, extra=()):
    spec = ground_spec("D")
    tv = _quad([-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0])
    mats = [0, 0]
    for tris in extra:
        tv += tris
        mats += [1] * len(tris)
    al = np.vstack([reflection.alpha_random(reflection.exact_gamma(spec, CENTERS)),
                    np.full(7, 0.05)])
    return SceneData(np.array(tv, float), np.array(mats, np.int32), al, np.zeros_like(al),
                     np.zeros_like(al), mat_phys=[spec, None])


def _cfg(**kw):
    base = dict(fs=FS, n_rays=200, ism_order=1, diffraction=False, normalize=False,
                ambisonic_order=1, rbs_scattering=False, n_threads=2, engine="python")
    base.update(kw)
    return BakeConfig(**base)


def _pair(r, zs=2.0, zr=1.5):
    return SourceDef("S", np.array([0.0, 0.0, zs])), ReceiverDef("R", np.array([r, 0.0, zr]))


def test_spec_and_profiles():
    with pytest.raises(ValueError):
        refraction.parse_spec({"gradient": 0.1, "wind_speed": 3.0})
    with pytest.raises(ValueError):
        refraction.parse_spec({"wind": 3.0})
    sp = refraction.parse_spec({"wind_speed": 5.0, "wind_toward_deg": 90.0})
    down = refraction.profile_for(sp, 343.0, 20.0, 90.0)       # propagating along +Y
    up = refraction.profile_for(sp, 343.0, 20.0, -90.0)
    assert down(10.0) == pytest.approx(348.0) and up(10.0) == pytest.approx(338.0)
    f = np.geomspace(10.0, 20000.0, 400)
    lp = refraction.lowpass(f, 500.0)
    assert lp[f < 350].min() == 1.0 and lp[f > 710].max() == 0.0
    assert np.all(np.diff(lp) <= 0.0)


def test_ground_must_be_flat_and_below():
    sc = _scene(50.0)
    tr = NumpyRaycaster(sc)
    g = refraction.find_ground(sc, tr, np.array([0.0, 0.0, 2.0]), np.array([30.0, 0.0, 1.5]))
    assert g.normal[2] == pytest.approx(1.0) and g.d == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError):
        refraction.find_ground(sc, tr, np.array([0.0, 0.0, 2.0]), np.array([80.0, 0.0, 1.5]))
    roof = _quad([10, -5, 3], [20, -5, 3], [20, 5, 3], [10, 5, 3])
    sc2 = _scene(50.0, extra=[roof])
    with pytest.raises(ValueError):
        refraction.find_ground(sc2, NumpyRaycaster(sc2), np.array([0.0, 0.0, 2.0]),
                               np.array([15.0, 0.0, 4.5]))


def test_zero_gradient_equals_the_straight_bake():
    sc = _scene(200.0)
    s, r = _pair(40.0)
    a = bake(sc, s, r, _cfg(max_time=0.3))
    b = bake(sc, s, r, _cfg(max_time=0.3, weather={"gradient": 0.0}))
    assert b.stats["weather_rays"] == 2.0
    # measured 1.9e-12 (rounding of the closed forms)
    assert np.abs(a.ambi - b.ambi).max() <= 1e-9 * np.abs(a.ambi).max()


def test_closed_room_ignores_the_weather():
    v = [[0, 0, 0], [6, 0, 0], [6, 5, 0], [0, 5, 0], [0, 0, 3], [6, 0, 3], [6, 5, 3], [0, 5, 3]]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6),
             (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    tv = np.array([[v[i] for i in f] for f in faces], float)
    al = np.full((1, 7), 0.2)
    room = SceneData(tv, np.zeros(12, np.int32), al, al * 0, al * 0)
    s, r = SourceDef("S", np.array([1.5, 1.5, 1.5])), ReceiverDef("R", np.array([4.0, 3.0, 1.2]))
    a = bake(room, s, r, _cfg(max_time=0.2))
    b = bake(room, s, r, _cfg(max_time=0.2, weather={"gradient": 0.1}))
    assert np.array_equal(a.ir, b.ir) and "weather_rays" not in b.stats


def test_shadow_zone_gets_the_parabolic_equation():
    g, zs, zr = -0.1, 2.0, 1.5
    r = 1.2 * refraction.shadow_range(343.0, g, zs, zr)
    s, rc = _pair(r, zs, zr)
    prof = weather.linear(343.0, g)
    sc = _scene()
    res = bake(sc, s, rc, _cfg(max_time=r / 343.0 + 0.4, weather=prof))
    assert res.stats["weather_pe"] == 1.0 and res.stats["weather_rays"] == 0.0
    w = res.ambi[:, 0]
    t = np.arange(len(w)) / FS
    beta = refraction.ground_admittance(
        reflection.build_admittance_table(sc.absorption, sc.mat_phys), 0)
    # the bake's air absorption: its band values (125 Hz held below)
    air = air_attenuation_db_per_m(temperature_c=20.0, humidity_percent=50.0)
    for f, a in ((100.0, air[0]), (250.0, air[1])):
        lb = 20 * np.log10(abs(np.sum(w * np.exp(-2j * np.pi * f * t))))
        lpe = 20 * np.log10(abs(pe.transfer_function([f], zs, r, zr, prof, beta,
                                                     air_db_per_m=float(a))[0]))
        assert abs(lb - lpe) < 0.2, (f, lb, lpe)
