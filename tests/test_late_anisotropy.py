# -*- coding: utf-8 -*-
"""Directional moments of the tracers and the anisotropic late field (BakeConfig.late_anisotropy)."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import native as N  # noqa: E402
from auralis.engine import late_field as LF  # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m  # noqa: E402
from auralis.engine.bands import N_BANDS  # noqa: E402
from auralis.engine.geometry import make_shoebox, surface_dims  # noqa: E402
from auralis.engine.hrtf import interaural_coherence, late_tail_binaural  # noqa: E402
from auralis.engine.ir_synthesis import synthesize_ambisonic, synthesize_binaural  # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402
from auralis.engine.stochastic import moments4, trace_python  # noqa: E402

SRC = np.array([2.0, 2.0, 1.5])
RCV = np.array([6.0, 4.0, 1.6])
C = 343.0


def _scene():
    return make_shoebox((8.0, 6.0, 3.0), wall_material="brick", floor_material="parquet",
                        ceiling_material="acoustic_tile")


def _energy4(m4):
    return m4[:, :3].sum(axis=1) + 2.0 * m4[:, 9:12].sum(axis=1)


def _fib(n):
    return LF._fibonacci(n)


def _coef_of_density(p, units, w):
    """Exact harmonic coefficients (degrees 0, 2, 4 and 1) of a sampled density."""
    y = LF.sh_orthonormal(units)
    c = (4 * np.pi * w * p) @ y / (4 * np.pi * (w * p).sum())
    deg = np.floor(np.sqrt(np.arange(LF.N_COEF))).astype(int)
    c[deg == 3] = 0.0
    return c


# ------------------------------------------------------------------ moments -> harmonics
def test_moments_give_the_exact_even_harmonics():
    rng = np.random.default_rng(1)
    u = rng.standard_normal((50, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    e = rng.random(50)
    n_bins = 1
    hist = np.zeros((N_BANDS, n_bins))
    hist[0, 0] = e.sum()
    dirs = (u * e[:, None]).sum(axis=0)[None, :]
    dirs4 = (moments4(u) * e[:, None]).sum(axis=0)[None, :]
    assert np.isclose(_energy4(dirs4)[0], e.sum())
    coef = LF.moment_coefficients(hist, dirs, dirs4, win=1)[0]
    ref = LF.sh_orthonormal(u).T @ e / e.sum()
    deg = np.floor(np.sqrt(np.arange(LF.N_COEF))).astype(int)
    assert np.allclose(coef[deg != 3], ref[deg != 3], atol=1e-12)
    assert np.all(coef[deg == 3] == 0.0)


def test_isotropic_bins_and_empty_bins():
    hist = np.zeros((N_BANDS, 3))
    coef = LF.moment_coefficients(hist, np.zeros((3, 3)), np.zeros((3, 15)), win=1)
    assert np.allclose(coef[:, 0], 1 / np.sqrt(4 * np.pi)) and np.all(coef[:, 1:] == 0)
    cov = LF.ambisonic_covariance(coef, 2)
    assert np.allclose(cov[0], np.diag([1] + [1 / 3] * 3 + [1 / 5] * 5), atol=1e-12)


# ------------------------------------------------------------------ coherence
def test_parametric_coherence_isotropic_is_the_diffuse_value():
    coef = np.zeros((4, LF.N_COEF))
    coef[:, 0] = 1 / np.sqrt(4 * np.pi)
    basis = (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0]))
    rho = LF.binaural_coherence(coef, basis, interaural_coherence(C), None, C)
    assert np.array_equal(rho, np.repeat(interaural_coherence(C)[:, None], 4, axis=1))


def test_parametric_coherence_matches_quadrature_of_the_truncated_density():
    """Two points on the ear axis: the closed form against a direct integration."""
    from auralis.engine.bands import CENTERS
    from auralis.engine.hrtf import HEAD_RADIUS
    u = _fib(20000)
    w = np.full(len(u), 1.0 / len(u))
    right = np.array([0.3, -0.9, 0.1])
    right /= np.linalg.norm(right)
    fwd = np.cross([0, 0, 1.0], right)
    fwd /= np.linalg.norm(fwd)
    up = np.cross(right, fwd)
    p = np.exp(6.0 * ((u @ fwd) ** 2 - 1))                       # along the front-back axis
    coef = _coef_of_density(p, u, w)[None, :]
    rho = LF.binaural_coherence(coef, (fwd, up, right), interaural_coherence(C), None, C)[:, 0]
    ptr = LF.sh_orthonormal(u) @ coef[0]
    k = 2 * np.pi * np.asarray(CENTERS) / C * 2 * HEAD_RADIUS
    ref = np.array([(w * ptr * np.cos(kk * (u @ right))).sum() / (w * ptr).sum() for kk in k])
    ref = np.clip(ref, -0.95, 0.95)
    assert np.allclose(rho, ref, atol=2e-3), (rho, ref)
    assert rho[3] > interaural_coherence(C)[3] + 0.1             # 1 kHz: more coherent


class _FakeSet:
    """A head-like kernel set: two points on the ear axis, per band centre."""

    def __init__(self):
        from auralis.engine.bands import CENTERS
        self.u = _fib(3000)
        self.w = np.full(len(self.u), 1.0 / len(self.u))
        k = 2 * np.pi * np.asarray(CENTERS) / C * 0.175
        kern = np.zeros((3, len(self.u), len(CENTERS)))
        kern[0] = np.cos(np.outer(self.u[:, 1], k))
        kern[1] = 1.0 + 0.3 * self.u[:, 1:2]                     # louder from the left
        kern[2] = 1.0 - 0.3 * self.u[:, 1:2]
        self.kern = kern

    def direction_kernels(self):
        return self.kern, self.u, self.w

    def iso(self):
        num = self.w @ self.kern[0]
        return num / np.sqrt((self.w @ self.kern[1]) * (self.w @ self.kern[2]))


def test_measured_set_coherence_isotropic_and_rotated():
    fs = _FakeSet()
    iso = fs.iso()
    coef = np.zeros((2, LF.N_COEF))
    coef[:, 0] = 1 / np.sqrt(4 * np.pi)
    basis = (np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    rho = LF.binaural_coherence(coef, basis, iso, fs, C)
    assert np.allclose(rho, iso[:, None], atol=1e-12)
    # a density along the world y axis is along the head's front-back axis here
    u = _fib(20000)
    w = np.full(len(u), 1.0 / len(u))
    p = np.exp(8.0 * ((u[:, 1]) ** 2 - 1))
    c1 = _coef_of_density(p, u, w)[None, :]
    rho1 = LF.binaural_coherence(c1, basis, iso, fs, C)[:, 0]
    # the same density in the head frame, integrated directly over the kernel directions
    q = LF.sh_orthonormal(fs.u) @ _coef_of_density(np.exp(8.0 * (u[:, 0] ** 2 - 1)), u, w)
    val = [(fs.w * q) @ fs.kern[i] for i in range(3)]
    assert np.allclose(rho1, np.clip(val[0] / np.sqrt(val[1] * val[2]), -0.999, 0.999),
                       atol=1e-6)


# ------------------------------------------------------------------ synthesis
def _echogram(n_bins=600, aniso=True):
    t = (np.arange(n_bins) + 0.5) * 1e-3
    hist = np.exp(-t / 0.12)[None, :] * np.linspace(1, 0.5, N_BANDS)[:, None] * 1e-3
    e = hist.sum(axis=0)
    u = _fib(4000)
    p = np.exp(10.0 * (u[:, 0] ** 2 - 1)) if aniso else np.ones(len(u))
    p /= p.sum()
    dirs = np.outer(e, (p[:, None] * u).sum(axis=0))
    dirs4 = np.outer(e, (p[:, None] * moments4(u)).sum(axis=0))
    return hist, dirs, dirs4


def test_isotropic_density_leaves_the_binaural_tail_unchanged():
    hist, dirs, dirs4 = _echogram(aniso=False)
    dirs4 = np.outer(hist.sum(axis=0), [1 / 5, 1 / 5, 1 / 5] + [0] * 6 + [1 / 15] * 3 + [0] * 3)
    coef = LF.moment_coefficients(hist, np.zeros_like(dirs), dirs4)
    assert np.allclose(coef[:, 1:], 0.0, atol=1e-12)
    coef[:, 1:] = 0.0
    right = np.array([0, -1.0, 0])
    basis = (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), right)
    rho = LF.binaural_coherence(coef, basis, interaural_coherence(C), None, C)
    n = 30000
    a = late_tail_binaural(hist, dirs * 0, 1e-3, 44100, n, right, C, np.random.default_rng(3))
    b = late_tail_binaural(hist, dirs * 0, 1e-3, 44100, n, right, C, np.random.default_rng(3),
                           rho_bins=rho)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_ambisonic_w_is_unchanged_and_covariance_follows_the_density():
    hist, dirs, dirs4 = _echogram()
    coef = LF.moment_coefficients(hist, dirs, dirs4)
    a0 = synthesize_ambisonic([], hist, dirs, 1e-3, 44100, order=2, seed=4)
    a1 = synthesize_ambisonic([], hist, dirs, 1e-3, 44100, order=2, seed=4, late_coef=coef)
    assert np.array_equal(a0[:, 0], a1[:, 0])
    # density along x: the x channel (ACN 3) carries more than y (ACN 1) and z (ACN 2)
    sl = slice(4410, 20000)
    e = (a1[sl] ** 2).sum(axis=0)
    assert e[3] > 2.0 * e[1] and e[3] > 2.0 * e[2]
    cov = LF.ambisonic_covariance(coef[300:301], 2)[0]
    assert np.isclose(e[3] / e[0], cov[3, 3], rtol=0.15)
    assert np.isclose(e[8] / e[0], cov[8, 8], rtol=0.15)     # x^2 - y^2: degree 2
    e0 = (a0[sl] ** 2).sum(axis=0)
    assert abs(e0[8] / e0[0] - 0.2) < 0.03                    # before: isotropic, 1/5


def test_binaural_front_back_field_is_more_coherent():
    hist, dirs, dirs4 = _echogram()
    coef = LF.moment_coefficients(hist, dirs, dirs4)
    kw = dict(forward=(1.0, 0, 0), up=(0, 0, 1.0), seed=2, normalize=False)
    off, _ = synthesize_binaural([], hist, dirs, 1e-3, 44100, C, **kw)
    on, _ = synthesize_binaural([], hist, dirs, 1e-3, 44100, C, late_coef=coef, **kw)
    from auralis.engine.rirmetrics import octave_split
    lo, hi = 4410, 26000
    co = []
    for ir in (off, on):
        li = octave_split(ir[:, 0], 44100, [1000.0])[0][lo:hi]
        ri = octave_split(ir[:, 1], 44100, [1000.0])[0][lo:hi]
        co.append(float(np.dot(li, ri) / np.sqrt(np.dot(li, li) * np.dot(ri, ri))))
    assert abs(co[0]) < 0.1 and co[1] > co[0] + 0.15, co
    # the energy per ear does not move
    assert np.isclose((on ** 2).sum(), (off ** 2).sum(), rtol=0.05)


# ------------------------------------------------------------------ tracers
def _trace_kw(n_bins=800):
    return dict(src=SRC, rcv=RCV, max_bounces=200, max_time=0.8, bin_dt=0.001, n_bins=n_bins,
                speed_of_sound=C, air_db_per_m=air_attenuation_db_per_m(),
                spec_exclude_order=2, energy_cap=1e-6, rcv_radius=0.3)


def test_python_tracer_moments_change_nothing_else():
    sc = _scene()
    kw = _trace_kw()
    h0, d0, s0 = trace_python(sc, n_rays=3000, seed=5, rbs=surface_dims(sc), **kw)
    d4 = np.zeros((kw["n_bins"], 15))
    h1, d1, s1 = trace_python(sc, n_rays=3000, seed=5, rbs=surface_dims(sc), dirs4=d4, **kw)
    assert np.array_equal(h0, h1) and np.array_equal(d0, d1) and s0 == s1
    assert np.allclose(_energy4(d4), h1.sum(axis=0), rtol=1e-9, atol=1e-300)


def _libs():
    out = []
    cpu = N.find_library()
    if cpu:
        out.append(("cpu", cpu))
    emu = os.path.join(ROOT, "auralis", "lib", N.platform_tag(), "libauralis_cuda_emu.so")
    if os.path.isfile(emu):
        out.append(("emu", emu))
    if N.gpu_available():
        out.append(("gpu", N.find_gpu_library()))
    return out


@pytest.mark.parametrize("kind", ["cpu", "emu", "gpu"])
@pytest.mark.parametrize("with_rbs", [False, True])
def test_native_moments_leave_the_old_outputs_bit_identical(kind, with_rbs):
    path = dict(_libs()).get(kind)
    if path is None:
        pytest.skip("no %s library" % kind)
    sc = _scene()
    eng = N.NativeEngine(sc, lib_path=path)
    if not eng.has_moments:
        pytest.skip("%s predates aur_trace3" % eng.version)
    kw = _trace_kw()
    kw.update(n_rays=20_000 if kind != "gpu" else 100_000, seed=9, n_threads=4,
              rbs=surface_dims(sc) if with_rbs else None)
    h0, d0, s0 = eng.trace(**kw)
    d4 = np.zeros((kw["n_bins"], 15))
    h1, d1, s1 = eng.trace(dirs4=d4, **kw)
    eng.close()
    assert np.array_equal(h0, h1) and np.array_equal(d0, d1) and s0 == s1
    e = h1.sum(axis=0)
    ok = e > 1e-6 * e.max()
    assert np.allclose(_energy4(d4)[ok], e[ok], rtol=2e-4)


def test_native_and_python_moments_agree():
    """The normalised late moments of the three tracers, statistically: from seed to seed they
    move by up to 0.02 at 60 k rays and 0.01 at 480 k (detection is a rare-event estimator).
    The box's late field is anisotropic (absorbing ceiling): z^4 0.08 against 0.2 isotropic."""
    libs = dict(_libs())
    if "cpu" not in libs:
        pytest.skip("no native library")
    sc = _scene()
    kw = _trace_kw()
    res = {}
    for kind, path in libs.items():
        eng = N.NativeEngine(sc, lib_path=path)
        if not eng.has_moments:
            pytest.skip("%s predates aur_trace3" % eng.version)
        d4 = np.zeros((kw["n_bins"], 15))
        eng.trace(n_rays=200_000, seed=3, n_threads=4, rbs=surface_dims(sc), dirs4=d4, **kw)
        eng.close()
        res[kind] = d4
    d4 = np.zeros((kw["n_bins"], 15))
    trace_python(sc, n_rays=20_000, seed=3, rbs=surface_dims(sc), dirs4=d4, **kw)
    res["python"] = d4
    norm = {k: v[50:600].sum(axis=0) / _energy4(v[50:600]).sum() for k, v in res.items()}
    for k, v in norm.items():
        assert np.allclose(v, norm["cpu"], atol=0.025), (k, v, norm["cpu"])
    assert norm["cpu"][2] < 0.12 and norm["cpu"][1] > 0.25


def test_bake_option_keeps_w_and_returns_moments():
    sc = _scene()
    cfg = dict(n_rays=4000, seed=5, max_time=0.6, normalize=False, engine="python", fdtd=False,
               ambisonic_order=2)
    src, rcv = SourceDef("S", SRC), ReceiverDef("R", RCV, forward=(1.0, 0, 0))
    r0 = bake(sc, src, rcv, BakeConfig(late_anisotropy=False, **cfg))
    r1 = bake(sc, src, rcv, BakeConfig(late_anisotropy=True, **cfg))
    assert r0.dirs4 is None and r1.dirs4 is not None and r1.dirs4.shape[1] == 15
    assert np.array_equal(r0.ambi[:, 0], r1.ambi[:, 0])
    assert np.array_equal(r0.hist, r1.hist)
    assert not np.array_equal(r0.ir, r1.ir)
