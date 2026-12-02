# -*- coding: utf-8 -*-
"""Paths over two edges: the generalized Fresnel integral, the uniform coefficient and its
limits, a thick screen against an exact solution, two screens on a ground, the exact filters,
and closed rooms left unchanged."""

import os
import sys
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from auralis.engine import ground, poromat, reflection                        # noqa: E402
from auralis.engine import materials as mat_lib                               # noqa: E402
from auralis.engine.bands import interp_band_gains                            # noqa: E402
from auralis.engine.diffraction import (EdgePairWedge, _edge_pairs,  # noqa: E402
                                        compute_diffraction,
                                        compute_double_diffraction, double_coefficient,
                                        double_transition, extract_edges, fresnel_F,
                                        gen_fresnel, utd_coefficient)
from auralis.engine.geometry import (NumpyRaycaster, SceneData, add_box,    # noqa: E402
                                     box_triangles, extract_planes, make_shoebox)
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402
from edge_bem_reference import engine_field, engine_scene, shapes            # noqa: E402

C = 343.0
FS = 48000


def test_generalized_fresnel_integral_matches_its_closed_forms():
    # G(0, y) = sign(y)/4 e^{jy^2} erfc(e^{j pi/4} |y|) = sign(y)/4 w(|y| e^{3j pi/4})
    for y in (-3.0, -0.4, 0.05, 0.7, 2.0, 6.0):
        ref = np.sign(y) / 4.0 * ground.faddeeva(abs(y) * np.exp(0.75j * np.pi))
        assert abs(gen_fresnel(0.0, y) - ref) < 1e-7, y
    # near the pole: y/(2 pi) int_x^inf dt/(t^2 + y^2) = atan(y/x)/(2 pi)
    assert abs(gen_fresnel(1e-4, 1e-5) - np.arctan(0.1) / (2.0 * np.pi)) < 1e-5
    # uncoupled edges: the transition function is the UTD product F(a^2) F(b^2)
    a, b = np.meshgrid([0.2, 0.9, 2.5, 3.9], [0.3, 1.7, 3.5])
    t0 = 4j * np.pi * a * b * (gen_fresnel(a, b) + gen_fresnel(b, a))
    assert np.abs(t0 - fresnel_F(a * a) * fresnel_F(b * b)).max() < 1e-5
    # and the coupled function joins the product where the product is used
    for w in (0.3, 0.9, 0.999):
        q = np.sqrt(1 - w * w)
        x, z = 3.99, 6.0
        direct = 2j * np.pi * x * z / q * (gen_fresnel(x, (z + w * x) / q)
                                           + gen_fresnel(z, (x + w * z) / q)
                                           + gen_fresnel(x, (z - w * x) / q)
                                           + gen_fresnel(z, (x - w * z) / q))
        assert abs(direct - double_transition(4.01, 6.0, w)) < 3e-3


def _thick_levels(ell, s1=5.0, s2=4.0, th_s=0.4, th_r=0.3, freqs=(63.0, 250.0, 1000.0)):
    """Paths over a screen ell thick against a half-plane, dB, source and receiver th_s and
    th_r below the top on either side."""
    out = []
    for f in freqs:
        k = np.array([2.0 * np.pi * f / C])
        phi0, phi = np.pi / 2 - th_s, 1.5 * np.pi + th_r
        dh = utd_coefficient(phi, phi0, 2.0, k, s1 * s2 / (s1 + s2))[0]
        ph = abs(dh) / np.sqrt(s1 * s2 * (s1 + s2))
        w = np.sqrt(s1 * s2 / ((s1 + ell) * (ell + s2)))
        d12 = double_coefficient((0.0, 1.5 * np.pi - phi0, 1.5, None, None),
                                 (np.pi + th_r, 0.0, 1.5, None, None), k,
                                 s1 * ell / (s1 + ell), ell * s2 / (ell + s2), w, True)[0]
        out.append(20 * np.log10(abs(d12) / np.sqrt(s1 * ell * s2 * (s1 + ell + s2)) / ph))
    return np.array(out)


def test_a_vanishing_thickness_gives_the_half_plane():
    """The uniform coefficient goes to the half-plane as the top narrows; the product of two
    UTD coefficients would go to zero."""
    assert np.abs(_thick_levels(1e-3)).max() < 0.6
    assert np.abs(_thick_levels(0.06)).max() < 1.5            # the merge threshold
    k = np.array([2.0 * np.pi * 250.0 / C])
    ell, s1, s2 = 1e-3, 5.0, 4.0
    prod = double_coefficient((0.0, 1.5 * np.pi - 1.17, 1.5, None, None),
                              (np.pi + 0.3, 0.0, 1.5, None, None), k,
                              s1 * ell / (s1 + ell), ell * s2 / (ell + s2), 0.0, True)[0]
    unif = double_coefficient((0.0, 1.5 * np.pi - 1.17, 1.5, None, None),
                              (np.pi + 0.3, 0.0, 1.5, None, None), k,
                              s1 * ell / (s1 + ell), ell * s2 / (ell + s2),
                              np.sqrt(s1 * s2 / ((s1 + ell) * (ell + s2))), True)[0]
    assert abs(prod) < 0.1 * abs(unif)


def test_the_coefficient_is_reciprocal():
    k = 2.0 * np.pi * np.array([80.0, 500.0, 3000.0]) / C
    a = double_coefficient((0.4, 2.2, 1.5, None, None), (3.6, 0.9, 1.7, None, None), k,
                           1.3, 0.8, 0.6, False)
    b = double_coefficient((0.9, 3.6, 1.7, None, None), (2.2, 0.4, 1.5, None, None), k,
                           0.8, 1.3, 0.6, False)
    assert np.allclose(a, b, rtol=1e-9)


# exact 3D solution (2.5D boundary elements, tools/edge_bem_reference.py): a rigid screen 3 m
# high and 1 m thick at 5 m on a rigid ground, source at 0.5 m, receiver at 1.5 m and 10 m,
# level re free field (dB)
_THICK_EXACT = {0.0: {63.0: -6.75, 100.0: -17.31, 160.0: -10.94, 250.0: -20.08},
                8.0: {63.0: -4.37, 100.0: -12.18, 160.0: -11.14}}


def test_thick_screen_matches_the_exact_solution():
    """Behind a thick screen no single edge sees both ends: first order has no path at all.
    The paths over the two top edges (with the ground before and after them) are within
    0.9 dB of the exact solution, also for rays oblique to the edges (receiver 8 m along)."""
    sc = engine_scene(shapes("thick", 3.0, 5.0, 1.0, 3.0))
    src = np.array([0.0, 0.0, 0.5])
    for dy, ref in _THICK_EXACT.items():
        rcv = np.array([10.0, dy, 1.5])
        f = np.array(sorted(ref))
        first, n1 = engine_field(sc, src, rcv, f, C, order2=False)
        both, n2 = engine_field(sc, src, rcv, f, C)
        assert n1 == 0 and n2 == 4
        err = 20 * np.log10(np.abs(both)) - np.array([ref[x] for x in f])
        assert np.abs(err).max() < 0.9, (dy, np.round(err, 2))


# the same exact solution for a screen 2 cm thick: one merged half-plane edge, first order
_THIN_EXACT = {0.0: {63.0: -4.22, 100.0: -15.28, 160.0: -10.09, 250.0: -13.52},
               8.0: {63.0: -2.39, 100.0: -8.29}}


def test_thin_screen_first_order_matches_the_exact_solution():
    """Over a 2 cm screen on a ground, the four first-order paths are within 1.1 dB of the
    exact solution, also for rays oblique to the edge (receiver 8 m along it, where the
    1/sin(beta) of the coefficient matters). The screen's foot on the ground is no edge: as
    one it added a path 5.7 dB too strong at 100 Hz."""
    sc = engine_scene(shapes("thin", 3.0, 5.0, 1.0, 3.0))
    src = np.array([0.0, 0.0, 0.5])
    for dy, ref in _THIN_EXACT.items():
        f = np.array(sorted(ref))
        p, n = engine_field(sc, src, np.array([10.0, dy, 1.5]), f, C, order2=False)
        assert n == 4
        err = 20 * np.log10(np.abs(p)) - np.array([ref[x] for x in f])
        assert np.abs(err).max() < 1.1, (dy, np.round(err, 2))


def _screens_on_ground(spec, gap=3.0, h1=3.0, h2=3.0):
    def quad(x, h):
        return [[[x, -20, 0], [x, 20, 0], [x, 20, h]], [[x, -20, 0], [x, 20, h], [x, -20, h]]]
    tv = np.array([[[-30, -30, 0], [40, -30, 0], [40, 30, 0]],
                   [[-30, -30, 0], [40, 30, 0], [-30, 30, 0]]]
                  + quad(5 - gap / 2, h1) + quad(5 + gap / 2, h2), float)
    al = np.vstack([poromat.alpha_bands(spec), np.zeros(7)])
    return SceneData(tv, np.array([0, 0, 1, 1, 1, 1], np.int32), al, np.zeros_like(al),
                     np.zeros_like(al), mat_phys=[spec, None], mat_names=["ground", "screen"])


def test_two_screens_get_the_paths_over_both_tops_with_the_ground_around_them():
    """Two thin screens 3 m apart on a ground: one path over both tops and the variants that
    reflect on the ground before the first, between them and/or after the second (eight in
    all), at the lengths of the unfolded paths. Without the reflections between: four."""
    sc = _screens_on_ground(ground.ground_spec("D"))
    planes, tp = extract_planes(sc, 48)
    tab = reflection.build_admittance_table(sc.absorption, sc.mat_phys)
    src, rcv = np.array([0.0, 0.0, 0.5]), np.array([10.0, 0.0, 1.5])
    edges = extract_edges(sc)
    t1, t2 = np.array([3.5, 0.0, 3.0]), np.array([6.5, 0.0, 3.0])
    mir = np.array([1.0, 1.0, -1.0])
    for between, mids, orders in ((False, (t2,), [2, 3, 3, 4]),
                                  (True, (t2, t2 * mir), [2, 3, 3, 3, 4, 4, 4, 5])):
        evs = compute_double_diffraction(sc, NumpyRaycaster(sc), edges, src, rcv, np.zeros(7),
                                         C, refl_amp=np.sqrt(sc.reflectance()), planes=planes,
                                         tri_plane=tp, adm_table=tab, spherical=True,
                                         between=between)
        evs = [e for e in evs if e.time * C < 20.0]
        want = sorted(np.linalg.norm(t1 - s) + np.linalg.norm(m - t1) + np.linalg.norm(r - t2)
                      for s in (src, src * mir) for m in mids for r in (rcv, rcv * mir))
        assert np.allclose(sorted(e.time * C for e in evs), want, atol=1e-6)
        assert sorted(e.order for e in evs) == orders
        assert all(e.exact and isinstance(e.wedge, EdgePairWedge) and not e.wedge.half
                   for e in evs)
        assert sum(e.wedge.between for e in evs) == (4 if between else 0)


def test_two_slab_screens_get_all_their_ground_paths():
    """Screens 2 cm thick are merged half-plane edges standing for their slab. A steep leg from
    the ground clips the slab corner near the edge: it must not count as blocked, so the slabs
    get the same eight paths as thin sheets."""
    sc = engine_scene(shapes("double", 3.0, 5.0, 1.0, 3.0))
    planes, tp = extract_planes(sc, 48)
    tab = reflection.build_admittance_table(sc.absorption, sc.mat_phys)
    src, rcv = np.array([0.0, 0.0, 0.5]), np.array([10.0, 0.0, 1.5])
    evs = compute_double_diffraction(sc, NumpyRaycaster(sc), extract_edges(sc), src, rcv,
                                     np.zeros(7), C, refl_amp=np.sqrt(sc.reflectance()),
                                     planes=planes, tri_plane=tp, adm_table=tab, spherical=True)
    t1, t2, mir = np.array([3.5, 0.0, 3.0]), np.array([6.5, 0.0, 3.0]), np.array([1.0, 1.0, -1.0])
    want = sorted(np.linalg.norm(t1 - s) + np.linalg.norm(m - t1) + np.linalg.norm(r - t2)
                  for s in (src, src * mir) for m in (t2, t2 * mir) for r in (rcv, rcv * mir))
    got = sorted(e.time * C for e in evs if e.time * C < 25.0)
    assert np.allclose(got, want, atol=1e-6), np.round(got, 2)


def test_rows_of_beams_pair_only_neighbouring_edges():
    """Over rows of beams at one height, the ray from one top edge to a far one grazes the
    tops in between, which diffract it too: those paths are of higher order and left out.
    Only neighbouring top edges pair up (7 pairs, both ways, over 4 beams)."""
    g = np.array([[[-30, -30, 0], [40, -30, 0], [40, 30, 0]],
                  [[-30, -30, 0], [40, 30, 0], [-30, 30, 0]]], float)
    tv, tm = [g], [np.zeros(2, np.int32)]
    for x in (1.0, 2.0, 3.0, 4.0):
        t, _ = box_triangles((0.1, 10.0, 0.5), (x, -5.0, 0.0), inward=False)
        tv.append(t)
        tm.append(np.ones(len(t), np.int32))
    al = np.zeros((2, 7))
    sc = SceneData(np.concatenate(tv), np.concatenate(tm), al, al.copy(), al.copy(),
                   mat_names=["ground", "beam"])
    edges = extract_edges(sc)

    def top(e):
        return abs(e.e[1]) > 0.99 and abs(e.a[2] - 0.5) < 1e-6

    pairs = [(i, j) for i, j in _edge_pairs(edges) if top(edges[i]) and top(edges[j])]
    assert len(pairs) == 14
    xs = {i: round(float(edges[i].a[0]), 2) for i, _ in pairs}
    assert all(abs(xs[i] - round(float(edges[j].a[0]), 2)) <= 0.91 for i, j in pairs)


def test_a_thin_slab_stays_one_half_plane():
    """A screen thinner than the merge width is one half-plane edge: no path over two edges
    joins its faces, and the response does not change."""
    tv, _ = box_triangles((8.0, 0.02, 3.0), (-4.0, -0.01, 0.0), inward=False)
    g = np.array([[[-30, -30, 0], [30, -30, 0], [30, 30, 0]],
                  [[-30, -30, 0], [30, 30, 0], [-30, 30, 0]]], float)
    mats = [mat_lib.get_preset("concrete"), mat_lib.get_preset("concrete")]
    sc = SceneData.from_materials(np.concatenate([g, tv]),
                                  np.array([0, 0] + [1] * len(tv), np.int32), mats,
                                  ["ground", "screen"])
    src, rcv = np.array([0.0, -4.0, 1.0]), np.array([0.5, 5.0, 1.5])
    evs = compute_double_diffraction(sc, NumpyRaycaster(sc), extract_edges(sc), src, rcv,
                                     np.zeros(7), C)
    assert all(e.time * C > 50.0 for e in evs)     # only via the far borders of the ground
    cfg = BakeConfig(fs=FS, n_rays=300, max_time=0.1, normalize=False, n_threads=2,
                     spherical_reflection=True)
    a = bake(sc, SourceDef("S", src), ReceiverDef("R", rcv), cfg)
    b = bake(sc, SourceDef("S", src), ReceiverDef("R", rcv),
             replace(cfg, diffraction_order2=False))
    assert np.array_equal(a.ir, b.ir)


def _thick_on_ground(spec):
    g = np.array([[[-30, -30, 0], [40, -30, 0], [40, 30, 0]],
                  [[-30, -30, 0], [40, 30, 0], [-30, 30, 0]]], float)
    tv, _ = box_triangles((1.0, 40.0, 2.0), (4.5, -20.0, 0.0), inward=False)
    al = np.vstack([poromat.alpha_bands(spec), np.zeros(7)])
    return SceneData(np.concatenate([g, tv]), np.array([0, 0] + [1] * len(tv), np.int32), al,
                     np.zeros_like(al), np.zeros_like(al), mat_phys=[spec, None],
                     mat_names=["ground", "wall"])


def test_spectrum_on_the_filter_grid_follows_the_coefficient():
    """The long filter takes the coefficient from a coarse grid below the frequency where every
    term reaches the plain product: within 0.3 % of the direct evaluation."""
    wedge = EdgePairWedge(first=(0.0, 3.6, 1.5, None, None), second=(3.4, 0.0, 1.5, None, None),
                          L1=0.8, L2=0.75, w=0.75, half=True, c=C, sinb=0.9)
    f = np.fft.rfftfreq(16384, 1.0 / FS)[1:]
    d, dc = wedge.spectrum(f, interp_band_gains)
    ref = wedge.coefficient(2.0 * np.pi * f / C)
    assert np.abs(d / ref - 1.0).max() < 3e-3
    assert np.allclose(dc, np.abs(wedge.coefficient(2.0 * np.pi * np.array(
        [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]) / C)), rtol=1e-9)


def test_rendered_paths_over_a_thick_wall_match_their_closed_form_sum():
    """In an open scene the paths over two edges are exact events: the rendered response is
    the sum of their complex spectra (uniform coefficient, spherical-wave ground)."""
    sc = _thick_on_ground(ground.ground_spec("C"))
    src, rcv = np.array([0.0, 0.0, 0.5]), np.array([10.0, 0.0, 1.0])
    cfg = BakeConfig(fs=FS, n_rays=200, ism_order=2, max_time=0.1, normalize=False,
                     ambisonic_order=1, rbs_scattering=False, n_threads=2,
                     diffraction_order2=None)
    res = bake(sc, SourceDef("S", src), ReceiverDef("R", rcv), cfg)
    tab = reflection.build_admittance_table(sc.absorption, sc.mat_phys)
    paths = [e for e in res.events if float(np.max(e.amps)) > 0.0]
    assert paths and all(isinstance(e.wedge, EdgePairWedge) and e.exact for e in paths)
    n = 1 << 16
    f = np.fft.rfftfreq(n, 1.0 / FS)
    fq = np.maximum(f, 1.0)
    P = np.zeros(len(f), complex)
    for e in paths:
        d, dc = reflection._wedge_spectrum(fq, e.wedge)
        mags = (reflection.band_R_mag(e.bounces, tab) if e.bounces else np.ones(7)) * dc
        q = reflection._bounce_product(fq, e.bounces, tab) if e.bounces else 1.0
        P += interp_band_gains(fq, e.amps / mags) * d * q * np.exp(-2j * np.pi * f * e.time)
    H = np.fft.rfft(np.asarray(res.ambi[:, 0]), n)
    for x in (125.0, 250.0, 500.0, 1000.0, 2000.0):
        m = (f >= x * 2 ** (-1 / 6)) & (f < x * 2 ** (1 / 6))
        e_db = 10 * np.log10(np.sum(np.abs(H[m]) ** 2) / np.sum(np.abs(P[m]) ** 2))
        assert abs(e_db) < 0.3, (x, e_db)


def test_closed_rooms_do_not_change():
    """In a closed room the paths over two edges stay off, also when they follow the open-scene
    paths (None): the bake is the same as with the option off, to the bit. Forced on, the
    pillar's edges give paths."""
    sc = add_box(make_shoebox((12.0, 9.0, 3.0)), (0.6, 0.6, 3.0), (5.7, 4.2, 0.0),
                 mat_lib.get_preset("concrete"))
    src, rcv = SourceDef("S", (2.0, 4.5, 1.5)), ReceiverDef("R", (10.0, 4.5, 1.5))
    cfg = BakeConfig(fs=FS, n_rays=500, max_time=0.3, n_threads=2, seed=5,
                     diffraction_order2=None)
    a = bake(sc, src, rcv, cfg)
    b = bake(sc, src, rcv, replace(cfg, diffraction_order2=False))
    assert np.array_equal(a.ir, b.ir)
    assert not any(isinstance(e.wedge, EdgePairWedge) for e in a.events)
    c = bake(sc, src, rcv, replace(cfg, diffraction_order2=True))
    assert any(isinstance(e.wedge, EdgePairWedge) for e in c.events)
