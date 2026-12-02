# -*- coding: utf-8 -*-
"""Fourth-order wall closure of the wave solver (FdtdGrid wall_order4)."""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine.conformal import conformal_corrections  # noqa: E402
from auralis.engine.geometry import make_shoebox  # noqa: E402


def _box(nx, ny, nz, z0=0.0, solid=None):
    """Air cells in a one-cell solid shell, dx = 1, cell k along z at z = k - 1 - z0."""
    s = np.ones((nx + 2, ny + 2, nz + 2), bool)
    s[1:-1, 1:-1, 1:-1] = False
    if solid is not None:
        s |= solid
    v = F.VoxelGrid(solid=s, mat=np.where(s, 0, -1).astype(np.int32),
                    origin=np.array([-1.0, -1.0, -1.0 - z0]), dx=1.0)
    v.air = ~s
    return v


def _run(g, srcs, rcvs, n, f_peak=0.08):
    idx, w = [], []
    for p, a in srcs:
        i, ww = g.taps(p)
        idx.append(i)
        w.append(a * ww)
    st = (np.concatenate(idx), np.concatenate(w))
    return F.run_grid_python(g, F.source_pulse(g.dt, f_peak, n), st, [g.taps(r) for r in rcvs], n)


def _step(g, p1, p0):
    """One lossless step with the formulas of run_grid_python (no faces, no absorbing layer)."""
    n = g.n_air
    p2 = np.empty(n + 1)
    nb, nb2 = g.nb, g.nb2
    i = g.i4
    p2[i] = (g.c4_c * p1[i] + g.c4_nb * sum(p1[nb[i, k]] for k in range(6))
             + g.c4_nb2 * sum(p1[nb2[i, k]] for k in range(6)) - p0[i])
    i = g.i4w
    p2[i] = (g.c_now[i] * p1[i] + g.c_nb[i] * (F._C4_NB * sum(p1[nb[i, k]] for k in range(6))
                                                 + F._C4_NB2 * sum(p1[nb2[i, k]]
                                                                   for k in range(6)))
             + g.c_old[i] * p0[i])
    i = g.i2
    p2[i] = (g.c_now[i] * p1[i] + g.c_nb[i] * sum(p1[nb[i, k]] for k in range(6))
             + g.c_old[i] * p0[i])
    if g.n_links:
        np.add.at(p2, g.l_cell, g.l_k * (p1[g.l_nb] - p1[g.l_cell]))
    p2[n] = 0.0
    return p2


def _scene(deg):
    """Rigid 4 x 3 x 2.5 m room with a box near the floor, turned by deg about z."""
    mat = {"absorption": np.zeros(7), "scattering": np.zeros(7), "transmission": np.zeros(7)}
    sc = make_shoebox((4.0, 3.0, 2.5), wall_material=mat, floor_material=mat,
                      ceiling_material=mat)
    ob = make_shoebox((0.9, 0.5, 0.7), wall_material=mat, floor_material=mat,
                      ceiling_material=mat)
    tv = np.concatenate([np.asarray(sc.tri_verts, np.float64),
                         np.asarray(ob.tri_verts, np.float64) + [1.3, 1.1, 0.13]])
    tm = np.concatenate([np.asarray(sc.tri_mat), np.asarray(ob.tri_mat)]).astype(np.int32)
    th = np.radians(deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    return replace(sc, tri_verts=(tv @ R.T).astype(np.float32), tri_mat=tm), R


def _grid(sc, R, dx, kind, gamma=np.zeros(1)):
    src = R @ np.array([0.6, 0.7, 0.5])
    vox = F.voxelize(sc, dx, src, include_points=[src])
    kw = {}
    if kind != "stair":
        aniso = kind == "aniso"
        phi, fw, st = conformal_corrections(sc, vox, smooth_sweeps=0 if aniso else 8,
                                            per_axis=aniso)
        kw = dict(phi=phi, face_area_w=fw, excess_axis=st.get("excess_axis") if aniso else None)
    return F.FdtdGrid(vox, gamma, 343.0, order=4, wall_order4=True, **kw), src


def test_rigid_face_is_an_exact_image_plane():
    """Box over a rigid floor = doubled box with the image source, to rounding."""
    nx, ny, nz = 30, 22, 12
    src = np.array([8.3, 9.6, 2.2])
    img = src * [1, 1, -1] - [0, 0, 1.0]           # mirror about the floor face z = -0.5
    rcv = [np.array([22.4, 13.1, 1.7]), np.array([18.2, 6.8, 0.3])]
    out = {}
    for w4 in (False, True):
        ga = F.FdtdGrid(_box(nx, ny, nz), np.zeros(1), 1.0, order=4, wall_order4=w4)
        gb = F.FdtdGrid(_box(nx, ny, 2 * nz, float(nz)), np.zeros(1), 1.0, order=4,
                        wall_order4=w4)
        pa = _run(ga, [(src, 1.0)], rcv, 400)
        pb = _run(gb, [(src, 1.0), (img, 1.0)], rcv, 400)
        out[w4] = np.abs(pa - pb).max() / np.abs(pb).max()
    assert out[True] < 1e-12, out             # measured 1e-14
    assert out[False] > 0.05, out             # second-order wall layers: measured ~0.3


@pytest.mark.parametrize("kind", ["stair", "spread", "aniso"])
def test_operator_is_symmetric_and_conserves_energy(kind):
    """Conformal volumes and tangential links included: the operator is symmetric in the
    volume-weighted product, its spectrum lies within the free-space time step, and the
    discrete energy is constant over long runs."""
    sc, R = _scene(30.0)
    g, src = _grid(sc, R, 0.17, kind)
    n = g.n_air
    assert len(g.i2) == 0                     # closed room: every cell at order 4
    ph = g.phi
    rng = np.random.default_rng(3)

    def op(v):
        p1 = np.append(v, 0.0)
        return _step(g, p1, np.zeros_like(p1))[:-1] - 2.0 * v

    # the replica is the reference solver: 30 steps with a source, every cell probed
    pu = F.source_pulse(g.dt, 60.0, 30)
    si, sw = g.taps(src)
    ref = F.run_grid_python(g, pu, (si, sw), [(np.arange(n, dtype=np.int32), np.ones(n))], 30)
    p0, p1 = np.zeros(n + 1), np.zeros(n + 1)
    for it in range(30):
        p2 = _step(g, p1, p0)
        p2[si] += pu[it] * sw
        assert abs(p2[:n].sum() - ref[it, 0]) <= 1e-12 * np.abs(ref).max()
        p0, p1 = p1, p2
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    a, b = u @ (ph * op(v)), v @ (ph * op(u))
    assert abs(a - b) < 1e-12 * (abs(a) + abs(b))
    # largest |eigenvalue| by power iteration on M^1/2 op M^-1/2: within 16 lam^2 < 4
    sq = np.sqrt(ph)
    x = rng.standard_normal(n)
    for _ in range(300):
        y = sq * op(x / sq)
        mu = (x @ y) / (x @ x)
        x = y / np.linalg.norm(y)
    assert -16.0 * g.lam2 - 1e-9 <= mu < 0.0
    x = rng.standard_normal(n) * 1e-3
    p1 = np.append(x - (ph @ x) / ph.sum(), 0.0)
    p0 = p1.copy()
    E = []
    for it in range(3000):
        p2 = _step(g, p1, p0)
        if it % 100 == 0:
            d = p2[:n] - p1[:n]
            E.append(d @ (ph * d) - p2[:n] @ (ph * op(p1[:n])))
        p0, p1 = p1, p2
    E = np.asarray(E)
    assert E.min() > 0.0
    assert np.abs(E / E[0] - 1.0).max() < 1e-11       # measured ~1e-15


@pytest.mark.parametrize("kind,alpha", [("stair", 0.0), ("stair", 0.1), ("aniso", 0.1)])
def test_reciprocity_near_walls(kind, alpha):
    """Source and receiver two to four cells from the walls of a room with an
    obstacle: S -> R = R -> S. Their cells carry no wall damping: a soft source added after
    the division by phi + Gamma would be (phi + Gamma) / phi too strong there."""
    sc, R = _scene(30.0)
    S, Rc = R @ np.array([0.6, 0.62, 0.55]), R @ np.array([3.42, 2.4, 1.95])
    g, _ = _grid(sc, R, 0.17, kind, gamma=F.gamma_from_alpha(np.full(1, alpha)))
    for p in (S, Rc):
        assert np.all(g.Gamma[g.taps(p)[0]] == 0.0)
    n = int(0.3 / g.dt)
    pu = F.source_pulse(g.dt, 60.0, n)
    sr = F.run_grid_python(g, pu, g.source_taps(S), [g.taps(Rc)], n)[:, 0]
    rs = F.run_grid_python(g, pu, g.source_taps(Rc), [g.taps(S)], n)[:, 0]
    assert np.linalg.norm(sr - rs) < 1e-10 * np.linalg.norm(sr)


def test_closure_leaves_the_absorbing_layers_alone():
    """No wall in the interior: the closure changes nothing (open-domain empty pass)."""
    s = np.zeros((40, 30, 30), bool)
    v = F.VoxelGrid(solid=s, mat=np.full(s.shape, -1, np.int32), origin=np.zeros(3), dx=1.0)
    v.air = ~s
    kw = dict(gamma_border=1.0, order=4, pml={"n": 8})
    g0 = F.FdtdGrid(v, np.zeros(1), 1.0, **kw)
    g1 = F.FdtdGrid(v, np.zeros(1), 1.0, wall_order4=True, **kw)
    assert np.array_equal(g0.i4, g1.i4) and g1.n_w4 == 0
    assert np.array_equal(g0.nb, g1.nb) and np.array_equal(g0.nb2, g1.nb2)


def test_wall_filters_and_resonant_sections_decay():
    """Filtering walls (two branches) and a resonant section on 4th-order cells: the field of
    a closed box only decays, as with the default closure."""
    v = _box(24, 18, 14)
    gi, fA, fL = np.array([0.02]), np.array([[0.05, 0.02]]), np.array([[0.02, 0.2]])
    res = [[(0.002, 0.05, 0.004)]]                  # (a, b, w0^2) in grid units
    rms = {}
    for w4 in (False, True):
        g = F.FdtdGrid(v, gi, 1.0, filt_mat=(gi, fA, fL), filt_res=res, order=4,
                       wall_order4=w4)
        assert (g.n_w4 > 0) == w4 and g.n_faces > 0 and g.n_rfaces > 0
        y = F.run_grid_python(g, F.source_pulse(g.dt, 0.05, 6000), g.taps((5.3, 6.6, 4.2)),
                              [g.taps((18.4, 11.1, 9.7)), g.taps((3.5, 15.2, 1.4))], 6000)
        assert np.isfinite(y).all()
        r = np.sqrt(np.mean(y.reshape(6, 1000, 2) ** 2, axis=(1, 2)))
        rms[w4] = r
        assert np.all(np.diff(r[1:]) < 0.0), r            # decays block after block
    # same walls, same losses: the decay rates agree within 5 %
    k = {w: np.log(rms[w][1] / rms[w][-1]) for w in rms}
    assert abs(k[True] / k[False] - 1.0) < 0.05, k


def test_subcell_opening_cells_stay_at_second_order():
    """A link of several faces would leave the 4th-order time step without margin."""
    v = _box(20, 12, 10)
    a = np.ravel_multi_index((3, 3, 3), v.shape)
    b = np.ravel_multi_index((15, 8, 6), v.shape)
    g = F.FdtdGrid(v, np.zeros(1), 1.0, order=4, wall_order4=True,
                   extra_links=(np.array([a]), np.array([b]), np.array([2.5])))
    ia, ib = g.cell_index[3, 3, 3], g.cell_index[15, 8, 6]
    assert set(g.i2.tolist()) == {ia, ib}
    assert (g.nb[g.i2] == g.n_air).sum() == 0          # interior cells: no ghost anyway


def _libs():
    """(native CPU, CUDA emulation, GPU or None) libraries present."""
    from auralis.engine import native as nat
    out = {}
    if nat.find_library():
        out["cpu"] = nat.load_library(nat.find_library())
        emu = os.path.join(os.path.dirname(nat.find_library()), "libauralis_cuda_emu.so")
        if os.path.exists(emu):
            out["emu"] = nat.load_library(emu)
    if nat.gpu_available() and nat.find_gpu_library():
        out["gpu"] = nat.load_library(nat.find_gpu_library())
    return out


def _case_grid(kind):
    """Closure grids whose order-4 cells have their own coefficients (mask 2)."""
    solid = np.zeros((32, 24, 14), bool)
    solid[12:16, 8:12, 1:5] = True                 # an obstacle on the floor
    if kind == "gamma":
        return F.FdtdGrid(_box(30, 22, 12, solid=solid), np.full(1, 0.2), 1.0, order=4,
                          wall_order4=True)
    if kind == "filters":
        gi, fA, fL = np.array([0.02]), np.array([[0.05, 0.02]]), np.array([[0.02, 0.2]])
        return F.FdtdGrid(_box(30, 22, 12, solid=solid), gi, 1.0, filt_mat=(gi, fA, fL),
                          filt_res=[[(0.002, 0.05, 0.004)]], order=4, wall_order4=True)
    if kind == "aniso":
        sc, R = _scene(30.0)
        g, _ = _grid(sc, R, 0.17, "aniso", gamma=F.gamma_from_alpha(np.full(1, 0.1)))
        return g
    # a ground through the absorbing layer, open above
    s = np.zeros((40, 30, 26), bool)
    s[:, :, :10] = True
    v = F.VoxelGrid(solid=s, mat=np.where(s, 0, -1).astype(np.int32), origin=np.zeros(3),
                    dx=1.0)
    v.air = ~s
    return F.FdtdGrid(v, np.full(1, 0.1), 1.0, gamma_border=1.0, order=4, pml={"n": 6},
                      wall_order4=True)


def _case_points(kind, g):
    if kind == "aniso":
        sc, R = _scene(30.0)
        return R @ np.array([0.6, 0.62, 0.55]), [R @ np.array([3.42, 2.4, 1.95])]
    if kind == "ground":
        return np.array([12.3, 14.6, 12.2]), [np.array([28.4, 15.1, 10.7]),
                                               np.array([20.5, 9.2, 15.5])]
    return np.array([6.3, 7.6, 3.2]), [np.array([24.4, 15.1, 1.7]), np.array([16.5, 15.2, 6.5])]


@pytest.mark.parametrize("kind", ["gamma", "filters", "aniso", "ground"])
def test_native_backends_equal_the_python_reference(kind, monkeypatch):
    """Mask 2 on the native CPU kernel, the CUDA emulation (one domain, 2 and 4 devices) and
    the GPU: float32 against the python reference, the native paths bit for bit."""
    libs = _libs()
    if "cpu" not in libs:
        pytest.skip("no native library")
    g = _case_grid(kind)
    assert g.n_w4 > 0
    src, rcvs = _case_points(kind, g)
    n = 600
    pu = F.source_pulse(g.dt, 0.08 if kind != "aniso" else 300.0, n)
    st, rt = g.source_taps(src), [g.taps(r) for r in rcvs]
    ref = F.run_grid_python(g, pu, st, rt, n)
    scale = np.abs(ref).max()
    monkeypatch.delenv("AURALIS_FDTD_GPUS", raising=False)
    out = {name: F.run_grid_native(g, pu, st, rt, n, lib) for name, lib in libs.items()}
    for name, o in out.items():
        assert np.abs(o - ref).max() < 3e-3 * scale, (name, np.abs(o - ref).max() / scale)
    if "emu" in out:
        assert np.array_equal(out["emu"], out["cpu"])
        for devs in ("0,1", "0,1,2,3"):
            monkeypatch.setenv("AURALIS_FDTD_GPUS", devs)
            assert np.array_equal(F.run_grid_native(g, pu, st, rt, n, libs["emu"]), out["emu"])
        monkeypatch.delenv("AURALIS_FDTD_GPUS", raising=False)


def test_mask_values_and_version_guard():
    """A library before the closure would read mask 2 as constant order 4: python instead."""
    assert not F.wall4_supported("auralis-native 2.7.0")
    assert not F.wall4_supported("auralis-cuda 2.8.2")
    assert F.wall4_supported("auralis-native 2.8.0") and F.wall4_supported("auralis-cuda 2.9.0")
    assert F.wall4_supported("auralis-cuda-emu 2.9.0")
    g = _case_grid("gamma")
    m = F.order_mask(g)
    assert set(np.unique(m).tolist()) == {1, 2} and np.array_equal(np.flatnonzero(m == 2), g.i4w)


@pytest.mark.parametrize("closure", ["order2", "order4"])
def test_the_discrete_wall_model_is_the_grid_s_own(closure):
    """A one-cell column: the default grid is exactly the 1D order-2 lattice, the closure the
    1D order-4 one (its mirrored side walls cancel). The reflection measured on the grid off a
    filtering wall with a resonant section is the model's (wall_R_discrete)."""
    from auralis.engine.reflection import wall_closure, wall_R_discrete
    w4 = closure == "order4"
    gi, fA, fL = np.array([0.15]), np.array([[0.05, 0.02]]), np.array([[0.02, 0.2]])
    res = [(0.002, 0.05, 0.004)]

    def column(n, wall):
        sol = np.ones((n + 2, 3, 3), bool)
        sol[1:-1, 1, 1] = False
        mat = np.full(sol.shape, -1, np.int32)
        if wall:
            mat[0, 1, 1] = 0                      # the filtering wall at the start only
        v = F.VoxelGrid(solid=sol, mat=mat, origin=np.zeros(3), dx=1.0)
        v.air = ~sol
        return F.FdtdGrid(v, gi, 1.0, filt_mat=(gi, fA, fL), filt_res=[res], order=4,
                          wall_order4=w4)
    n_steps, q, s0, ext = 9000, 1000, 1500, 4000
    gw, gf = column(4500, True), column(4500 + ext, False)
    pu = F.source_pulse(gw.dt, 0.04, n_steps)
    pw = F.run_grid_python(gw, pu, gw.taps((s0 + 1.0, 1.0, 1.0)), [gw.taps((q + 1.0, 1, 1))],
                           n_steps)[:, 0]
    pf = F.run_grid_python(gf, pu, gf.taps((s0 + ext + 1.0, 1.0, 1.0)),
                           [gf.taps((q + ext + 1.0, 1, 1))], n_steps)[:, 0]
    f = np.fft.rfftfreq(1 << 16, gw.dt)
    Rf, If = np.fft.rfft(pw - pf, 1 << 16), np.fft.rfft(pf, 1 << 16)
    sel = (f > 0.01) & (f < 0.07)                  # 14 to 100 cells per wavelength
    wdt = 2 * np.pi * f[sel] * gw.dt
    if w4:
        Lam = -4.0 * np.sin(0.5 * wdt) ** 2 / gw.lam2
        kdx = np.arccos(4.0 - np.sqrt(9.0 - 3.0 * Lam))
    else:
        kdx = 2.0 * np.arcsin(np.sin(0.5 * wdt) / gw.lam)
    meas = Rf[sel] / If[sel] * np.exp(2j * kdx * q)
    with wall_closure(closure):
        model = wall_R_discrete(f[sel], gi[0], fA[0], fL[0], gw.dt, gw.lam, res=res)
    assert np.abs(meas - model).max() < 1e-4, np.abs(meas - model).max()


def test_rigid_closure_runs_on_the_native_kernels():
    """Rigid faces and unit volumes: a table change only (mask 1), the order-4 kernels run it
    as before; with an absorbing floor the mask-2 cells run natively too."""
    from auralis.engine import native as nat
    if not nat.find_library():
        pytest.skip("no native library")
    lib = nat.load_library(nat.find_library())
    solid = np.zeros((32, 24, 14), bool)
    solid[12:16, 8:12, 1:5] = True                 # an obstacle on the floor
    g = F.FdtdGrid(_box(30, 22, 12, solid=solid), np.zeros(1), 1.0, order=4, wall_order4=True)
    assert g.n_w4 == 0 and len(g.i2) == 0
    st, rt = g.taps((6.3, 7.6, 3.2)), [g.taps((24.4, 15.1, 1.7))]
    pu = F.source_pulse(g.dt, 0.08, 500)
    ref = F.run_grid_python(g, pu, st, rt, 500)
    out = F.run_grid_native(g, pu, st, rt, 500, lib)
    assert np.abs(out - ref).max() < 3e-3 * np.abs(ref).max()     # float32: measured 7.7e-4
    gw = F.FdtdGrid(_box(30, 22, 12, solid=solid), np.full(1, 0.2), 1.0, order=4,
                    wall_order4=True)
    assert gw.n_w4 > 0
    refw = F.run_grid_python(gw, pu, st, rt, 500)
    outw = F.run_grid_native(gw, pu, st, rt, 500, lib)
    assert np.abs(outw - refw).max() < 3e-3 * np.abs(refw).max()


@pytest.mark.parametrize("case_name", ["closed", "open"])
def test_a_slab_built_closure_equals_the_whole_grid(case_name, monkeypatch):
    """Each slab its own FdtdGrid with the closure (sub boxes, absorbing zone in the whole
    box's coordinates): the same floats as the whole grid, 3 slabs on the emulation."""
    from auralis.engine import native as nat
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_fdtd_multi_device import _closed, _open
    emu = os.path.join(os.path.dirname(nat.find_library() or ""), "libauralis_cuda_emu.so")
    if not os.path.isfile(emu) or not hasattr(nat.load_library(emu), "aur_fdtd_slabs_create"):
        pytest.skip("no emulation library with aur_fdtd_slabs_create")
    lib = nat.load_library(emu)

    def run(slabs):
        monkeypatch.setattr(F, "_pick_fdtd_backend", lambda engine, grid=None: (
            (grid.runner, "slabs") if getattr(grid, "wide_index", False) else
            (lambda *a, **k: F.run_grid_native(*a, lib=lib, **k), "native")))
        monkeypatch.setenv("AURALIS_FDTD_DENSE_LIB", emu)
        if slabs:
            monkeypatch.setenv("AURALIS_FDTD_SLABS", "1")
            monkeypatch.setenv("AURALIS_FDTD_SLABS_LIB", emu)
            monkeypatch.setenv("AURALIS_FDTD_GPUS", slabs)
        else:
            monkeypatch.delenv("AURALIS_FDTD_SLABS", raising=False)
            monkeypatch.delenv("AURALIS_FDTD_GPUS", raising=False)
        F._VOX_CACHE.clear()
        F._CONF_CACHE.clear()
        sc, src, rcvs, fc = (_closed if case_name == "closed" else _open)()
        ir, _ = F.run_low_band(sc, src, rcvs, fs=8000, duration=0.06, f_cross=fc,
                               speed_of_sound=343.0, conformal_aniso=True, wall_order4=True)
        return np.asarray(ir)
    ref = run(None)
    out = run("0,1,2")
    assert np.abs(ref).max() > 0
    assert np.array_equal(out, ref), np.abs(out - ref).max() / np.abs(ref).max()
