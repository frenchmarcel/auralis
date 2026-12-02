# -*- coding: utf-8 -*-
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine import subcell  # noqa: E402
from auralis.engine.geometry import add_box, make_shoebox  # noqa: E402

DX = 0.1
FC = 343.0 / (9.0 * 1.5 * DX)          # wave_dx(FC) = DX
SRC, RCV = np.array([0.5, 0.4, 0.4]), np.array([1.7, 0.4, 0.4])


def _rooms(gap, thick=0.2, alpha=0.05, x0=1.0):
    """Two rooms 0.8 m wide and high behind a partition (x x0 to x0 + thick; x0 = 1: two of
    1 m) with a full-height slot of width `gap` (0: none) at y = 0.4."""
    mat = {"absorption": np.full(7, alpha), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    sc = make_shoebox((2.0 + thick, 0.8, 0.8), wall_material=mat, floor_material=mat,
                      ceiling_material=mat)
    y0 = 0.4 - 0.5 * gap
    sc = add_box(sc, (thick, y0, 0.8), (x0, 0.0, 0.0), mat)
    return add_box(sc, (thick, 0.8 - y0 - gap, 0.8), (x0, y0 + gap, 0.0), mat)


def test_a_slot_narrower_than_the_cell_joins_the_rooms_with_its_conductance():
    sc = _rooms(0.04)
    vox = F.voxelize(sc, DX, SRC)
    assert not vox.air[vox.index_of(RCV)]                     # the voxel rule closes the slot
    nv, links, st = subcell.open_pockets(sc, vox)
    assert nv is not vox and not vox.air[vox.index_of(RCV)]   # the cached grid is untouched
    assert nv.air[nv.index_of(RCV)] and len(st["opened"]) == 1
    w = st["opened"][0]["w"]
    # g H / (L dx) = 0.04 * 0.8 / (0.2 * 0.1) = 1.6 faces, less the spreading at both mouths
    assert 1.0 < w < 1.8, w
    assert abs(links[2].sum() - w) < 1e-9 * w
    assert st["opened"][0]["flux_balance"] < 1e-2
    # each part of the slot feeds the facing part of the other mouth: along the slot's height
    # (z) the links join cells about one cell apart at most, never the top to the bottom
    za = np.unravel_index(links[0], nv.shape)[2]
    zb = np.unravel_index(links[1], nv.shape)[2]
    assert np.sum(links[2] * np.abs(za - zb)) / w < 1.0


def test_a_wall_without_gap_stays_closed():
    sc = _rooms(0.0)
    vox = F.voxelize(sc, DX, SRC)
    nv, links, st = subcell.open_pockets(sc, vox)
    assert links is None and nv is vox and st["n_pockets"] >= 1 and not st["opened"]


def test_the_rooms_resonate_through_the_slot_at_the_helmholtz_frequency():
    """Two closed rooms joined by a neck: f = c / (2 pi) sqrt(G (1/V1 + 1/V2)) with
    G = g H / (L + 2 d), d the end correction of a slit of width g in a wall W wide,
    (g / pi)(1 - ln(pi g / (2 W))). A 3 cm slit through 0.5 m of wall, 4 cm cells: the
    links carry the slit's inertance, the grid its radiation at both mouths."""
    g, L, W, H, V = 0.03, 0.5, 0.8, 0.8, 0.64
    sc = _rooms(g, thick=L, alpha=0.02)
    rcv = np.array([1.0 + L + 0.5, 0.4, 0.4])
    kw = dict(fs=2000, duration=4.0, f_cross=FC, speed_of_sound=343.0, engine="auto")
    os.environ["AURALIS_FDTD_SUBCELL"] = "0"
    try:
        with pytest.raises(ValueError):
            F.run_low_band(sc, SRC, rcv, **kw)
    finally:
        os.environ.pop("AURALIS_FDTD_SUBCELL", None)
    os.environ["AURALIS_FDTD_SUBSONIC_HZ"] = "0"
    try:
        ir, _info = F.run_low_band(sc, SRC, rcv, **kw)
    finally:
        os.environ.pop("AURALIS_FDTD_SUBSONIC_HZ", None)
    assert np.all(np.isfinite(ir))
    n = len(ir)
    spec = np.abs(np.fft.rfft(ir, 16 * n))
    f = np.fft.rfftfreq(16 * n, 1.0 / kw["fs"])
    k = (f > 5.0) & (f < 120.0)
    f_peak = f[k][np.argmax(spec[k])]
    d = (g / np.pi) * (1.0 - np.log(np.pi * g / (2.0 * W)))
    f_h = 343.0 / (2.0 * np.pi) * np.sqrt(g * H / (L + 2.0 * d) * 2.0 / V)
    assert abs(f_peak / f_h - 1.0) < 0.05, (f_peak, f_h)


@pytest.mark.parametrize("x0", [1.0, 0.7], ids=["equal", "unequal"])
def test_a_source_on_the_other_side_gets_the_same_links(x0):
    """The joined air seen from either room: the same links, computed once. Also for rooms of
    unequal volume, where the pocket threshold (1 % of the source's air) differs by side."""
    sc = _rooms(0.04, x0=x0)
    subcell._CACHE.clear()
    subcell._CACHE_JOINED.clear()
    va = F.voxelize(sc, DX, SRC)
    na, la, _sa = subcell.open_pockets(sc, va)
    vb = F.voxelize(sc, DX, RCV)
    nb, lb, _sb = subcell.open_pockets(sc, vb)
    assert np.array_equal(na.air, nb.air)
    assert all(np.array_equal(x, y) for x, y in zip(la, lb))


def _rooms_two_slots(wide, narrow, thick=0.2):
    """_rooms with a second, narrower full-height slot at y = 0.1."""
    mat = {"absorption": np.full(7, 0.05), "scattering": np.full(7, 0.1),
           "transmission": np.zeros(7)}
    sc = make_shoebox((2.0 + thick, 0.8, 0.8), wall_material=mat, floor_material=mat,
                      ceiling_material=mat)
    ya, yb = 0.4 - 0.5 * wide, 0.1 - 0.5 * narrow
    sc = add_box(sc, (thick, yb, 0.8), (1.0, 0.0, 0.0), mat)
    sc = add_box(sc, (thick, ya - yb - narrow, 0.8), (1.0, yb + narrow, 0.0), mat)
    return add_box(sc, (thick, 0.8 - ya - wide, 0.8), (1.0, ya + wide, 0.0), mat)


def _channel_box(vox):
    """(largest pocket, first and last coarse cells of its channel box), as pocket_links."""
    reach = max(4, int(np.ceil(0.6 / DX)))
    pockets, _n = subcell.find_pockets(vox, reach, 0.01)
    pk = max(pockets, key=lambda p: int(p.sum()))
    near = vox.solid & subcell._dilate(vox.air, reach) & subcell._dilate(pk, reach)
    ijk = np.argwhere(near)
    lo = np.maximum(ijk.min(axis=0) - 1, 0)
    hi = np.minimum(ijk.max(axis=0) + 2, np.asarray(vox.shape))
    return pk, lo, hi


def test_both_rooms_get_the_same_conductance_in_the_same_iterations():
    """Seen from either room, the channel is the same problem in -v: the same conductance to
    the last bit, in the same few iterations of the multigrid solve. The Jacobi CG it replaces
    took 13 times more iterations from one side of a door than from the other."""
    sc = _rooms(0.04, x0=0.7)
    stats = []
    for p in (SRC, RCV):
        subcell._CACHE.clear()
        subcell._CACHE_JOINED.clear()
        _nv, _links, st = subcell.open_pockets(sc, F.voxelize(sc, DX, p))
        stats.append(st["opened"][0])
    a, b = stats
    assert (a["w"], a["w_h"], a["w_2h"]) == (b["w"], b["w_h"], b["w_2h"])
    assert a["cg_iter"] == b["cg_iter"] and max(a["cg_iter"]) <= 25
    assert a["n_mouth"] == b["n_mouth"][::-1]


def test_the_solve_on_the_cells_that_carry_flux_matches_the_whole_box():
    """At h, only the coarse cells where the flux at 2 h is above 1e-6 of the total are
    solved: the same conductance as the whole box to 1e-5, with fewer unknowns."""
    sc = _rooms(0.04)
    vox = F.voxelize(sc, DX, SRC)
    pk, lo, hi = _channel_box(vox)
    half = subcell.channel_flux(sc, vox, pk, lo, hi, 6, activity=True)
    active = subcell._dilate(half["activity"] > 1e-6 * half["G"], 1)
    part = subcell.channel_flux(sc, vox, pk, lo, hi, 12, active=active)
    whole = subcell.channel_flux(sc, vox, pk, lo, hi, 12)
    assert part["restricted"] and part["n_u"] < whole["n_u"]
    assert abs(part["G"] / whole["G"] - 1.0) < 1e-5


def test_a_gap_that_only_opens_at_h_is_not_left_out():
    """A 1.6 cm slot is closed on the 2 h grid (h = 1.67 cm) and open at h. Cells kept around
    the wide slot only: the check sees the path through the cells left out, and the whole box
    is solved."""
    sc = _rooms_two_slots(0.04, 0.016)
    vox = F.voxelize(sc, DX, SRC)
    pk, lo, hi = _channel_box(vox)
    half = subcell.channel_flux(sc, vox, pk, lo, hi, 6, activity=True)
    active = subcell._dilate(half["activity"] > 1e-6 * half["G"], 1)
    y = vox.origin[1] + DX * np.arange(lo[1], hi[1])
    active[:, y < 0.25, :] = False
    part = subcell.channel_flux(sc, vox, pk, lo, hi, 16, active=active)
    whole = subcell.channel_flux(sc, vox, pk, lo, hi, 16)
    single = _rooms(0.04)
    vs = F.voxelize(single, DX, SRC)
    pks, los, his = _channel_box(vs)
    alone = subcell.channel_flux(single, vs, pks, los, his, 16)
    assert whole["G"] > 1.05 * alone["G"]            # the narrow slot carries flux at h
    assert not part["restricted"] and part["G"] == whole["G"]


def _log_sinkhorn(X, a, Y, b, eps, n_iter=2000, tol=1e-9):
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
    f, g = np.zeros(len(a)), np.zeros(len(b))
    for _ in range(n_iter):
        M = (g[None, :] - C) / eps
        f = eps * (np.log(a) - (M.max(axis=1)
                                + np.log(np.exp(M - M.max(axis=1)[:, None]).sum(axis=1))))
        M = (f[:, None] - C) / eps
        g = eps * (np.log(b) - (M.max(axis=0)
                                + np.log(np.exp(M - M.max(axis=0)[None, :]).sum(axis=0))))
        P = np.exp((f[:, None] + g[None, :] - C) / eps)
        if np.abs(P.sum(axis=1) - a).max() < tol:
            break
    return P


@pytest.mark.parametrize("eps", [0.02, 0.0005])
def test_the_pairing_of_the_mouths_follows_the_log_domain_iterates(eps):
    """The scaling form of the transport plan is the log-domain iteration computed with
    matrix-vector products. At the small regularisation the kernel underflows far from the
    plan, and the steps that need it are done in the log domain."""
    rng = np.random.default_rng(5)
    X = rng.random((60, 3))
    Y = rng.random((45, 3)) + np.array([0.3, 0.0, 0.0])
    a = rng.random(60) + 0.1
    b = rng.random(45) + 0.1
    a, b = a / a.sum(), b / b.sum()
    P = subcell._sinkhorn_plan(X, a, Y, b, eps)
    assert np.all(np.isfinite(P))
    assert np.abs(P - _log_sinkhorn(X, a, Y, b, eps)).max() < 1e-12


@pytest.mark.parametrize("gap", [0.03, 0.04, 0.047])
def test_the_widened_slot_is_as_wide_as_the_real_one_on_any_fine_grid(gap):
    """Across the slot, the fine rule leaves an open width that jumps with the alignment of
    the fine grid. With the air it dropped given back, the open width is the slot's."""
    sc = _rooms(gap)
    vox = F.voxelize(sc, DX, SRC)
    pk, lo, hi = _channel_box(vox)
    for Fi in (8, 11, 18):
        cls, org = subcell._fine_box(sc, vox, pk, lo, hi, Fi)
        assert subcell._both_sides(cls)
        h = DX / Fi
        ix = int(round((1.1 - org[0]) / h))          # middle of the partition
        iz = cls.shape[2] // 2
        iy = np.flatnonzero(cls[ix, :, iz] != 0)
        cells = np.ravel_multi_index((np.full(len(iy), ix), iy, np.full(len(iy), iz)),
                                     cls.shape)
        width = subcell._widths(sc, org, h, cls, cells)
        assert len(iy) * h <= gap + 1e-9
        assert abs(width[:, 1].sum() * h - gap) < 1e-6      # float32 vertices


def test_the_widened_conductance_converges_smoothly():
    """On a grid-aligned 4 cm slot the conductance at h jumps with the alignment, and the
    extrapolations from (h, 2 h) at two resolutions disagree by more than 20 %. Widened, it
    grows steadily with the resolution and the two agree to 3 %."""
    sc = _rooms(0.04)
    vox = F.voxelize(sc, DX, SRC)
    pk, lo, hi = _channel_box(vox)
    for widen in (False, True):
        w = {Fi: subcell.channel_flux(sc, vox, pk, lo, hi, Fi, widen=widen)["G"] / Fi
             for Fi in (6, 8, 12, 16)}
        r1, r2 = 2.0 * w[12] - w[6], 2.0 * w[16] - w[8]
        if widen:
            assert w[6] < w[8] < w[12] < w[16]
            assert abs(r1 / r2 - 1.0) < 0.03
        else:
            assert abs(r1 / r2 - 1.0) > 0.2
