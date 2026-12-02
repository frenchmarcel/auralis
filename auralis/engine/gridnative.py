# -*- coding: utf-8 -*-
"""ctypes bridge to the native wave-band grid builder (libauralis, ABI 2.4 to 2.7)."""
from __future__ import annotations

import ctypes as ct
import os

import numpy as np

_STATE = {"lib": None, "tried": False}
_D = ct.POINTER(ct.c_double)
_I32 = ct.POINTER(ct.c_int32)
_I64 = ct.POINTER(ct.c_int64)
_U8 = ct.POINTER(ct.c_uint8)


def lib():
    """libauralis with the aur_grid_* functions bound, else None with one loud warning.

    AURALIS_GRID_NATIVE=0 selects the Python reference without a warning. Every function
    gets its argtypes: without them ctypes passes pointers as 32-bit ints on some platforms."""
    if os.environ.get("AURALIS_GRID_NATIVE", "1") == "0":
        return None
    if _STATE["tried"]:
        return _STATE["lib"]
    _STATE["tried"] = True
    try:
        from .native import load_library
        L = load_library()
    except OSError as exc:
        print("[Auralis] WARNING: native grid builder unavailable (%s): Python grid "
              "construction (slow). Build it with native/build.sh." % exc)
        return None
    if not hasattr(L, "aur_grid_wall_faces"):
        print("[Auralis] WARNING: libauralis has no grid builder (ABI < 2.4): Python grid "
              "construction (slow). Rebuild it with native/build.sh.")
        return None
    L.aur_grid_voxelize.restype = ct.c_int32
    L.aur_grid_voxelize.argtypes = [_D, ct.c_int32, _I32, _D, ct.c_double, _I32, _U8, _I32,
                                    _U8, ct.c_int32]
    L.aur_grid_flood.restype = ct.c_int64
    L.aur_grid_flood.argtypes = [_U8, _I32, ct.c_int64, _U8]
    L.aur_grid_fine_fraction.restype = ct.c_int32
    L.aur_grid_fine_fraction.argtypes = [_D, ct.c_int32, _D, ct.c_double, _I32, ct.c_int32,
                                         _U8, ct.c_int32, _D, ct.c_int32]
    L.aur_grid_donate.restype = ct.c_int32
    L.aur_grid_donate.argtypes = [_I32, _U8, _D, ct.c_int32, ct.c_double, _D, _U8, ct.c_int32]
    if hasattr(L, "aur_grid_structure"):
        L.aur_grid_structure.restype = ct.c_int64
        L.aur_grid_structure.argtypes = [_U8, _I32, _I32, _I32, _I32, _D, _I32, _U8, ct.c_int32]
        L.aur_grid_pml_axis.restype = ct.c_int64
        L.aur_grid_pml_axis.argtypes = [_I32, _I32, ct.c_int64, _I32, ct.c_int32, ct.c_int32,
                                        _I64, _I32, ct.c_int32]
        if hasattr(L, "aur_grid_wall_list"):
            L.aur_grid_wall_list.restype = ct.c_int64
            L.aur_grid_wall_list.argtypes = [_I32, _I32, ct.c_int64, _I32, ct.c_int32, _I64,
                                             _U8, ct.c_int32]
        if hasattr(L, "aur_grid_coefficients"):
            L.aur_grid_coefficients.restype = None
            L.aur_grid_coefficients.argtypes = [ct.c_int64, ct.c_double, ct.c_double,
                                                ct.c_double, _D, _D, _D, _D, _D, _D, _D, _D,
                                                _D, _D, ct.c_int32]
        L.aur_grid_collar.restype = None
        L.aur_grid_collar.argtypes = [_I32, _I32, ct.c_int64, _U8, _U8, ct.c_int32]
    L.aur_grid_wall_faces.restype = ct.c_int64
    L.aur_grid_wall_faces.argtypes = [_D, ct.c_int32, _D, ct.c_double, _I32, _U8, _I64,
                                      ct.c_int32, _D, _D, _D, ct.c_int32]
    if hasattr(L, "aur_grid_flood_mt"):
        L.aur_grid_flood_mt.restype = ct.c_int64
        L.aur_grid_flood_mt.argtypes = [_U8, _I32, ct.c_int64, _U8, ct.c_int32]
    if hasattr(L, "aur_grid_wall_faces_fw") and hasattr(L, "aur_grid_donate_axis"):
        L.aur_grid_wall_faces_fw.restype = ct.c_int64
        L.aur_grid_wall_faces_fw.argtypes = [_D, ct.c_int32, _D, ct.c_double, _I32, _U8,
                                             ct.c_int32, ct.c_double, ct.c_double, ct.c_double,
                                             ct.c_double, ct.c_double, _D, _D, _D, _I64,
                                             ct.c_int32]
        L.aur_grid_donate_axis.restype = ct.c_int32
        L.aur_grid_donate_axis.argtypes = [_I32, _U8, _D, ct.c_double, _D, _I64, _I64, _D, _D,
                                           _I64, _I64, ct.c_int32]
    if hasattr(L, "aur_grid_order4"):
        L.aur_grid_to_f32.restype = None
        L.aur_grid_to_f32.argtypes = [_D, ct.c_int64, ct.POINTER(ct.c_float), ct.c_int32]
        L.aur_grid_max_scalar.restype = None
        L.aur_grid_max_scalar.argtypes = [_D, ct.c_int64, ct.c_double, _D, ct.c_int32]
        L.aur_grid_count_outside.restype = ct.c_int64
        L.aur_grid_count_outside.argtypes = [_I32, ct.c_int64, ct.c_int64, ct.c_int64,
                                             ct.c_int64, ct.c_int32]
        L.aur_grid_order4.restype = None
        L.aur_grid_order4.argtypes = [_U8, _D, _D, _U8, _U8, ct.c_int64, _U8, ct.c_int32]
    if hasattr(L, "aur_grid_links"):
        L.aur_grid_links.restype = ct.c_int64
        L.aur_grid_links.argtypes = [_I32, ct.c_int64, _I64, _D, ct.c_int64, _D, _D, _D,
                                     ct.c_double, _I32, _I32, _D, _I32, _I64, _U8, _I64,
                                     ct.c_int32]
    if hasattr(L, "aur_grid_wall_coeffs"):
        L.aur_grid_wall_coeffs.restype = ct.c_int64
        L.aur_grid_wall_coeffs.argtypes = [_I32, _I32, ct.c_int64, _I32, _I32, _U8, _D, _D,
                                           ct.c_int32, _D, _D, ct.c_double, _D, _U8, _I32, _D,
                                           _D, ct.c_int32]
    if hasattr(L, "aur_grid_pml_axis2"):
        L.aur_grid_pml_axis2.restype = ct.c_int64
        L.aur_grid_pml_axis2.argtypes = [_I32, _I32, ct.c_int64, _I32, ct.c_int32, ct.c_int32,
                                         ct.c_int32, ct.c_int32, _I64, _I32, _I32, _I32, _I32,
                                         _D, ct.c_int32]
    else:
        print("[Auralis] WARNING: libauralis is older than ABI 2.7: the same wave grid, but a "
              "slower, partly single-threaded preparation. Rebuild it with native/build.sh.")
    _STATE["lib"] = L
    return L


def _p(a, t):
    return a.ctypes.data_as(t)


def _threads():
    try:
        return int(os.environ.get("AURALIS_GRID_THREADS", "0"))
    except ValueError:
        return 0


def _cpus():
    """CPUs this process may run on (a batch job's share of a node)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


def _tris(tv):
    return np.ascontiguousarray(np.asarray(tv, dtype=np.float64).reshape(-1, 9))


def voxelize_tris(tv, tri_mat, origin, dx, n):
    """(solid, matid, nrmq) of fdtd.voxelize's triangle loop."""
    L = lib()
    t = _tris(tv)
    tm = np.ascontiguousarray(tri_mat, dtype=np.int32)
    o = np.ascontiguousarray(origin, dtype=np.float64)
    n32 = np.ascontiguousarray(n, dtype=np.int32)
    shape = tuple(int(v) for v in n)
    solid = np.empty(shape, dtype=bool)
    matid = np.empty(shape, dtype=np.int32)
    nrmq = np.empty(shape + (3,), dtype=np.uint8)
    L.aur_grid_voxelize(_p(t, _D), len(t), _p(tm, _I32), _p(o, _D), float(dx), _p(n32, _I32),
                        _p(solid, _U8), _p(matid, _I32), _p(nrmq, _U8), _threads())
    return solid, matid, nrmq


def flood(solid, seed):
    """Air component (bool) of fdtd._flood_air, from the seed cell (i, j, k)."""
    L = lib()
    s = np.ascontiguousarray(solid, dtype=bool)
    n32 = np.asarray(s.shape, dtype=np.int32)
    air = np.empty(s.shape, dtype=bool)
    seed_id = int(np.ravel_multi_index(seed, s.shape))
    if hasattr(L, "aur_grid_flood_mt"):
        L.aur_grid_flood_mt(_p(s, _U8), _p(n32, _I32), seed_id, _p(air, _U8), _threads())
    else:
        L.aur_grid_flood(_p(s, _U8), _p(n32, _I32), seed_id, _p(air, _U8))
    return air


def fine_fraction(tv, org_f, dx_f, shape, factor, air, n_iter):
    """conformal.fine_air_fractions after its RAM check: TRUE air fraction per coarse cell."""
    L = lib()
    t = _tris(tv)
    o = np.ascontiguousarray(org_f, dtype=np.float64)
    n32 = np.ascontiguousarray(shape, dtype=np.int32)
    a = np.ascontiguousarray(air, dtype=bool)
    frac = np.empty(tuple(int(v) for v in shape), dtype=np.float64)
    L.aur_grid_fine_fraction(_p(t, _D), len(t), _p(o, _D), float(dx_f), _p(n32, _I32),
                             int(factor), _p(a, _U8), int(n_iter), _p(frac, _D), _threads())
    return frac


def wall_faces(tv, origin_center, dx, air, idx, max_walk):
    """(W, cell_area, stats) of conformal.wall_face_areas."""
    L = lib()
    t = _tris(tv)
    o = np.ascontiguousarray(origin_center, dtype=np.float64)
    a = np.ascontiguousarray(air, dtype=bool)
    n32 = np.asarray(a.shape, dtype=np.int32)
    ix = np.ascontiguousarray(idx, dtype=np.int64)
    W = np.zeros((int(np.count_nonzero(a)), 6), dtype=np.float64)
    cell_area = np.zeros(a.shape, dtype=np.float64)
    st = np.zeros(5, dtype=np.float64)
    L.aur_grid_wall_faces(_p(t, _D), len(t), _p(o, _D), float(dx), _p(n32, _I32), _p(a, _U8),
                          _p(ix, _I64), int(max_walk), _p(W, _D), _p(cell_area, _D), _p(st, _D),
                          _threads())
    stats = {"area_true_m2": float(st[0]), "area_mapped_m2": float(st[1]),
             "area_dropped_m2": float(st[2]), "area_membrane_m2": float(st[3]),
             "area_edge_m2": float(st[4])}
    return W, cell_area, stats


def has_fast_conformal():
    """True if the library has the conformal path without grid-sized temporaries (ABI 2.7)."""
    L = lib()
    return L is not None and hasattr(L, "aur_grid_wall_faces_fw") and hasattr(
        L, "aur_grid_donate_axis")


def wall_faces_fw(tv, origin_center, dx, air, max_walk, frac, rad_f, dx3, dx2, w_floor,
                  w_cap, n_air=None):
    """(face_w, stats, n_faces_data, n_faces_capped) of conformal_corrections, with the
    conservative slab of every cell with pieces added to frac in place (float64, C order)."""
    L = lib()
    t = _tris(tv)
    o = np.ascontiguousarray(origin_center, dtype=np.float64)
    a = np.ascontiguousarray(air, dtype=bool)
    if not (frac.dtype == np.float64 and frac.flags.c_contiguous and frac.shape == a.shape):
        raise ValueError("frac must be a C-ordered float64 grid of the air's shape")
    n32 = np.asarray(a.shape, dtype=np.int32)
    m = int(np.count_nonzero(a)) if n_air is None else int(n_air)
    face_w = np.empty((m, 6), dtype=np.float64)
    st = np.zeros(5, dtype=np.float64)
    cnt = np.zeros(2, dtype=np.int64)
    L.aur_grid_wall_faces_fw(_p(t, _D), len(t), _p(o, _D), float(dx), _p(n32, _I32), _p(a, _U8),
                             int(max_walk), float(rad_f), float(dx3), float(dx2), float(w_floor),
                             float(w_cap), _p(frac, _D), _p(face_w, _D), _p(st, _D),
                             _p(cnt, _I64), _threads())
    stats = {"area_true_m2": float(st[0]), "area_mapped_m2": float(st[1]),
             "area_dropped_m2": float(st[2]), "area_membrane_m2": float(st[3]),
             "area_edge_m2": float(st[4])}
    return face_w, stats, int(cnt[0]), int(cnt[1])


def donate_axis(air, frac, phi_cap, n_air=None):
    """(phi capped, cells above the cap, excess cells (air indices), (3, m) excess by axis,
    their phi before the cap, orphan donors (flat indices)) of the donation without
    diffusion."""
    L = lib()
    a = np.ascontiguousarray(air, dtype=bool)
    f = np.ascontiguousarray(frac, dtype=np.float64)
    n32 = np.asarray(a.shape, dtype=np.int32)
    sizes = np.zeros(2, dtype=np.int64)
    nul = ct.POINTER(ct.c_double)()
    L.aur_grid_donate_axis(_p(n32, _I32), _p(a, _U8), _p(f, _D), float(phi_cap), nul,
                           ct.POINTER(ct.c_int64)(), ct.POINTER(ct.c_int64)(), nul, nul,
                           ct.POINTER(ct.c_int64)(), _p(sizes, _I64), _threads())
    m, n_orph = int(sizes[0]), int(sizes[1])
    phi = np.empty(int(np.count_nonzero(a)) if n_air is None else int(n_air), dtype=np.float64)
    n_over = np.zeros(1, dtype=np.int64)
    ex_cells = np.empty(m, dtype=np.int64)
    ex_vals = np.empty((3, m), dtype=np.float64)
    ex_phi = np.empty(m, dtype=np.float64)
    orph = np.empty(n_orph, dtype=np.int64)
    L.aur_grid_donate_axis(_p(n32, _I32), _p(a, _U8), _p(f, _D), float(phi_cap), _p(phi, _D),
                           _p(n_over, _I64), _p(ex_cells, _I64), _p(ex_vals, _D),
                           _p(ex_phi, _D), _p(orph, _I64), _p(sizes, _I64), _threads())
    return phi, int(n_over[0]), ex_cells, ex_vals, ex_phi, orph


def donate(air, frac, smooth_sweeps, t_diff):
    """(phi before the cap, orphan mask) of the default path of conformal_corrections."""
    L = lib()
    a = np.ascontiguousarray(air, dtype=bool)
    f = np.ascontiguousarray(frac, dtype=np.float64)
    n32 = np.asarray(a.shape, dtype=np.int32)
    phi = np.empty(int(np.count_nonzero(a)), dtype=np.float64)
    orphan = np.empty(a.shape, dtype=bool)
    L.aur_grid_donate(_p(n32, _I32), _p(a, _U8), _p(f, _D), int(smooth_sweeps), float(t_diff),
                      _p(phi, _D), _p(orphan, _U8), _threads())
    return phi, orphan


def has_structure():
    """True if the library also builds the FdtdGrid structure (ABI 2.5)."""
    L = lib()
    return L is not None and hasattr(L, "aur_grid_structure")


def structure(air):
    """(idx, cells, nb, K, nb2, full) of FdtdGrid: grid -> air index (-1), coordinates,
    neighbours (ghost = n_air), air-neighbour count, second neighbours, all 12 in air."""
    L = lib()
    a = np.ascontiguousarray(air, dtype=bool)
    n32 = np.asarray(a.shape, dtype=np.int32)
    n_air = int(np.count_nonzero(a))
    idx = np.empty(a.shape, dtype=np.int32)
    cells = np.empty((n_air, 3), dtype=np.int32)
    nb = np.empty((n_air, 6), dtype=np.int32)
    K = np.empty(n_air, dtype=np.float64)
    nb2 = np.empty((n_air, 6), dtype=np.int32)
    full = np.empty(n_air, dtype=bool)
    L.aur_grid_structure(_p(a, _U8), _p(n32, _I32), _p(idx, _I32), _p(cells, _I32),
                         _p(nb, _I32), _p(K, _D), _p(nb2, _I32), _p(full, _U8), _threads())
    return idx, cells, nb, K, nb2, full


def pml_axis(cells, nb, shape, npml, axis):
    """(sel int64, locm int32) of the CPML table of one axis."""
    L = lib()
    n_air = len(cells)
    n32 = np.asarray(shape, dtype=np.int32)
    sel = np.empty(n_air, dtype=np.int64)
    locm = np.empty(n_air, dtype=np.int32)
    m = int(L.aur_grid_pml_axis(_p(cells, _I32), _p(nb, _I32), n_air, _p(n32, _I32),
                                int(npml), int(axis), _p(sel, _I64), _p(locm, _I32),
                                _threads()))
    return sel[:m].copy(), locm[:m].copy()


def collar(nb, nb2, pmlm):
    """Air cells that are CPML cells or reach one through nb / nb2 (bool)."""
    L = lib()
    pm = np.ascontiguousarray(pmlm, dtype=bool)
    out = np.empty(len(nb), dtype=bool)
    L.aur_grid_collar(_p(nb, _I32), _p(nb2, _I32), len(nb), _p(pm, _U8), _p(out, _U8),
                      _threads())
    return out


def wall_list(cells, nb, shape, f):
    """(wi int64, inb bool) of the wall faces of direction f; None if the library is older
    than ABI 2.6 (the numpy scan is used then)."""
    L = lib()
    if L is None or not hasattr(L, "aur_grid_wall_list"):
        return None
    n_air = len(cells)
    n32 = np.asarray(shape, dtype=np.int32)
    wi = np.empty(n_air, dtype=np.int64)
    inb = np.empty(n_air, dtype=bool)
    m = int(L.aur_grid_wall_list(_p(cells, _I32), _p(nb, _I32), n_air, _p(n32, _I32), int(f),
                                 _p(wi, _I64), _p(inb, _U8), _threads()))
    return wi[:m].copy(), inb[:m].copy()


def coefficients(half_lam, lam2, lam_dt, gam, K, s_half, ph, with_drv):
    """(Gamma, c_center, c_old, c_now, c_nb, c_drv or None) of FdtdGrid, or None if the library
    is older than ABI 2.6."""
    L = lib()
    if L is None or not hasattr(L, "aur_grid_coefficients"):
        return None
    arrs = [np.ascontiguousarray(a, dtype=np.float64) for a in (gam, K, s_half, ph)]
    n = len(arrs[0])
    out = [np.empty(n) for _ in range(5)]
    drv = np.empty(n) if with_drv else None
    L.aur_grid_coefficients(n, float(half_lam), float(lam2), float(lam_dt),
                            *[_p(a, _D) for a in arrs], *[_p(o, _D) for o in out],
                            _p(drv, _D) if drv is not None else None, _threads())
    return tuple(out) + (drv,)


def _has(name):
    L = lib()
    return L is not None and hasattr(L, name)


def has_elementwise():
    """True if the library has the threaded passes of FdtdGrid (ABI 2.7)."""
    return (_has("aur_grid_order4") and _has("aur_grid_pml_axis2")
            and _has("aur_grid_wall_coeffs") and _has("aur_grid_links"))


_BIG = 1 << 20      # below this, numpy's single pass costs less than starting the threads


def to_f32(a):
    """np.ascontiguousarray(a, dtype=np.float32), on all threads for a large float64 array."""
    a = np.asarray(a)
    if a.dtype != np.float64 or a.size < _BIG or not _has("aur_grid_to_f32"):
        return np.ascontiguousarray(a, dtype=np.float32)
    src = np.ascontiguousarray(a)
    out = np.empty(src.shape, dtype=np.float32)
    lib().aur_grid_to_f32(_p(src, _D), src.size, out.ctypes.data_as(ct.POINTER(ct.c_float)),
                          _threads())
    return out


def maximum(a, lo):
    """np.maximum(a, lo) for a float64 array, on all threads when large."""
    a = np.asarray(a, dtype=np.float64)
    if a.size < _BIG or not _has("aur_grid_max_scalar"):
        return np.maximum(a, lo)
    src = np.ascontiguousarray(a)
    out = np.empty(src.shape, dtype=np.float64)
    lib().aur_grid_max_scalar(_p(src, _D), src.size, float(lo), _p(out, _D), _threads())
    return out


def count_outside(x, ghost, lo, hi):
    """Number of entries of the int32 array x that are not ghost and lie outside [lo, hi)."""
    x = np.asarray(x)
    if x.dtype != np.int32 or x.size < _BIG or not _has("aur_grid_count_outside"):
        return int(np.count_nonzero((x != ghost) & ((x < lo) | (x >= hi))))
    src = np.ascontiguousarray(x)
    return int(lib().aur_grid_count_outside(_p(src, _I32), src.size, int(ghost), int(lo),
                                            int(hi), _threads()))


def order4(full, s_half, phi, has_link, collar=None):
    """full & (s_half <= 0) & (phi == 1) & ~has_link [& ~collar] (bool), the order-4 cells of
    FdtdGrid, or None if the library is older than ABI 2.7."""
    if not _has("aur_grid_order4"):
        return None
    f = np.ascontiguousarray(full, dtype=bool)
    s = np.ascontiguousarray(s_half, dtype=np.float64)
    p = np.ascontiguousarray(phi, dtype=np.float64)
    h = np.ascontiguousarray(has_link, dtype=bool)
    c = None if collar is None else np.ascontiguousarray(collar, dtype=bool)
    out = np.empty(len(f), dtype=bool)
    lib().aur_grid_order4(_p(f, _U8), _p(s, _D), _p(p, _D), _p(h, _U8),
                          None if c is None else _p(c, _U8), len(f), _p(out, _U8), _threads())
    return out


def pml_axis_full(cells, nb, shape, npml, axis, offset, eff):
    """(sel int64, locm, locp, nbm, nbp int32, us float64) of FdtdGrid's CPML table of one
    axis, coordinates cells + offset; None if the library is older than ABI 2.7."""
    if not _has("aur_grid_pml_axis2"):
        return None
    n_air = len(cells)
    n32 = np.asarray(shape, dtype=np.int32)
    sel = np.empty(n_air, dtype=np.int64)
    i32 = [np.empty(n_air, dtype=np.int32) for _ in range(4)]
    us = np.empty(n_air, dtype=np.float64)
    m = int(lib().aur_grid_pml_axis2(_p(cells, _I32), _p(nb, _I32), n_air, _p(n32, _I32),
                                     int(npml), int(axis), int(offset), int(eff), _p(sel, _I64),
                                     *[_p(x, _I32) for x in i32], _p(us, _D), _threads()))
    return (sel[:m].copy(),) + tuple(x[:m].copy() for x in i32) + (us[:m].copy(),)


def copy(a):
    """a.copy() for a C-ordered array, by slabs of its first axis on several threads when it
    is large (numpy releases the GIL while copying)."""
    a = np.asarray(a)
    if a.ndim == 0 or a.nbytes < (64 << 20) or not a.flags.c_contiguous:
        return a.copy()
    out = np.empty_like(a)
    k = max(1, min(_threads() or _cpus(), len(a)))
    if k == 1:
        np.copyto(out, a)
        return out
    from concurrent.futures import ThreadPoolExecutor
    cuts = np.linspace(0, len(a), k + 1).astype(np.int64)
    with ThreadPoolExecutor(k) as ex:
        list(ex.map(lambda i: np.copyto(out[cuts[i]:cuts[i + 1]], a[cuts[i]:cuts[i + 1]]),
                    range(k)))
    return out


def elementwise(fn, inputs, n_out, min_chunk=1 << 20):
    """fn(*inputs) for an elementwise numpy function of 1-D arrays, computed on slices of at
    least min_chunk elements on several threads (numpy releases the GIL in its loops): the
    same function on every element, so the same values. Returns n_out arrays."""
    n = len(inputs[0])
    k = min(_threads() or _cpus(), n // min_chunk)
    if k <= 1:
        return fn(*inputs)
    cuts = np.linspace(0, n, k + 1).astype(np.int64)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(k) as ex:
        parts = list(ex.map(lambda i: fn(*[x[cuts[i]:cuts[i + 1]] for x in inputs]), range(k)))
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(n_out))


def wall_coeffs(cells, nb, shape, mat, nrmq, face_area_w, gm, fA, fL, gamma_border):
    """(gam, touch_solid, filter faces: cells int32, fA[m] w, fL[m]) of FdtdGrid's wall faces
    in one threaded pass. nrmq and face_area_w may be None, and fA, fL too (no filter)."""
    L = lib()
    n_air = len(cells)
    n32 = np.asarray(shape, dtype=np.int32)
    mt = np.ascontiguousarray(mat, dtype=np.int32)
    nq = None if nrmq is None else np.ascontiguousarray(nrmq, dtype=np.uint8)
    fw = None if face_area_w is None else np.ascontiguousarray(face_area_w, dtype=np.float64)
    g = np.ascontiguousarray(gm, dtype=np.float64)
    a = None if fA is None else np.ascontiguousarray(fA, dtype=np.float64)
    lv = None if fL is None else np.ascontiguousarray(fL, dtype=np.float64)

    def call(gam, touch, fc, fa, fl):
        return int(L.aur_grid_wall_coeffs(
            _p(cells, _I32), _p(nb, _I32), n_air, _p(n32, _I32), _p(mt, _I32),
            None if nq is None else _p(nq, _U8), None if fw is None else _p(fw, _D), _p(g, _D),
            len(g), None if a is None else _p(a, _D), None if lv is None else _p(lv, _D),
            float(gamma_border), None if gam is None else _p(gam, _D),
            None if touch is None else _p(touch, _U8), None if fc is None else _p(fc, _I32),
            None if fa is None else _p(fa, _D), None if fl is None else _p(fl, _D), _threads()))
    gam = np.empty(n_air, dtype=np.float64)
    touch = np.empty(n_air, dtype=bool)
    m = call(gam, touch, None, None, None)
    fc = np.empty(m, dtype=np.int32)
    fa = np.empty((m, 2), dtype=np.float64)
    fl = np.empty((m, 2), dtype=np.float64)
    if m:
        call(None, None, fc, fa, fl)
    return gam, touch, fc, fa, fl


def links(nb, ecell, ex, ph, gamma, s_half, lam2):
    """(l_cell, l_nb, l_k, l_rows, l_ptr, has_link) of FdtdGrid's tangential apertures, from
    an excess on strictly ascending cells, in one threaded pass."""
    L = lib()
    n_air = len(nb)
    e = np.ascontiguousarray(ecell, dtype=np.int64)
    x = np.ascontiguousarray(ex, dtype=np.float64)
    arrs = [np.ascontiguousarray(v, dtype=np.float64) for v in (ph, gamma, s_half)]
    n_rows = np.zeros(1, dtype=np.int64)

    def call(out):
        return int(L.aur_grid_links(_p(nb, _I32), n_air, _p(e, _I64), _p(x, _D), len(e),
                                    *[_p(v, _D) for v in arrs], float(lam2),
                                    *[None if o is None else _p(o, t) for o, t in out],
                                    _p(n_rows, _I64), _threads()))
    m = call([(None, _I32), (None, _I32), (None, _D), (None, _I32), (None, _I64), (None, _U8)])
    out = [np.empty(m, np.int32), np.empty(m, np.int32), np.empty(m, np.float64),
           np.empty(int(n_rows[0]), np.int32), np.empty(int(n_rows[0]) + 1, np.int64),
           np.empty(n_air, dtype=bool)]
    call(list(zip(out, (_I32, _I32, _D, _I32, _I64, _U8))))
    return tuple(out)
