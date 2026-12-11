"""Gaps narrower than a wave-grid cell: enclosed pockets joined to the air by sub-cell links."""
import os
import time

import numpy as np


def _flood(blocked, seed):
    """Cells 6-connected to seed through ~blocked (bool mask of the grid)."""
    from . import gridnative
    if gridnative.lib() is not None:
        return gridnative.flood(blocked, tuple(int(v) for v in seed))
    out = np.zeros_like(blocked)
    out[tuple(seed)] = True
    open_ = ~blocked
    while True:
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        grown[:, :, 1:] |= out[:, :, :-1]
        grown[:, :, :-1] |= out[:, :, 1:]
        grown &= open_
        if grown.sum() == out.sum():
            return out
        out = grown


def _dilate(mask, r):
    """Chebyshev dilation of a bool grid by r cells (separable, one axis at a time)."""
    out = mask.copy()
    for ax in range(3):
        acc = out.copy()
        for s in range(1, int(r) + 1):
            if s >= out.shape[ax]:
                break
            dst = [slice(None)] * 3
            src = [slice(None)] * 3
            dst[ax], src[ax] = slice(s, None), slice(None, -s)
            acc[tuple(dst)] |= out[tuple(src)]
            dst[ax], src[ax] = slice(None, -s), slice(s, None)
            acc[tuple(dst)] |= out[tuple(src)]
        out = acc
    return out


def _exterior(free):
    """Free cells connected to a face of the box (what lies outside a closed room)."""
    ext = np.zeros_like(free)
    faces = [(0, 0), (0, -1), (1, 0), (1, -1), (2, 0), (2, -1)]
    for _ in range(32):
        seed = None
        for ax, side in faces:
            sl = [slice(None)] * 3
            sl[ax] = side
            m = free[tuple(sl)] & ~ext[tuple(sl)]
            if m.any():
                loc = list(np.unravel_index(int(np.argmax(m)), m.shape))
                loc.insert(ax, side % free.shape[ax])
                seed = tuple(loc)
                break
        if seed is None:
            return ext
        ext |= _flood(~free, seed)
    print("[Auralis] sub-cell openings: more than 32 separate free regions on the faces "
          "of the box; the rest is taken as interior")
    return ext


def find_pockets(vox, reach, min_m3, max_pockets=64):
    """Enclosed free regions (not the main air, not outside the box) that come within
    `reach` cells of the main air through solid cells, of at least min_m3: a list of bool
    masks, and the number of smaller ones skipped."""
    free = ~vox.solid
    rest = free & ~vox.air
    if not rest.any():
        return [], 0
    near = rest & _dilate(vox.air, reach + 1)
    if not near.any():
        return [], 0
    interior = rest & ~_exterior(free)
    near &= interior
    pockets, n_small = [], 0
    cell_m3 = float(vox.dx) ** 3
    while near.any():
        if len(pockets) + n_small >= max_pockets:
            print("[Auralis] sub-cell openings: more than %d pockets next to the air, the "
                  "others stay closed" % max_pockets)
            break
        seed = np.unravel_index(int(np.argmax(near)), near.shape)
        comp = _flood(~interior, seed)
        near &= ~comp
        if comp.sum() * cell_m3 >= min_m3:
            pockets.append(comp)
        else:
            n_small += 1
    return pockets, n_small


def _fine_solid(scene, origin_f, h, nf):
    """Solid mask of a fine box (cell centres origin_f + i h): a cell within h/2 of a triangle.
    Thinner than the 0.87 dx of fdtd.voxelize and still without leaks for 6-neighbour steps:
    a step of length h that crosses a triangle has an end within h/2 of it."""
    from .fdtd import _point_tri_dist
    tv = np.asarray(scene.tri_verts, dtype=np.float64)
    org = np.asarray(origin_f, dtype=np.float64)
    nf = np.asarray(nf, dtype=np.int64)
    rad = 0.5 * h * (1.0 + 1e-9)
    solid = np.zeros(tuple(int(v) for v in nf), dtype=bool)
    blo, bhi = org - rad, org + (nf - 1) * h + rad
    tlo, thi = tv.min(axis=1), tv.max(axis=1)
    inside = np.all((thi >= blo) & (tlo <= bhi), axis=1)
    for t in np.flatnonzero(inside):
        a, b, c = tv[t]
        i0 = np.maximum(np.floor((tlo[t] - rad - org) / h).astype(np.int64), 0)
        i1 = np.minimum(np.ceil((thi[t] + rad - org) / h).astype(np.int64) + 1, nf)
        if np.any(i0 >= i1):
            continue
        nrm = np.cross(b - a, c - a)
        ln = float(np.sqrt(nrm @ nrm))
        if ln <= 0.0:
            continue
        nrm = nrm / ln
        gx = org[0] + h * np.arange(i0[0], i1[0])
        gy = org[1] + h * np.arange(i0[1], i1[1])
        gz = org[2] + h * np.arange(i0[2], i1[2])
        pd = np.abs((gx[:, None, None] - a[0]) * nrm[0] + (gy[None, :, None] - a[1]) * nrm[1]
                    + (gz[None, None, :] - a[2]) * nrm[2])
        cand = np.argwhere(pd <= rad)
        if len(cand) == 0:
            continue
        P = np.stack([gx[cand[:, 0]], gy[cand[:, 1]], gz[cand[:, 2]]], axis=1)
        hit = _point_tri_dist(P, a, b, c) <= rad
        k = cand[hit] + i0
        solid[k[:, 0], k[:, 1], k[:, 2]] = True
    return solid


def _reach(open_, seeds, max_floods=256):
    """Cells of open_ 6-connected to a seed cell (floods until every seed is reached); None
    past max_floods separate pieces."""
    out = np.zeros_like(open_)
    left = seeds & open_
    blocked = ~open_
    for _ in range(max_floods):
        if not left.any():
            return out
        seed = np.unravel_index(int(np.argmax(left)), left.shape)
        comp = _flood(blocked, seed)
        out |= comp
        left &= ~comp
    print("[Auralis] sub-cell openings: more than %d separate pieces of a mouth in a fine box"
          % max_floods)
    return None


class _Level:
    """One level of the multigrid hierarchy: A x = diag x - sum_s wt[s] x[nb[s]] (nb == n:
    no link; wt None: every link weighs 1). sdir[s] is the grid direction of slot s."""

    def __init__(self, n, nb, wt, sdir, diag, coord):
        self.n, self.nb, self.wt, self.sdir = n, nb, wt, sdir
        self.diag, self.dinv, self.coord = diag, 1.0 / diag, coord
        self.xe = np.zeros(n + 1)
        self.agg = self.nc = self.inv = None

    def mat(self, x):
        xe = self.xe
        xe[:self.n] = x
        y = self.diag * x
        for s in range(self.nb.shape[0]):
            if self.wt is None:
                y -= xe[self.nb[s]]
            else:
                y -= self.wt[s] * xe[self.nb[s]]
        return y


def _components(n, nb, ok):
    """Smallest node index of each node's connected component through the links ok[s] of
    nb[s] (min-label propagation with pointer jumping)."""
    lab = np.arange(n, dtype=np.int64)
    labe = np.empty(n + 1, dtype=np.int64)
    labe[n] = n
    while True:
        labe[:n] = lab
        new = lab.copy()
        for s in range(nb.shape[0]):
            np.minimum(new, np.where(ok[s], labe[nb[s]], n), out=new)
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


def _coarsen(L):
    """Galerkin coarse level of L for a piecewise-constant transfer. An aggregate is a part of
    a 2x2x2 block of nodes that is connected inside the block: the two sides of a thin wall
    never share one, or the coarse level could not hold the potential jump across it."""
    n = L.n
    cc = L.coord // 2
    span = cc.max(axis=0) + 1
    bk = (cc[:, 0] * span[1] + cc[:, 1]) * span[2] + cc[:, 2]
    bke = np.append(bk, -1)
    ok = (L.nb < n) & (bke[L.nb] == bk[None, :])
    if L.wt is not None:
        ok &= L.wt > 0
    lab = _components(n, L.nb, ok)
    del ok
    roots = np.flatnonzero(lab == np.arange(n))
    roots = roots[np.argsort(bk[roots], kind="stable")]
    nc = len(roots)
    rank = np.empty(n, dtype=np.int64)
    rank[roots] = np.arange(nc)
    agg = rank[lab]
    del lab, rank
    rbk = bk[roots]
    first = np.full(int(np.prod(span)), -1, dtype=np.int64)
    first[rbk[::-1]] = np.arange(nc)[::-1]
    local = np.arange(nc) - first[rbk]
    lmax = int(local.max()) + 1
    agge = np.append(agg, -1)
    diag = np.bincount(agg, weights=L.diag, minlength=nc)
    strides = np.array([span[1] * span[2], span[2], 1], dtype=np.int64)
    nb_c, wt_c, dir_c = [], [], []
    for d in range(6):
        W = None
        for s in np.flatnonzero(L.sdir == d):
            j = L.nb[s]
            aj = agge[j]
            same = (j < n) & (aj == agg)
            inter = np.flatnonzero((j < n) & (aj != agg))
            w_same = None if L.wt is None else L.wt[s][same]
            w_inter = None if L.wt is None else L.wt[s][inter]
            diag -= np.bincount(agg[same], weights=w_same, minlength=nc)
            if len(inter):
                if W is None:
                    W = np.zeros(nc * lmax)
                W += np.bincount(agg[inter] * lmax + local[aj[inter]], weights=w_inter,
                                 minlength=nc * lmax)
        if W is None:
            continue
        W = W.reshape(nc, lmax)
        nblk = rbk + (1 if d % 2 else -1) * strides[d // 2]
        for l in range(lmax):
            has = W[:, l] > 0
            if has.any():
                jj = np.full(nc, nc, dtype=np.int32)
                jj[has] = first[nblk[has]] + l
                nb_c.append(jj)
                wt_c.append(np.where(has, W[:, l], 0.0))
                dir_c.append(d)
    L.agg, L.nc = agg.astype(np.int32), nc
    return _Level(nc, np.array(nb_c, dtype=np.int32).reshape(len(nb_c), nc),
                  np.array(wt_c).reshape(len(wt_c), nc), np.array(dir_c, dtype=np.int64),
                  diag, cc[roots])


def _hierarchy(deg, nbs, wts, coord, n_dense=1500):
    """Aggregation hierarchy of the fine operator down to a dense coarsest level."""
    levels = [_Level(len(deg), nbs, wts, np.arange(6), deg, coord.astype(np.int64))]
    while levels[-1].n > n_dense:
        C = _coarsen(levels[-1])
        if C.n > 0.9 * levels[-1].n:
            levels[-1].agg = None           # no more reduction: solved iteratively below
            break
        levels.append(C)
    last = levels[-1]
    if last.n <= 4 * n_dense:
        A = np.diag(last.diag)
        for s in range(last.nb.shape[0]):
            v = np.flatnonzero(last.nb[s] < last.n)
            A[v, last.nb[s, v]] -= 1.0 if last.wt is None else last.wt[s, v]
        last.inv = np.linalg.inv(A)
    return levels


def _coarsest(L, r):
    if L.inv is not None:
        return L.inv @ r
    x, _it, _res = _fcg(L, r, lambda q: L.dinv * q, 1e-3, 200)
    return x


def _kcycle(levels, k, r, omega=0.67):
    """K-cycle: one Jacobi smoothing before and after, the coarse correction from two
    Krylov steps on the next level (aggregation multigrid stays mesh independent this way)."""
    L = levels[k]
    if k == len(levels) - 1:
        return _coarsest(L, r)
    x = omega * L.dinv * r
    rc = np.bincount(L.agg, weights=r - L.mat(x), minlength=L.nc)
    C = levels[k + 1]
    if k + 1 == len(levels) - 1:
        e = _coarsest(C, rc)
    else:
        c = _kcycle(levels, k + 1, rc, omega)
        v = C.mat(c)
        rho1 = float(c @ v)
        if rho1 <= 0.0:                       # no coarse residual left
            e = np.zeros(C.n)
        else:
            a1 = float(c @ rc) / rho1
            r2 = rc - a1 * v
            e = a1 * c
            if np.sqrt(r2 @ r2) > 0.25 * np.sqrt(rc @ rc):
                dd = _kcycle(levels, k + 1, r2, omega)
                w = C.mat(dd)
                gam, bet, a2 = float(dd @ v), float(dd @ w), float(dd @ r2)
                rho2 = bet - gam * gam / rho1
                if rho2 > 0.0:
                    e = (a1 - gam * a2 / (rho1 * rho2)) * c + (a2 / rho2) * dd
    x = x + e[L.agg]
    return x + omega * L.dinv * (r - L.mat(x))


def _fcg(L, b, prec, tol, max_iter):
    """Flexible CG on L.mat x = b with a possibly nonlinear preconditioner. Returns (x,
    iterations, relative residual)."""
    x = np.zeros(len(b))
    r = b.copy()
    bn = float(np.sqrt(b @ b)) or 1.0
    res = 1.0
    p = q = None
    pq = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        z = prec(r)
        p = z if p is None else z - (float(z @ q) / pq) * p
        q = L.mat(p)
        pq = float(p @ q)
        if pq <= 0.0:
            break
        a = float(p @ r) / pq
        x += a * p
        r -= a * q
        res = float(np.sqrt(r @ r)) / bn
        if res < tol:
            break
    return x, it, res


def _solve_potential(deg, nbs, wts, coord, b, tol, max_iter=300):
    """A v = b for A = diag(deg) - weighted adjacency (wts None: weights 1), by
    multigrid-preconditioned flexible CG.
    Odd in b to the last bit (every step is linear or a ratio of inner products), so the
    potential of the swapped problem is exactly -v."""
    levels = _hierarchy(deg, nbs, wts, coord)
    if len(levels) == 1 and levels[0].inv is not None:
        v = levels[0].inv @ b
        return v, 1, 0.0
    L0 = levels[0]
    if L0.agg is None:
        prec = lambda r: L0.dinv * r     # noqa: E731
        print("[Auralis] sub-cell openings: the channel grid does not coarsen, Jacobi CG")
        max_iter = 40 * max_iter
    else:
        prec = lambda r: _kcycle(levels, 0, r)     # noqa: E731
    v, it, res = _fcg(L0, b, prec, tol, max_iter)
    if res >= tol:
        print("[Auralis] WARNING: sub-cell openings: the channel solve stopped at a relative "
              "residual of %.1e after %d iterations (target %.0e)" % (res, it, tol))
    return v, it, res


def _both_sides(cls):
    """Keep as unknowns (3) only the fine air reached from both sides: dead ends and closed
    pockets carry no flux. False when no channel joins the sides."""
    from_main = _reach(cls != 0, cls == 1)
    if from_main is None or not (from_main & (cls == 2)).any():
        return False
    from_pocket = _reach(cls != 0, cls == 2)
    if from_pocket is None:
        return False
    cls[(cls == 3) & ~(from_main & from_pocket)] = 0
    return True


def _fine_box(scene, vox, pocket, lo, hi, F):
    """(classes, origin) of the fine box of coarse cells lo..hi (cell h = dx / F): 0 solid,
    1 main air, 2 pocket, 3 fine air inside coarse solid cells."""
    dx = float(vox.dx)
    nf = (hi - lo) * F
    origin_f = np.asarray(vox.origin, dtype=np.float64) + (lo - 0.5 + 0.5 / F) * dx
    fsolid = _fine_solid(scene, origin_f, dx / F, nf)
    sub = tuple(slice(int(lo[k]), int(hi[k])) for k in range(3))
    cls_c = np.zeros(tuple(hi - lo), dtype=np.int8)
    cls_c[vox.solid[sub]] = 3
    cls_c[vox.air[sub]] = 1
    cls_c[pocket[sub]] = 2
    cls = np.repeat(np.repeat(np.repeat(cls_c, F, axis=0), F, axis=1), F, axis=2)
    cls[fsolid] = 0
    return cls, origin_f


def _touching(m):
    """Cells 6-adjacent to m."""
    t = np.zeros_like(m)
    t[1:] |= m[:-1]
    t[:-1] |= m[1:]
    t[:, 1:] |= m[:, :-1]
    t[:, :-1] |= m[:, 1:]
    t[:, :, 1:] |= m[:, :, :-1]
    t[:, :, :-1] |= m[:, :, 1:]
    return t


def _restrict(cls, active, F):
    """The fine unknowns of the active coarse cells, cropped: (classes of the crop, its first
    fine cell, cells left out next to the main air, same next to the pocket). None when the
    cells left out join the two sides by themselves (a gap that opens at h but not at 2 h)."""
    keep = np.repeat(np.repeat(np.repeat(active, F, axis=0), F, axis=1), F, axis=2)
    keep &= cls == 3
    rest = (cls != 0) & ~keep
    r1 = _reach(rest, cls == 1)
    if r1 is None or (r1 & (cls == 2)).any():
        return None
    r2 = _reach(rest, cls == 2)
    if r2 is None:
        return None
    del rest
    # left-out air that reaches no terminal without crossing kept cells is enclosed by them:
    # it may bridge two kept cells, so it is kept too
    loose = (cls == 3) & ~keep & ~r1 & ~r2
    if (loose & _touching(keep)).any():
        bridge = _reach(keep | loose, keep)
        if bridge is None:
            return None
        keep |= bridge & loose
    del loose
    ijk = np.argwhere(keep)
    if not len(ijk):
        return None
    c0 = np.maximum(ijk.min(axis=0) - 1, 0)
    c1 = np.minimum(ijk.max(axis=0) + 2, np.asarray(cls.shape))
    del ijk
    crop = tuple(slice(int(c0[k]), int(c1[k])) for k in range(3))
    sub = cls[crop].copy()
    sub[(sub == 3) & ~keep[crop]] = 0
    if not _both_sides(sub):
        return None
    out1 = r1[crop] & (cls[crop] == 3)
    out2 = r2[crop] & (cls[crop] == 3)
    return sub, c0, out1, out2


def _axis_gaps(scene, origin_f, h, shape, coords, blocked):
    """Distance from fine cell centres to the first triangle along each blocked direction
    (blocked (n, 6): -x, +x, -y, +y, -z, +z), up to 1.5 h; inf where nothing is hit."""
    tv = np.asarray(scene.tri_verts, dtype=np.float64)
    org = np.asarray(origin_f, dtype=np.float64)
    n = len(coords)
    dist = np.full((n, 6), np.inf)
    rows = np.flatnonzero(blocked.any(axis=1))
    if not len(rows):
        return dist
    ids = np.full(tuple(int(v) for v in shape), -1, dtype=np.int32)
    ids[tuple(coords[rows].T)] = rows.astype(np.int32)
    tmax = 1.5 * h
    nf = np.asarray(shape, dtype=np.int64)
    tlo, thi = tv.min(axis=1), tv.max(axis=1)
    pad = tmax + h
    blo, bhi = org - pad, org + (nf - 1) * h + pad
    for t in np.flatnonzero(np.all((thi >= blo) & (tlo <= bhi), axis=1)):
        A, B, C = tv[t]
        nrm = np.cross(B - A, C - A)
        if not np.any(nrm):
            continue
        i0 = np.maximum(np.floor((tlo[t] - pad - org) / h).astype(np.int64), 0)
        i1 = np.minimum(np.ceil((thi[t] + pad - org) / h).astype(np.int64) + 1, nf)
        if np.any(i0 >= i1):
            continue
        sl = ids[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        cand = sl[sl >= 0]
        if not len(cand):
            continue
        P = org + h * coords[cand]
        eps = 1e-9 * float(np.abs(nrm).max())
        for d in range(6):
            ax, sg = d // 2, (1.0 if d % 2 else -1.0)
            if abs(nrm[ax]) < 1e-12 * np.abs(nrm).max():
                continue                      # ray parallel to the triangle
            m = blocked[cand, d]
            if not m.any():
                continue
            Q = P[m]
            tt = ((A - Q) @ nrm) / (sg * nrm[ax])
            ok = (tt >= 0.0) & (tt <= tmax)
            if not ok.any():
                continue
            Q = Q[ok]
            tt = tt[ok]
            b_, c_ = [k for k in range(3) if k != ax]
            qb, qc = Q[:, b_], Q[:, c_]
            e0 = (B[b_] - A[b_]) * (qc - A[c_]) - (B[c_] - A[c_]) * (qb - A[b_])
            e1 = (C[b_] - B[b_]) * (qc - B[c_]) - (C[c_] - B[c_]) * (qb - B[b_])
            e2 = (A[b_] - C[b_]) * (qc - C[c_]) - (A[c_] - C[c_]) * (qb - C[b_])
            inside = (((e0 >= -eps) & (e1 >= -eps) & (e2 >= -eps))
                      | ((e0 <= eps) & (e1 <= eps) & (e2 <= eps)))
            r = cand[m][ok][inside]
            np.minimum.at(dist[:, d], r, tt[inside])
    return dist


def _widths(scene, origin_f, h, sub, cells):
    """Open width (in cells, 1 to 3) of the fine cells `cells` (flat indices into sub) across
    each axis. The fine rule makes a cell solid within h/2 of a triangle, which drops on
    average h/2 of air at each wall: a cell next to a solid cell gets back the air between its
    face and the wall, measured along the axis. A gap of width g then has an open width of g,
    not about g - h, whatever its alignment with the fine grid, and the conductance converges
    smoothly in h.
    Not the default (AURALIS_FDTD_SUBCELL_WIDEN=1): the links end at the centres of the mouth
    cells, and the coarse grid adds its own spreading from there. With converged channel
    conductances, two rooms joined by a slot resonate 3 to 7 % below the analytic Helmholtz
    frequency."""
    shape = sub.shape
    coords = np.stack(np.unravel_index(cells, shape), axis=1)
    blocked = np.zeros((len(cells), 6), dtype=bool)
    for d in range(6):
        ax, sg = d // 2, (1 if d % 2 else -1)
        nb = coords.copy()
        nb[:, ax] += sg
        inb = (nb[:, ax] >= 0) & (nb[:, ax] < shape[ax])
        blocked[inb, d] = sub[tuple(nb[inb].T)] == 0
    dist = _axis_gaps(scene, origin_f, h, shape, coords, blocked)
    ext = np.where(np.isfinite(dist), np.clip(dist / h - 0.5, 0.0, 1.0), 0.0)
    return 1.0 + ext[:, 0::2] + ext[:, 1::2]


def channel_flux(scene, vox, pocket, lo, hi, F, tol=1e-7, active=None, activity=False,
                 widen=False):
    """Potential flow through the sub-cell channels between the main air (u = 1) and the
    pocket (u = 0) on a fine box (cell h = dx / F, coarse cells lo..hi): coarse air cells
    are equipotential terminals, fine air inside coarse solid cells is unknown.

    The problem is solved for v = u - 1/2 with the sides at +1/2 and -1/2: swapping the sides
    gives exactly -v, so both rooms get the same conductance and the same iterations.
    active (bool, coarse box): solve only in these coarse cells. The cells left out must
    carry no flux. This is checked: a path between the sides outside them, or a flux of more
    than 1e-4 of the total into them (taken at the terminal potential), falls back to the
    whole box.
    widen: faces along a wall get the open width the fine rule dropped (_widths).
    Returns a dict: qa / qb ({coarse flat index: flux} main / pocket side), G (mean of the
    two, fine-face units), it, res, n_u, and activity (flux through the fine faces of each
    coarse cell of the box) if asked."""
    h = float(vox.dx) / F
    nc = hi - lo
    none = {"qa": {}, "qb": {}, "G": 0.0, "it": 0, "res": 0.0, "n_u": 0, "activity": None,
            "restricted": False, "lost": 0.0}
    cls, origin_f = _fine_box(scene, vox, pocket, lo, hi, F)
    c0 = np.zeros(3, dtype=np.int64)
    out1 = out2 = None
    if active is not None:
        rs = _restrict(cls, active, F)
        if rs is None:
            print("[Auralis] sub-cell openings: a gap opens at dx/%d outside the cells that "
                  "carry the flux at dx/%d: whole fine box" % (F, F // 2))
        else:
            cls, c0, out1, out2 = rs
    if out1 is None and not _both_sides(cls):
        return none
    nf = np.asarray(cls.shape, dtype=np.int64)
    flat = cls.ravel()
    unk = np.flatnonzero(flat == 3)
    n_u = len(unk)
    if n_u == 0:
        return none
    idx = np.full(flat.size, n_u, dtype=np.int32)
    idx[unk] = np.arange(n_u, dtype=np.int32)
    coord = np.stack(np.unravel_index(unk, tuple(nf)), axis=1)
    strides = (nf[1] * nf[2], nf[2], 1)
    nbf = np.full((6, n_u), -1, dtype=np.int64)       # open neighbours (fine flat index)
    inside = []
    for d in range(6):
        ax, sgn = d // 2, (1 if d % 2 else -1)
        ok = np.flatnonzero((coord[:, ax] + sgn >= 0) & (coord[:, ax] + sgn < nf[ax]))
        inside.append(ok)
        nb = unk[ok] + sgn * strides[ax]
        op = flat[nb] != 0
        nbf[d, ok[op]] = nb[op]
    if widen:
        cells = np.union1d(unk, nbf[nbf >= 0])
        width = _widths(scene, origin_f + h * c0, h, cls, cells)
        wu = width[np.searchsorted(cells, unk)]
    deg = np.zeros(n_u)
    b = np.zeros(n_u)
    nbs = np.full((6, n_u), n_u, dtype=np.int32)
    wts = np.zeros((6, n_u)) if widen else None
    term = []                        # (unknown, fine flat of the terminal, side, weight)
    cut = []                         # (unknown, side): faces onto cells left out
    for d in range(6):
        ax, sgn = d // 2, (1 if d % 2 else -1)
        m = np.flatnonzero(nbf[d] >= 0)
        nb = nbf[d, m]
        c = flat[nb]
        w = np.ones(len(m))
        if widen:
            wq = width[np.searchsorted(cells, nb)]
            for k in range(3):
                if k != ax:
                    w *= 1.0 + 0.5 * ((wu[m, k] - 1.0) + (wq[:, k] - 1.0))
        deg[m] += w
        u_ = c == 3
        nbs[d, m[u_]] = idx[nb[u_]]
        if widen:
            wts[d, m[u_]] = w[u_]
        for side in (1, 2):
            t = c == side
            if t.any():
                term.append((m[t], nb[t], side, w[t]))
        b[m] += np.where(c == 1, 0.5 * w, 0.0)
        b[m] -= np.where(c == 2, 0.5 * w, 0.0)
        if out1 is not None:
            ok = inside[d]
            ok = ok[nbf[d, ok] < 0]
            q = unk[ok] + sgn * strides[ax]
            for side, rr in ((1, out1), (2, out2)):
                hit = rr.ravel()[q]
                if hit.any():
                    cut.append((ok[hit], side))
    del flat, idx, nbf, inside
    v, it, res = _solve_potential(deg, nbs, wts, coord, b, tol)
    sides = {1: {}, 2: {}}
    for m, tf, side, w in term:
        q = w * ((0.5 - v[m]) if side == 1 else (0.5 + v[m]))
        fc = (np.stack(np.unravel_index(tf, tuple(nf)), axis=1) + c0) // F + lo
        cflat = np.ravel_multi_index(fc.T, vox.shape)
        keys, inv = np.unique(cflat, return_inverse=True)
        sums = np.bincount(inv, weights=q)
        for k_, s_ in zip(keys, sums):
            sides[side][int(k_)] = sides[side].get(int(k_), 0.0) + float(s_)
    G = 0.5 * (sum(sides[1].values()) + sum(sides[2].values()))
    lost = 0.0
    if out1 is not None:
        # flux the left-out cells would draw if they sat at their terminal's potential
        lost = sum(float(np.abs((0.5 - v[m]) if side == 1 else (0.5 + v[m])).sum())
                   for m, side in cut)
        if lost > 1e-4 * G:
            print("[Auralis] sub-cell openings: %.1e of the flux leaves the cells kept at "
                  "dx/%d: whole fine box" % (lost / G, F))
            return channel_flux(scene, vox, pocket, lo, hi, F, tol, None, activity, widen)
    out = {"qa": sides[1], "qb": sides[2], "G": G, "it": it, "res": res, "n_u": n_u,
           "activity": None, "restricted": out1 is not None, "lost": lost / G}
    if activity:
        cb = np.ravel_multi_index(((coord + c0) // F).T, tuple(nc))
        act = np.zeros(int(np.prod(nc)))
        ve = np.append(v, 0.0)
        for d in range(6):
            ok = nbs[d] < n_u
            w = 1.0 if wts is None else wts[d][ok]
            act += np.bincount(cb[ok], weights=w * np.abs(v[ok] - ve[nbs[d][ok]]),
                               minlength=act.size)
        for m, _tf, side, w in term:
            act += np.bincount(cb[m], weights=w * np.abs(0.5 - v[m] if side == 1
                                                         else 0.5 + v[m]),
                               minlength=act.size)
        out["activity"] = act.reshape(tuple(nc))
    return out


def _sinkhorn_plan(X, a, Y, b, eps, n_iter=2000, tol=1e-9, absorb=50.0):
    """Entropic optimal transport plan between masses a (at X) and b (at Y), cost |x - y|^2,
    regularisation eps (m^2): P (n_a, n_b) with P 1 = a, P^T 1 = b.

    The iterates of the log-domain form (f from g, then g from f), computed in the scaling
    form: two matrix-vector products per iteration on a kernel that holds the potentials, the
    scalings folded back into them whenever they leave [e^-absorb, e^absorb]. A step that
    would underflow is done in the log domain."""
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
    la, lb = np.log(a), np.log(b)

    def f_of(g):
        M = (g[None, :] - C) / eps
        mx = M.max(axis=1)
        return eps * (la - (mx + np.log(np.exp(M - mx[:, None]).sum(axis=1))))

    def g_of(f):
        M = (f[:, None] - C) / eps
        mx = M.max(axis=0)
        return eps * (lb - (mx + np.log(np.exp(M - mx[None, :]).sum(axis=0))))

    f = f_of(np.zeros(len(b)))
    g = g_of(f)
    K = np.exp((f[:, None] + g[None, :] - C) / eps)
    u = np.ones(len(a))
    v = np.ones(len(b))
    Kv = K.sum(axis=1)
    for _ in range(n_iter - 1):
        if np.abs(u * Kv - a).max() < tol:
            break
        with np.errstate(divide="ignore", over="ignore"):
            u_new = a / Kv
            Ku = u_new @ K
            v_new = b / Ku
        if not (np.all(Kv > 0) and np.all(Ku > 0) and np.all(np.isfinite(v_new))):
            f = f_of(g + eps * np.log(v))
            g = g_of(f)
            u[:] = 1.0
            v[:] = 1.0
            K = np.exp((f[:, None] + g[None, :] - C) / eps)
        else:
            u, v = u_new, v_new
            if max(np.abs(np.log(u)).max(), np.abs(np.log(v)).max()) > absorb:
                f += eps * np.log(u)
                g += eps * np.log(v)
                u[:] = 1.0
                v[:] = 1.0
                K = np.exp((f[:, None] + g[None, :] - C) / eps)
        Kv = K @ v
    return u[:, None] * K * v[None, :]


def pocket_links(scene, vox, pocket, reach, h_target, max_fine):
    """((cells a, cells b, w), stats) linking the main air to one pocket, or None if no channel.

    w is in FDTD face units (a whole face = 1). It is the channel's potential-flow conductance,
    extrapolated to h -> 0 from h and 2 h because the fine rule narrows each channel by about
    h. It is shared between the cells of both mouths by an entropic optimal transport of their
    fluxes, so each part of a mouth feeds the nearest part of the other."""
    dx = float(vox.dx)
    C = vox.solid & _dilate(vox.air, reach) & _dilate(pocket, reach)
    if not C.any():
        return None
    ijk = np.argwhere(C)
    lo = np.maximum(ijk.min(axis=0) - 1, 0)
    hi = np.minimum(ijk.max(axis=0) + 2, np.asarray(vox.shape))
    nc = hi - lo
    F = max(8, int(np.ceil(dx / h_target)))     # a gap of half a cell spans 4 fine cells
    F = F + (F % 2)
    while F > 4 and np.prod(nc * F, dtype=np.float64) > max_fine:
        F -= 2
    if np.prod(nc * F, dtype=np.float64) > max_fine:
        print("[Auralis] sub-cell openings: channel box %s cells too large for a fine grid of "
              "%.0f M cells, pocket of %.2f m3 left CLOSED"
              % (tuple(int(v) for v in nc), max_fine / 1e6, pocket.sum() * dx ** 3))
        return None
    t0 = time.time()
    widen = os.environ.get("AURALIS_FDTD_SUBCELL_WIDEN", "0") == "1"     # see _widths
    # 2 h on the whole box first. Its flux shows the coarse cells that matter, and the solve
    # at h keeps only those: the fine air along the walls far from a gap (most of the box on
    # a door) carries nothing
    half = channel_flux(scene, vox, pocket, lo, hi, F // 2, activity=True, widen=widen)
    active = None
    if half["G"] > 0.0:
        active = _dilate(half["activity"] > 1e-6 * half["G"], 1)
    full = channel_flux(scene, vox, pocket, lo, hi, F, active=active, widen=widen)
    G, G2 = full["G"], half["G"]
    qa, qb = full["qa"], full["qb"]
    if G / F < 1e-3 or not qa or not qb:
        return None                     # no gap (or one of less than a thousandth of a face)
    w_h, w_2h = G / F, G2 / (F // 2)
    w0 = float(np.clip(2.0 * w_h - w_2h, w_h, 1.5 * w_h))
    # diagnostic only (sensitivity of a result to the conductance): AURALIS_FDTD_SUBCELL_SCALE
    w0 *= float(os.environ.get("AURALIS_FDTD_SUBCELL_SCALE", "1"))
    ka = np.array(sorted(qa))
    kb = np.array(sorted(qb))
    a = np.array([qa[k] for k in ka])
    b = np.array([qb[k] for k in kb])
    keep_a, keep_b = a > 1e-9 * a.sum(), b > 1e-9 * b.sum()
    ka, a, kb, b = ka[keep_a], a[keep_a], kb[keep_b], b[keep_b]
    a, b = a / a.sum(), b / b.sum()
    if len(a) * len(b) > 4e6:
        print("[Auralis] sub-cell openings: %d x %d mouth cells, too many to pair; pocket of "
              "%.2f m3 left CLOSED" % (len(a), len(b), pocket.sum() * dx ** 3))
        return None
    org = np.asarray(vox.origin, dtype=np.float64)
    X = org + dx * np.stack(np.unravel_index(ka, vox.shape), axis=1)
    Y = org + dx * np.stack(np.unravel_index(kb, vox.shape), axis=1)
    P = _sinkhorn_plan(X, a, Y, b, eps=2.0 * dx * dx)
    P[P < 1e-6 * P.max()] = 0.0
    P *= 1.0 / P.sum()
    ia, ib = np.nonzero(P)
    w = w0 * P[ia, ib]
    stats = {"w": w0, "w_h": w_h, "w_2h": w_2h, "F": F, "cg_iter": (full["it"], half["it"]),
             "cg_res": full["res"], "n_unknown": (full["n_u"], half["n_u"]),
             "restricted": full["restricted"], "lost": full["lost"],
             "n_mouth": (len(ka), len(kb)),
             "n_links": len(w), "t_s": time.time() - t0,
             "flux_balance": abs(G - sum(qa.values())) / G}
    return (ka[ia].astype(np.int64), kb[ib].astype(np.int64), w), stats


_CACHE: dict = {}
_CACHE_JOINED: dict = {}    # joined airs (last two): a source on the other side reuses the links


def _cache_put(cache, key, value):
    if len(cache) >= 2:
        cache.pop(next(iter(cache)))
    cache[key] = value


def open_pockets(scene, vox, reach_m=0.6, h_target=0.006, max_fine=1.2e8, min_m3=None):
    """Open the enclosed pockets that the geometry joins to the air through sub-cell gaps.

    A gap narrower than ~1.7 dx (a door ajar, a slot under a door) through walls up to
    reach_m thick is closed by the voxelisation. The pocket is added to the air and joined by
    links carrying the channel's conductance. Returns (vox, links, stats). vox is a new
    VoxelGrid sharing the solid arrays, or the same object when nothing opens. links is
    (cells a, cells b, w) on flat coarse indices, or None. The links are symmetric, so a
    source in the pocket gets the same ones."""
    from .fdtd import VoxelGrid, _air_key, _geometry_key
    dx = float(vox.dx)
    reach = max(4, int(np.ceil(float(reach_m) / dx)))     # cells: the walls a gap may cross
    if min_m3 is None:
        # a pocket below 1 % of the air cannot change the room's response, and each one
        # costs minutes of fine grid (a hall can hold dozens under its seating)
        min_m3 = 0.01 * float(vox.air.sum()) * dx ** 3
    # no pocket threshold in the base key: it is 1 % of this side's air, so the other side of
    # the same gap would miss the joined-air cache. The joined air itself is compared below.
    base = (_geometry_key(scene), dx, tuple(np.round(vox.origin, 12)), vox.shape, int(reach),
            float(h_target), float(max_fine))

    def _new_vox(air):
        nv = VoxelGrid(solid=vox.solid, mat=vox.mat, origin=vox.origin, dx=vox.dx,
                       nrmq=vox.nrmq)
        nv.air = air.copy()
        return nv
    key = base + (float(min_m3), _air_key(vox.air))
    hit = _CACHE.get(key)
    if hit is not None:
        air, links, stats = hit
        if links is None:
            return vox, None, stats
        return _new_vox(air), tuple(a.copy() for a in links), stats
    pockets, n_small = find_pockets(vox, reach, min_m3)
    for fa, links, stats in _CACHE_JOINED.get(base, []):
        # the same joined air seen from a pocket: this air and the pockets it opened
        if (vox.air & ~fa).any():
            continue
        cand = vox.air.copy()
        for pk in pockets:
            if (pk & fa).any():
                cand |= pk
        if np.array_equal(cand, fa):
            print("[Auralis] sub-cell openings: the links of the same joined air (a source on "
                  "the other side) are reused")
            return _new_vox(fa), tuple(a.copy() for a in links), stats
    out = _open_pockets(scene, vox, reach, h_target, max_fine, pockets, n_small)
    _cache_put(_CACHE, key, (out[0].air.copy(),
                             None if out[1] is None else tuple(a.copy() for a in out[1]), out[2]))
    if out[1] is not None:
        kept = _CACHE_JOINED.get(base, [])[-1:]
        _CACHE_JOINED.clear()
        _CACHE_JOINED[base] = kept + [(out[0].air.copy(), tuple(a.copy() for a in out[1]),
                                       out[2])]
    return out


def _open_pockets(scene, vox, reach, h_target, max_fine, pockets, n_small):
    """open_pockets without its caches, on the pockets find_pockets gave."""
    from .fdtd import VoxelGrid
    dx = float(vox.dx)
    stats = {"n_pockets": len(pockets), "n_small": n_small, "opened": []}
    if not pockets:
        return vox, None, stats
    air = vox.air.copy()
    la, lb, lw = [], [], []
    for pk in pockets:
        out = pocket_links(scene, vox, pk, reach, h_target, max_fine)
        if out is None:
            continue
        (ca, cb, w), st = out
        st["m3"] = float(pk.sum()) * dx ** 3
        stats["opened"].append(st)
        air |= pk
        la.append(ca)
        lb.append(cb)
        lw.append(w)
    if not la:
        return vox, None, stats
    nv = VoxelGrid(solid=vox.solid, mat=vox.mat, origin=vox.origin, dx=vox.dx, nrmq=vox.nrmq)
    nv.air = air
    return nv, (np.concatenate(la), np.concatenate(lb), np.concatenate(lw)), stats
