# -*- coding: utf-8 -*-
"""Closed shells joined into one room: touching faces opened, passages through walls, T-junctions split."""
from __future__ import annotations

import math

import numpy as np

PLANE_TOL = 1e-4                         # m: two faces this close lie on one plane
PARALLEL_COS = math.cos(math.radians(0.5))
WELD_TOL = 1e-6                          # m: vertices this close are one vertex
EDGE_TOL = 1e-6                          # m: a vertex this close to an edge splits it
AREA_MIN = 1e-9                          # m2: pieces smaller than this are float noise
COVER_TOL = 0.01                         # m: an opening may stop this short of a wall face
CONVEX_TOL = 0.01                        # relative: a region within 1 % of its hull is convex


def signed_volume(tri):
    """Volume enclosed by a closed triangle set, positive when its normals point outward."""
    tri = np.asarray(tri, dtype=np.float64)
    if not len(tri):
        return 0.0
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def orient_inward(tri):
    """The triangles with their normals pointing into the enclosed air (the engine's room
    convention: edge diffraction reads the air side from the normals)."""
    tri = np.asarray(tri, dtype=np.float64)
    return tri[:, ::-1].copy() if signed_volume(tri) > 0.0 else tri.copy()


# -- 2D convex polygons (counter-clockwise (k, 2) arrays) ------------------------------
def _area2(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip(poly, a, b, left, eps=1e-9):
    """Part of a convex polygon on the left (or right) of the line a -> b."""
    if len(poly) == 0:
        return poly
    d = b - a
    s = (d[0] * (poly[:, 1] - a[1]) - d[1] * (poly[:, 0] - a[0])) / max(math.hypot(*d), 1e-300)
    if not left:
        s = -s
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp, sq = s[i], s[(i + 1) % n]
        if sp >= -eps:
            out.append(p)
        if (sp > eps and sq < -eps) or (sp < -eps and sq > eps):
            t = sp / (sp - sq)
            out.append(p + t * (q - p))
    return np.array(out).reshape(-1, 2)


def _intersect(p, c):
    """Convex p clipped by convex c."""
    for i in range(len(c)):
        p = _clip(p, c[i], c[(i + 1) % len(c)], True)
        if len(p) < 3:
            return np.zeros((0, 2))
    return p


def _subtract(p, c):
    """Convex p minus convex c, as convex pieces (an empty list when c covers p)."""
    pieces, rest = [], p
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        out = _clip(rest, a, b, False)
        if len(out) >= 3 and _area2(out) > AREA_MIN:
            pieces.append(out)
        rest = _clip(rest, a, b, True)
        if len(rest) < 3 or _area2(rest) <= AREA_MIN:
            return pieces
    return pieces


def _hull(pts):
    """Convex hull, counter-clockwise (monotone chain)."""
    pts = np.unique(np.round(np.asarray(pts, dtype=np.float64), 12), axis=0)
    if len(pts) < 3:
        return pts

    def half(points):
        h = []
        for p in points:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 1e-15:
                h.pop()
            h.append(p)
        return h
    lo, hi = half(pts), half(pts[::-1])
    return np.array(lo[:-1] + hi[:-1])


def _basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def _normals(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    return n / np.where(ln > 0, ln, 1.0)[:, None], ln


def _planes(tri):
    """Plane groups of a triangle set: list of (unit normal, offset, triangle indices)."""
    n, ln = _normals(tri)
    d = np.einsum("ij,ij->i", n, tri[:, 0])
    groups = []
    for i in np.flatnonzero(ln > 0):
        for g in groups:
            if np.dot(g[0], n[i]) > PARALLEL_COS and abs(g[1] - d[i]) < PLANE_TOL:
                g[2].append(int(i))
                break
        else:
            groups.append((n[i], float(d[i]), [int(i)]))
    return groups


# -- union of shells that touch along faces ---------------------------------------------
def _weld(points, tol=WELD_TOL):
    """Index of one representative per cluster of points closer than tol (grid hashing)."""
    keys = np.floor(points / tol).astype(np.int64)
    table, rep = {}, np.empty(len(points), dtype=np.int64)
    out = []
    for i, k in enumerate(map(tuple, keys)):
        hit = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in table.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                        if np.abs(out[j] - points[i]).max() <= tol:
                            hit = j
                            break
                    if hit >= 0:
                        break
                if hit >= 0:
                    break
            if hit >= 0:
                break
        if hit < 0:
            hit = len(out)
            out.append(points[i])
            table.setdefault(k, []).append(hit)
        rep[i] = hit
    return np.array(out).reshape(-1, 3), rep


def _split_t_junctions(verts, polys):
    """Insert into every polygon edge the vertices lying on it, so that neighbouring faces
    share their edges vertex to vertex (a topologically closed mesh)."""
    order = np.argsort(verts[:, 0], kind="stable")
    xs = verts[order, 0]
    out = []
    for poly in polys:
        new = []
        k = len(poly)
        for i in range(k):
            a, b = poly[i], poly[(i + 1) % k]
            new.append(a)
            pa, pb = verts[a], verts[b]
            lo = np.searchsorted(xs, min(pa[0], pb[0]) - EDGE_TOL, "left")
            hi = np.searchsorted(xs, max(pa[0], pb[0]) + EDGE_TOL, "right")
            cand = order[lo:hi]
            cand = cand[(cand != a) & (cand != b)]
            if not len(cand):
                continue
            d = pb - pa
            L2 = float(np.dot(d, d))
            if L2 <= 0:
                continue
            t = (verts[cand] - pa) @ d / L2
            off = verts[cand] - pa - t[:, None] * d
            on = (t > 0) & (t < 1) & (np.einsum("ij,ij->i", off, off) <= EDGE_TOL ** 2)
            if on.any():
                sel = cand[on][np.argsort(t[on], kind="stable")]
                new.extend(int(x) for x in sel)
        out.append(new)
    return out


def _triangulate(verts, polys, labels):
    """Planar convex polygons -> triangles: kept as is with three corners, else fanned from
    their centroid (never degenerate, whatever extra vertices lie on the edges)."""
    verts = list(verts)
    faces, fl = [], []
    for poly, lab in zip(polys, labels):
        if len(poly) == 3:
            faces.append(poly)
            fl.append(lab)
            continue
        c = np.mean([verts[i] for i in poly], axis=0)
        ci = len(verts)
        verts.append(c)
        for i in range(len(poly)):
            faces.append([ci, poly[i], poly[(i + 1) % len(poly)]])
            fl.append(lab)
    return np.array(verts).reshape(-1, 3), np.array(faces, dtype=np.int64).reshape(-1, 3), \
        np.array(fl, dtype=np.int64)


def union(shells, labels=None):
    """One mesh from closed shells that touch along faces but do not overlap in volume
    (rooms side by side, a passage between two rooms). Where faces of two shells lie on one
    plane back to back, the common part is open air: it is removed from both. Faces are
    oriented into each shell's air first. Returns (verts, faces, face_label, removed_m2);
    labels are one integer per triangle of each shell (default: the shell index)."""
    tris, labs, owner = [], [], []
    for k, sh in enumerate(shells):
        sh = orient_inward(sh)
        tris.append(sh)
        lab = np.full(len(sh), k) if labels is None else np.asarray(labels[k]).reshape(-1)
        if len(lab) != len(sh):
            raise ValueError("labels: one per triangle of each shell")
        labs.append(lab)
        owner.append(np.full(len(sh), k))
    tri = np.concatenate(tris)
    lab = np.concatenate(labs)
    owner = np.concatenate(owner)
    n, ln = _normals(tri)
    d = np.einsum("ij,ij->i", n, tri[:, 0])
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    keep = ln > 0
    # partners: back-to-back coplanar faces of another shell whose boxes overlap
    partners = [[] for _ in range(len(tri))]
    idx = np.flatnonzero(keep)
    for i in idx:
        m = (keep & (owner != owner[i]) & (n @ n[i] < -PARALLEL_COS)
             & (np.abs(d + d[i]) < PLANE_TOL)
             & np.all(lo <= hi[i] + PLANE_TOL, axis=1) & np.all(hi >= lo[i] - PLANE_TOL, axis=1))
        partners[i] = np.flatnonzero(m).tolist()
    pts, polys, plabs = [], [], []
    removed = 0.0
    for i in idx:
        if not partners[i]:
            polys.append([len(pts), len(pts) + 1, len(pts) + 2])
            pts.extend(tri[i])
            plabs.append(lab[i])
            continue
        e1, e2 = _basis(n[i])
        o = tri[i, 0]

        def to2(p):
            q = np.asarray(p) - o
            return np.stack([q @ e1, q @ e2], axis=-1)
        own = to2(tri[i])                       # counter-clockwise: n[i] = e1 x e2
        pieces = [own]
        for j in partners[i]:
            c = to2(tri[j])[::-1]               # the partner faces the other way
            pieces = [q for p in pieces for q in _subtract(p, c)]
            if not pieces:
                break
        removed += 0.5 * ln[i] - sum(_area2(p) for p in pieces)
        corners2, corners3 = own, tri[i]
        for p in pieces:
            first = len(pts)
            for q in p:
                # a corner of either face keeps its exact 3D point (no drift off its edges)
                dist = np.abs(corners2 - q).max(axis=1)
                j = int(np.argmin(dist))
                if dist[j] <= WELD_TOL:
                    pts.append(corners3[j])
                    continue
                pj = [np.abs(to2(tri[k]) - q).max(axis=1) for k in partners[i]]
                hit = [(float(x.min()), k, int(np.argmin(x))) for x, k in zip(pj, partners[i])]
                best = min(hit) if hit else (1.0, -1, -1)
                if best[0] <= WELD_TOL:
                    pts.append(tri[best[1], best[2]])
                else:
                    pts.append(o + q[0] * e1 + q[1] * e2)
            polys.append(list(range(first, first + len(p))))
            plabs.append(lab[i])
    pts = np.array(pts).reshape(-1, 3)
    verts, rep = _weld(pts)
    polys = [[int(rep[x]) for x in p] for p in polys]
    clean = []
    for p, lb in zip(polys, plabs):
        q = [x for k, x in enumerate(p) if x != p[k - 1]]
        if len(q) >= 3:
            clean.append((q, lb))
    polys = _split_t_junctions(verts, [p for p, _ in clean])
    v, f, fl = _triangulate(verts, polys, [lb for _, lb in clean])
    return v, f, fl, removed / 2.0


# -- passages through a wall between two rooms --------------------------------------------
def passage(shell_a, shell_b, opening, max_gap=1.0):
    """The air prism of an opening (door, open window) through the wall between two closed
    rooms -> (triangles, info): info holds the cross-section `area_m2` and the wall
    thickness `gap_m`, or the `reason` when there is no passage (triangles None). The opening (any triangles, typically an IFC
    opening element) must reach from a wall face of room A to a parallel wall face of room
    B at most `max_gap` behind it; its cross-section is its outline on that wall, within
    both wall faces. The prism ends lie on the two wall faces, so `union` opens them."""
    a, b = orient_inward(shell_a), orient_inward(shell_b)
    op = np.asarray(opening, dtype=np.float64).reshape(-1, 3)
    best = None
    pa_list, pb_list = _planes(a), _planes(b)
    for na, da, ia in pa_list:
        h = op @ na - da                        # > 0 inside room A
        for nb, db, ib in pb_list:
            if np.dot(na, nb) > -PARALLEL_COS:
                continue
            # wall face B lies `gap` behind wall face A
            gap = float(np.dot(b[ib[0], 0], -na) + da)
            if not (PLANE_TOL < gap <= max_gap):
                continue
            if h.max() < -COVER_TOL or h.min() > -gap + COVER_TOL:
                continue                        # the opening does not reach both faces
            e1, e2 = _basis(na)
            o = da * na

            def to2(p):
                q = np.asarray(p) - o
                return np.stack([q @ e1, q @ e2], axis=-1)
            hull = _hull(to2(op))
            if len(hull) < 3:
                continue
            region = []
            for faces in (a[ia], b[ib]):
                pieces = []
                for t in faces:
                    t2 = to2(t)
                    if _area2(t2) < 0:
                        t2 = t2[::-1]
                    c = _intersect(hull, t2)
                    if len(c) >= 3 and _area2(c) > AREA_MIN:
                        pieces.append(c)
                if not pieces:
                    region = None
                    break
                h2 = _hull(np.concatenate(pieces))
                if _area2(h2) > (1 + CONVEX_TOL) * sum(_area2(p) for p in pieces):
                    return None, {"reason": "the opening crosses an edge of a wall face: its "
                                            "outline on the wall is not convex"}
                region.append(h2)
            if region is None:
                continue
            sec = _intersect(region[0], region[1])
            if len(sec) < 3 or _area2(sec) <= 1e-4:
                continue
            if best is None or _area2(sec) > best[0]:
                best = (_area2(sec), sec, o, e1, e2, na, nb, db, gap)
    if best is None:
        return None, {"reason": "no pair of parallel wall faces of the two rooms around the "
                                "opening"}
    area, sec, o, e1, e2, na, nb, db, gap = best
    capa = o + sec[:, :1] * e1 + sec[:, 1:] * e2
    s = (capa @ nb - db) / np.dot(na, nb)
    capb = capa - s[:, None] * na
    k = len(sec)
    tri = []
    for i in range(1, k - 1):
        tri.append([capa[0], capa[i], capa[i + 1]])
        tri.append([capb[0], capb[i + 1], capb[i]])
    for i in range(k):
        j = (i + 1) % k
        tri.append([capa[i], capb[i], capb[j]])
        tri.append([capa[i], capb[j], capa[j]])
    return orient_inward(np.array(tri)), {"area_m2": float(area), "gap_m": gap}
