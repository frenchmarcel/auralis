#!/usr/bin/env python3
"""Area of a room OBJ hidden in narrow gaps, per material.

A face point is in a gap when the first surface along its normal is closer than D (the normals
of the bench models point into the air). A box drawn a few cm from a wall hides its back face
and the strip of wall behind it. Eyring's formula counts that area at full weight, but a ray
field hardly reaches it. The fitted BRAS materials are an Eyring calibration over the whole
area of the model, so a large gap share makes the simulated decay slower than that calibration.
Usage: python BRAS/bras_gap_area.py model.obj [D ...]"""
import argparse
import sys

import numpy as np

DEFAULT_D = (0.05, 0.10, 0.20)
CHUNK = 256


def read_obj(path):
    """(triangles (n, 3, 3), material per triangle) of an OBJ with usemtl groups."""
    v, tris, mats, cur = [], [], [], None
    for ln in open(path, encoding="utf-8", errors="replace"):
        s = ln.split()
        if not s:
            continue
        if s[0] == "v":
            v.append([float(x) for x in s[1:4]])
        elif s[0] == "usemtl":
            cur = s[1]
        elif s[0] == "f":
            idx = [int(t.split("/")[0]) - 1 for t in s[1:]]
            for k in range(1, len(idx) - 1):
                tris.append([v[idx[0]], v[idx[k]], v[idx[k + 1]]])
                mats.append(cur)
    return np.asarray(tris, dtype=np.float64), np.asarray(mats, dtype=object)


def first_hit(tris, o, d):
    """Distance to the first triangle along each ray (o, d): (n, 3) arrays (inf if none)."""
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    best = np.full(len(o), np.inf)
    for c0 in range(0, len(tris), CHUNK):
        a, b, t0 = e1[c0:c0 + CHUNK], e2[c0:c0 + CHUNK], tris[c0:c0 + CHUNK, 0]
        p = np.cross(d[:, None, :], b[None])
        det = np.einsum("tk,ntk->nt", a, p)
        inv = 1.0 / np.where(np.abs(det) > 1e-14, det, np.inf)
        s = o[:, None, :] - t0[None]
        u = np.einsum("ntk,ntk->nt", s, p) * inv
        q = np.cross(s, a[None])
        w = np.einsum("nk,ntk->nt", d, q) * inv
        t = np.einsum("tk,ntk->nt", b, q) * inv
        t = np.where((u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-5), t, np.inf)
        best = np.minimum(best, t.min(axis=1))
    return best


def gap_areas(tris, mats, distances=DEFAULT_D, density=100.0, max_points=400, seed=0):
    """({material: area}, {D: {material: area in gaps narrower than D}}), by sampling about
    `density` points per m2 on every face (8 to max_points per face)."""
    rng = np.random.default_rng(seed)
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    nrm = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.maximum(2.0 * area, 1e-30)[:, None]
    total, gap = {}, {D: {} for D in distances}
    for i in np.flatnonzero(area > 1e-6):
        m = str(mats[i])
        total[m] = total.get(m, 0.0) + area[i]
        n = int(np.clip(area[i] * density, 8, max_points))
        r1, r2 = rng.random(n), rng.random(n)
        flip = r1 + r2 > 1.0
        r1[flip], r2[flip] = 1.0 - r1[flip], 1.0 - r2[flip]
        pts = tris[i, 0] + r1[:, None] * e1[i] + r2[:, None] * e2[i] + 1e-4 * nrm[i]
        dist = first_hit(tris, pts, np.repeat(nrm[i][None], n, axis=0))
        for D in distances:
            gap[D][m] = gap[D].get(m, 0.0) + area[i] * float((dist < D).mean())
    return total, gap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obj")
    ap.add_argument("distances", nargs="*", type=float, default=list(DEFAULT_D),
                    help="gap widths (m)")
    ap.add_argument("--density", type=float, default=100.0, help="sample points per m2")
    a = ap.parse_args(argv)
    tris, mats = read_obj(a.obj)
    total, gap = gap_areas(tris, mats, a.distances, density=a.density)
    names = sorted(total)
    print("%s: %d triangles, %.2f m2" % (a.obj, len(tris), sum(total.values())))
    print("%-32s %9s" % ("material", "area m2") + "".join("%12s" % ("< %.2f m" % D) for D in a.distances))
    for m in names:
        print("%-32s %9.2f" % (m, total[m]) + "".join("%12.2f" % gap[D].get(m, 0.0) for D in a.distances))
    print("%-32s %9.2f" % ("all", sum(total.values()))
          + "".join("%12.2f" % sum(gap[D].values()) for D in a.distances))
    return 0


if __name__ == "__main__":
    sys.exit(main())
