# -*- coding: utf-8 -*-
"""Waterhouse corrections of the geometrical solver's diffuse energy: room and nearby walls."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from .bands import CENTERS

# Cells of the voxel grid that measures the room's air volume.
VOXEL_BUDGET = 2e6
_MEMO: "OrderedDict" = OrderedDict()
_MEMO_SIZE = 16
_TOLD = set()


def waterhouse_db(volume_m3: float, area_m2: float, speed_of_sound: float,
                  centers=CENTERS) -> np.ndarray:
    """Level change per octave in dB (<= 0) of a diffuse field far from the walls.

    Near a boundary the incident and reflected waves interfere, and the field there holds
    S lambda / 8 more volume's worth of energy than diffuse-field theory gives it
    (Waterhouse, 1955). For a given decay, the energy density far from the walls is then
    1 / (1 + S c / (8 V f)) of the diffuse-field value, averaged over each octave for a flat
    spectrum. The factor holds at equal decay. A wave field that also decays more slowly than
    the rays keeps part of that energy in a longer tail instead."""
    f = np.asarray(centers, dtype=np.float64)
    f1, f2 = f / np.sqrt(2.0), f * np.sqrt(2.0)
    a = float(area_m2) * float(speed_of_sound) / (8.0 * float(volume_m3))
    k = 1.0 - a * np.log((f2 + a) / (f1 + a)) / (f2 - f1)
    return 10.0 * np.log10(k)


def local_db(scene, planes, tri_plane, tracer, rcv, speed_of_sound: float,
             n_f: int = 64) -> np.ndarray:
    """Level per octave in dB of a diffuse field at rcv, relative to its value far from the walls.

    Near a wall the incident and reflected waves interfere. The mean square pressure is
    1 + w j0(k L) times the far value, with L the path from the receiver to the wall and back,
    and w = 2 R / (1 + R^2) for a pressure reflection factor R = sqrt(1 - alpha) (Waterhouse,
    1955). Near an edge or a corner, the images of the image in the other walls add their own
    terms with the product of the weights, which is exact in a right-angled edge or corner. A
    wall smaller than the first Fresnel zone of its path weighs its share of that zone.

    The walls are those the receiver sees by a specular reflection (the image-source
    validation). The retro-reflected paths of an edge run through the edge itself and fail
    that test, so they are built from the walls seen. Averaged over each octave for a flat
    spectrum. Images farther than 1.2 wavelengths at a band centre are left out of that band,
    since their octave mean is below one per cent."""
    from itertools import combinations, permutations

    from .ism import compute_image_sources
    c = float(speed_of_sound)
    f0 = np.asarray(CENTERS, dtype=np.float64)
    l_max = 1.2 * c / f0
    rcv = np.asarray(rcv, dtype=np.float64)
    first = compute_image_sources(scene, planes, tri_plane, tracer, rcv, rcv, 1,
                                  np.zeros(len(f0)), c, min_amp=1.0 / float(l_max.max()))
    seen = {}
    for ev in first:
        L = float(ev.time) * c
        if np.isfinite(L) and 0.0 < L <= l_max.max() and ev.planes:
            r = np.clip(np.asarray(ev.amps, dtype=np.float64) * L, 0.0, 1.0)
            q = int(ev.planes[0])
            # A patch smaller than the first Fresnel zone of the path (area pi lambda L / 4)
            # reflects only that share of the field.
            fresnel = np.clip(planes[q].area / (np.pi * (c / f0) * L / 4.0), 0.0, 1.0)
            seen[q] = 2.0 * r / (1.0 + r * r) * fresnel
    images = []
    for n in (1, 2, 3):
        for combo in combinations(sorted(seen), n):
            nrm = [np.asarray(planes[q].normal, dtype=np.float64) for q in combo]
            if any(abs(float(np.dot(a, b))) > 0.5 for a, b in combinations(nrm, 2)):
                continue        # edges and corners join walls at 60 to 120 degrees
            w = np.prod([seen[q] for q in combo], axis=0)
            for order in permutations(combo):
                p = rcv.copy()
                for q in order:
                    p = p - 2.0 * (float(np.dot(planes[q].normal, p)) - planes[q].d) \
                        * planes[q].normal
                L = float(np.linalg.norm(p - rcv))
                # One image per point: the two halves of a folded wall, or the two orders of a
                # right-angled edge, give the same image.
                if 1e-9 < L <= l_max.max() and all(np.linalg.norm(p - o) > 0.05
                                                   for o, _L, _w in images):
                    images.append((p, L, w))
    f = f0[:, None] * np.linspace(2.0 ** -0.5, 2.0 ** 0.5, n_f)[None, :]
    k = 2.0 * np.pi * f / c
    v = np.ones(len(f0))
    for _p, L, w in images:
        v += np.where(L <= l_max, w * np.sinc(k * L / np.pi).mean(axis=1), 0.0)
    return 10.0 * np.log10(np.maximum(v, 0.1))


def _scene_key(scene) -> str:
    h = hashlib.blake2b(digest_size=16)
    for arr in (scene.tri_verts, scene.tri_mat):
        arr = np.ascontiguousarray(arr)
        h.update(("%s%s" % (arr.dtype.str, arr.shape)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def room_air(scene, points):
    """Volume in m3 and boundary area in m2 of the air around the first of points in the air.

    Returns None when that air reaches the edge of the voxel grid (an open scene) or when no
    point is in the air. The volume is the flooded cells plus half a cell over the boundary,
    since the cells stop short of every surface. The area counts the triangles with air on
    one side, twice when both sides are air (a thin panel inside the room). A side is air
    when the cell two cells off the centroid, or off the middle of a corner and the centroid,
    is air. One probe point alone misses triangles in niches and corners."""
    from .fdtd import voxelize
    tv = np.asarray(scene.tri_verts, dtype=np.float64)
    lo, hi = tv.reshape(-1, 3).min(axis=0), tv.reshape(-1, 3).max(axis=0)
    dx = max(0.05, float(np.prod(np.maximum(hi - lo, 1e-3)) / VOXEL_BUDGET) ** (1.0 / 3.0))
    g = None
    for p in points:
        try:
            g = voxelize(scene, dx, np.asarray(p, dtype=np.float64), margin_cells=2)
            break
        except ValueError:
            continue
    if g is None:
        return None
    air = g.air
    if (air[0].any() or air[-1].any() or air[:, 0].any() or air[:, -1].any()
            or air[:, :, 0].any() or air[:, :, -1].any()):
        return None
    e1, e2 = tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]
    nrm = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    unit = nrm / np.maximum(2.0 * area, 1e-30)[:, None]
    cen = tv.mean(axis=1)
    probes = [cen] + [0.5 * (cen + tv[:, k]) for k in range(3)]
    sides = np.zeros(len(tv))
    for sgn in (1.0, -1.0):
        hit = np.zeros(len(tv), dtype=bool)
        for q in probes:
            idx = np.rint((q + sgn * 2.0 * dx * unit - g.origin) / dx).astype(np.int64)
            ok = np.all((idx >= 0) & (idx < np.asarray(air.shape)), axis=1)
            hit[ok] |= air[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
        sides += hit
    s_wet = float((area * sides).sum())
    volume = float(air.sum()) * dx ** 3 + 0.5 * dx * s_wet
    return volume, s_wet


def diffuse_gains(scene, source_pos, speed_of_sound: float, receiver_pos=None):
    """Energy factors per band (7,) for the diffuse echogram of the geometrical solver.

    They come from the volume and boundary area of the room around the source. Returns None
    in an open scene, with a message printed once."""
    pts = [source_pos] + ([] if receiver_pos is None else [receiver_pos])
    key = (_scene_key(scene), tuple(np.round(np.asarray(source_pos, dtype=np.float64), 3)))
    if key in _MEMO:
        _MEMO.move_to_end(key)
        va = _MEMO[key]
    else:
        va = room_air(scene, pts)
        _MEMO[key] = va
        while len(_MEMO) > _MEMO_SIZE:
            _MEMO.popitem(last=False)
    if va is None:
        if (key[0], "open") not in _TOLD:
            _TOLD.add((key[0], "open"))
            print("[Auralis] Waterhouse correction OFF: the air around the source reaches "
                  "the edge of the model (open scene), or the source is inside a wall",
                  flush=True)
        return None
    db = waterhouse_db(va[0], va[1], speed_of_sound)
    told = (key[0], round(va[0], 1))
    if told not in _TOLD:
        _TOLD.add(told)
        print("[Auralis] Waterhouse correction of the diffuse energy (geometrical solver "
              "alone): V %.0f m3, S %.0f m2, %s dB at %s Hz"
              % (va[0], va[1], " / ".join("%.2f" % x for x in db[:3]),
                 " / ".join("%d" % f for f in CENTERS[:3])), flush=True)
    return 10.0 ** (db / 10.0)


def receiver_gains(scene, planes, tri_plane, tracer, source_pos, receiver_pos,
                   speed_of_sound: float):
    """Energy factors per band (7,) for the diffuse echogram at a receiver.

    The room's interior factor (diffuse_gains) times the interference term of the walls,
    edges and corners near the receiver (local_db). None in an open scene."""
    g = diffuse_gains(scene, source_pos, speed_of_sound, receiver_pos)
    if g is None:
        return None
    near = local_db(scene, planes, tri_plane, tracer, receiver_pos, speed_of_sound)
    return g * 10.0 ** (near / 10.0)


def apply(hist, dirs, gains) -> None:
    """Scale the echogram (NB, n_bins) per band, in place.

    The directional sums (n_bins, 3) follow the change of each bin's total, so their ratio to
    the echogram is kept."""
    h0 = hist.sum(axis=0)
    hist *= np.asarray(gains, dtype=np.float64)[:, None]
    if dirs is not None:
        h1 = hist.sum(axis=0)
        r = np.divide(h1, h0, out=np.ones_like(h1), where=h0 > 0)
        dirs *= r[:, None]
