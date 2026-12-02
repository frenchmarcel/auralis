# -*- coding: utf-8 -*-
"""Waterhouse correction of the geometrical solver's diffuse energy far from the walls."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

import numpy as np

from .bands import CENTERS

# cells of the voxel grid that measures the room's air volume
VOXEL_BUDGET = 2e6
_MEMO: "OrderedDict" = OrderedDict()
_MEMO_SIZE = 16
_TOLD = set()


def waterhouse_db(volume_m3: float, area_m2: float, speed_of_sound: float,
                  centers=CENTERS) -> np.ndarray:
    """Per-octave level change (dB, <= 0) of a diffuse field far from the walls.

    Near a boundary the incident and reflected waves interfere: the field there holds
    S lambda / 8 more volume's worth of energy than the diffuse-field theory gives it
    (Waterhouse 1955). For a given decay, the energy density far from the walls is then
    1 / (1 + S c / (8 V f)) of the diffuse-field value, averaged here over each octave for a
    flat spectrum."""
    f = np.asarray(centers, dtype=np.float64)
    f1, f2 = f / np.sqrt(2.0), f * np.sqrt(2.0)
    a = float(area_m2) * float(speed_of_sound) / (8.0 * float(volume_m3))
    k = 1.0 - a * np.log((f2 + a) / (f1 + a)) / (f2 - f1)
    return 10.0 * np.log10(k)


def _scene_key(scene) -> str:
    h = hashlib.blake2b(digest_size=16)
    for arr in (scene.tri_verts, scene.tri_mat):
        arr = np.ascontiguousarray(arr)
        h.update(("%s%s" % (arr.dtype.str, arr.shape)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def room_air(scene, points):
    """(volume m3, boundary area m2) of the air around the first of `points` that lies in
    the air of a voxel grid, or None when that air reaches the edge of the grid (an open
    scene) or no point is in the air.

    Volume: the flooded cells plus half a cell over the boundary (the cells stop short of
    every surface). Area: the triangles with air on one side, twice when both sides are
    air (a thin panel inside the room). A side is air when a cell two cells off the
    centroid, or off the middle of a corner and the centroid, is air: one point alone
    misses triangles in niches and corners."""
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
    """Per-band energy factors (7,) for the geometrical solver's diffuse echogram, from the
    volume and boundary area of the room around the source, or None in an open scene
    (said once)."""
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


def apply(hist, dirs, gains) -> None:
    """Scale the echogram (NB, n_bins) per band, in place, and its directional sums (n_bins,
    3) by the matching change of each bin's total, so that their ratio stays the same."""
    h0 = hist.sum(axis=0)
    hist *= np.asarray(gains, dtype=np.float64)[:, None]
    if dirs is not None:
        h1 = hist.sum(axis=0)
        r = np.divide(h1, h0, out=np.ones_like(h1), where=h0 > 0)
        dirs *= r[:, None]
