"""Geometrical solver alone, with and without the Waterhouse correction, against the wave band: python tools/waterhouse_check.py --dims 6 5 3 [--perturb 0.4 --furniture 4] [--near] -o DIR."""
import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine import add_box, make_shoebox  # noqa: E402
from auralis.engine.air import config_speed_of_sound  # noqa: E402
from auralis.engine.fdtd import run_low_band  # noqa: E402
from auralis.engine.geometry import SceneData  # noqa: E402
from auralis.engine.grid import grid_metrics  # noqa: E402
from auralis.engine.pipeline import BakeConfig, SourceDef  # noqa: E402
from auralis.engine.rirmetrics import band_metrics_at, strength_db  # noqa: E402
from auralis.engine.waterhouse import room_air, waterhouse_db  # noqa: E402

CEN = [125.0, 250.0, 500.0]
# distances (m) of the near-boundary receiver groups
NEAR = {"wall": (0.1, 0.2, 0.4, 0.8), "edge": (0.1, 0.2, 0.4), "corner": (0.1, 0.2, 0.4)}


def build_room(dims, alpha, scat, perturb, furniture, seed):
    """Box of one material, corners moved by up to `perturb` m, with `furniture` boxes inside.
    Returns (scene, [(origin, size)] of the boxes)."""
    mat = {"absorption": np.full(7, alpha, np.float32),
           "scattering": np.full(7, scat, np.float32), "transmission": np.zeros(7, np.float32)}
    scene = make_shoebox(tuple(dims), wall_material=mat)
    rng = np.random.default_rng(seed + 100)
    if perturb > 0:
        tv = np.asarray(scene.tri_verts, dtype=np.float64).copy()
        moves = {}
        for v in tv.reshape(-1, 3):
            moves.setdefault(tuple(np.round(v, 4)), rng.uniform(-perturb, perturb, 3))
        for i in range(tv.shape[0]):
            for j in range(3):
                tv[i, j] += moves[tuple(np.round(tv[i, j], 4))]
        scene = SceneData(tv, scene.tri_mat, scene.absorption, scene.scattering,
                          scene.transmission, mat_names=scene.mat_names)
    boxes = []
    for k in range(furniture):
        size = rng.uniform(0.4, 1.2, 3) * np.array([1.0, 1.0, 0.8])
        org = np.array([rng.uniform(0.3, dims[0] - 0.3 - size[0]),
                        rng.uniform(0.3, dims[1] - 0.3 - size[1]),
                        rng.uniform(0.0, dims[2] - 0.6 - size[2])])
        boxes.append((org, size))
        scene = add_box(scene, tuple(size), tuple(org), mat, name="object%d" % k)
    return scene, boxes


def positions(rng, n, dims, margin, boxes):
    """n points at least `margin` from the nominal walls and 0.4 m from every box."""
    m = np.minimum(margin, 0.35 * dims)
    out = []
    while len(out) < n:
        p = m + rng.random(3) * (dims - 2 * m)
        if not any(np.all(p > o - 0.4) and np.all(p < o + s + 0.4) for o, s in boxes):
            out.append(p)
    return out


def near_positions(rng, n, dims, kind, d, margin=1.0):
    """n points of a bare box at distance d from one wall, two walls (an edge) or three walls
    (a corner), picked at random, and at least `margin` from every other wall."""
    k = {"wall": 1, "edge": 2, "corner": 3}[kind]
    out = []
    for _ in range(n):
        p = margin + rng.random(3) * (dims - 2 * margin)
        for ax in rng.permutation(3)[:k]:
            p[ax] = d if rng.random() < 0.5 else dims[ax] - d
        out.append(p)
    return out


def receiver_groups(dims, boxes, n_rcv, n_near, near, seed):
    """{group: [points]}: 'interior' (1 m from the walls), and with `near` the groups of
    NEAR (bare box only)."""
    groups = {"interior": positions(np.random.default_rng(seed), n_rcv, dims, 1.0, boxes)}
    if near:
        rng = np.random.default_rng(seed + 7)
        for kind, ds in NEAR.items():
            for d in ds:
                groups["%s %.2f" % (kind, d)] = near_positions(rng, n_near, dims, kind, d)
    return groups


def _rows(groups, srcs, min_d=1.0):
    """(source index, group, receiver index, point) of every pair at least min_d apart."""
    out = []
    for si, s in enumerate(srcs):
        for g, pts in groups.items():
            for ri, r in enumerate(pts):
                if np.linalg.norm(np.asarray(r) - s) >= min_d:
                    out.append((si, g, ri, np.asarray(r, dtype=np.float64)))
    return out


def geometrical(scene, srcs, groups, cfg, wall_dist):
    """Per pair: G and T30 (echogram) of the geometrical solver without and with the
    Waterhouse correction. The receiver sphere shrinks near a wall (a cut sphere
    under-counts)."""
    rows = _rows(groups, srcs)
    out = []
    for si, s in enumerate(srcs):
        mine = [r for r in rows if r[0] == si]
        if not mine:
            continue
        pts = np.array([r[3] for r in mine])
        radii = np.minimum(cfg.rcv_radius, 0.9 * np.array([wall_dist(p) for p in pts]))
        res = {}
        for on in (False, True):
            res[on] = grid_metrics(scene, SourceDef("S", s), pts, replace(cfg, waterhouse=on),
                                   rcv_radii=radii)
        for i, (_si, g, ri, _p) in enumerate(mine):
            out.append({"si": si, "group": g, "ri": ri,
                        "g": res[False]["G_db"][i, :3].tolist(),
                        "g_wh": res[True]["G_db"][i, :3].tolist(),
                        "t30": res[False]["T30"][i, :3].tolist(),
                        "t30_wh": res[True]["T30"][i, :3].tolist()})
        print("geometrical: source %d / %d" % (si + 1, len(srcs)), flush=True)
    return out


def wave(scene, srcs, groups, c, fs, dur, fc, conf, engine="native"):
    """Per pair: G and T30 of the wave band (raw, not through the crossover)."""
    rows = _rows(groups, srcs)
    out = []
    for si, s in enumerate(srcs):
        mine = [r for r in rows if r[0] == si]
        if not mine:
            continue
        ir, _info = run_low_band(scene, s, [r[3] for r in mine], fs=fs, duration=dur,
                                 f_cross=fc, speed_of_sound=c, engine=engine,
                                 max_cells=60_000_000, conformal=(conf != "off"),
                                 conformal_aniso=(conf == "aniso"))
        for k, (_si, g, ri, _p) in enumerate(mine):
            m = band_metrics_at(ir[:, k], fs, CEN)
            out.append({"si": si, "group": g, "ri": ri, "g": strength_db(ir[:, k], fs, CEN),
                        "t30": m["T30"]})
        print("wave band: source %d / %d" % (si + 1, len(srcs)), flush=True)
    return out


def box_waterhouse_db(p, dims, c, alpha, centers=CEN, n_f=256):
    """Waterhouse (1955) level of a diffuse field at p in a box, relative to the field far
    from the walls (dB per octave, flat spectrum): 1 + sum over the images of p in the walls,
    up to one reflection per axis (walls, edges, corners), of r j0(k |p - image|), with
    r = 2 R / (1 + R^2) per reflection for a pressure reflection factor R = sqrt(1 - alpha)."""
    R = np.sqrt(1.0 - alpha)
    rr = 2.0 * R / (1.0 + R * R)
    p = np.asarray(p, dtype=np.float64)
    dims = np.asarray(dims, dtype=np.float64)
    terms = []
    for mx in (0, -1, 1):
        for my in (0, -1, 1):
            for mz in (0, -1, 1):
                m = np.array([mx, my, mz])
                if not m.any():
                    continue
                img = p.copy()
                img[m == -1] = -p[m == -1]
                img[m == 1] = 2.0 * dims[m == 1] - p[m == 1]
                terms.append((float(np.linalg.norm(img - p)), rr ** int(np.abs(m).sum())))
    out = []
    for fc in centers:
        f = np.linspace(fc / np.sqrt(2.0), fc * np.sqrt(2.0), n_f)
        k = 2.0 * np.pi * f / c
        v = 1.0 + sum(w * np.sinc(k * L / np.pi) for L, w in terms)
        out.append(float(10.0 * np.log10(np.mean(v))))
    return out


def _emean(x):
    x = np.asarray(x, dtype=np.float64)
    return 10.0 * np.log10(np.nanmean(10.0 ** (x / 10.0), axis=0))


def _by_source(rows, group, key):
    """{source: (n, 3) array of `key` over the pairs of that group}."""
    out = {}
    for r in rows:
        if r["group"] == group:
            out.setdefault(r["si"], []).append([np.nan if v is None else v for v in r[key]])
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def summary(geo, wav, groups, dims=None, c=343.0, alpha=0.12):
    """Interior: energy-mean G of each solver minus the wave band's, with the spread over the
    sources (one standard error), and the T30 ratio. Near groups: the level over that of the
    interior receivers, per source then averaged (the source's own power cancels), for the
    wave band, the geometrical solver and Waterhouse's diffuse field."""
    out = {"interior": {}, "near": {}}
    srcs = sorted(_by_source(wav, "interior", "g"))
    for key in ("g", "g_wh"):
        Ge, Gw = _by_source(geo, "interior", key), _by_source(wav, "interior", "g")
        d = np.array([_emean(Ge[s]) - _emean(Gw[s]) for s in srcs])
        all_e = np.vstack([Ge[s] for s in srcs])
        all_w = np.vstack([Gw[s] for s in srcs])
        out["interior"][key] = {"diff": (_emean(all_e) - _emean(all_w)).tolist(),
                                "sem": (np.nanstd(d, axis=0) / np.sqrt(len(srcs))).tolist()}
    out["interior"]["G_wave"] = _emean(np.vstack(
        list(_by_source(wav, "interior", "g").values()))).tolist()
    for key, rows in (("t30_geo", geo), ("t30_wave", wav)):
        t = _by_source(rows, "interior", "t30")
        out["interior"][key] = np.nanmean(np.vstack(list(t.values())), axis=0).tolist()
    t = _by_source(geo, "interior", "t30_wh")
    out["interior"]["t30_geo_wh"] = np.nanmean(np.vstack(list(t.values())), axis=0).tolist()
    for g in groups:
        if g == "interior":
            continue
        row = {}
        for name, rows, key in (("wave", wav, "g"), ("geo", geo, "g"), ("geo_wh", geo, "g_wh")):
            a, b = _by_source(rows, g, key), _by_source(rows, "interior", key)
            d = np.array([_emean(a[s]) - _emean(b[s]) for s in a if s in b])
            if len(d):
                row[name] = np.nanmean(d, axis=0).tolist()
                row[name + "_sem"] = (np.nanstd(d, axis=0) / np.sqrt(len(d))).tolist()
        for name, key in (("err", "g"), ("err_wh", "g_wh")):
            a, b = _by_source(geo, g, key), _by_source(wav, g, "g")
            ks = [k for k in a if k in b]
            if ks:
                row[name] = (_emean(np.vstack([a[k] for k in ks]))
                             - _emean(np.vstack([b[k] for k in ks]))).tolist()
        if dims is not None:
            th = [box_waterhouse_db(p, dims, c, alpha) for p in groups[g]]
            ti = [box_waterhouse_db(p, dims, c, alpha) for p in groups["interior"]]
            row["theory"] = (_emean(th) - _emean(ti)).tolist()
        out["near"][g] = row
    return out


def print_summary(s, wh, V, S, c):
    f3 = lambda a: " ".join("%+5.2f" % x for x in a)
    i = s["interior"]
    print("interior receivers, geometrical minus wave G (dB) at %s Hz"
          % " / ".join("%d" % f for f in CEN))
    print("  without the correction  %s   (+- %s)" % (f3(i["g"]["diff"]), f3(i["g"]["sem"])))
    print("  with it                 %s   (+- %s)" % (f3(i["g_wh"]["diff"]),
                                                      f3(i["g_wh"]["sem"])))
    print("  Waterhouse interior factor %s dB" % f3(wh[:3]))
    vv = 1.0 + S * c / (8.0 * V * np.asarray(CEN))
    print("  T30 wave / geometrical  %s   (1 + S c / 8 V f: %s)"
          % (" ".join("%5.2f" % (a / b) for a, b in zip(i["t30_wave"], i["t30_geo"])),
             " ".join("%5.2f" % x for x in vv)))
    if s["near"]:
        print("near-boundary groups, level over the interior receivers (dB): wave / theory / "
              "geometrical / geometrical corrected; then geometrical minus wave G without / "
              "with the correction")
        for g, r in s["near"].items():
            print("  %-12s %s || %s" % (g, " | ".join(
                "%+5.2f %+5.2f %+5.2f %+5.2f" % (r["wave"][b], r.get("theory", [np.nan] * 3)[b],
                                                 r["geo"][b], r["geo_wh"][b])
                for b in range(3)), " | ".join("%+5.2f %+5.2f" % (r["err"][b], r["err_wh"][b])
                                               for b in range(3))))


def run_room(out, dims, alpha=0.12, scat=0.3, perturb=0.0, furniture=0, seed=5, near=False,
             fc=800.0, conf="aniso", n_src=8, n_rcv=16, n_near=8, rays=40000,
             engine="native", stage="all", quiet=False):
    """Both solvers in one room, results cached in `out`. Returns the summary (dict), or
    None while a stage is missing."""
    dims = np.asarray(dims, dtype=np.float64)
    if near and (perturb > 0 or furniture):
        raise ValueError("near-boundary receivers need a bare box")
    scene, boxes = build_room(dims, alpha, scat, perturb, furniture, seed)
    groups = receiver_groups(dims, boxes, n_rcv, n_near, near, seed)
    srcs = positions(np.random.default_rng(seed + 1), n_src, dims, 1.0, boxes)
    cfg = BakeConfig(fs=16000, n_rays=rays, seed=3, engine="native", n_threads=0,
                     output_layout="stereo", ambisonic_order=1, normalize=False)
    c = config_speed_of_sound(cfg)
    V, S = room_air(scene, [srcs[0]])
    wh = waterhouse_db(V, S, c)
    print("room %s m, V %.1f m3, S %.1f m2, Waterhouse %s dB"
          % (" x ".join("%g" % x for x in dims), V, S, " / ".join("%.2f" % x for x in wh[:3])),
          flush=True)
    os.makedirs(out, exist_ok=True)
    wall_dist = (lambda p: float(min(np.min(p), np.min(dims - p))))
    gp = os.path.join(out, "geometrical.json")
    if stage in ("all", "geo") and not os.path.exists(gp):
        t0 = time.time()
        json.dump(geometrical(scene, srcs, groups, cfg, wall_dist), open(gp, "w"))
        print("geometrical solver: %.0f s" % (time.time() - t0), flush=True)
    wp = os.path.join(out, "wave_%s_%d.json" % (conf, fc))
    if stage in ("all", "wave") and not os.path.exists(wp):
        t0 = time.time()
        dur = 2.2 * max(0.5, 0.161 * V / (alpha * S))
        json.dump(wave(scene, srcs, groups, c, cfg.fs, dur, fc, conf, engine), open(wp, "w"))
        print("wave band %s, fc %g Hz: %.0f s" % (conf, fc, time.time() - t0), flush=True)
    if not (os.path.exists(gp) and os.path.exists(wp)):
        return None
    s = summary(json.load(open(gp)), json.load(open(wp)), groups,
                dims if (perturb == 0 and not furniture) else None, c, alpha)
    s.update({"dims": dims.tolist(), "perturb": perturb, "furniture": furniture, "V": V,
              "S": S, "waterhouse_db": [float(x) for x in wh[:3]], "fc": fc, "conf": conf,
              "n_src": n_src})
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    if not quiet:
        print_summary(s, wh, V, S, c)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dims", type=float, nargs=3, default=[6.0, 5.0, 3.0])
    ap.add_argument("--alpha", type=float, default=0.12)
    ap.add_argument("--scat", type=float, default=0.3)
    ap.add_argument("--perturb", type=float, default=0.0, help="corner jitter in m")
    ap.add_argument("--furniture", type=int, default=0, help="boxes in the room")
    ap.add_argument("--fc", type=float, default=800.0,
                    help="wave band transition; the 500 Hz octave needs fc >= 480")
    ap.add_argument("--conf", default="aniso", help="conformal correction: default, aniso, off")
    ap.add_argument("--n-src", type=int, default=8)
    ap.add_argument("--n-rcv", type=int, default=16)
    ap.add_argument("--near", action="store_true", help="receivers near walls, edges and "
                    "corners (bare box only)")
    ap.add_argument("--n-near", type=int, default=8, help="receivers per near group")
    ap.add_argument("--rays", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--engine", default="native", help="wave solver: native (CPU), gpu, auto")
    ap.add_argument("--stage", choices=["all", "geo", "wave"], default="all")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    run_room(a.out, a.dims, a.alpha, a.scat, a.perturb, a.furniture, a.seed, a.near, a.fc,
             a.conf, a.n_src, a.n_rcv, a.n_near, a.rays, a.engine, a.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
