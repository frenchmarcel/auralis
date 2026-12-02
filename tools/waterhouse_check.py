"""Geometrical solver alone, without and with the Waterhouse correction, against the wave band in a
room of one material: python tools/waterhouse_check.py --dims 6 5 3 --fc 400 --conf default aniso
[--perturb 0.4 --furniture 4] -o out_dir (results cached per run in out_dir, table printed)"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine import add_box, make_shoebox  # noqa: E402
from auralis.engine.air import config_speed_of_sound  # noqa: E402
from auralis.engine.fdtd import run_low_band  # noqa: E402
from auralis.engine.geometry import SceneData  # noqa: E402
from auralis.engine.metrics import events_to_hist  # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402
from auralis.engine.rirmetrics import band_metrics_at, strength_db  # noqa: E402
from auralis.engine.waterhouse import room_air, waterhouse_db  # noqa: E402

CEN = [125.0, 250.0]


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


def geometrical(scene, srcs, rcvs, cfg):
    """Per pair: G of the echogram and the energy of the direct sound, of the image sources
    and of the rays per octave, so that the correction can be applied to the rays' share."""
    pairs = []
    for si, s in enumerate(srcs):
        for ri, r in enumerate(rcvs):
            if np.linalg.norm(r - s) < 1.0:
                continue
            out = bake(scene, SourceDef("S", s), ReceiverDef("R", r), cfg)
            w = np.asarray(out.ambi[:, 0], dtype=np.float64)
            nb = out.hist.shape[1]
            m = band_metrics_at(w, cfg.fs, CEN)
            pairs.append({"si": si, "ri": ri, "d": float(np.linalg.norm(r - s)),
                          "e_dir": events_to_hist(out.events[:1], nb, cfg.bin_dt, 7)
                          .sum(axis=1)[:2].tolist(),
                          "e_ism": events_to_hist(out.events[1:], nb, cfg.bin_dt, 7)
                          .sum(axis=1)[:2].tolist(),
                          "e_rays": out.hist.sum(axis=1)[:2].tolist(),
                          "g": [float(x) for x in out.metrics["g_bands"][:2]],
                          "t30": m["T30"], "dur": len(w) / cfg.fs})
    return pairs


def wave(scene, srcs, rcvs, c, fs, dur, fc, conf):
    """Per pair: G and T30 of the wave band (raw, not through the crossover)."""
    pairs = []
    for si, s in enumerate(srcs):
        keep = [(ri, r) for ri, r in enumerate(rcvs) if np.linalg.norm(r - s) >= 1.0]
        ir, _info = run_low_band(scene, s, [r for _, r in keep], fs=fs, duration=dur, f_cross=fc,
                                 speed_of_sound=c, engine="native", max_cells=30_000_000,
                                 conformal=(conf != "off"), conformal_aniso=(conf == "aniso"))
        for k, (ri, _r) in enumerate(keep):
            m = band_metrics_at(ir[:, k], fs, CEN)
            pairs.append({"si": si, "ri": ri, "g": strength_db(ir[:, k], fs, CEN),
                          "t30": m["T30"]})
    return pairs


def table(geo, waves, wh):
    """Geometrical minus wave G (energy means), without and with the correction."""
    k = 10 ** (np.asarray(wh) / 10)
    P = {(p["si"], p["ri"]): p for p in geo}
    print("%-12s %5s | %-15s | %-15s | %-23s" % ("wave band", "pairs", "geo-wave",
                                                 "corrected", "T30 wave/rays 125 250"))
    for name, w in waves.items():
        W = {(p["si"], p["ri"]): p for p in w["pairs"]}
        keys = [q for q in W if q in P]

        def emean(rows):
            v = np.array([[np.nan if x is None else x for x in r] for r in rows], float)
            return 10 * np.log10(np.nanmean(10 ** (v / 10), axis=0))
        gw = emean([W[q]["g"] for q in keys])
        ge = emean([P[q]["g"] for q in keys])
        e = sum(np.array([P[q][key] for q in keys]) for key in ("e_dir", "e_ism"))
        gc = 10 * np.log10(np.mean(e + k[:2] * np.array([P[q]["e_rays"] for q in keys]),
                                   axis=0)) + 20

        def tm(rows):
            return np.nanmean(np.array([[np.nan if x is None else x for x in r] for r in rows],
                                       float), axis=0)
        tw, tg = tm([W[q]["t30"] for q in keys]), tm([P[q]["t30"] for q in keys])
        ok = 1.5 * w["fc"] >= 250.0 * 2 ** 0.5 * 1.18      # the grid holds the 250 Hz octave
        f2 = lambda a: "%+5.2f / %s" % (a[0], "%+5.2f" % a[1] if ok else "  -  ")
        print("%-12s %5d | %-15s | %-15s | %4.2f/%4.2f  %s"
              % (name, len(keys), f2(ge - gw), f2(gc - gw), tw[0], tg[0],
                 "%4.2f/%4.2f" % (tw[1], tg[1]) if ok else "-"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dims", type=float, nargs=3, default=[6.0, 5.0, 3.0])
    ap.add_argument("--alpha", type=float, default=0.12)
    ap.add_argument("--scat", type=float, default=0.3)
    ap.add_argument("--perturb", type=float, default=0.0, help="corner jitter in m")
    ap.add_argument("--furniture", type=int, default=0, help="boxes in the room")
    ap.add_argument("--fc", type=float, nargs="+", default=[400.0],
                    help="wave band transitions; 250 Hz needs fc >= 280")
    ap.add_argument("--conf", nargs="+", default=["default", "aniso"],
                    help="conformal corrections: default, aniso, off")
    ap.add_argument("--n-src", type=int, default=3)
    ap.add_argument("--n-rcv", type=int, default=12)
    ap.add_argument("--rays", type=int, default=40000)
    ap.add_argument("--margin", type=float, default=1.0, help="distance to the walls in m")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    dims = np.asarray(a.dims, dtype=np.float64)
    scene, boxes = build_room(dims, a.alpha, a.scat, a.perturb, a.furniture, a.seed)
    rcvs = positions(np.random.default_rng(a.seed), a.n_rcv, dims, a.margin, boxes)
    srcs = positions(np.random.default_rng(a.seed + 1), a.n_src, dims, a.margin, boxes)
    cfg = BakeConfig(fs=16000, n_rays=a.rays, seed=3, engine="native", n_threads=2,
                     output_layout="stereo", ambisonic_order=1, normalize=False)
    c = config_speed_of_sound(cfg)
    V, S = room_air(scene, [srcs[0]])
    wh = waterhouse_db(V, S, c)
    print("room %s m, V %.1f m3, S %.1f m2, Waterhouse %.2f / %.2f dB at 125 / 250 Hz"
          % (" x ".join("%g" % x for x in dims), V, S, wh[0], wh[1]), flush=True)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "geometrical.json")
    if not os.path.exists(path):
        t0 = time.time()
        json.dump(geometrical(scene, srcs, rcvs, cfg), open(path, "w"))
        print("geometrical solver: %.0f s" % (time.time() - t0), flush=True)
    geo = json.load(open(path))
    for conf in a.conf:
        for fc in a.fc:
            path = os.path.join(a.out, "wave_%s_%d.json" % (conf, fc))
            if not os.path.exists(path):
                t0 = time.time()
                pairs = wave(scene, srcs, rcvs, c, cfg.fs, geo[0]["dur"], fc, conf)
                json.dump({"fc": fc, "conf": conf, "pairs": pairs}, open(path, "w"))
                print("wave band %s, fc %g Hz: %.0f s" % (conf, fc, time.time() - t0), flush=True)
    waves = {os.path.basename(p)[5:-5]: json.load(open(p))
             for p in sorted(glob.glob(os.path.join(a.out, "wave_*.json")))}
    table(geo, waves, wh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
