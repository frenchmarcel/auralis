"""Reciprocal wave band of an ensemble against the direct one, with the grid-shift spread."""
import argparse
import dataclasses
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine.directivity import Directivity, get_directivity  # noqa: E402
from auralis.engine.fdtd import design_crossover, wave_dx  # noqa: E402
from auralis.engine.geometry import add_box, make_shoebox  # noqa: E402
from auralis.engine.pipeline import (BakeConfig, ReceiverDef, SourceDef,  # noqa: E402
                                     ensemble_low_bands, low_band_setup, wave_plan)

MODES = {"default": dict(fdtd_conformal=True, fdtd_conformal_aniso=False),
         "aniso": dict(fdtd_conformal=True, fdtd_conformal_aniso=True),
         "staircase": dict(fdtd_conformal=False),
         "order2": dict(fdtd_order=2)}


def rotate(scene, deg, about):
    """The scene turned by deg about the vertical through `about`."""
    t = np.radians(deg)
    R = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    v = (np.asarray(scene.tri_verts, np.float64) - about) @ R.T + about
    return dataclasses.replace(scene, tri_verts=v), R


def with_marker(scene, corner):
    """The scene plus a tiny triangle at `corner`, outside the room: it moves the corner of the
    grid's box, so the room falls on another sub-cell offset (the grid-shift spread)."""
    c = np.asarray(corner, np.float64)
    tri = np.array([[c, c + [0.01, 0, 0], c + [0, 0.01, 0]]])
    return dataclasses.replace(scene, tri_verts=np.concatenate([scene.tri_verts, tri]),
                               tri_mat=np.concatenate([scene.tri_mat, [0]]))


def ensemble(open_scene=False):
    """A room of 7 x 5 x 3.6 m turned by 17 deg, an obstacle, 5 sources, 2 listeners."""
    sc = make_shoebox((7.0, 5.0, 3.6), wall_material="plaster", floor_material="carpet_thin",
                      ceiling_material="wood_panel")
    if open_scene:
        keep = np.asarray(sc.tri_mat) != 1                 # no ceiling: an open shell
        sc = dataclasses.replace(sc, tri_verts=np.asarray(sc.tri_verts)[keep],
                                 tri_mat=np.asarray(sc.tri_mat)[keep])
    sc = add_box(sc, (0.6, 0.7, 1.0), (3.2, 0.9, 0.0), "wood_panel", name="piano")
    about = np.array([3.5, 2.5, 0.0])
    sc, R = rotate(sc, 17.0, about)

    def P(x, y, z):
        return (np.array([x, y, z]) - about) @ R.T + about

    def U(x, y, z):
        u = np.array([x, y, z], float) @ R.T
        return u / np.linalg.norm(u)
    card = get_directivity("cardioid")
    spec = Directivity(get_directivity("omni").table * np.array([1.6, 1.3, 1.1, 1.0, 0.9, 0.8,
                                                                0.7])[:, None], "omni+spectrum")
    srcs = [SourceDef("cardioid", P(1.6, 1.4, 1.3), directivity=card, forward=U(1, 0.2, 0)),
            SourceDef("supercardioid", P(1.4, 3.4, 1.1), directivity="supercardioid",
                      forward=U(1, -0.4, 0.2)),
            SourceDef("speaker_2way", P(2.2, 2.4, 1.7), directivity="speaker_2way",
                      forward=U(1, 0, -0.1), gain_db=-3.0),
            SourceDef("omni_spectrum", P(2.4, 1.6, 1.5), directivity=spec, gain_db=-4.0),
            SourceDef("omni", P(1.2, 2.4, 2.0))]
    rcvs = [ReceiverDef("near", P(4.6, 2.0, 1.2), forward=U(-1, 0, 0)),
            ReceiverDef("far", P(5.9, 3.3, 1.2), forward=U(-1, 0.1, 0))]
    return sc, srcs, rcvs


def octave_db(x, fs, centres, frac=1):
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    E = np.abs(np.fft.rfft(x, n)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / fs)
    half = 2.0 ** (0.5 / frac)
    return np.array([10 * np.log10(max(E[(f >= c / half) & (f < c * half)].sum(), 1e-30))
                     for c in centres])


def compare(a, b, fs, fc):
    """Low-passed at the crossover (what the hybrid keeps): relative RMS of a - b over the
    whole IR and over its first 80 ms, and the level differences in the octaves and third
    octaves wholly below the crossover (dB)."""
    lp, _hp, dl = design_crossover(fc, fs)
    a = np.convolve(a, lp)[dl:dl + len(a)]
    b = np.convolve(b, lp)[dl:dl + len(b)]
    k = int(0.08 * fs) + int(np.argmax(np.abs(b) > 0.05 * np.abs(b).max()))
    rel = np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2))
    rel_e = np.sqrt(np.sum((a[:k] - b[:k]) ** 2) / np.sum(b[:k] ** 2))
    oc = [c for c in (63.0, 125.0, 250.0) if c * 2 ** 0.5 <= fc]
    th = [c for c in 1000.0 * 2.0 ** (np.arange(-14, -2) / 3.0) if c * 2 ** (1 / 6) <= fc]
    return (rel, rel_e, octave_db(a, fs, oc) - octave_db(b, fs, oc),
            octave_db(a, fs, th, 3) - octave_db(b, fs, th, 3), oc)


def lows(sc, srcs, rcvs, cfg, recip):
    out = ensemble_low_bands(sc, srcs, rcvs, dataclasses.replace(cfg, wave_reciprocal=recip))
    return {s: {r: v[0] for r, v in low.items()} for s, (low, _e) in out.items()}


def table(title, ref, other, srcs, rcvs, fs, fc):
    rows = []
    for s in srcs:
        for r in rcvs:
            A, B = other[s.name][r.name], ref[s.name][r.name]
            for k in range(A.shape[1] if A.ndim == 2 else 1):
                a = A[:, k] if A.ndim == 2 else A
                b = B[:, k] if B.ndim == 2 else B
                rows.append((s.name, r.name, k) + compare(a, b, fs, fc)[:4])
    oc = [c for c in (63.0, 125.0, 250.0) if c * 2 ** 0.5 <= fc]
    rel = np.array([x[3] for x in rows])
    rel_e = np.array([x[4] for x in rows])
    doc = np.array([x[5] for x in rows])
    dth = np.array([x[6] for x in rows])
    print("\n%s" % title)
    print("  IR rel. RMS: median %.3g %%, max %.3g %% | first 80 ms: median %.3g %%, max %.3g %%"
          % (100 * np.median(rel), 100 * rel.max(), 100 * np.median(rel_e), 100 * rel_e.max()))
    print("  octaves %s Hz: mean %s dB, mean |dB| %s, max |dB| %s"
          % ("/".join("%.0f" % c for c in oc), np.round(doc.mean(0), 3).tolist(),
             np.round(np.abs(doc).mean(0), 3).tolist(), np.round(np.abs(doc).max(0), 3).tolist()))
    th = [c for c in 1000.0 * 2.0 ** (np.arange(-14, -2) / 3.0) if c * 2 ** (1 / 6) <= fc]
    print("  third octaves (%d, below the crossover): mean %+.3f dB, mean |dB| %.3f, max |dB| "
          "%.3f" % (dth.shape[1], dth.mean(), np.abs(dth).mean(), np.abs(dth).max()))
    print("    per band %s Hz: mean |dB| %s, max |dB| %s"
          % ("/".join("%.0f" % c for c in th), np.round(np.abs(dth).mean(0), 2).tolist(),
             np.round(np.abs(dth).max(0), 2).tolist()))
    for s in srcs:
        m = [x for x in rows if x[0] == s.name]
        print("    %-14s rel. RMS %s %%" % (s.name, " ".join("%.3g" % (100 * x[3]) for x in m)))
    return rel, doc, dth


def profile(sc, cfg, fc, c, dx, cells=(1.5, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14)):
    """Reciprocity error against the height above the floor, in cells: omni sources on a
    vertical line, the two ears of a listener 1.2 m above the floor. Both paths share one
    domain box (run_low_band domain_points), so only the scheme's reciprocity is measured."""
    from auralis.engine.fdtd import run_low_band
    from auralis.engine.pipeline import wave_ear_half
    about = np.array([3.5, 2.5, 0.0])
    t = np.radians(17.0)
    R = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])
    srcs = [(np.array([1.8, 2.5, k * dx]) - about) @ R.T + about for k in cells]
    centre = (np.array([4.6, 2.0, 1.2]) - about) @ R.T + about
    left = np.array([0.0, 1.0, 0.0]) @ R.T
    h = wave_ear_half(cfg)
    ears = [centre + h * left, centre - h * left]
    union = srcs + ears
    kw = dict(fs=cfg.fs, duration=float(cfg.max_time), f_cross=fc, speed_of_sound=c,
              engine=cfg.engine, order=int(cfg.fdtd_order), conformal=bool(cfg.fdtd_conformal),
              conformal_aniso=bool(cfg.fdtd_conformal_aniso), domain_points=union)
    rec = np.stack([run_low_band(sc, e, srcs, **kw)[0] for e in ears], axis=2)   # (n, S, 2)
    print("  cells above the floor: IR rel. RMS (%%, left/right ear), third octaves max |dB|")
    for j, (k, s) in enumerate(zip(cells, srcs)):
        dirr = run_low_band(sc, s, ears, **kw)[0]                               # (n, 2)
        res = [compare(rec[:, j, e], dirr[:, e], cfg.fs, fc) for e in (0, 1)]
        worst = max(np.abs(x[3]).max() for x in res)
        print("  %5.1f  %6.2f / %6.2f   %.2f" % (k, 100 * res[0][0], 100 * res[1][0], worst))


def main():
    ap = argparse.ArgumentParser(description=(
        "A room of 7 x 5 x 3.6 m turned by 17 deg, 5 sources (directional, omni, a spectrum "
        "table, gains) and 2 binaural listeners: the reciprocal wave band against the direct "
        "one per conformal mode, and the direct one against itself on a grid moved by half a "
        "cell. CPU (native), a few minutes per mode at 200 Hz."))
    ap.add_argument("--fc", type=float, default=200.0)
    ap.add_argument("--time", type=float, default=1.2, help="IR length (s)")
    ap.add_argument("--modes", default="default,aniso,staircase,order2")
    ap.add_argument("--open", action="store_true", help="no ceiling: an open domain (CPML)")
    ap.add_argument("--no-shift", action="store_true", help="skip the grid-shift spread")
    ap.add_argument("--head", default="ears", help="wave_head: ears | hrtf | hrtf2")
    ap.add_argument("--engine", default="native", help="native (CPU) | gpu")
    ap.add_argument("--profile", action="store_true",
                    help="the error against the height of a source above the floor, in cells")
    a = ap.parse_args()
    sc, srcs, rcvs = ensemble(a.open)
    base = BakeConfig(fs=8000, fdtd=True, fdtd_fcross=a.fc, max_time=a.time, normalize=False,
                      engine=a.engine, ambisonic_order=2, n_threads=2, wave_head=a.head)
    c, _dur, fc = low_band_setup(sc, base)
    dx = wave_dx(fc, c)
    lo = np.asarray(sc.tri_verts, np.float64).reshape(-1, 3).min(0)
    marker = with_marker(sc, lo - (np.array([0.5, 0.5, 0.5]) * dx))
    print("plan: %s, dx %.3f m" % (wave_plan(sc, srcs, rcvs, base), dx))
    for mode in a.modes.split(","):
        cfg = dataclasses.replace(base, **MODES[mode])
        if a.profile:
            print("\n==== %s: profile" % mode)
            profile(sc, cfg, fc, c, dx)
            continue
        t0 = time.time()
        d = lows(sc, srcs, rcvs, cfg, False)
        t1 = time.time()
        r = lows(sc, srcs, rcvs, cfg, True)
        t2 = time.time()
        print("\n==== %s (%s domain): direct %.0f s, reciprocal %.0f s"
              % (mode, "open" if a.open else "closed", t1 - t0, t2 - t1))
        table("reciprocal vs direct", d, r, srcs, rcvs, cfg.fs, fc)
        if not a.no_shift:
            s_ = lows(marker, srcs, rcvs, cfg, False)
            table("direct, grid shifted by half a cell, vs direct", d, s_, srcs, rcvs, cfg.fs,
                  fc)


if __name__ == "__main__":
    main()
