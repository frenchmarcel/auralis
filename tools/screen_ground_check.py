"""Screens on a ground: rays (one edge, four paths, paths over two edges) against the wave solver.

Level re free field in third octaves behind a rigid screen: thin, thick (a box) or two thin
screens in a row. The wave solver is the reference. By default a finite plate cut by a time
gate acts as an infinite ground (see ground_effect_check.py); --box M instead runs the ground
and the screens through the absorbing layer of a domain M metres larger than the source and the
receiver, which needs far fewer cells (a laptop CPU at 400 Hz). The ray responses get the same
gate. The paths over two edges are shown as the engine has them, and without those that
reflect on the ground between the edges.
Usage: python tools/screen_ground_check.py [--shape thin|thick|double] [--width 1.0] [--gap 3.0]
       [--ground D|rigid] [--height 2.0] [--height2 H] [--fc 600] [--gate-ms 40] [--ppw 9]
       [--box 4]
"""
import argparse
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("AURALIS_FDTD_SUBSONIC_HZ", "0")

from auralis.engine import ground, poromat                       # noqa: E402
from auralis.engine.air import config_speed_of_sound             # noqa: E402
from auralis.engine.diffraction import EdgePairWedge             # noqa: E402
from auralis.engine.fdtd import run_low_band                     # noqa: E402
from auralis.engine.geometry import SceneData, box_triangles     # noqa: E402
from auralis.engine.ir_synthesis import synthesize_mono          # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402
from auralis.engine.reflection import build_admittance_table     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_effect_check import _plate_for_gate, plane         # noqa: E402

FS = 48000
THIRDS = 1000.0 * 2.0 ** (np.arange(-10, 8) / 3.0)            # 100 Hz - 5 kHz


def _quad(x, ly, h):
    return np.array([[[x, -ly, 0.0], [x, ly, 0.0], [x, ly, h]],
                     [[x, -ly, 0.0], [x, ly, h], [x, -ly, h]]])


def screen_scene(spec, x0, x1, ly, xs, height, shape="thin", width=1.0, gap=3.0,
                 height2=None, screen_ly=None):
    """Ground plate (material 0: the ground model, or rigid when spec is None) and rigid
    screens (material 1). thin: one quad at xs; thick: a box width wide centred on xs; double:
    two quads gap apart, centred on xs. screen_ly: half length of the screens (default ly)."""
    sl = ly if screen_ly is None else screen_ly
    h2 = height if height2 is None else height2
    if shape == "thin":
        scr = _quad(xs, sl, height)
    elif shape == "thick":
        scr, _ = box_triangles((width, 2 * sl, height), (xs - 0.5 * width, -sl, 0.0),
                               inward=False)
    elif shape == "double":
        scr = np.concatenate([_quad(xs - 0.5 * gap, sl, height), _quad(xs + 0.5 * gap, sl, h2)])
    else:
        raise ValueError("unknown shape '%s'" % shape)
    tv = np.concatenate([plane(x0, x1, -ly, ly, 0.0), scr])
    tm = np.concatenate([np.zeros(2, np.int32), np.ones(len(scr), np.int32)])
    al = np.vstack([poromat.alpha_bands(spec) if spec is not None else np.zeros(7), np.zeros(7)])
    return SceneData(tv, tm, al, np.zeros_like(al), np.zeros_like(al),
                     mat_phys=[spec, None], mat_names=["ground", "screen"])


def probe_scene(x, z):
    tv = plane(x, x + 0.01, 0.0, 0.01, z)
    return SceneData(tv, np.zeros(2, np.int32), np.zeros((1, 7)), np.zeros((1, 7)),
                     np.zeros((1, 7)), mat_names=["probe"])


def gated_thirds(h, h0, t_gate, taper=0.005):
    n = 1 << 17
    t = np.arange(max(len(h), len(h0))) / FS
    w = np.where(t < t_gate, 1.0, np.where(t < t_gate + taper,
                                           0.5 + 0.5 * np.cos(np.pi * (t - t_gate) / taper), 0.0))
    G = np.abs(np.fft.rfft(np.pad(h, (0, len(w) - len(h))) * w, n)) ** 2
    G0 = np.abs(np.fft.rfft(np.pad(h0, (0, len(w) - len(h0))) * w, n)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / FS)
    out = []
    for x in THIRDS:
        m = (f >= x * 2 ** (-1 / 6)) & (f < x * 2 ** (1 / 6))
        out.append(10 * np.log10(G[m].sum() / G0[m].sum()))
    return np.array(out)


def _tops(shape, xs, height, width, gap, height2):
    h2 = height if height2 is None else height2
    if shape == "thin":
        return [np.array([xs, 0.0, height])]
    if shape == "thick":
        return [np.array([xs - 0.5 * width, 0.0, height]),
                np.array([xs + 0.5 * width, 0.0, height])]
    return [np.array([xs - 0.5 * gap, 0.0, height]), np.array([xs + 0.5 * gap, 0.0, h2])]


def _longest_path(src, rcv, tops):
    """Longest of the paths over the screen tops, with the source and receiver images."""
    best = 0.0
    for s in (src, src * [1, 1, -1]):
        for r in (rcv, rcv * [1, 1, -1]):
            pts = [s] + tops + [r]
            best = max(best, sum(float(np.linalg.norm(pts[i + 1] - pts[i]))
                                 for i in range(len(pts) - 1)))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shape", default="thin", choices=("thin", "thick", "double"))
    ap.add_argument("--width", type=float, default=1.0, help="thick screen width, m")
    ap.add_argument("--gap", type=float, default=3.0, help="distance between two screens, m")
    ap.add_argument("--ground", default="D", help="Nord2000 ground class A-G, or rigid")
    ap.add_argument("--height", type=float, default=2.0, help="screen height, m")
    ap.add_argument("--height2", type=float, default=None, help="second screen height, m")
    ap.add_argument("--fc", type=float, default=600.0, help="wave solver limit, Hz")
    ap.add_argument("--gate-ms", type=float, default=40.0)
    ap.add_argument("--ppw", type=float, default=9.0, help="wave solver points per wavelength")
    ap.add_argument("--box", type=float, default=0.0,
                    help="margin (m) of a domain box that the ground and screens run through")
    ap.add_argument("--max-cells", type=float, default=90e6)
    a = ap.parse_args()
    spec = None if a.ground.lower() == "rigid" else ground.ground_spec(a.ground)
    src, rcv, xs = np.array([0.0, 0.0, 0.5]), np.array([10.0, 0.0, 1.5]), 5.0
    geo = dict(shape=a.shape, width=a.width, gap=a.gap, height2=a.height2)
    tops = _tops(a.shape, xs, a.height, a.width, a.gap, a.height2)
    cfg0 = BakeConfig(fs=FS, n_rays=2000, ism_order=2, max_time=0.2, normalize=False,
                      ambisonic_order=1, rbs_scattering=False, diffraction=True)
    c = config_speed_of_sound(cfg0)
    t_gate = _longest_path(src, rcv, tops) / c + a.gate_ms / 1e3
    if a.box > 0.0:
        m = a.box
        top = max(t[2] for t in tops)
        box = ((src[0] - m, -m, -0.3), (rcv[0] + m, m, top + m))
        sc = screen_scene(spec, -1e3, 1e3, 1e3, xs, a.height, screen_ly=200.0, **geo)
        plate = "ground and screens through the absorbing layer, margin %.1f m" % m
    else:
        box = None
        lx, ly, _ = _plate_for_gate(src, rcv, c * (t_gate + 0.007))
        sc = screen_scene(spec, -lx, 10.0 + lx, ly, xs, a.height, **geo)
        plate = "plate %.0f x %.0f m" % (10 + 2 * lx, 2 * ly)
    sc0 = probe_scene(5.0, max(t[2] for t in tops) + 1.0)
    S, R = SourceDef("S", src), ReceiverDef("R", rcv)
    rows = {}
    free = np.asarray(bake(sc0, S, R, cfg0).ambi[:, 0])
    rows["rays, one edge path"] = gated_thirds(
        np.asarray(bake(sc, S, R, replace(cfg0, spherical_reflection=False)).ambi[:, 0]),
        free, t_gate)
    res = bake(sc, S, R, replace(cfg0, spherical_reflection=True, diffraction_order2=True))
    tab = build_admittance_table(sc.absorption, sc.mat_phys)
    pair = [isinstance(e.wedge, EdgePairWedge) for e in res.events]
    between = [p and e.wedge.between for p, e in zip(pair, res.events)]

    def mono(evs):
        return synthesize_mono(evs, res.hist, cfg0.bin_dt, FS, seed=cfg0.seed,
                               adm_table=tab).ravel()

    free_m = synthesize_mono(bake(sc0, S, R, cfg0).events, np.zeros_like(res.hist),
                             cfg0.bin_dt, FS, seed=cfg0.seed).ravel()
    rows["rays, four paths"] = gated_thirds(
        mono([e for e, p in zip(res.events, pair) if not p]), free_m, t_gate)
    if any(between):
        rows["two edges, no between"] = gated_thirds(
            mono([e for e, b in zip(res.events, between) if not b]), free_m, t_gate)
    if any(pair):
        rows["two edges"] = gated_thirds(mono(res.events), free_m, t_gate)
    kw = dict(fs=FS, duration=t_gate + 0.03, f_cross=a.fc, speed_of_sound=c,
              max_cells=int(a.max_cells), conformal_aniso=True, ppw=a.ppw, domain_box=box)
    if box is not None:
        kw["pml_cells"] = 20
    h, info = run_low_band(sc, src, rcv, **kw)
    h0, _ = run_low_band(sc0, src, rcv, **kw)
    wv = gated_thirds(h, h0, t_gate)
    wv[THIRDS > 1.2 * a.fc] = np.nan
    rows["waves (reference)"] = wv
    print("%s screen %.1f m at 5 m%s, source 0.5 m, receiver 1.5 m at 10 m, ground %s; %s, "
          "gate %.0f ms; wave solver dx %.1f cm, %.1f M cells, %.0f s, %s; %d events over two "
          "edges (%d reflected between them)"
          % (a.shape, a.height, {"thin": "", "thick": " (%.2f m thick)" % a.width,
                                 "double": " (two, %.1f m apart)" % a.gap}[a.shape],
             a.ground, plate, a.gate_ms, 100 * info.dx, info.n_cells / 1e6, info.runtime_s,
             info.engine, sum(pair), sum(between)))
    print("level re free field (dB)")
    print("%-22s" % "third octave (Hz)" + "".join("%7.0f" % f for f in THIRDS))
    for k, v in rows.items():
        print("%-22s" % k + "".join("%7.1f" % x for x in v))
    ok = ~np.isnan(wv) & (THIRDS >= 100.0)
    for k in rows:
        if k.startswith("waves"):
            continue
        d = np.abs(rows[k] - wv)[ok]
        print("%-22s max deviation from the waves %.1f dB, mean %.1f dB" % (k, d.max(), d.mean()))


if __name__ == "__main__":
    main()
