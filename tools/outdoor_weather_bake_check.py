"""Weather refraction in the bake against the standalone solvers and the 1995 benchmark curves.

Parts (--part): "zero" (a zero gradient against the straight open-scene bake), "levels" (the
bake's level against range and frequency, against the standalone parabolic equation and curved
rays), "benchmark" (against the digitised curves of the 1995 benchmark paper).
Usage: python tools/outdoor_weather_bake_check.py [--part all|zero|levels|benchmark]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auralis.engine import curved_rays, pe, reflection, refraction, weather   # noqa: E402
from auralis.engine.air import air_attenuation_db_per_m                    # noqa: E402
from auralis.engine.bands import CENTERS, interp_band_gains                 # noqa: E402
from auralis.engine.geometry import SceneData                               # noqa: E402
from auralis.engine.ground import ground_spec                               # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402

FS = 48000
C0 = 343.0
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "data", "attenborough1995_curves.json")


def bench_ground():
    """The benchmark ground as a complex admittance table (engine convention), exact at 10, 100
    and 1000 Hz, the frequencies of the paper's impedance table."""
    with open(REF) as fh:
        z = {float(k): complex(*v) for k, v in json.load(fh)["impedance"].items()}
    f = sorted(z)
    b = [np.conj(1.0 / z[x]) for x in f]
    return {"gamma_table": {"f": f, "re": [x.real for x in b], "im": [x.imag for x in b]}}


def flat_scene(spec, half=3000.0, extra=()):
    """A square ground of side 2 half, centred on the origin, plus extra (triangles, spec)."""
    a, b, c, d = [-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]
    tv = [[a, b, c], [a, c, d]]
    mats = [0, 0]
    specs = [spec]
    for tris, sp in extra:
        specs.append(sp)
        tv += tris
        mats += [len(specs) - 1] * len(tris)
    al = np.vstack([reflection.alpha_random(reflection.exact_gamma(s, CENTERS)) if s
                    else np.zeros(7) for s in specs])
    al = np.clip(al, 0.0, 0.99)
    return SceneData(np.array(tv, float), np.array(mats, np.int32), al, np.zeros_like(al),
                     np.zeros_like(al), mat_phys=specs, mat_names=["m%d" % i for i in range(len(specs))])


def config(**kw):
    base = dict(fs=FS, n_rays=200, ism_order=1, diffraction=False, normalize=False,
                ambisonic_order=1, rbs_scattering=False, n_threads=2, temperature_c=20.0,
                humidity_percent=70.0)
    base.update(kw)
    return BakeConfig(**base)


def omni_tf(res, freqs):
    """Transfer function of the bake's omni (W) channel at the given frequencies."""
    w = np.asarray(res.ambi[:, 0], dtype=np.float64)
    n = np.arange(len(w)) / FS
    return np.array([np.sum(w * np.exp(-2j * np.pi * f * n)) for f in freqs])


def bake_at(scene, r, zs, zr, wspec, freqs, **kw):
    cfg = config(weather=wspec, max_time=np.hypot(r, zs - zr) / C0 + 0.45, **kw)
    src = SourceDef("S", np.array([0.0, 0.0, zs]))
    rcv = ReceiverDef("R", np.array([r, 0.0, zr]))
    res = bake(scene, src, rcv, cfg)
    return omni_tf(res, freqs), res


def band_air(f, temperature_c=20.0, humidity=70.0):
    """Air absorption the bake applies at frequency f (dB/m): its band values interpolated."""
    a = air_attenuation_db_per_m(temperature_c=temperature_c, humidity_percent=humidity)
    k = np.sqrt(10.0 ** (-np.asarray(a) / 10.0))         # amplitude per metre
    return -20.0 * np.log10(interp_band_gains(np.atleast_1d(f), k))


def part_zero():
    print("== zero gradient against the straight open-scene bake ==")
    gd = ground_spec("D")

    def quad(p, q, r, s):
        return [[p, q, r], [p, r, s]]
    wall = quad([60, -40, 0], [60, 40, 0], [60, 40, 12], [60, -40, 12])
    screen = quad([12, -15, 0], [12, 15, 0], [12, 15, 2.5], [12, -15, 2.5])
    concrete = {"gamma_table": {"f": [100.0, 1000.0], "re": [0.01, 0.01], "im": [0.0, 0.0]}}
    scene = flat_scene(gd, 400.0, extra=[(wall, concrete), (screen, concrete)])
    for rcv, label in (((30.0, 60.0, 1.5), "clear, far"), ((10.0, 3.0, 1.5), "clear, near"),
                       ((25.0, -2.0, 1.2), "behind the screen")):
        for layout, amb in (("binaural", 2), ("stereo", 0)):
            for wspec in ({"gradient": 0.0}, {"temperature_gradient": 0.0, "wind_speed": 0.0}):
                cfg0 = config(ism_order=2, diffraction=True, ambisonic_order=amb,
                              output_layout=layout, max_time=0.5, n_rays=2000)
                cfg1 = config(ism_order=2, diffraction=True, ambisonic_order=amb,
                              output_layout=layout, max_time=0.5, n_rays=2000, weather=wspec)
                s = SourceDef("S", np.array([0.0, 0.0, 2.0]))
                r = ReceiverDef("R", np.array(rcv))
                a, b = bake(scene, s, r, cfg0), bake(scene, s, r, cfg1)
                d_ir = float(np.abs(a.ir - b.ir).max() / np.abs(a.ir).max())
                d_am = (float(np.abs(a.ambi - b.ambi).max() / np.abs(a.ambi).max())
                        if amb else 0.0)
                d_g = max(abs(a.metrics["spl_bands"][i] - b.metrics["spl_bands"][i])
                          for i in range(7))
                print("%-18s %-8s %-38s IR %.1e  ambi %.1e  SPL %.1e dB  events %d/%d, "
                      "curved rays %d" % (label, layout, json.dumps(wspec), d_ir, d_am, d_g,
                                          len(a.events), len(b.events),
                                          int(b.stats.get("weather_rays", -1))))


def _standalone(r, zs, zr, prof, beta, f, air):
    """Standalone level re 1 m: the parabolic equation and the curved rays."""
    p_pe = pe.transfer_function([f], zs, r, zr, prof, beta, air_db_per_m=air)[0]
    c0, g = refraction.ray_gradient(prof, zs, zr, r)
    rays = curved_rays.eigenrays(r, zs, zr, c0, g)
    p_ray = curved_rays.pressure(rays, [f], beta, air_db_per_m=air, c0=c0)[0] if rays else 0.0
    return (20 * np.log10(max(abs(p_pe), 1e-30)), 20 * np.log10(max(abs(p_ray), 1e-30)))


def part_levels():
    print("== bake level re 1 m against the standalone solvers (bake - standalone, dB) ==")
    gd = ground_spec("D")
    scene = flat_scene(gd, 3000.0)
    def beta(f):
        return reflection.exact_gamma(gd, np.atleast_1d(f))
    freqs = np.array([63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0])
    zs, zr = 2.0, 1.5
    for g in (0.1, -0.1, 0.03, -0.03):
        prof = weather.linear(C0, g)
        r_s = refraction.shadow_range(C0, g, zs, zr)
        print("gradient %+.2f /s, shadow-boundary range %.0f m, PE beyond %.0f m" % (
            g, r_s, refraction.PE_RANGE_FRACTION * r_s))
        for x in (0.1, 0.3, 0.6, 0.9, 1.2):
            r = x * r_s
            t = time.time()
            tf, res = bake_at(scene, r, zs, zr, prof, freqs)
            dt = time.time() - t
            line = "  r %6.0f m (%.1f r_s) pe %d:" % (r, x, int(res.stats.get("weather_pe", 0)))
            for f, h in zip(freqs, tf):
                air = float(band_air(f)[0])
                lpe, lray = _standalone(r, zs, zr, prof, beta, f, air)
                lb = 20 * np.log10(max(abs(h), 1e-30))
                ref = lpe if (res.stats.get("weather_pe") and f <= refraction.PE_HZ
                              / np.sqrt(2.0)) else lray
                if ref < -500.0:
                    line += "  %4.0f Hz shadow %+6.1f re ff (PE %+6.2f)" % (
                        f, lb + 20 * np.log10(r), lb - lpe)
                else:
                    line += "  %4.0f Hz %+6.2f (PE %+6.2f)" % (f, lb - ref, lb - lpe)
            print(line + "  [%.1f s]" % dt, flush=True)


def part_benchmark():
    print("== bake against the 1995 benchmark curves (bake - reference, dB) ==")
    with open(REF) as fh:
        ref = json.load(fh)
    scene = flat_scene(bench_ground(), 6000.0)
    prof = {1: weather.homogeneous(C0), 2: weather.linear(C0, 0.1), 3: weather.linear(C0, -0.1),
            4: weather.piecewise_linear([0.0, 100.0, 300.0], [C0, C0 + 10.0, C0 - 10.0])}
    ranges = np.array([25, 40, 60, 80, 100, 120, 140, 160, 180, 200], float)
    for case in (1, 2, 3, 4):
        res_f = {f: [] for f in (10, 100, 1000)}
        t = time.time()
        for r in ranges:
            tf, _res = bake_at(scene, r, 5.0, 1.0, prof[case], [10.0, 100.0, 1000.0])
            for f, h in zip((10, 100, 1000), tf):
                res_f[f].append(20 * np.log10(max(abs(h), 1e-30)))
        for f in (10, 100, 1000):
            key = "c%d_f%d_200" % (case, f)
            if key not in ref["panels"]:
                continue
            rr = np.asarray(ref["panels"][key]["range_m"])
            lr = np.asarray(ref["panels"][key]["level_db"])
            sel = ranges >= max(20.0, 3.0 * C0 / f)
            lref = np.interp(ranges[sel], rr, lr)
            d = np.asarray(res_f[f])[sel] - lref
            print("case %d %5d Hz, 25-200 m: mean %+.2f rms %.2f max %.2f  [%.0f s]" % (
                case, f, d.mean(), np.sqrt(np.mean(d * d)), np.abs(d).max(), time.time() - t),
                flush=True)
    # longer ranges at 100 Hz, against the 10 km panels
    for case in (1, 3, 4):
        key = "c%d_f100_10k" % case
        rr = np.asarray(ref["panels"][key]["range_m"])
        lr = np.asarray(ref["panels"][key]["level_db"])
        out = []
        for r in (500.0, 1000.0, 1500.0, 2000.0):
            tf, _res = bake_at(scene, r, 5.0, 1.0, {"profile": prof[case], "pe_hz": 200.0},
                               [100.0])
            out.append(20 * np.log10(max(abs(tf[0]), 1e-30)) - float(np.interp(r, rr, lr)))
        print("case %d   100 Hz, 0.5-2 km: %s" % (case, " ".join("%+.2f" % v for v in out)),
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", default="all", choices=["all", "zero", "levels", "benchmark"])
    a = ap.parse_args()
    if a.part in ("all", "zero"):
        part_zero()
    if a.part in ("all", "levels"):
        part_levels()
    if a.part in ("all", "benchmark"):
        part_benchmark()


if __name__ == "__main__":
    main()
