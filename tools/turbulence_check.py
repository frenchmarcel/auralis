"""Turbulence checks: the book's coherence figure, the time series, the bake, the shadow floor.

Parts (--part): "figure" (Fig. 10.14 of Predicting Outdoor Sound: the ground effect of a 600 m
path in turbulence), "ensemble" (the time series against the coherence factor), "bake" (the
coherence through the whole bake, in third octaves), "floor" (the scattered floor behind a
screen and in upward refraction), "identity" (bakes saved for a comparison between two
checkouts: --root picks the engine, --out the file; "compare" reads two such files),
"demo" (a fluctuating render of a static pair, written as WAV files to --out).
Usage: python tools/turbulence_check.py --part figure
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if "--root" in sys.argv:
    ROOT = os.path.abspath(sys.argv[sys.argv.index("--root") + 1])
sys.path.insert(0, ROOT)

from auralis.engine import poromat, reflection                               # noqa: E402
from auralis.engine.bands import CENTERS                                     # noqa: E402
from auralis.engine.geometry import SceneData                                # noqa: E402
from auralis.engine.ground import ground_spec, spherical_reflection          # noqa: E402
from auralis.engine.pipeline import BakeConfig, ReceiverDef, SourceDef, bake  # noqa: E402

FS = 48000
C0 = 343.0
FIG = os.path.join(HERE, "data", "pos2007_fig10_14.json")


def flat_scene(spec, half=2000.0, extra=()):
    """A square ground of side 2 half, plus extra (triangles, spec)."""
    a, b, c, d = [-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]
    tv = [[a, b, c], [a, c, d]]
    mats = [0, 0]
    specs = [spec]
    for tris, sp in extra:
        specs.append(sp)
        tv += tris
        mats += [len(specs) - 1] * len(tris)
    al = np.vstack([reflection.alpha_random(reflection.exact_gamma(s, CENTERS)) if s
                    else np.full(7, 0.05) for s in specs])
    al = np.clip(al, 0.0, 0.99)
    return SceneData(np.array(tv, float), np.array(mats, np.int32), al, np.zeros_like(al),
                     np.zeros_like(al), mat_phys=specs,
                     mat_names=["m%d" % i for i in range(len(specs))])


def quad(p, q, r, s):
    return [[p, q, r], [p, r, s]]


def config(**kw):
    base = dict(fs=FS, n_rays=300, ism_order=1, diffraction=False, normalize=False,
                ambisonic_order=1, rbs_scattering=False, n_threads=4, temperature_c=20.0,
                humidity_percent=70.0)
    base.update(kw)
    return BakeConfig(**base)


def two_path_level(f, hs, hr, d, beta, T):
    from auralis.engine import turbulence as tb
    r2 = np.hypot(d, hs + hr)
    q = spherical_reflection(f, beta, (hs + hr) / r2, r2, C0)
    return 10.0 * np.log10(tb.mean_square_two_path(f, hs, hr, d, q, T, C0))


def part_figure():
    from auralis.engine import turbulence as tb
    ref = json.load(open(FIG))
    g = ref["geometry"]
    hs, hr, d = g["hs"], g["hr"], g["d"]
    print("== Fig. 10.14: source %.1f m, receiver %.1f m, range %.0f m, no air absorption =="
          % (hs, hr, d))
    curves = {k: np.array(v) for k, v in ref["curves"].items()}
    f0 = curves["mu2=0"][:, 0]
    # the turbulence-free curve decides the ground convention: the book's sigma_e, or a
    # quarter of it (the 0.218 form of the same model, whose sigma_e is four times larger)
    best = None
    for label, sig in (("sigma_e 30000 (0.436 form)", g["sigma_e"]),
                       ("sigma_e 7500 (0.218 form)", g["sigma_e"] / 4.0)):
        spec = {"layers": [{"model": "variable_porosity", "sigma": sig, "alpha_e": 0.0}]}
        beta = poromat.gamma_normal(spec, f0)
        lv = two_path_level(f0, hs, hr, d, beta, 1.0)
        e = lv - curves["mu2=0"][:, 1]
        i = int(np.argmin(lv))
        print("%-28s no turbulence: model - figure mean %+.2f rms %.2f dB, dip %.1f dB at "
              "%.0f Hz (figure %.1f dB at %.0f Hz)"
              % (label, e.mean(), np.sqrt(np.mean(e * e)), lv[i], f0[i],
                 curves["mu2=0"][:, 1].min(), f0[np.argmin(curves["mu2=0"][:, 1])]))
        print("    model/figure: " + " ".join(
            "%g:%.1f/%.1f" % (fq, np.interp(np.log(fq), np.log(f0), lv),
                              np.interp(np.log(fq), np.log(f0), curves["mu2=0"][:, 1]))
            for fq in (110, 150, 200, 300, 500, 1000, 2000, 5000, 9500)))
        if best is None or np.mean(e * e) < best[0]:
            best = (np.mean(e * e), spec, label)
    spec = best[1]
    print("ground taken: %s" % best[2])
    print("turbulent curves: level, model - figure, mean and rms in dB (dip level, frequency);")
    print("  then the change that turbulence brings, (turbulent - still) of the model minus the")
    print("  same of the figure, below and above 500 Hz")
    zero = curves["mu2=0"]
    for key, mu2 in (("mu2=1e-7", 1e-7), ("mu2=1e-6", 1e-6)):
        cv = curves[key]
        f = cv[:, 0]
        beta = poromat.gamma_normal(spec, f)
        lv0 = two_path_level(f, hs, hr, d, beta, 1.0)
        fig0 = np.interp(np.log(f), np.log(zero[:, 0]), zero[:, 1])
        print("  <mu^2> = %g: figure dip %.1f dB at %.0f Hz" % (mu2, cv[:, 1].min(),
                                                                 f[np.argmin(cv[:, 1])]))
        for L0 in (1.0, hs):
            for half in (False, True):
                t = tb.Turbulence(mu2=mu2, scale=L0, half_separation=half)
                T = tb.coherence(f, d, tb.separation_two_path(hs, hr), t, C0)
                lv = two_path_level(f, hs, hr, d, beta, T)
                e = lv - cv[:, 1]
                i = int(np.argmin(lv))
                de = (lv - lv0) - (cv[:, 1] - fig0)
                lo, hi = f < 500.0, f >= 500.0
                print("    L0 %.1f m, h %s: %+.2f, %.2f   dip %.1f dB at %.0f Hz   change: "
                      "%+.2f, %.2f / %+.2f, %.2f"
                      % (L0, "half" if half else "full", e.mean(), np.sqrt(np.mean(e * e)),
                         lv[i], f[i], de[lo].mean(), np.sqrt(np.mean(de[lo] ** 2)),
                         de[hi].mean(), np.sqrt(np.mean(de[hi] ** 2))))
    t = tb.Turbulence(mu2=1e-6, scale=1.0, spectrum="von_karman")
    tg = tb.Turbulence(mu2=1e-6, scale=1.0)
    h = tb.separation_two_path(hs, hr)
    for fr in (250.0, 500.0, 1000.0, 2000.0):
        print("  T at %4.0f Hz, <mu^2> 1e-6, scale 1 m: Gaussian %.3f, von Karman %.3f"
              % (fr, float(tb.coherence(fr, d, h, tg, C0)), float(tb.coherence(fr, d, h, t, C0))))


def part_ensemble():
    from auralis.engine import turbulence as tb
    hs, hr, d = 1.8, 1.5, 600.0
    src, rcv = np.array([0.0, 0.0, hs]), np.array([d, 0.0, hr])
    g = np.array([d * hs / (hs + hr), 0.0, 0.0])
    paths = [np.array([src, rcv]), np.array([src, g, rcv])]
    print("== time series: time mean of cos(w (tau1 - tau2)) against T (Eq. 10.17) ==")
    for spec, wind in (("gaussian", 0.0), ("von_karman", 0.0), ("gaussian", 1.0)):
        t = tb.Turbulence(mu2=1e-6 * (1 - wind), mu2_wind=1e-6 * wind, scale=1.0,
                          spectrum=spec)
        t0 = time.time()
        fl = tb.fluctuation_series(paths, t, 4000.0, C0, advection=2.0, rate=20.0, seed=3)
        dt = fl.delay[0] - fl.delay[1]
        h = tb.separation_two_path(hs, hr)
        row = []
        for f in (250.0, 500.0, 1000.0, 2000.0, 4000.0):
            w = 2 * np.pi * f
            A = float(tb.a_factor(1000.0, d, t.scale, C0))
            T = float(np.exp(-A * tb.phase_variance(f, d, t, C0) * tb.decorrelation(h, t)))
            row.append("%g Hz %.3f / %.3f" % (f, np.mean(np.cos(w * dt)), T))
        print("%-10s wind %.0f: sigma_tau %.1f us, sigma_chi %.3f; %s  (%.1f s)"
              % (spec, wind, 1e6 * fl.sigma_delay[0], fl.sigma_chi, "; ".join(row),
                 time.time() - t0))
        lvl = 20 * np.log10(fl.gain)
        print("   level std %.2f dB (expected %.2f), mean energy %.3f"
              % (np.std(lvl), 8.686 * fl.sigma_chi, np.mean(fl.gain ** 2)))


def third_octaves(ir, fc):
    n = 1 << int(np.ceil(np.log2(len(ir) * 2)))
    spec = np.abs(np.fft.rfft(ir, n)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / FS)
    return np.array([spec[(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))].sum() for c in fc])


def part_bake():
    from auralis.engine import turbulence as tb
    from auralis.engine.air import air_attenuation_db_per_m
    from auralis.engine.bands import interp_band_gains
    hs, hr = 1.8, 1.5
    spec = ground_spec(30000.0, alpha_e=0.0)
    scene = flat_scene(spec, 1500.0)
    fc = 1000.0 * 2.0 ** (np.arange(-9, 10) / 3.0)
    a = air_attenuation_db_per_m(temperature_c=20.0, humidity_percent=70.0)
    k_air = np.sqrt(10.0 ** (-np.asarray(a) / 10.0))
    print("== the bake against Eq. 10.15 in third octaves, level re free field (dB) ==")
    for d in (100.0, 600.0):
        src = SourceDef("S", np.array([0.0, 0.0, hs]))
        rcv = ReceiverDef("R", np.array([d, 0.0, hr]))
        r1 = np.hypot(d, hs - hr)
        r2 = np.hypot(d, hs + hr)
        # the direct sound alone: the bake's own free field, air included
        res_d = bake(scene, src, rcv, config(max_time=r1 / C0 + 0.3, ism_order=0))
        e0 = third_octaves(np.asarray(res_d.ambi[:, 0], float), fc)
        for mu2 in (0.0, 1e-6, 1e-5):
            turb = None if mu2 == 0.0 else {"mu2": mu2, "scale": 1.0}
            t0 = time.time()
            # the incoherent share is a noise burst: its band energy is a random draw, so the
            # mean over seeds is compared
            seeds = (1,) if turb is None else range(1, 17)
            e = np.mean([third_octaves(np.asarray(bake(scene, src, rcv, config(
                turbulence=turb, max_time=r1 / C0 + 0.3, seed=sd)).ambi[:, 0], float), fc)
                for sd in seeds], axis=0)
            diff, line = [], []
            for i, c in enumerate(fc):
                ff = np.geomspace(c * 2 ** (-1 / 6), c * 2 ** (1 / 6), 400)
                beta = poromat.gamma_normal(spec, ff)
                T = 1.0 if turb is None else tb.coherence(ff, r1, tb.separation_two_path(hs, hr),
                                                          tb.parse(turb), C0)
                q = spherical_reflection(ff, beta, (hs + hr) / r2, r2, C0)
                air = interp_band_gains(ff, k_air) ** (2 * r1)
                model = 10 * np.log10(np.mean(tb.mean_square_two_path(ff, hs, hr, d, q, T, C0)
                                              * air) / np.mean(air / r1 ** 2))
                lvl = 10 * np.log10(e[i] / e0[i])
                diff.append(lvl - model)
                line.append("%g:%+.1f/%+.1f" % (c, lvl, model))
            diff = np.array(diff)
            print("d %4.0f m, <mu^2> %-6g bake - model: mean %+.2f rms %.2f max %.2f dB (%.0f s)"
                  % (d, mu2, diff.mean(), np.sqrt(np.mean(diff ** 2)), np.abs(diff).max(),
                     time.time() - t0))
            print("   " + " ".join(line))


def part_floor():
    from auralis.engine import turbulence as tb
    from auralis.engine.air import air_attenuation_db_per_m
    a = air_attenuation_db_per_m(temperature_c=20.0, humidity_percent=70.0)
    print("== scattered floor, level re free field per octave (dB), 125 Hz to 8 kHz ==")
    print("   (Harmonoise caps the excess attenuation in shadow zones at 15 dB)")
    cases = [("screen 4 m at 10 m, source 0.5 m, receiver 1.5 m at 50 m",
              dict(zs=0.5, zr=1.5, d=50.0, screen=(10.0, 4.0))),
             ("screen 4 m at 5 m, source 0.5 m, receiver 4 m at 200 m",
              dict(zs=0.5, zr=4.0, d=200.0, screen=(5.0, 4.0))),
             ("upward refraction -0.1 1/s, source 5 m, receiver 1 m at 500 m (1.9 r_s)",
              dict(zs=5.0, zr=1.0, d=500.0, refraction=(343.0, -0.1))),
             ("upward refraction -0.1 1/s, source 5 m, receiver 1 m at 1000 m (3.7 r_s)",
              dict(zs=5.0, zr=1.0, d=1000.0, refraction=(343.0, -0.1))),
             ("upward refraction -0.1 1/s, source 5 m, receiver 1 m at 2000 m (7.5 r_s)",
              dict(zs=5.0, zr=1.0, d=2000.0, refraction=(343.0, -0.1)))]
    turbs = [("mu2 1e-6, scale 1 m (C_n^2 1.9e-6)", tb.Turbulence(mu2=1e-6, scale=1.0)),
             ("C_v^2 0.1, C_T^2 1e-3 K^2 (day, light wind)",
              tb.Turbulence(cv2=0.1, cn2=1e-3 / (4 * 293.15 ** 2))),
             ("C_v^2 1.0 (windy)", tb.Turbulence(cv2=1.0, cn2=0.0)),
             ("von Karman, mu2 1e-6, scale 1 m",
              tb.Turbulence(mu2=1e-6, scale=1.0, spectrum="von_karman")),
             ("von Karman, C_v^2 1.0, scale 10 m",
              tb.Turbulence(cv2=1.0, cn2=0.0, scale=10.0, spectrum="von_karman"))]
    for label, kw in cases:
        d = kw["d"]
        r1 = np.hypot(d, kw["zs"] - kw["zr"])
        n_bins = int((3.0 * d + 400.0) / C0 / 0.002) + 10
        print(label)
        for tl, t in turbs:
            t0 = time.time()
            res = {}
            info = {}
            for n in ((80, 60, 60), (150, 110, 110), (220, 160, 160)):
                h, _dirs = tb.scattered_floor(kw["zs"], kw["zr"], d, t, C0, a, 0.002, n_bins,
                                              screen=kw.get("screen"),
                                              refraction=kw.get("refraction"), n=n, info=info)
                free = 10.0 ** (-np.asarray(a) * r1 / 10.0) / r1 ** 2
                res[n] = 10 * np.log10(np.maximum(h.sum(axis=1), 1e-300) / free)
            n0, n1, n2 = res
            print("   %-44s %s  (grid change %.2f dB, smallest angle %.1f deg, %.0f s)"
                  % (tl, " ".join("%6.1f" % v for v in res[n2]),
                     float(np.max(np.abs(res[n2] - res[n1]))), info["theta_min_deg"],
                     time.time() - t0))
        h, _ = tb.scattered_floor(kw["zs"], kw["zr"], d, turbs[0][1], C0, a, 0.002, n_bins,
                                  screen=kw.get("screen"), refraction=kw.get("refraction"),
                                  extent=8.0)
        free = 10.0 ** (-np.asarray(a) * r1 / 10.0) / r1 ** 2
        print("   extent 8 instead of 4, first turbulence: %s"
              % " ".join("%6.1f" % v for v in 10 * np.log10(h.sum(axis=1) / free)))
        if "refraction" in kw:
            # the deterministic shadow of the parabolic equation, ground class D
            from auralis.engine import pe, weather
            prof = weather.linear(343.0, -0.1)
            row = []
            for i, fq in enumerate(CENTERS[:5]):
                p = pe.transfer_function([fq], kw["zs"], d, kw["zr"], prof, "D",
                                         air_db_per_m=a[i])[0]
                row.append("%6.1f" % (20 * np.log10(max(abs(p), 1e-30)) + 20 * np.log10(r1)
                                      + a[i] * r1))
            print("   parabolic equation, no turbulence (125 Hz-2 kHz): %s" % " ".join(row))


def identity_bakes():
    """Bakes that must not change while the turbulence option is off."""
    gd = ground_spec("D")
    wall = quad([60, -40, 0], [60, 40, 0], [60, 40, 12], [60, -40, 12])
    screen = quad([12, -15, 0], [12, 15, 0], [12, 15, 2.5], [12, -15, 2.5])
    concrete = {"gamma_table": {"f": [100.0, 1000.0], "re": [0.01, 0.01], "im": [0.0, 0.0]}}
    ground = flat_scene(gd, 400.0, extra=[(wall, concrete), (screen, concrete)])
    box = []
    L, Wd, H = 8.0, 6.0, 3.0
    v = [[0, 0, 0], [L, 0, 0], [L, Wd, 0], [0, Wd, 0], [0, 0, H], [L, 0, H], [L, Wd, H],
         [0, Wd, H]]
    for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        box += quad(*[v[i] for i in f])
    al = np.full((1, 7), 0.15)
    room = SceneData(np.array(box, float), np.zeros(len(box), np.int32), al, np.full_like(al, 0.1),
                     np.zeros_like(al))
    out = {}
    for name, scene, s, r in (("room", room, (2.0, 2.0, 1.5), (6.0, 4.0, 1.2)),
                              ("ground_clear", ground, (0.0, 0.0, 2.0), (30.0, 60.0, 1.5)),
                              ("ground_screen", ground, (0.0, 0.0, 2.0), (25.0, -2.0, 1.2))):
        for layout, amb in (("binaural", 2), ("stereo", 0)):
            cfg = config(ism_order=2, diffraction=True, ambisonic_order=amb, output_layout=layout,
                         max_time=0.5, n_rays=2000, n_threads=1)
            res = bake(scene, SourceDef("S", np.array(s)), ReceiverDef("R", np.array(r)), cfg)
            out["%s_%s_ir" % (name, layout)] = res.ir
            if amb:
                out["%s_%s_ambi" % (name, layout)] = res.ambi
    return out


def part_identity(path):
    np.savez(path, **identity_bakes())
    print("saved %s from %s" % (path, ROOT))


def part_compare(a, b):
    A, B = np.load(a), np.load(b)
    for k in sorted(A.files):
        same = A[k].shape == B[k].shape and np.array_equal(A[k], B[k])
        print("%-28s %s" % (k, "bit-identical" if same else
                            "DIFFERS (max %.3e)" % float(np.abs(A[k] - B[k]).max())))


def write_wav(path, x, fs):
    import wave
    y = np.clip(x, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def part_demo(out_dir):
    from auralis.engine import turbulence as tb
    from auralis.engine.ir_synthesis import synthesize_mono
    os.makedirs(out_dir, exist_ok=True)
    hs, hr, d = 3.0, 1.5, 300.0
    spec = ground_spec("D")
    scene = flat_scene(spec, 1500.0)
    src = SourceDef("S", np.array([0.0, 0.0, hs]))
    rcv = ReceiverDef("R", np.array([d, 0.0, hr]))
    r1 = np.hypot(d, hs - hr)
    cfg = config(max_time=r1 / C0 + 0.4, n_rays=2000)
    res = bake(scene, src, rcv, cfg)
    events = [ev for ev in res.events if float(np.max(ev.amps)) > 0.0]
    adm = reflection.build_admittance_table(scene.absorption, scene.mat_phys)
    tail = synthesize_mono([], res.hist, cfg.bin_dt, FS, seed=1)
    dur = 20.0
    rng = np.random.default_rng(7)
    n = int(dur * FS)
    t = np.arange(n) / FS
    # dry signal: pink noise and a harmonic hum at 90 Hz, like a distant engine
    wn = np.fft.rfft(rng.standard_normal(n))
    ff = np.maximum(np.fft.rfftfreq(n, 1.0 / FS), 20.0)
    pink = np.fft.irfft(wn / np.sqrt(ff), n)
    pink /= np.std(pink)
    hum = sum(np.sin(2 * np.pi * 90.0 * k * t + k) / k for k in range(1, 30))
    dry = 0.1 * (pink + 0.7 * hum / np.std(hum))
    paths = tb.event_paths(events, src.position, rcv.position)
    print("== demo: %d events, source %.1f m, receiver %.1f m, range %.0f m, ground D =="
          % (len(events), hs, hr, d))
    renders = {}
    for label, mu2 in (("static", 0.0), ("mu2_1e-6", 1e-6), ("mu2_1e-5", 1e-5)):
        if mu2 == 0.0:
            fl = tb.Fluctuations(t=np.array([0.0, dur + 1.0]), delay=np.zeros((len(events), 2)),
                                 gain=np.ones(2), sigma_delay=np.zeros(len(events)),
                                 sigma_chi=0.0)
        else:
            fl = tb.fluctuation_series(paths, tb.Turbulence(mu2=mu2, scale=1.0), dur + 1.0, C0,
                                       advection=2.0, rate=200.0, seed=11)
        y = tb.render_fluctuating(dry, FS, events, adm, fl, tail=tail, seed=1)
        renders[label] = (y, fl)
    peak = max(float(np.abs(y).max()) for y, _ in renders.values())
    for label, (y, fl) in renders.items():
        write_wav(os.path.join(out_dir, "turbulence_%s.wav" % label), 0.5 * y / peak, FS)
        # level against the static render, per octave over 250 ms windows inside the signal:
        # the same dry signal, so only the turbulence moves it
        win = int(0.25 * FS)
        i0, i1 = int(1.0 * FS) // win, int((dur - 1.0) * FS) // win
        fq = np.fft.rfftfreq(win, 1.0 / FS)
        y0 = renders["static"][0]
        rows = []
        for fc in (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0):
            m = (fq >= fc / np.sqrt(2)) & (fq < fc * np.sqrt(2))
            lv = [10 * np.log10(np.sum(np.abs(np.fft.rfft(
                z[i0 * win:i1 * win].reshape(-1, win), axis=1)[:, m]) ** 2, axis=1))
                for z in (y, y0)]
            dl = lv[0] - lv[1]
            rows.append("%g: %+.1f/%.1f" % (fc, 10 * np.log10(np.mean(10 ** (dl / 10))),
                                             dl.std()))
        print("%-9s sigma_tau %s us, sigma_chi %.3f; level re static per octave, energy mean / "
              "std (dB) "
              "%s" % (label, " ".join("%.0f" % v for v in 1e6 * fl.sigma_delay), fl.sigma_chi,
                      " ".join(rows)))
    print("wrote %s/turbulence_*.wav" % out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", default="figure",
                    choices=["figure", "ensemble", "bake", "floor", "identity", "compare", "demo"])
    ap.add_argument("--root", default=None, help="engine checkout to import (identity)")
    ap.add_argument("--out", default="turbulence_identity.npz", help="output file or folder")
    ap.add_argument("--other", default=None, help="second file for compare")
    a = ap.parse_args()
    t0 = time.time()
    if a.part == "figure":
        part_figure()
    elif a.part == "ensemble":
        part_ensemble()
    elif a.part == "bake":
        part_bake()
    elif a.part == "floor":
        part_floor()
    elif a.part == "identity":
        part_identity(a.out)
    elif a.part == "compare":
        part_compare(a.out, a.other)
    else:
        part_demo(a.out)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
