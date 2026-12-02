"""Wave runs of an app simulation by the direct and the reciprocal path, and their times."""
import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def example_sim(store, library, key):
    """The concert of one Odeon hall example (examples.HALLS), built once in this store."""
    from webapp.server import examples
    mark = os.path.join(store.root, "ensemble_wave_runs.json")
    known = {}
    if os.path.exists(mark):
        with open(mark) as fh:
            known = json.load(fh)
    if key not in known:
        spec = next(h for h in examples.HALLS if h[0] == key)
        p = store.create_project("Wave runs", "")
        s = store.create_space(p["id"], "Halls", "")
        r = examples._hall(store, library, s["id"], *spec)
        if not r:
            raise SystemExit("example '%s' needs the local Odeon data (data_odeon/)" % key)
        known[key] = r["simulation"]
        with open(mark, "w") as fh:
            json.dump(known, fh)
    return known[key]


def own_box(scene, srcs, rcvs, cfg, fc, c):
    """Sources whose direct run builds another box than the reciprocal runs (a point within 6
    cells of the model's box moves the grid): the paths then differ by a grid shift too."""
    from auralis.engine.fdtd import wave_dx
    from auralis.engine.pipeline import wave_probes
    dx = wave_dx(fc, c, float(cfg.fdtd_ppw))
    tv = np.asarray(scene.tri_verts, np.float64).reshape(-1, 3)
    probes = np.array([q for r in rcvs for q in wave_probes(r, cfg, fc, c)])

    def low(s):
        return np.asarray(s.position_low if s.position_low is not None else s.position, float)

    def box(pts):
        return (np.minimum(tv.min(0), pts.min(0) - 6 * dx), np.maximum(tv.max(0),
                                                                       pts.max(0) + 6 * dx))
    ref = box(np.vstack([probes] + [low(s)[None] for s in srcs]))
    out = set()
    for s in srcs:
        own = box(np.vstack([probes, low(s)[None]]))
        if not all(np.allclose(u, v) for u, v in zip(own, ref)):
            out.add(s.name)
    return out


# a mix of patterns close to an orchestra's: most players directional in the wave band
PATTERNS = ["cardioid"] * 12 + ["supercardioid"] * 8 + ["subcardioid"] * 8 + \
    ["hypercardioid"] * 7 + ["speaker_2way"] * 8 + ["omni"] * 4


def bras_ensemble(path, n_players, obj_dir=""):
    """A synthetic ensemble in a BRAS room: n players on a 1 m grid around the room's loudspeaker
    positions (cells with air two cells around them), facing the audience, with preset patterns,
    and two binaural listeners at the first two microphone positions. Configured as the app's
    Default mode (fc automatic, two ears and the ambisonic centre)."""
    from auralis.engine.fdtd import voxelize, wave_dx
    from auralis.engine.pipeline import ReceiverDef, SourceDef, low_band_setup
    from auralis.engine.project import build_config, build_scene
    with open(path) as fh:
        man = json.load(fh)
    scene = build_scene(man, obj_dir or os.path.dirname(os.path.abspath(path)))
    cfg = build_config(man)
    cfg.ambisonic_order = 2
    ls = np.unique(np.array([p["source"] for p in man["pairs"]], float), axis=0)
    mp = []
    for p in man["pairs"]:
        if not any(np.allclose(p["receiver"], q) for q in mp):
            mp.append(np.array(p["receiver"], float))
    centre = ls.mean(axis=0)
    aud = np.mean(mp[:2], axis=0) - centre
    aud[2] = 0.0
    aud /= np.linalg.norm(aud)
    c, _dur, fc = low_band_setup(scene, cfg)
    vox = voxelize(scene, wave_dx(fc, c, float(cfg.fdtd_ppw)), ls[0])
    grid = [centre + np.array([dx_, dy_, 0.0]) for dx_ in np.arange(-6.0, 6.5, 1.0)
            for dy_ in np.arange(-6.0, 6.5, 1.0)]
    grid.sort(key=lambda q: float(np.linalg.norm(q - centre)))
    players = []
    for q in grid:
        i = np.array(vox.index_of(q))
        lo, hi = i - 2, i + 3
        if np.all(lo >= 0) and np.all(hi <= vox.shape) and \
                vox.air[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].all():
            players.append(q)
        if len(players) == n_players:
            break
    srcs = [SourceDef("P%02d" % (k + 1), q, directivity=PATTERNS[k % len(PATTERNS)],
                      forward=aud.copy()) for k, q in enumerate(players)]
    rcvs = [ReceiverDef("MP%d" % (k + 1), m, forward=np.r_[-aud[:2], 0.0])
            for k, m in enumerate(mp[:2])]
    return man["name"], scene, srcs, rcvs, cfg


def compare(a, b, fs, fc):
    """Relative RMS of a - b and level differences per third octave below fc, both low-passed
    at the crossover as the hybrid keeps them."""
    from auralis.engine.fdtd import design_crossover
    lp, _hp, dl = design_crossover(fc, fs)
    a = np.convolve(a, lp)[dl:dl + len(a)]
    b = np.convolve(b, lp)[dl:dl + len(b)]
    n = 1 << int(np.ceil(np.log2(2 * len(a))))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    A, B = np.abs(np.fft.rfft(a, n)) ** 2, np.abs(np.fft.rfft(b, n)) ** 2
    th = [c for c in 1000.0 * 2.0 ** (np.arange(-14, 0) / 3.0) if c * 2 ** (1 / 6) <= fc]
    d = [10 * np.log10(max(A[m].sum(), 1e-30) / max(B[m].sum(), 1e-30))
         for c in th for m in [(f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))]]
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2))), np.array(d)


def main():
    ap = argparse.ArgumentParser(description=(
        "Counts the wave runs of an app simulation both ways (an Odeon hall example built in a "
        "throwaway store, or a simulation of a store). --run times both paths and compares "
        "their wave bands below the transition. --export saves the scene to run it elsewhere "
        "with --load."),
        epilog="e.g. --store /tmp/wr --example rfh --run | --load scene.pkl --run")
    ap.add_argument("--store", default="", help="a throwaway store directory")
    ap.add_argument("--export", default="", help="save the scene, sources, receivers and "
                    "settings to this pickle")
    ap.add_argument("--load", default="", help="run from a pickle of --export instead")
    ap.add_argument("--bras", default="", help="a BRAS bench manifest: a synthetic ensemble "
                    "in that room instead (bras_ensemble)")
    ap.add_argument("--players", type=int, default=47, help="players of --bras")
    ap.add_argument("--obj-dir", default="", help="folder of the manifest's OBJ (default: the "
                    "manifest's folder)")
    ap.add_argument("--example", default="rfh", help="rfh | musikverein | goteborg")
    ap.add_argument("--sim", default="", help="a simulation id of the store instead")
    ap.add_argument("--run", action="store_true", help="time both paths and compare them")
    ap.add_argument("--fc", type=float, default=0.0, help="transition (Hz), 0: automatic")
    ap.add_argument("--max-cells", type=float, default=0.0, help="fdtd_max_cells, 0: default")
    a = ap.parse_args()
    import pickle
    from auralis.engine.pipeline import ensemble_low_bands, low_band_setup, wave_plan
    if a.bras:
        mid, scene, srcs, rcvs, cfg = bras_ensemble(a.bras, a.players, a.obj_dir)
        counted = None
    elif a.load:
        with open(a.load, "rb") as fh:
            mid, scene, srcs, rcvs, cfg = pickle.load(fh)
        counted = None
    else:
        if not a.store:
            raise SystemExit("--store or --load")
        os.makedirs(a.store, exist_ok=True)
        os.environ["AURALIS_PROJECTS"] = os.path.abspath(a.store)
        from auralis.engine.project import build_config, build_scene
        from webapp.server import runner
        from webapp.server import sim as simlib
        from webapp.server.library import Library
        from webapp.server.store import Store
        store = Store(os.path.abspath(a.store))
        library = Library(os.path.join(store.root, "materials_custom.json"))
        mid = a.sim or example_sim(store, library, a.example)
        sim = store.get_simulation(mid)
        geometry = store.get_geometry(sim["geometry_id"])
        mesh = store.load_mesh(sim["geometry_id"])
        sim["settings"] = dict(sim["settings"], mode="default")
        open_scene = simlib.is_open_scene(sim["settings"], geometry)
        man = simlib.build_manifest(sim, mesh, library, open_scene)
        scene = build_scene(man, "")
        cfg = build_config(man)
        srcs = [runner.source_def(s, store.root) for s in sim["sources"]]
        rcvs = [runner.receiver_def(r) for r in sim["receivers"]]

        def counted(fc):
            return simlib.wave_run_counts(sim, store.root, fc)
    if a.fc > 0:
        cfg.fdtd_fcross = a.fc
    if a.max_cells > 0:
        cfg.fdtd_max_cells = int(a.max_cells)
    if a.export:
        with open(a.export, "wb") as fh:
            pickle.dump((mid, scene, srcs, rcvs, cfg), fh, protocol=pickle.HIGHEST_PROTOCOL)
        print("saved %s" % a.export)
    c, dur, fc = low_band_setup(scene, cfg)
    plan = wave_plan(scene, srcs, rcvs, cfg)
    n_dir = sum(1 for s in srcs if s.directivity is not None)
    print("simulation %s: %d sources (%d with a directivity), %d receivers, transition %.0f Hz, "
          "IR %.2f s" % (mid, len(srcs), n_dir, len(rcvs), fc, dur))
    print("wave runs: direct %d, reciprocal %d -> %s path%s"
          % (plan["direct"], plan["reciprocal"], plan["path"], "" if counted is None else
             " (the app's estimate counts %s)" % "/".join(str(x) for x in counted(fc))))
    if not a.run:
        return
    shifted = own_box(scene, srcs, rcvs, cfg, fc, c)
    print("%d of %d sources build another domain box in their direct run (within 6 cells of the "
          "model's box): their comparison includes a grid shift" % (len(shifted), len(srcs)))
    out, times = {}, {}
    for recip in (True, False):
        t0 = time.time()
        out[recip] = ensemble_low_bands(scene, srcs, rcvs,
                                        dataclasses.replace(cfg, wave_reciprocal=recip))
        times[recip] = time.time() - t0
        print("%s path: %.1f s" % ("reciprocal" if recip else "direct", times[recip]), flush=True)
    print("reciprocal %.1f s against direct %.1f s (x%.1f)"
          % (times[True], times[False], times[False] / max(times[True], 1e-9)))
    for group, names in (("same grid", [s.name for s in srcs if s.name not in shifted]),
                         ("grid shifted", sorted(shifted))):
        rel, dth = [], []
        for name in names:
            for r in rcvs:
                A, B = out[True][name][0].get(r.name), out[False][name][0].get(r.name)
                if A is None or B is None:
                    print("  %s -> %s: missing (reciprocal %s, direct %s)"
                          % (name, r.name, A is None, B is None))
                    continue
                A, B = A[0], B[0]
                for k in range(A.shape[1] if A.ndim == 2 else 1):
                    x, d = compare(A[:, k] if A.ndim == 2 else A,
                                   B[:, k] if B.ndim == 2 else B, cfg.fs, fc)
                    rel.append(x)
                    dth.append(d)
        if not rel:
            continue
        rel, dth = np.array(rel), np.array(dth)
        print("%s, %d sources, %d probe IRs, wave band below the transition: rel. RMS median "
              "%.1f %%, 90th percentile %.1f %%, max %.1f %%; third octaves mean %+.2f dB, mean "
              "|dB| %.2f, 90th percentile %.2f, max %.2f"
              % (group, len(names), len(rel), 100 * np.median(rel), 100 * np.percentile(rel, 90),
                 100 * rel.max(), dth.mean(), np.abs(dth).mean(), np.percentile(np.abs(dth), 90),
                 np.abs(dth).max()))


if __name__ == "__main__":
    main()
