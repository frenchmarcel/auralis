"""Time one wave run of a manifest's room on 1, 2 and 4 GPUs, and check the responses match."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def one(manifest, fc_scale, out):
    """Child: one omni wave run for the first pair's source and every receiver of the manifest."""
    from auralis.engine import fdtd as F
    from auralis.engine.pipeline import ReceiverDef, SourceDef, low_band_setup, \
        precompute_low_bands
    from auralis.engine.project import build_config, build_scene
    from dataclasses import replace
    man = json.load(open(manifest))
    scene = build_scene(man, os.path.dirname(os.path.abspath(manifest)))
    cfg = build_config(man)
    c, dur, fc = low_band_setup(scene, cfg)
    cfg = replace(cfg, fdtd_fcross=fc * fc_scale, fdtd_max_cells=10 ** 12)
    solver = []
    real = F._with_progress

    def timed(lib, n_steps, call):
        t = time.time()
        try:
            return real(lib, n_steps, call)
        finally:
            solver.append(time.time() - t)
    F._with_progress = timed
    src = SourceDef("s", np.asarray(man["pairs"][0]["source"], float))
    seen, rcvs = set(), []
    for p in man["pairs"]:
        k = tuple(p["receiver"])
        if k not in seen:
            seen.add(k)
            rcvs.append(ReceiverDef("r%d" % len(rcvs), np.asarray(p["receiver"], float)))
    t0 = time.time()
    low = precompute_low_bands(scene, src, rcvs, cfg)
    total = time.time() - t0
    h = hashlib.sha1()
    for k in sorted(low):
        h.update(np.ascontiguousarray(np.asarray(low[k][0], np.float64)).tobytes())
    finfo = next(iter(low.values()))[1] if low else None
    json.dump({"devs": os.environ.get("AURALIS_FDTD_GPUS", ""), "fc": fc * fc_scale,
               "duration": dur, "n_air": int(getattr(finfo, "n_air", 0) or 0),
               "engine": getattr(finfo, "engine", None), "solver_s": solver,
               "total_s": total, "sha1": h.hexdigest()}, open(out, "w"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("--fc-scale", type=float, default=1.0, help="crossover = automatic x this")
    p.add_argument("--counts", default="1,2,4", help="GPU counts to time")
    p.add_argument("--child", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        return one(a.manifest, a.fc_scale, a.child)
    rows = []
    for n in [int(x) for x in a.counts.split(",")]:
        env = dict(os.environ)
        env.pop("AURALIS_FDTD_GPUS", None)
        if n > 1:
            env["AURALIS_FDTD_GPUS"] = ",".join(str(k) for k in range(n))
        out = "gpu_split_%d.json" % n
        subprocess.run([sys.executable, __file__, a.manifest, "--fc-scale", str(a.fc_scale),
                        "--child", out], env=env, check=True)
        r = json.load(open(out))
        r["n"] = n
        rows.append(r)
        print("n=%d fc=%.0f Hz air=%.1f M solver=%s s total=%.1f s sha1=%s" % (
            n, r["fc"], r["n_air"] / 1e6, ["%.1f" % s for s in r["solver_s"]], r["total_s"],
            r["sha1"][:12]), flush=True)
    same = len({r["sha1"] for r in rows}) == 1
    print("BIT FOR BIT across counts: %s" % same)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
