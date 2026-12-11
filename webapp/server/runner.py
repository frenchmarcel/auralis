# -*- coding: utf-8 -*-
"""Run one simulation in its own process, so an out-of-memory crash spares the server."""
from __future__ import annotations

import dataclasses
import json
import multiprocessing
import os
import pickle
import shutil
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from auralis.engine import presets                               # noqa: E402
from auralis.engine import speech                                # noqa: E402
from auralis.engine.parameters import (band63_levels, clean, decay_reached,  # noqa: E402,F401
                                       extra_metrics, ir_decay_reached, pair_parameters,
                                       part_metrics, short_decay_bands)
from auralis.engine.pipeline import (ReceiverDef, SourceDef, bake_pair,  # noqa: E402
                                     ensemble_low_bands, gpu_available, source_low_bands,
                                     wave_plan)
from auralis.engine.project import build_config, build_scene     # noqa: E402
from auralis.engine.grid import grid_metrics                     # noqa: E402
from webapp.server import directivities as dirlib                # noqa: E402
from webapp.server import grids as gridlib                       # noqa: E402
from webapp.server import meshcheck                              # noqa: E402
from webapp.server import sim as simlib                          # noqa: E402
from webapp.server import sourceeq                                # noqa: E402
from webapp.server.library import Library                         # noqa: E402
from webapp.server.store import Store                             # noqa: E402

GPU_WAIT_S = 300
GPU_POLL_S = 15


def emit(**kw):
    """Progress line for the job manager: '@@' + JSON. Any other line is the engine log."""
    print("@@" + json.dumps(kw), flush=True)


def choose_engine(cfg):
    """Handle a GPU that refuses new CUDA contexts (seen on a laptop after a session).

    The wave solver waits for it (the CPU is ~50x slower there). The geometrical solver
    goes to the CPU at once. Either way the fallback is explicit, never silent."""
    if cfg.engine not in ("auto", "gpu") or gpu_available():
        return
    from auralis.engine.native import find_gpu_library
    if os.environ.get("AURALIS_GPU", "1") == "0" or find_gpu_library() is None:
        # no GPU on this machine (or disabled on purpose): nothing refused, nothing to wait for
        print("[Auralis] no GPU: running on the CPU%s." % (
            " (wave solver: much slower)" if cfg.fdtd else ""), flush=True)
        cfg.engine = "native"
        os.environ["AURALIS_GPU"] = "0"
        return
    if cfg.fdtd and os.environ.get("AURALIS_GPU", "1") != "0":    # GPU not disabled on purpose
        t0 = time.time()
        while time.time() - t0 < GPU_WAIT_S:
            emit(stage="waiting for the GPU (CUDA context refused)")
            time.sleep(GPU_POLL_S)
            if gpu_available():
                return
    print("[Auralis] WARNING: the GPU refuses CUDA contexts: running on the CPU%s." % (
        " (wave solver: much slower)" if cfg.fdtd else ""), flush=True)
    cfg.engine = "native"
    os.environ["AURALIS_GPU"] = "0"


def apply_gpu_plan(est, environ=None):
    """Put the wave runs on the GPUs the estimate chose (gpuplan.gpu_env), loudly. Nothing on a
    machine with one GPU, with the GPU disabled, or when AURALIS_FDTD_GPUS fixes the GPUs."""
    from auralis.engine.gpuplan import apply_env, gpu_env
    environ = os.environ if environ is None else environ
    mem = est.get("memory") or {}
    plan = mem.get("gpu_plan")
    if not plan or environ.get("AURALIS_GPU", "1") == "0":
        return
    if plan.get("fixed_by"):
        print("[Auralis] wave solver GPUs %s." % plan["reason"], flush=True)
        return
    if (plan.get("available") or 0) < 2 or not plan.get("devices"):
        return
    apply_env(gpu_env(plan["devices"]), environ)
    print("[Auralis] wave solver on %d of %d GPUs (%s): %s; about %.1f GB on each." % (
        plan["n_gpus"], plan["available"],
        ", ".join("%s %s" % (d["index"], d["name"]) for d in plan["devices"]),
        plan["reason"], mem.get("gpu_gb") or 0.0), flush=True)


def receiver_def(r):
    fwd = simlib.direction(r.get("azimuth_deg", 0), r.get("elevation_deg", 0))
    up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    return ReceiverDef(name=r["id"], position=np.asarray(r["position"], float),
                       forward=fwd, up=up)


def source_def(s, root=None):
    """Engine source of an app source; imported directivities are read from the store
    `root` (with their on-axis level at 1 m when they carry one)."""
    d = s.get("directivity") or "omni"
    if root is not None:
        dirv, spl = dirlib.engine_directivity(root, d), dirlib.on_axis_spl(root, d)
    else:
        dirv, spl = (None if d == "omni" else d), 94.0
    return SourceDef(name=s["id"], position=np.asarray(s["position"], float),
                     gain_db=float(s.get("gain_db", 0.0)), directivity=dirv, spl_1m=spl,
                     forward=simlib.direction(s.get("azimuth_deg", 0), s.get("elevation_deg", 0)),
                     surface=str(s.get("surface_layer") or ""))


class WaveTicker:
    """Progress of the wave solver every 2 s, never going back.

    While the grid is built (no step yet): an estimate kept within the first 30 %.
    Then the step the native kernels report (ABI 2.3, longest run only) fills 30-100 %,
    shared between the `runs` of a directional source (a monopole and a dipole run).
    Without ABI 2.3: the estimate, capped at 95 %."""

    def __init__(self, estimate_s, report, runs=1):
        import threading
        from auralis.engine import fdtd as _fdtd
        self.t0, self.est, self.report = time.time(), float(estimate_s), report
        self.step, self.last = None, 0.0
        self.runs, self.run_i = max(int(runs), 1), 0
        self._fdtd = _fdtd
        _fdtd.set_progress_hook(self._hook)
        self.done = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _hook(self, k, n):
        if n > 0 and (self.step is None or n >= self.step[1]):
            if self.step is not None and n == self.step[1] and k + n // 10 < self.step[0]:
                self.run_i = min(self.run_i + 1, self.runs - 1)     # the next run began
            self.step = (k, n)

    def _loop(self):
        while not self.done.wait(2.0):
            est = (time.time() - self.t0) / self.est
            if self.step is not None:
                f = 0.3 + 0.7 * (self.run_i + self.step[0] / self.step[1]) / self.runs
                kind = "steps"
            else:
                f, kind = min(0.3, 0.3 * est), "building"
            self.last = max(self.last, min(0.99, f))
            self.report(self.last, kind)

    def stop(self):
        self.done.set()
        self._fdtd.set_progress_hook(None)


def receiver_radii(rcvs, mesh, nominal):
    """Ray receiver sphere per receiver (presets.receiver_radii on the mesh's triangles)."""
    return presets.receiver_radii(rcvs, mesh[0][mesh[1]], nominal)


def run_grids(sim, geometry, mesh, closure, scene, cfg, srcs, out_dir, emit_fn, ck=None):
    """Receiver grids: energy-based parameters of the geometrical solver at every valid
    point, with G and SPL taking the wave band in its octaves when cfg.fdtd (one FDTD grid per
    grid and source), one npz per grid and source (those of an interrupted run, in `ck`, are
    kept)."""
    grids = sim.get("receiver_grids", [])
    if not grids:
        return []
    os.makedirs(os.path.join(out_dir, "grids"), exist_ok=True)
    noise = speech.noise_levels(sim["settings"].get("background_noise", "none"))
    effort = sim["settings"].get("speech_effort", "normal")
    sti_mode = sim["settings"].get("sti_mode") or "talker"
    n_rays = int(sim["settings"].get("grid_rays", gridlib.DEFAULT_RAYS))
    out = []
    work = [(g, s) for g in grids for s in srcs]
    for k, (g, s) in enumerate(work):
        kept = ck.data["grids"].get("%s__%s" % (g["id"], s.name)) if ck is not None else None
        if kept is not None:
            out.append(kept)
            continue
        p, valid, why, area, nrm, uax = gridlib.points(g, sim, geometry, mesh, closure, axes=True)
        gcfg = dataclasses.replace(cfg, rcv_radius=gridlib.receiver_radius(g))
        t0 = time.time()

        def cb(frac, stage, _k=k):
            emit_fn(stage="grid %s, %s: %s" % (g["name"], s.name, stage),
                    progress=(_k + float(frac)) / len(work))

        dist = meshcheck.distance_to_surfaces(p[valid], mesh[0][mesh[1]])
        res = grid_metrics(scene, s, p[valid], gcfg, n_rays=n_rays, speech_effort=effort,
                           noise_db=noise, progress=cb, sti_mode=sti_mode,
                           rcv_radii=np.clip(dist, 0.1, gcfg.rcv_radius))
        arrays = {}
        for key in grid_params():
            a = np.full((len(p),) + res[key].shape[1:], np.nan)
            a[valid] = res[key]
            arrays[key] = a
        np.savez(os.path.join(out_dir, "grids", "%s__%s.npz" % (g["id"], s.name)), points=p,
                 valid=valid, area_m2=area, normals=nrm, u_axes=uax, **arrays)
        with open(os.path.join(out_dir, "grids", "%s__%s_reasons.json" % (g["id"], s.name)),
                  "w") as fh:
            json.dump({str(k): v for k, v in why.items()}, fh)
        out.append({"grid_id": g["id"], "source_id": s.name, "n_points": int(len(p)),
                    "n_valid": int(valid.sum()), "n_rays": n_rays,
                    "rcv_radius_m": gcfg.rcv_radius, "duration_s": round(time.time() - t0, 1)})
        if ck is not None:
            ck.grid_done("%s__%s" % (g["id"], s.name), out[-1])
    by = {}
    for x in out:
        by.setdefault(x["grid_id"], []).append(x)
    return [{"grid_id": gid, "sources": v} for gid, v in by.items()]


def fingerprint(sim, man):
    """Hash of everything a result depends on: a checkpoint is reused only for the same
    model, materials, settings, sources, receivers and grids."""
    import hashlib
    key = {"geometry_id": sim.get("geometry_id"), "manifest": man, "sources": sim["sources"],
           "receivers": sim["receivers"], "grids": sim.get("receiver_grids", []),
           "settings": sim.get("settings", {})}
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


class Checkpoint:
    """Per-source progress of a run in its .tmp results folder, so a run interrupted by
    a server stop resumes after its finished sources (and grids). A folder with another
    fingerprint, or none, is wiped."""

    def __init__(self, tmp, fp):
        self.path = os.path.join(tmp, "checkpoint.json")
        self.data = None
        try:
            with open(self.path) as fh:
                d = json.load(fh)
            if d.get("fingerprint") == fp:
                self.data = d
        except (OSError, ValueError):
            pass
        if self.data is None:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(os.path.join(tmp, "irs"))
            self.data = {"fingerprint": fp, "sources": {}, "grids": {}, "fc_used": None,
                         "engine_used": None, "wave_failed": []}
        else:
            print("[Auralis] resuming an interrupted run: %d source(s) and %d grid run(s) "
                  "kept from it." % (len(self.data["sources"]), len(self.data["grids"])),
                  flush=True)

    def _save(self):
        part = self.path + ".part"
        with open(part, "w") as fh:
            json.dump(self.data, fh)
        os.replace(part, self.path)

    def source_done(self, sid, pairs, fc_used, engine_used, wave_failed):
        self.data["sources"][sid] = pairs
        self.data["fc_used"], self.data["engine_used"] = fc_used, engine_used
        self.data["wave_failed"].extend(wave_failed)
        self._save()

    def grid_done(self, key, entry):
        self.data["grids"][key] = entry
        self._save()


def grid_params():
    from auralis.engine.grid import PARAMS, SINGLE
    return PARAMS + SINGLE


def measure_pair(scene, cfg, s, r, low, radius, eq, label, settings, tmp, progress=None):
    """Bakes one pair, saves its responses in tmp/irs and measures them. Returns
    (pair entry, peak of the binaural IR, engine used). Runs in the runner, or in a
    worker of PairPool."""
    t0 = time.time()
    # no precomputed wave band: geometrical solver only (bake would otherwise
    # run its own FDTD pass, the one that just failed)
    res = bake_pair(scene, s, r, cfg, low, rcv_radius=radius,
                    own_wave_pass=False, progress=progress)
    if eq:                                  # per-octave source EQ (sourceeq)
        sourceeq.apply_to_result(res, eq)
    ir = np.asarray(res.ir, dtype=np.float32)
    peak = float(np.abs(ir).max())
    np.save(os.path.join(tmp, "irs", "%s__%s.npy" % (s.name, r.name)), ir)
    if res.ambi is not None:
        # the engine synthesises at least order 2: a lower order is its first channels
        n_ch = simlib.ambi_channels(simlib.ambisonic_order(settings))
        np.save(os.path.join(tmp, "irs", "%s__%s_ambi.npy" % (s.name, r.name)),
                np.asarray(res.ambi[:, :n_ch], dtype=np.float32))
    if res.omni_parts is not None and not res.metrics.get("wave_only"):
        for part in ("geo", "wave"):
            np.save(os.path.join(tmp, "irs", "%s__%s_omni_%s.npy" % (s.name, r.name, part)),
                    np.asarray(res.omni_parts[part], dtype=np.float32))
    # ISO 3382 parameters on the omnidirectional IR (ambisonic W): the mean of
    # the two ears is not a pressure (up to 10 % on T30, 2 dB on C80)
    met = pair_parameters(res, settings, s, r)
    short = short_decay_bands(met)
    if short:
        print("[Auralis] WARNING: %s -> %s: the IR ends before a 45 dB decay in the %s "
              "band(s): T30 is unreliable there; lengthen the IR (Advanced: IR length "
              "or decay criterion)." % (label, r.name, ", ".join(short)), flush=True)
    entry = {"source_id": s.name, "receiver_id": r.name, "metrics": met,
             "timings": {"total_s": round(time.time() - t0, 2)}}
    return entry, peak, res.engine_used


_WORKER = {}


def _pair_worker_init(payload):
    try:                                    # Linux: a worker dies with its runner (cancel)
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))
    except Exception:
        pass
    _WORKER.update(zip(("scene", "cfg", "settings", "tmp"), pickle.loads(payload)))


def _pair_worker_run(s, r, low, radius, eq, label):
    w = _WORKER
    return measure_pair(w["scene"], w["cfg"], s, r, low, radius, eq, label, w["settings"],
                        w["tmp"])


def pair_workers(n_pairs, cfg):
    """Number of worker processes for the pairs.

    The geometrical part of a pair is mostly CPU work (the synthesis of its responses:
    ~85 % of a pair in a concert hall, the GPU tracer ~10 %), so pairs run side by side.
    Each worker opens its own CUDA context for the tracer (6 of them and an FDTD run
    share a laptop GPU). AURALIS_PAIR_WORKERS sets the count (1 = all pairs in the
    runner). Without it: workers only with the GPU tracer (the CPU tracer already uses
    every core), at most 6 and a third of the cores."""
    env = os.environ.get("AURALIS_PAIR_WORKERS", "").strip()
    if env:
        return max(1, min(int(env), n_pairs))
    if cfg.engine not in ("auto", "gpu") or os.environ.get("AURALIS_GPU", "1") == "0" \
            or not gpu_available():
        return 1
    return max(1, min(6, (os.cpu_count() or 1) // 3, n_pairs))


class PairPool:
    """Pairs baked in worker processes. Each worker receives the runner's scene once
    (pickled: rebuilding it there would redo the material inference, 10 s for a hall).
    Each pair is a fixed function of its inputs (seeded noise): the same responses as
    in the runner, bit for bit with the CPU tracer. The GPU tracer differs by ~1e-10
    from one run to the next anyway (float atomics)."""

    def __init__(self, n, scene, cfg, settings, tmp):
        payload = pickle.dumps((scene, cfg, settings, tmp), protocol=pickle.HIGHEST_PROTOCOL)
        self.ex = ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"),
                                      initializer=_pair_worker_init, initargs=(payload,))
        self.futs = {}

    def submit(self, tag, *args):
        self.futs[self.ex.submit(_pair_worker_run, *args)] = tag

    def finished(self, block):
        """(tag, result) of the pairs done so far; block = wait for at least one."""
        if not self.futs:
            return []
        done, _ = wait(list(self.futs), timeout=None if block else 0,
                       return_when=FIRST_COMPLETED)
        return [(self.futs.pop(f), f.result()) for f in done]

    def close(self):
        self.ex.shutdown(wait=True, cancel_futures=True)


def run(store_root, mid):
    """Run simulation `mid` and write its results.

    Command line: python -m webapp.server.runner <store_root> <simulation_id>
    """
    store = Store(store_root)
    sim = store.get_simulation(mid)
    geometry = store.get_geometry(sim["geometry_id"])
    mesh = store.load_mesh(sim["geometry_id"])
    library = Library(os.path.join(store.root, "materials_custom.json"))
    check = simlib.validate(sim, geometry, mesh, library, store.load_closure(sim["geometry_id"]))
    if not check["ok_to_run"]:
        raise ValueError("not runnable: " + "; ".join(check["blocking"]))
    open_scene = simlib.is_open_scene(sim["settings"], geometry)
    man = simlib.build_manifest(sim, mesh, library, open_scene)
    scene = build_scene(man, "")
    cfg = build_config(man)
    if open_scene and cfg.fdtd and sim["settings"].get("conformal", True):
        print("[Auralis] open scene: ANISOTROPIC conformal correction (cut layer + tangential "
              "apertures). The default correction degrades open scenes with sharp edges.",
              flush=True)
    est = None
    if cfg.fdtd:
        # before choose_engine: the GPU choice sets CUDA_VISIBLE_DEVICES, read when the
        # process opens its CUDA context
        try:
            est = simlib.estimate_runtime(sim, geometry, mesh, library, gpu=cfg.engine != "native",
                                          root=store.root,
                                          gpus=os.environ.get("AURALIS_APP_GPUS", "auto"))
        except Exception as exc:
            print("[Auralis] WARNING: run estimate failed (%s: %s): one GPU, default progress "
                  "pace." % (type(exc).__name__, exc), flush=True)
        if est is not None:
            apply_gpu_plan(est)
    choose_engine(cfg)

    tmp = store.results_dir(mid) + ".tmp"
    ck = Checkpoint(tmp, fingerprint(sim, man))
    srcs = [source_def(s, store.root) for s in sim["sources"]]
    eqs = {s["id"]: sourceeq.clean_eq(s.get("eq_db")) for s in sim["sources"]}
    rcvs = [receiver_def(r) for r in sim["receivers"]]
    radii = receiver_radii(rcvs, mesh, cfg.rcv_radius)
    n_s, n_r = len(srcs), len(rcvs)
    prog = {s.name: 0.0 for s in srcs}
    pairs, fc_used, engine_used, peak = [], ck.data["fc_used"], ck.data["engine_used"], 0.0
    wave_failed = list(ck.data["wave_failed"])
    t_start = time.time()

    pair_share = 0.5 if sim.get("receiver_grids") and n_r else (1.0 if n_r else 0.0)
    wave_estimate_s, wave_total_s, fc_guess = 60.0, 60.0, None
    if est is not None:
        wave_estimate_s = max(5.0, est["wave_s"] / max(n_s, 1))
        wave_total_s = max(5.0, est["wave_s"])
        fc_guess = est.get("transition_hz")

    def report(stage):
        emit(stage=stage, progress=pair_share * sum(prog.values()) / n_s, sources=prog)

    results, shares, left, engines = {}, {}, {}, []

    def pair_finished(sid, label, entry, pk, eng):
        nonlocal peak, engine_used
        results[(sid, entry["receiver_id"])] = entry
        peak, engine_used = max(peak, pk), eng
        engines.append(eng)
        left[sid] -= 1
        prog[sid] = shares[sid] + (1 - shares[sid]) * (n_r - left[sid]) / n_r
        report("%s - done %d/%d" % (label, n_r - left[sid], n_r))
        if not left[sid]:
            ck.source_done(sid, [results[(sid, r.name)] for r in rcvs], fc_used, engine_used,
                           [w for w in wave_failed if w["source_id"] == sid])

    def run_sources(sources, pool):
        """Wave band of each source in the runner (GPU), then its pairs: in the
        runner, or handed to the pool while the next source's wave band runs."""
        nonlocal fc_used, peak
        for s in sources:
            label = next(x["name"] for x in sim["sources"] if x["id"] == s.name)
            if s.name in ck.data["sources"]:           # finished before the server stopped
                for e in ck.data["sources"][s.name]:
                    results[(s.name, e["receiver_id"])] = e
                for r in rcvs:
                    peak = max(peak, float(np.abs(np.load(os.path.join(
                        tmp, "irs", "%s__%s.npy" % (s.name, r.name)))).max()))
                prog[s.name] = 1.0
                report("%s - kept from the interrupted run" % label)
                continue
            low, share = {}, 0.0
            if cfg.fdtd:
                share = 0.5
                if s.name in ensemble:                 # the reciprocal pass of the ensemble
                    low, err = ensemble[s.name]
                else:
                    report("wave band (FDTD) - %s" % label)
                    runs = simlib.wave_runs(next(x for x in sim["sources"] if x["id"] == s.name),
                                            store.root, fc_guess) if fc_guess else 1
                    ticker = WaveTicker(wave_estimate_s, lambda f, kind, _l=label, _n=s.name: (
                        prog.__setitem__(_n, share * f),
                        report("wave band (FDTD) - %s (%s)"
                               % (_l, "building the grid" if kind == "building"
                                  else "%d%%" % round(100 * f)))), runs=runs)
                    try:
                        low, err = source_low_bands(scene, s, rcvs, cfg, fallback=True)
                    finally:
                        ticker.stop()
                if err:                                # watchdog: unstable boundary mode
                    print("[Auralis] WARNING: wave band FAILED for %s (%s): this source uses the "
                          "geometrical solver only." % (label, err), flush=True)
                    wave_failed.append({"source_id": s.name, "error": err})
                for _nm, (_ir, _finfo, fc) in low.items():
                    fc_used = float(fc)
                missing = [r.name for r in rcvs if r.name not in low]
                if missing and low:
                    print("[Auralis] WARNING: wave band failed for %s -> %s: those pairs use "
                          "the geometrical solver only." % (label, ", ".join(missing)), flush=True)
                prog[s.name] = share
            shares[s.name], left[s.name] = share, n_r
            for k, r in enumerate(rcvs):
                lr = {r.name: low[r.name]} if r.name in low else {}
                if pool is not None:
                    pool.submit((s.name, label), s, r, lr, radii[r.name], eqs.get(s.name), label)
                    for tag, out in pool.finished(block=False):
                        pair_finished(*tag, *out)
                    continue

                def cb(frac, stage, _k=k):
                    prog[s.name] = share + (1 - share) * (_k + float(frac)) / n_r
                    report("%s - %s" % (label, stage))
                pair_finished(s.name, label, *measure_pair(scene, cfg, s, r, lr, radii[r.name],
                                                           eqs.get(s.name), label,
                                                           sim["settings"], tmp, cb))

    ensemble = {}
    todo_src = [s for s in srcs if s.name not in ck.data["sources"]]
    if cfg.fdtd and rcvs and todo_src:
        plan = wave_plan(scene, todo_src, rcvs, cfg)
        if plan["path"] == "reciprocal":
            # many sources, few listeners: one run per ear probe instead of one or two per
            # source; every source's wave band is ready before its pairs
            names = [s.name for s in todo_src]
            ticker = WaveTicker(wave_total_s, lambda f, kind: (
                [prog.__setitem__(n, 0.5 * f) for n in names],
                report("wave band (FDTD) by reciprocity, %d runs for %d sources (%s)"
                       % (plan["reciprocal"], len(names), "building the grid"
                          if kind == "building" else "%d%%" % round(100 * f)))),
                runs=plan["reciprocal"])
            try:
                ensemble = ensemble_low_bands(scene, todo_src, rcvs, cfg, fallback=True,
                                              domain_sources=srcs)
            finally:
                ticker.stop()

    todo = len(todo_src) * n_r
    n_workers = pair_workers(todo, cfg) if todo > 1 else 1
    pool = PairPool(n_workers, scene, cfg, sim["settings"], tmp) if n_workers > 1 else None
    if pool is not None:
        print("[Auralis] %d pairs on %d worker processes (AURALIS_PAIR_WORKERS=1: one at a "
              "time in the runner)." % (todo, n_workers), flush=True)
    try:
        run_sources(srcs if rcvs else [], pool)
        while pool is not None and pool.futs:
            for tag, out in pool.finished(block=True):
                pair_finished(*tag, *out)
    finally:
        if pool is not None:
            pool.close()
    pairs = [results[(s.name, r.name)] for s in srcs for r in rcvs]
    if len(set(engines)) > 1:
        print("[Auralis] WARNING: the pairs did not all use the same engine (%s): a worker "
              "fell back from the GPU." % ", ".join("%s x%d" % (e, engines.count(e))
                                                     for e in sorted(set(engines))),
              flush=True)

    def grid_emit(stage, progress):
        emit(stage=stage, progress=pair_share + (1.0 - pair_share) * progress)

    grid_meta = run_grids(sim, geometry, mesh, store.load_closure(sim["geometry_id"]), scene, cfg,
                          srcs, tmp, grid_emit, ck)

    meta = {"bands_hz": [125, 250, 500, 1000, 2000, 4000, 8000], "fs": int(cfg.fs),
            "metrics_ir": "omni" if cfg.ambisonic_order > 0 else "binaural mean",
            "ambisonic_order": simlib.ambisonic_order(sim["settings"]),
            "transition_hz": fc_used, "engine_used": engine_used,
            "ir_scale": (0.9 / peak) if peak > 0 else 1.0,
            "settings": sim["settings"], "pairs": pairs, "grids": grid_meta,
            # the levels hold these gains: a later gain edit is compared with them
            "source_gains_db": {s["id"]: float(s.get("gain_db", 0.0)) for s in sim["sources"]},
            "wave_failed": wave_failed,
            # the EQ each source had for this run (the results page shows it)
            "source_eq": eqs,
            "duration_s": round(time.time() - t_start, 1)}
    with open(os.path.join(tmp, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    if os.path.exists(ck.path):
        os.remove(ck.path)
    final = store.results_dir(mid)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    emit(stage="done", progress=1.0, sources={s.name: 1.0 for s in srcs},
         engine_used=engine_used, duration_s=meta["duration_s"])


if __name__ == "__main__":
    try:
        run(sys.argv[1], sys.argv[2])
    except Exception as exc:
        traceback.print_exc()
        emit(error="%s: %s" % (type(exc).__name__, exc))
        sys.exit(1)
