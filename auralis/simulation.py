# -*- coding: utf-8 -*-
"""Sources, receivers and simulations of the public API, run with the app's modes."""
from __future__ import annotations

import dataclasses
import os
import time

import numpy as np

from .room import Material, Room, _load_manifest

DEFAULT_STORE = os.path.join(os.path.expanduser("~"), "AuralisProjects")
ADVANCED_ONLY = ("ism_order", "n_rays", "rbs_scattering", "waterhouse", "weather", "solvers",
                 "stop_decay_db")
HEAD_FILES = {"fabian": os.path.join("data_hrtf", "fabian", "fabian_measured_hato0.npz")}


def _vec3(v, what):
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError("%s: three finite coordinates (x, y, z) in metres" % what)
    return a


def _axis(forward, azimuth_deg, elevation_deg, what):
    from .engine.presets import direction
    if forward is not None and (azimuth_deg is not None or elevation_deg is not None):
        raise ValueError("%s: give forward or azimuth/elevation, not both" % what)
    if forward is None:
        return direction(azimuth_deg or 0.0, elevation_deg or 0.0)
    f = _vec3(forward, what + " forward")
    n = float(np.linalg.norm(f))
    if n <= 0:
        raise ValueError("%s: forward must not be zero" % what)
    return f / n


class Source:
    """A point source.

    position: (x, y, z) in metres. name: shown in the results (default S1, S2 ...).
    directivity: None or "omni", a preset name (auralis.engine.DIRECTIVITY_NAMES) or an
    auralis.engine.Directivity. forward: front axis, or azimuth_deg / elevation_deg (degrees,
    azimuth counter-clockwise from +X); default +X, as in the app. gain_db: level offset in dB.
    spl_1m: level at 1 m on axis in dB SPL (sets SPL, not G)."""

    def __init__(self, position, name=None, directivity=None, forward=None, gain_db=0.0,
                 spl_1m=94.0, azimuth_deg=None, elevation_deg=None, position_low=None):
        self.position = _vec3(position, "source position")
        self.name = None if name is None else str(name)
        if isinstance(directivity, str) and directivity != "omni":
            from .engine.directivity import get_directivity
            get_directivity(directivity)                  # raises on an unknown preset
        self.directivity = None if directivity == "omni" else directivity
        self.forward = _axis(forward, azimuth_deg, elevation_deg, "source")
        self.gain_db = float(gain_db)
        self.spl_1m = float(spl_1m)
        self.position_low = None if position_low is None else _vec3(position_low, "position_low")
        self.id = None
        self._def = None              # an engine SourceDef given as is (web-app simulations)
        self._eq = None               # per-octave EQ of a web-app source (dB)

    def __repr__(self):
        return "Source(%r, %s)" % (self.name, np.round(self.position, 3).tolist())

    def engine_def(self):
        """The engine's SourceDef of this source."""
        from .engine.pipeline import SourceDef
        if self._def is not None:
            return self._def
        return SourceDef(name=self.id or self.name, position=self.position.copy(),
                         gain_db=self.gain_db, position_low=self.position_low,
                         spl_1m=self.spl_1m, directivity=self.directivity,
                         forward=self.forward.copy())


class Receiver:
    """A listener: binaural, ambisonic and omni responses at one point.

    position: (x, y, z) in metres. name: default R1, R2 ... forward: look direction, or
    azimuth_deg / elevation_deg; default +X, as in the app. head: "model" (spherical head
    model), "fabian" (measured, when installed) or the path of a head .npz; None takes the
    simulation's head."""

    def __init__(self, position, name=None, forward=None, head=None, azimuth_deg=None,
                 elevation_deg=None):
        self.position = _vec3(position, "receiver position")
        self.name = None if name is None else str(name)
        self.forward = _axis(forward, azimuth_deg, elevation_deg, "receiver")
        self.head = head
        self.id = None
        self._def = None

    def __repr__(self):
        return "Receiver(%r, %s)" % (self.name, np.round(self.position, 3).tolist())

    def engine_def(self):
        """The engine's ReceiverDef of this receiver (up = +Z, or +X when looking up or down)."""
        from .engine.pipeline import ReceiverDef
        if self._def is not None:
            return self._def
        fwd = self.forward
        up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        return ReceiverDef(name=self.id or self.name, position=self.position.copy(),
                           forward=fwd.copy(), up=up)


def head_path(head):
    """Measured head file (.npz) of a head: '' for the model head."""
    if head in (None, "", "model"):
        return ""
    if os.path.isfile(str(head)):
        return os.path.abspath(str(head))
    if head in HEAD_FILES:
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = os.path.join(repo, HEAD_FILES[head])
        if os.path.exists(p):
            return p
        raise ValueError("the %s head is not installed: %s (see data_hrtf/README.md)" % (head, p))
    raise ValueError("head %r: 'model', %s or the path of a head .npz"
                     % (head, ", ".join("'%s'" % k for k in HEAD_FILES)))


def _named(items, cls, prefix):
    out = []
    for k, x in enumerate(items or []):
        if not isinstance(x, cls):
            x = cls(x)
        if x.name is None:
            x.name = "%s%d" % (prefix, k + 1)
        if x.id is None:
            x.id = x.name
        out.append(x)
    names = [x.name for x in out]
    if len(set(names)) != len(names):
        raise ValueError("%s names must be unique: %s" % (cls.__name__.lower(), names))
    return out


def _bake_fields():
    from .engine.pipeline import BakeConfig
    return {f.name for f in dataclasses.fields(BakeConfig)}


def _apply_overrides(cfg, overrides):
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError("%s: unknown BakeConfig field" % key)
        cur = getattr(cfg, key)
        setattr(cfg, key, type(cur)(val) if cur is not None and val is not None
                and not isinstance(cur, (tuple, dict)) else val)
    return cfg


def _choose_engine(cfg):
    """No usable GPU: the native CPU engine, said once (the app's rule, without waiting)."""
    from .engine.native import find_gpu_library
    from .engine.pipeline import gpu_available
    if cfg.engine not in ("auto", "gpu") or gpu_available():
        return
    slow = " (wave solver: much slower)" if cfg.fdtd else ""
    if os.environ.get("AURALIS_GPU", "1") == "0" or find_gpu_library() is None:
        # no GPU on this machine, or disabled on purpose: nothing was refused
        print("[Auralis] no GPU: running on the CPU%s." % slow, flush=True)
    else:
        print("[Auralis] WARNING: the GPU refuses CUDA contexts: running on the CPU%s." % slow,
              flush=True)
    cfg.engine = "native"


class Simulation:
    """A simulation: a room, sources, receivers and settings, run pair by pair.

    mode: "survey" (geometrical solver only), "default" (hybrid: wave solver below an
    automatic transition, image sources and rays above) or "advanced" (every setting as
    given), exactly as in the web app. transition_hz (Hz) and ir_length (s): advanced mode.
    temperature_c (C) and humidity_percent (%): the air. open_scene: None decides from the
    mesh (not closed = open). ambisonic_order: 1-5 for the saved ambisonic responses. head:
    the default head of the receivers. pairs: [(source name, receiver name), ...] to run only
    those (default: every pair).

    Other keywords: an app setting (ism_order, n_rays, solvers, conformal, diffraction,
    rbs_scattering, waterhouse, weather, spherical_reflection, speech_effort,
    background_noise, stop_decay_db) with the app's meaning; or any other
    auralis.engine.BakeConfig field, which overrides what the mode chose (for example seed,
    engine, fdtd_max_cells). `engine` is a dict of such overrides that always wins, also for
    the names an app setting shares (for example engine={"n_rays": 5000} in survey mode)."""

    def __init__(self, room, sources, receivers, mode="default", transition_hz=None,
                 ir_length=None, temperature_c=20.0, humidity_percent=50.0, open_scene=None,
                 ambisonic_order=2, head="model", pairs=None, engine=None, **settings):
        from .engine import presets
        if not isinstance(room, Room):
            raise TypeError("room must be an auralis.Room")
        if mode not in presets.MODES:
            raise ValueError("mode must be one of %s" % ", ".join(presets.MODES))
        if mode != "advanced" and (transition_hz or ir_length):
            raise ValueError("transition_hz and ir_length are advanced settings: "
                             "use mode='advanced'")
        self.room = room
        self.sources = _named(sources, Source, "S")
        self.receivers = _named(receivers, Receiver, "R")
        st = presets.default_settings()
        st.update(mode=mode, transition_hz=transition_hz, ir_length_s=ir_length,
                  temperature_c=float(temperature_c), humidity_percent=float(humidity_percent),
                  ambisonic_order=ambisonic_order, head=head)
        presets.ambisonic_order(st)
        app_keys = set(st) | {"spherical_reflection"}
        fields = _bake_fields()
        overrides = {}
        for k, v in settings.items():
            if k in app_keys:
                st[k] = v
                if k in ADVANCED_ONLY and mode != "advanced":
                    print("[Auralis] WARNING: %s is an advanced setting: ignored in %s mode, as "
                          "in the app (mode='advanced', or engine={'%s': ...} to force it)."
                          % (k, mode, k), flush=True)
            elif k in fields:
                overrides[k] = v
            else:
                raise TypeError("unknown setting '%s' (an app setting or a BakeConfig field)" % k)
        for k in engine or {}:
            if k not in fields:
                raise ValueError("engine.%s: unknown BakeConfig field" % k)
        overrides.update(engine or {})
        self.settings = st
        self.engine_overrides = overrides
        self.open_scene = open_scene
        self.head = head
        head_path(head)
        names = {(s.name, r.name) for s in self.sources for r in self.receivers}
        if pairs is not None:
            pairs = [(str(a), str(b)) for a, b in pairs]
            bad = [p for p in pairs if p not in names]
            if bad:
                raise ValueError("pairs %s name no source and receiver of this simulation" % bad)
        self.pairs = pairs
        self._raw = None          # an engine manifest's own settings (from_manifest, no mode)
        self._app = None          # a web-app simulation (from_app)

    def __repr__(self):
        return "Simulation(%r, mode=%r, %d sources, %d receivers)" % (
            self.room.name, self.mode, len(self.sources), len(self.receivers))

    @property
    def mode(self):
        """survey, default, advanced, or "manifest" (an engine manifest's own settings)."""
        return "manifest" if self._raw is not None else self.settings["mode"]

    # -- construction from files ---------------------------------------------
    @classmethod
    def from_manifest(cls, manifest, mode=None, base_dir=None, **kwargs):
        """A simulation from an engine manifest (JSON path or dict; see the manifest docs).

        Pairs come from "pairs" (positions, with labels "SRC-RCV"), or from "sources" and
        "receivers" lists. Without `mode` the manifest's own engine settings run as they are
        (the benchmark's rule); with a mode, the app's settings of that mode run, with the
        manifest's air (temperature_c, humidity_percent) and, in advanced mode, its duration."""
        man, base = _load_manifest(manifest, base_dir)
        room = Room.from_manifest(man, base)
        srcs, rcvs, pairs = _manifest_points(man, base)
        pairs = kwargs.pop("pairs", pairs)
        eng = dict(man.get("engine", {}))
        if mode is None and man.get("settings"):
            mode = man["settings"].get("mode")
            kwargs = dict({k: v for k, v in man["settings"].items() if k != "mode"}, **kwargs)
        if mode is None:
            sim = cls(room, srcs, rcvs, mode="survey", pairs=pairs, **kwargs)
            sim._raw = {"engine": eng, "fs": int(man.get("fs", 48000)),
                        "duration": man.get("duration"), "name": man.get("name", room.name)}
            return sim
        air = {k: eng.pop(k) for k in ("temperature_c", "humidity_percent") if k in eng}
        if mode == "advanced" and man.get("duration") and "ir_length" not in kwargs:
            kwargs["ir_length"] = float(man["duration"])
        if eng:
            print("[Auralis] mode '%s': the manifest's engine settings %s are not used (the "
                  "mode sets them)." % (mode, ", ".join(sorted(eng))), flush=True)
        return cls(room, srcs, rcvs, mode=mode, pairs=pairs, **dict(air, **kwargs))

    @classmethod
    def from_app(cls, simulation_id, store=None):
        """The simulation `simulation_id` of the web app's project store: the same manifest,
        sources, receivers and settings the app runs. store: the store folder (default
        $AURALIS_PROJECTS or ~/AuralisProjects). Needs the webapp package of a source checkout."""
        app = _app_modules()
        root = _store_root(store)
        st = app["store"].Store(root)
        try:
            m = st.get_simulation(simulation_id)
        except KeyError:
            raise ValueError("no simulation '%s' in the store %s" % (simulation_id, root))
        gid = m["geometry_id"]
        geometry, mesh = st.get_geometry(gid), st.load_mesh(gid)
        library = app["library"].Library(os.path.join(st.root, "materials_custom.json"))
        simlib = app["sim"]
        check = simlib.validate(m, geometry, mesh, library, st.load_closure(gid))
        if not check["ok_to_run"]:
            raise ValueError("not runnable: " + "; ".join(check["blocking"]))
        open_scene = simlib.is_open_scene(m["settings"], geometry)
        man = simlib.build_manifest(m, mesh, library, open_scene)
        verts, faces, face_layer, _closed, names = mesh
        mats = {n: Material.from_entry(library.get(m["layers"][n]["material_id"])) for n in names}
        room = Room(verts, faces, face_layer, names, mats, name=m.get("name", simulation_id))
        runner = app["runner"]
        srcs, rcvs = [], []
        for s in m["sources"]:
            src = Source(s["position"], name=s.get("name") or s["id"])
            src.id, src._def = s["id"], runner.source_def(s, st.root)
            src._eq = app["sourceeq"].clean_eq(s.get("eq_db"))
            srcs.append(src)
        for r in m["receivers"]:
            rcv = Receiver(r["position"], name=r.get("name") or r["id"])
            rcv.id, rcv._def = r["id"], runner.receiver_def(r)
            rcvs.append(rcv)
        if len({x.name for x in srcs}) < len(srcs):
            for x in srcs:
                x.name = x.id
        if len({x.name for x in rcvs}) < len(rcvs):
            for x in rcvs:
                x.name = x.id
        sim = cls.__new__(cls)
        sim.room, sim.sources, sim.receivers = room, srcs, rcvs
        sim.settings = dict(m["settings"])
        sim.engine_overrides, sim.open_scene, sim.head = {}, open_scene, m["settings"].get("head")
        sim.pairs, sim._raw = None, None
        sim._app = {"store": st, "simulation": m, "geometry": geometry, "mesh": mesh,
                    "library": library, "manifest": man, "closure": st.load_closure(gid)}
        return sim

    # -- engine settings -----------------------------------------------------
    def _open(self):
        if self._app is not None:
            return bool(self.open_scene)
        if self.open_scene is None:
            is_open = not self.room.is_closed
            if is_open and not getattr(self, "_open_noted", False):
                self._open_noted = True
                print("[Auralis] the model is not closed: treated as an open scene (pass "
                      "open_scene=False to override).", flush=True)
            return is_open
        return bool(self.open_scene)

    def manifest(self):
        """The engine manifest of this simulation (auralis.engine.project format)."""
        from .engine import presets
        if self._app is not None:
            return self._app["manifest"]
        self.room.check_materials()
        room = self.room
        mats = {n: room._materials[n] for n in room.layer_names}
        if self._raw is not None:
            man = {"name": self._raw["name"], "fs": self._raw["fs"],
                   "engine": dict(self._raw["engine"]),
                   "geometry": {"triangles": room.vertices[room.faces],
                                "tri_mat": room.face_layer.astype(np.int32)},
                   "materials": {n: mats[n].manifest_entry() for n in room.layer_names}}
            if self._raw["duration"]:
                man["duration"] = float(self._raw["duration"])
            return man
        perf = None
        if any((m.physical or {}).get("type") == "perforated" for m in mats.values()):
            from .room import _perforated_builder
            perf = _perforated_builder()
        man = presets.build_manifest(room.name, self.settings, room.vertices, room.faces,
                                     room.face_layer, room.layer_names,
                                     {n: m.entry() for n, m in mats.items()}, None,
                                     self._open(), head_path(self.head), perf)
        for n, m in mats.items():
            if m._manifest is not None:
                man["materials"][n] = m.manifest_entry()
        return man

    def _config_of(self, man):
        from .engine.project import build_config
        cfg = _apply_overrides(build_config(man), self.engine_overrides)
        if self._raw is not None and int(cfg.ambisonic_order) < 1:
            print("[Auralis] ambisonic_order 0 -> 2: the parameters are measured on the omni "
                  "(ambisonic W) response.", flush=True)
            cfg.ambisonic_order = 2
        return cfg

    @property
    def config(self):
        """The auralis.engine.BakeConfig this simulation runs with (a fresh copy: changing it
        changes nothing; use engine= overrides)."""
        return self._config_of(self.manifest())

    def _pairs(self):
        if self.pairs is None:
            return [(s, r) for s in self.sources for r in self.receivers]
        want = set(self.pairs)
        return [(s, r) for s in self.sources for r in self.receivers if (s.name, r.name) in want]

    def _saved_ambi_order(self, cfg):
        from .engine import presets
        if self._raw is not None:
            return int(cfg.ambisonic_order)
        return presets.ambisonic_order(self.settings)

    # -- estimate ------------------------------------------------------------
    def estimate(self, gpu=None, gpus="auto"):
        """Rough run time and wave-solver size before a run: {"pairs_s", "wave_s", "total_s"
        (s), "transition_hz", "ir_length_s", "wave_runs" (direct, reciprocal, path),
        "memory" (cells, GPU and host GB, refusal, gpu_plan), "n_pairs"}. gpu: None = this
        machine. gpus: 'auto' or 1, 2, 4, the GPU count of the wave runs (the fewest GPUs that
        hold them, then more while they pay); AURALIS_FDTD_GPUS, when set, fixes them.

        Rough and fast (about a second): fixed unit costs times the run's size, memory from
        the mesh alone (no voxelization). The wave solver's CPU time is the least sure: it has
        come out about ten times too long. Receiver grids of an app simulation are not counted."""
        from .engine import presets
        from .engine.air import config_speed_of_sound
        from .engine.pipeline import estimate_max_time, gpu_available, low_band_setup, wave_plan
        from .engine.project import build_scene
        gpu = gpu_available() if gpu is None else bool(gpu)
        man = self.manifest()
        scene = build_scene(man, "")
        cfg = self._config_of(man)
        c = config_speed_of_sound(cfg)
        dur = float(cfg.max_time or estimate_max_time(scene, c))
        eng = {"n_rays": cfg.n_rays, "ism_order": cfg.ism_order,
               "ambisonic_order": cfg.ambisonic_order, "fdtd": cfg.fdtd,
               "wave_only": cfg.wave_only, "fdtd_order": cfg.fdtd_order,
               "fdtd_conformal_aniso": cfg.fdtd_conformal_aniso,
               "fdtd_max_cells": cfg.fdtd_max_cells}
        pairs = self._pairs()
        out = {"n_pairs": len(pairs), "pairs_s": len(pairs) * presets.pair_seconds(eng, dur, gpu),
               "wave_s": 0.0, "transition_hz": None, "ir_length_s": round(dur, 2),
               "wave_runs": None, "memory": None, "gpu": gpu}
        if cfg.fdtd and pairs:
            srcs = [s.engine_def() for s in self.sources]
            rcvs = [r.engine_def() for r in self.receivers]
            c, duration, fc = low_band_setup(scene, cfg)
            plan = wave_plan(scene, srcs, rcvs, cfg)
            V = self.room.volume or float(np.prod(np.ptp(self.room.vertices, axis=0)))
            g = presets.wave_gcells(V, duration, c, fc)
            rate = presets.COST["fdtd_gcell_per_s_gpu" if gpu else "fdtd_gcell_per_s_cpu"]
            setup = presets.COST["fdtd_setup_s"]
            if plan["path"] == "reciprocal":
                wave_t = (setup, plan["reciprocal"] * g / rate)
            else:
                wave_t = (len(srcs) * setup, plan["direct"] * g / rate)
            out["transition_hz"] = round(float(fc), 1)
            out["wave_runs"] = {k: plan[k] for k in ("direct", "reciprocal", "path")}
            out["memory"] = presets.wave_memory_estimate(
                (self.room.vertices, self.room.faces), fc, c, duration, eng,
                self._open() if self._raw is None else not self.room.is_closed,
                self.room.volume, gpu, 2 * max(len(rcvs), 1), gpus=gpus, wave_time=wave_t)
            speed = 1.0
            if out["memory"].get("gpu_plan"):
                from .engine.gpuplan import split_speedup
                speed = split_speedup(out["memory"]["n_gpus"], out["memory"]["air_cells"])
            out["wave_s"] = wave_t[0] + wave_t[1] / speed
        out["pairs_s"] = round(out["pairs_s"], 1)
        out["wave_s"] = round(out["wave_s"], 1)
        out["total_s"] = round(out["pairs_s"] + out["wave_s"], 1)
        out["note"] = ("rough: from unit costs measured once on a reference %s%s"
                       % ("GPU" if gpu else "CPU",
                          "" if gpu or not out["wave_s"] else
                          "; the wave solver's CPU time has come out about ten times too long"))
        return out

    # -- run -----------------------------------------------------------------
    def run(self, progress=True, keep_bake_results=False):
        """Run every pair and return the Results.

        The wave band runs once per source for all its receivers (or once per receiver probe
        by reciprocity when that takes fewer runs), then each pair is baked and measured as
        in the app. progress: True prints the stages, False is quiet, a callable gets
        (fraction 0-1, stage text). keep_bake_results keeps each pair's BakeResult
        (echograms, events) in PairResult.bake_result."""
        from .engine import parameters as P
        from .engine import presets
        from .engine.pipeline import (bake_pair, ensemble_low_bands, source_low_bands,
                                      wave_plan)
        from .engine.project import build_scene
        from .results import PairResult, Results
        t_start = time.time()
        report = _reporter(progress)
        man = self.manifest()
        scene = build_scene(man, "")
        cfg = self._config_of(man)
        if self._raw is None and cfg.fdtd and cfg.fdtd_conformal_aniso:
            print("[Auralis] open scene: ANISOTROPIC conformal correction (cut layer + "
                  "tangential apertures).", flush=True)
        _choose_engine(cfg)
        todo = self._pairs()
        if not todo:
            raise ValueError("no pair to run: add sources and receivers")
        src_of = {s.id: s for s in self.sources}
        rcv_of = {r.id: r for r in self.receivers}
        sdefs = [s.engine_def() for s in self.sources]
        rdefs = [r.engine_def() for r in self.receivers]
        radii = presets.receiver_radii(rdefs, self.room.triangles, cfg.rcv_radius)
        groups = {}
        for r, rd in zip(self.receivers, rdefs):
            path = (cfg.hrtf_path if (self._app is not None or self._raw is not None
                                      or r.head is None) else head_path(r.head))
            groups.setdefault(path, []).append(rd)
        n_ch = presets.ambi_channels(self._saved_ambi_order(cfg))
        want = {(s.id, r.id) for s, r in todo}
        results, wave_failed, fc_used, engines = {}, [], None, []
        n_done, n_all = 0, len(todo)
        for path, g_rcvs in groups.items():
            gcfg = cfg if path == cfg.hrtf_path else dataclasses.replace(cfg, hrtf_path=path)
            ensemble = {}
            if gcfg.fdtd:
                plan = wave_plan(scene, sdefs, g_rcvs, gcfg)
                if plan["path"] == "reciprocal":
                    report(n_done / n_all, "wave band (FDTD) by reciprocity, %d runs for %d "
                           "sources" % (plan["reciprocal"], len(sdefs)))
                    ensemble = ensemble_low_bands(scene, sdefs, g_rcvs, gcfg, fallback=True,
                                                  domain_sources=sdefs)
            for sd in sdefs:
                s = src_of[sd.name]
                rcvs = [rd for rd in g_rcvs if (sd.name, rd.name) in want]
                if not rcvs:
                    continue
                low, err = {}, None
                if gcfg.fdtd:
                    if sd.name in ensemble:
                        low, err = ensemble[sd.name]
                    else:
                        report(n_done / n_all, "wave band (FDTD) - %s" % s.name)
                        low, err = source_low_bands(scene, sd, rcvs, gcfg, fallback=True)
                    if err:
                        print("[Auralis] WARNING: wave band FAILED for %s (%s): this source "
                              "uses the geometrical solver only." % (s.name, err), flush=True)
                        wave_failed.append({"source": s.name, "error": err})
                    for _nm, (_ir, _finfo, fc) in low.items():
                        fc_used = float(fc)
                    missing = [rcv_of[rd.name].name for rd in rcvs if rd.name not in low]
                    if missing and low:
                        print("[Auralis] WARNING: wave band failed for %s -> %s: those pairs "
                              "use the geometrical solver only." % (s.name, ", ".join(missing)),
                              flush=True)
                for rd in rcvs:
                    r = rcv_of[rd.name]
                    lr = {rd.name: low[rd.name]} if rd.name in low else {}

                    def cb(frac, stage, _k=n_done, _l="%s -> %s" % (s.name, r.name)):
                        report((_k + float(frac)) / n_all, "%s: %s" % (_l, stage))
                    res = bake_pair(scene, sd, rd, gcfg, lr, rcv_radius=radii[rd.name],
                                    own_wave_pass=False, progress=cb)
                    if s._eq:
                        _app_modules()["sourceeq"].apply_to_result(res, s._eq)
                    met = P.pair_parameters(res, self.settings, sd, rd)
                    short = P.short_decay_bands(met)
                    if short:
                        print("[Auralis] WARNING: %s -> %s: the IR ends before a 45 dB decay in "
                              "the %s band(s): T30 is unreliable there; lengthen the IR "
                              "(ir_length, or stop_decay_db in advanced mode)."
                              % (s.name, r.name, ", ".join(short)), flush=True)
                    parts = None
                    if res.omni_parts is not None and not res.metrics.get("wave_only"):
                        parts = {k: np.asarray(res.omni_parts[k]) for k in ("geo", "wave")}
                    results[(sd.name, rd.name)] = PairResult(
                        s.name, r.name, res.ir, res.fs, met,
                        ambisonic=None if res.ambi is None else res.ambi[:, :n_ch],
                        omni=P.omni_ir(res), solver_omni=parts,
                        transition_hz=res.stats.get("fdtd_fc") or None,
                        engine_used=res.engine_used, source_id=sd.name, receiver_id=rd.name,
                        bake_result=res if keep_bake_results else None)
                    engines.append(res.engine_used)
                    n_done += 1
                    report(n_done / n_all, "%s -> %s done (%d/%d)" % (s.name, r.name, n_done,
                                                                       n_all))
        pairs = [results[(s.id, r.id)] for s, r in todo]
        meta = {"name": self.room.name, "mode": self.mode, "fs": int(cfg.fs),
                "bands_hz": [125, 250, 500, 1000, 2000, 4000, 8000], "metrics_ir": "omni",
                "ambisonic_order": self._saved_ambi_order(cfg), "transition_hz": fc_used,
                "engine_used": engines[-1] if engines else None,
                "settings": (dict(self.settings) if self._raw is None
                             else {"engine": dict(self._raw["engine"])}),
                "wave_failed": wave_failed,
                "duration_s": round(time.time() - t_start, 1)}
        return Results(pairs, meta)

    # -- parametric study ----------------------------------------------------
    def sweep(self, *vary, progress=True, batch_positions=True, name=None):
        """Run a parametric study of this simulation and return its StudyResults: one or two
        auralis.Vary (two make a grid of every combination). See auralis.Study."""
        from .study import Study
        if len(vary) == 1 and isinstance(vary[0], (list, tuple)):
            vary = tuple(vary[0])
        return Study(self, list(vary), name=name,
                     batch_positions=batch_positions).run(progress=progress)


def _reporter(progress):
    if callable(progress):
        return progress
    if not progress:
        return lambda frac, stage: None
    last = {"stage": None}

    def show(frac, stage):
        key = stage.split(":")[0]
        if key != last["stage"] or "done" in stage:
            last["stage"] = key
            print("[Auralis] %3d%% %s" % (round(100 * min(max(frac, 0.0), 1.0)), stage),
                  flush=True)
    return show


def _manifest_points(man, base):
    """(sources, receivers, pairs) of an engine manifest."""
    if man.get("sources") or man.get("receivers"):
        srcs = [Source(**d) for d in man.get("sources", [])]
        rcvs = [Receiver(**d) for d in man.get("receivers", [])]
        pairs = None
        if man.get("pairs"):
            pairs = [(p["source"], p["receiver"]) for p in man["pairs"]]
        return srcs, rcvs, pairs
    sdef = man.get("source", {})
    dirv = None
    fwd = np.array([0.0, 0.0, -1.0])            # the engine's default front, as the benchmark
    if sdef.get("directivity_json"):
        import json
        from .engine.directivity import Directivity
        with open(os.path.join(base, sdef["directivity_json"]), encoding="utf-8") as fj:
            dj = json.load(fj)
        dirv = Directivity(np.asarray(dj["table"], dtype=float), name=dj.get("name", "measured"))
        fwd = np.asarray(sdef.get("forward", [0.0, 0.0, 1.0]), dtype=float)
    elif sdef.get("directivity"):
        dirv = sdef["directivity"]
        fwd = np.asarray(sdef.get("forward", fwd), dtype=float)
    pts = man.get("pairs", [])
    labels = [str(p.get("label", "")) for p in pts]
    split = [lab.split("-", 1) if "-" in lab else None for lab in labels]

    def unique(key, part, prefix):
        names, pos = [], []
        for p, sp in zip(pts, split):
            x = np.asarray(p[key], dtype=float)
            nm = sp[part] if sp else None
            for k, q in enumerate(pos):
                if np.allclose(q, x, atol=1e-9):
                    break
            else:
                pos.append(x)
                names.append(nm)
        ok = all(names) and len(set(names)) == len(names)
        return pos, (names if ok else ["%s%d" % (prefix, k + 1) for k in range(len(pos))])

    spos, snames = unique("source", 0, "S")
    rpos, rnames = unique("receiver", 1, "R")
    srcs = [Source(p, name=n, directivity=dirv, forward=fwd) for p, n in zip(spos, snames)]
    rcvs = [Receiver(p, name=n, forward=[0.0, 1.0, 0.0]) for p, n in zip(rpos, rnames)]

    def index(pos, x):
        return next(k for k, q in enumerate(pos) if np.allclose(q, x, atol=1e-9))
    pairs = [(snames[index(spos, np.asarray(p["source"], float))],
              rnames[index(rpos, np.asarray(p["receiver"], float))]) for p in pts]
    return srcs, rcvs, pairs


def _store_root(store):
    root = os.path.abspath(store or os.environ.get("AURALIS_PROJECTS") or DEFAULT_STORE)
    if not os.path.isdir(os.path.join(root, "simulations")):
        raise FileNotFoundError("no web-app project store at %s" % root)
    return root


def _app_modules():
    """The web app's server modules (a source checkout's webapp package), imported lazily.
    Never webapp.server.app: importing it opens the store and starts its jobs."""
    try:
        from webapp.server import library, runner, sim, sourceeq, store
    except ImportError as exc:
        raise ImportError("this needs the web app's 'webapp' package of an Auralis source "
                          "checkout on the Python path (%s)" % exc)
    return {"library": library, "runner": runner, "sim": sim, "sourceeq": sourceeq,
            "store": store}
