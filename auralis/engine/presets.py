# -*- coding: utf-8 -*-
"""Simulation modes to engine settings and manifests, shared by the app and the API."""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .bands import CENTERS

BAND63_HZ = 63.0        # nominal centre of the 63 Hz octave (same as the band63 metrics)
PERFORATED_KEYS = ("kind", "size_mm", "t_mm", "open_pct", "plenum_mm", "wool_mm", "wool_sigma",
                   "fleece_rayl")
MODES = ("survey", "default", "advanced")
AMBI_ORDERS = (1, 2, 3, 4, 5)
WEATHER_LIMITS = {"temperature_gradient": (-0.2, 0.2), "wind_speed": (0.0, 30.0),
                  "wind_toward_deg": (-360.0, 360.0)}

# unit costs measured on a laptop GPU (RTX 2000 Ada). pair_fixed_s includes the order-2
# ambisonic synthesis; each further channel costs ambi_channel_s per second of IR (measured on
# a 3.3 s IR: 0.84 s at order 2, 2.97 s at order 5)
COST = {"pair_fixed_s": 1.0, "trace_200k_gpu_s": 0.4, "trace_200k_cpu_s": 3.5,
        "ism_order2_s": 0.4, "fdtd_gcell_per_s_gpu": 2.0, "fdtd_gcell_per_s_cpu": 0.04,
        "fdtd_setup_s": 15.0, "grid_point_s": 0.15, "ambi_channel_s": 0.024}


def default_settings():
    """The settings of a new simulation (a fresh dict): survey mode, 2nd-order image sources,
    200 000 rays, 20 C and 50 % relative humidity, model head, second-order ambisonics."""
    return {"mode": "survey", "transition_hz": None, "ir_length_s": None,
            "ism_order": 2, "n_rays": 200000, "solvers": "both",
            "temperature_c": 20.0, "humidity_percent": 50.0,
            "diffraction": True, "conformal": True, "open_scene": False,
            "speech_effort": "normal", "background_noise": "none", "grid_rays": 50000,
            "stop_decay_db": None, "rbs_scattering": True, "head": "model",
            "background_recording": None, "ambisonic_order": 2, "waterhouse": None,
            "weather": None, "sti_mode": "talker"}


def direction(az_deg, el_deg):
    """Unit vector of an azimuth (degrees, counter-clockwise from +X) and an elevation
    (degrees above the horizontal plane)."""
    az, el = math.radians(float(az_deg or 0.0)), math.radians(float(el_deg or 0.0))
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def uses_wave(settings):
    """True when the settings run the wave solver (default mode, or advanced with it on)."""
    mode = settings.get("mode", "survey")
    if mode == "default":
        return True
    if mode == "advanced":
        return settings.get("solvers", "both") in ("both", "wave")
    return False


def wave_only(settings):
    """Advanced mode, wave solver only: the wave band alone, up to the transition."""
    return settings.get("mode") == "advanced" and settings.get("solvers") == "wave"


def ambisonic_order(settings):
    """Ambisonic order of the saved responses (1-5, default 2)."""
    order = settings.get("ambisonic_order", 2)
    if isinstance(order, bool) or order not in AMBI_ORDERS:
        raise ValueError("ambisonic_order must be one of %s"
                         % ", ".join(str(o) for o in AMBI_ORDERS))
    return int(order)


def ambi_channels(order):
    """Channels of an ambisonic signal of that order: (order + 1)^2."""
    return (int(order) + 1) ** 2


def clean_weather(w):
    """The Weather block of the settings, checked: None, or a dict of the engine's weather keys
    (temperature gradient in K/m, wind speed in m/s at 10 m, azimuth it blows towards)."""
    if w is None:
        return None
    if not isinstance(w, dict):
        raise ValueError("weather must be an object or null")
    bad = sorted(set(w) - set(WEATHER_LIMITS))
    if bad:
        raise ValueError("weather: unknown key(s) %s" % ", ".join(bad))
    out = {}
    for k, (lo, hi) in WEATHER_LIMITS.items():
        v = float(w.get(k, 0.0))
        if not lo <= v <= hi:
            raise ValueError("weather.%s must be within %g to %g" % (k, lo, hi))
        out[k] = v
    return out


def engine_settings(settings, open_scene=False, hrtf_path=""):
    """Settings -> (engine dict of BakeConfig fields, IR length in s or None).

    survey: geometrical solver only. default: hybrid, automatic transition. advanced: every
    setting as given. An open scene gets the ANISOTROPIC conformal correction (cut layer +
    tangential apertures). The default one degrades open scenes with sharp edges. This one is
    better on RS7 and neutral on RS6. Closed rooms keep the default (CR2 1.07 against 1.24
    JND). An open scene also gets spherical-wave reflections on its image sources: the ground
    effect of a point source, which plane-wave reflections miss by up to 10 dB. `hrtf_path` is
    the measured head (.npz), '' for the model head."""
    mode = settings.get("mode", "survey")
    if mode not in MODES:
        raise ValueError("unknown mode '%s'" % mode)
    eng = {"ism_order": int(settings.get("ism_order", 2)),
           "n_rays": int(settings.get("n_rays", 200000)),
           "temperature_c": float(settings.get("temperature_c", 20.0)),
           "humidity_percent": float(settings.get("humidity_percent", 50.0)),
           "diffraction": bool(settings.get("diffraction", True)),
           "fdtd_conformal": bool(settings.get("conformal", True)),
           "fdtd_conformal_aniso": bool(settings.get("conformal", True)) and bool(open_scene),
           "spherical_reflection": bool(settings.get("spherical_reflection", open_scene)),
           "fdtd": uses_wave(settings),
           "fdtd_fcross": 0.0,
           # never below 2: the engine draws the late noise of degrees 0-2 the same way at
           # every order from 2 up, so W and the parameters do not depend on the order chosen
           # (order 1 keeps the first 4 channels)
           "ambisonic_order": max(2, ambisonic_order(settings))}
    if hrtf_path:
        eng["hrtf_path"] = hrtf_path
    if mode == "advanced" and settings.get("transition_hz"):
        eng["fdtd_fcross"] = float(settings["transition_hz"])
    if mode == "advanced":
        # surface-size scattering and specular-share image sources (Christensen & Rindel
        # 2005): the engine default, off only on request
        eng["rbs_scattering"] = bool(settings.get("rbs_scattering", True))
        if settings.get("waterhouse") is not None:
            # the geometrical solver alone: its diffuse energy far from the walls (Waterhouse)
            eng["waterhouse"] = bool(settings["waterhouse"])
        w = clean_weather(settings.get("weather"))
        if w is not None and open_scene:
            # refraction is an outdoor effect: curved rays and the parabolic equation
            eng["weather"] = w
    if mode != "advanced":
        eng["ism_order"], eng["n_rays"] = 2, 200000
    cap = os.environ.get("AURALIS_FDTD_MAX_CELLS")
    if cap:
        # a deployment knob, not a setting: the default cap (12 M cells) suits a laptop GPU; a
        # node of large GPUs raises it (the Paris street at 250 Hz: 1.08 G cells on 4 B200)
        eng["fdtd_max_cells"] = int(float(cap))
    if wave_only(settings):
        # the geometrical part is computed and dropped: a light pass is enough
        eng.update(wave_only=True, n_rays=min(eng["n_rays"], 5000), ism_order=1)
    duration = settings.get("ir_length_s") if mode == "advanced" else None
    return eng, (float(duration) if duration else None)


def triangle_areas(verts, faces):
    """Area (m^2) of each triangle of an indexed mesh."""
    tri = np.asarray(verts)[np.asarray(faces)]
    return 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def ir_length_for_decay(verts, faces, face_layer, layer_absorption, volume_m3, decay_db):
    """IR length (s) for a decay of `decay_db` + 10 dB of margin in EVERY band: Eyring
    per band (the automatic rule only looks at 500 Hz - 1 kHz), plus the room's diagonal
    in flight time. `layer_absorption`: the 7 octave alphas of each layer, in layer order;
    `volume_m3` None takes the bounding box. Clamped to 0.3-8 s."""
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    A = np.zeros(len(CENTERS))
    for i, a in enumerate(layer_absorption):
        A += area[face_layer == i].sum() * np.asarray(a, float)
    S = float(area.sum())
    ext = np.ptp(verts.reshape(-1, 3), axis=0)
    V = float(volume_m3 or np.prod(np.maximum(ext, 0.1)))
    abar = np.clip(A / max(S, 1e-9), 1e-3, 0.99)
    t60 = 0.161 * V / (-S * np.log(1.0 - abar))
    t = float(t60.max()) * (float(decay_db) + 10.0) / 60.0 + float(np.linalg.norm(ext)) / 343.0
    return float(np.clip(t, 0.3, 8.0))


def rt_estimate(layer_areas, layer_absorption, volume_m3, surface_m2):
    """(Sabine, Eyring) reverberation times (s) per octave, 125 Hz - 8 kHz, without air
    absorption: `layer_areas` (m^2) and `layer_absorption` (7 alphas) in layer order, the air
    volume (m^3) and the whole boundary area (m^2)."""
    A = np.zeros(len(CENTERS))
    for area, a in zip(layer_areas, layer_absorption):
        A += area * np.asarray(a)
    abar = np.clip(A / surface_m2, 1e-4, 0.999)
    return (0.161 * volume_m3 / np.maximum(A, 1e-9),
            0.161 * volume_m3 / (-surface_m2 * np.log(1 - abar)))


def manifest_material(m, scattering=None, perforated_spec=None):
    """Manifest entry of a library material `m` (dict: absorption, absorption_63, scattering,
    physical), with an optional per-layer `scattering` override (one or 7 values).
    `perforated_spec(**params)` builds the stack of a perforated panel (the material
    library's builder); a perforated material needs it."""
    sc = scattering
    if sc is None:
        sc = m["scattering"]
    d = {"scattering": [float(x) for x in sc] if isinstance(sc, (list, tuple)) else float(sc)}
    phys = m.get("physical")
    if phys and phys.get("type") == "porous":
        # anchor_alpha: the wave band keeps the model's alphas and takes its phase
        d["phys"] = {"model": phys["model"], "sigma": phys["sigma"],
                     "thickness_mm": phys["thickness_mm"], "air_gap_mm": phys["air_gap_mm"],
                     "anchor_alpha": True}
    elif phys and phys.get("type") == "perforated":
        if perforated_spec is None:
            raise ValueError("a perforated material needs the material library's panel builder")
        d["phys"] = dict(perforated_spec(**{k: phys[k] for k in PERFORATED_KEYS if k in phys}),
                         anchor_alpha=True)
        d["absorption"] = list(m["absorption"])
    elif phys and phys.get("type") == "ground":
        # a ground's own model: the wave band, the complex and spherical-wave
        # reflections; the rays its random-incidence alphas
        from .ground import ground_spec
        d["phys"] = ground_spec(float(phys["sigma"]), roughness=phys.get("roughness"),
                                alpha_e=phys.get("alpha_e"), bosses=phys.get("bosses"))
        d["absorption"] = list(m["absorption"])
    elif phys and phys.get("type") == "spec":
        # the engine's own description (JCA, layered stack, resonant panel), passed as it is
        # stored; the rays take the material's random-incidence alphas
        d["phys"] = json.loads(json.dumps(phys["spec"]))
        d["absorption"] = list(m["absorption"])
    elif phys and phys.get("type") == "table":
        # measured complex admittance: the wave band and the complex reflections
        # use it, the rays its random-incidence alphas
        d["phys"] = {"gamma_table": phys["gamma_table"]}
        d["absorption"] = list(m["absorption"])
    else:
        d["absorption"] = list(m["absorption"])
        if m.get("absorption_thirds"):
            # third-octave table: the wave band follows it, as in the BRAS manifests
            th = m["absorption_thirds"]
            d["absorption_full"] = {"f": [float(x) for x in th["f"]],
                                    "alpha": [float(x) for x in th["alpha"]]}
        elif m.get("absorption_63") is not None:
            # the wave band follows the material down to 63 Hz instead of holding
            # its 125 Hz value below 125 Hz. The rays keep the 7 octaves.
            d["absorption_full"] = {"f": [BAND63_HZ] + [float(c) for c in CENTERS],
                                    "alpha": [float(m["absorption_63"])]
                                    + [float(x) for x in m["absorption"]]}
    if m.get("transmission") is not None and np.any(np.asarray(m["transmission"]) != 0.0):
        t = m["transmission"]
        d["transmission"] = [float(x) for x in t] if isinstance(t, (list, tuple)) else float(t)
    return d


def build_manifest(name, settings, verts, faces, face_layer, layer_names, materials,
                   scattering=None, open_scene=False, hrtf_path="", perforated_spec=None,
                   surfaces=None):
    """Engine manifest (the format of auralis.engine.project) of a mesh and its settings.

    `materials`: {layer name: library material dict}; `scattering`: {layer name: override or
    None}. One manifest material per layer. `surfaces`: optional per-surface materials,
    [(manifest material name, library material dict, scattering override or None, triangle
    indices into `faces`)]; each adds a material after those of the layers and an entry of
    `geometry.surface_materials`. In advanced mode, `stop_decay_db` without an IR length sets
    the length from the decay (ir_length_for_decay)."""
    scattering = scattering or {}
    mats = {}
    for lname in layer_names:
        mats[lname] = manifest_material(materials[lname], scattering.get(lname), perforated_spec)
    face_mat, absorption = face_layer, [materials[n]["absorption"] for n in layer_names]
    overrides = []
    for sname, m, sc, tris in surfaces or []:
        if sname in mats:
            raise ValueError("surface material name '%s' is already used" % sname)
        if not overrides:
            face_mat = np.array(face_layer, dtype=np.int32, copy=True)
        mats[sname] = manifest_material(m, sc, perforated_spec)
        tris = [int(t) for t in np.asarray(tris).reshape(-1)]
        face_mat[tris] = len(absorption)
        absorption.append(m["absorption"])
        overrides.append({"material": sname, "triangles": tris})
    eng, duration = engine_settings(settings, open_scene, hrtf_path)
    if duration is None and settings.get("mode") == "advanced" and settings.get("stop_decay_db"):
        duration = ir_length_for_decay(verts, faces, face_mat, absorption, None,
                                       settings["stop_decay_db"])
    man = {"name": name, "fs": 48000, "engine": eng,
           "geometry": {"triangles": verts[faces], "tri_mat": face_layer.astype(np.int32)},
           "materials": mats}
    if overrides:
        man["geometry"]["surface_materials"] = overrides
    if duration:
        man["duration"] = duration
    return man


def receiver_radii(receivers, tri, nominal):
    """Ray receiver sphere (m) per receiver name: the nominal radius, shrunk to the distance
    of the nearest surface (0.1 m min). A sphere cut by a wall under-counts: measured
    -0.8 dB at 0.10 m with 0.3 m, ~0 once the radius <= distance. `tri`: (n, 3, 3) triangles."""
    from .geometry import distance_to_surfaces
    if not receivers:
        return {}
    d = distance_to_surfaces([r.position for r in receivers], tri)
    out = {}
    for r, di in zip(receivers, d):
        out[r.name] = float(nominal) if di >= nominal else float(max(0.1, di))
        if di < nominal:
            print("[Auralis] receiver %s is %.2f m from a surface: ray receiver radius %.2f m "
                  "instead of %.2f m (unbiased level, a little more noise)."
                  % (r.name, di, out[r.name], nominal), flush=True)
    return out


def pair_seconds(eng, duration, gpu):
    """Rough time (s) of one pair's geometrical part from the unit costs (COST): tracer, image
    sources and the ambisonic channels above order 2 over an IR of `duration` s."""
    rays = eng["n_rays"] / 200000.0
    n_ambi = ambi_channels(eng["ambisonic_order"])
    return (COST["pair_fixed_s"] + rays * COST["trace_200k_gpu_s" if gpu else "trace_200k_cpu_s"]
            + COST["ism_order2_s"] * (eng["ism_order"] / 2.0) ** 2
            + COST["ambi_channel_s"] * (n_ambi - ambi_channels(2)) * (duration or 0.0))


def wave_gcells(volume_m3, duration, c, fc):
    """Cell updates (G) of one wave run: air volume, IR length (s), speed of sound (m/s) and
    transition (Hz), with 30 % for the absorbing layer and the walls."""
    from .fdtd import _LAMBDA4
    h = c / (13.5 * float(fc))
    return 1.3 * volume_m3 * duration * c / (_LAMBDA4 * h ** 4) / 1e9


def wave_runs_of(directivity, fc):
    """FDTD runs of a point source: 2 when it is directional below ~2 fc (monopole and
    dipole, as pipeline.wave_source_pattern), else 1."""
    from .directivity import as_directivity
    d = as_directivity(directivity)
    if d is None:
        return 1
    return 2 if np.any(d.first_order_weights()[CENTERS <= 2.0 * fc] <= 0.98) else 1


def wave_memory_estimate(mesh, fc, c, duration, eng, open_scene, volume_m3, gpu, n_probes=2,
                         gpus="auto", wave_time=None):
    """GPU and host memory of the wave run, from the mesh alone (no voxelization), against
    what this machine has free now. 'refusal' says why the run would skip its wave band.
    `mesh`: (vertices, faces, ...).

    On a GPU, 'gpu_plan' says how many GPUs the run takes (gpuplan.choose_gpu_count: the
    fewest that hold it, then more while they pay): `gpus` is 'auto' or a count (1, 2, 4);
    AURALIS_FDTD_GPUS, when set, fixes the GPUs instead. `wave_time` (setup s, solver s on
    one GPU) feeds the time rule; None counts the solver alone."""
    from . import gpuplan
    from . import memory as mem
    from .fdtd import _LAMBDA, _LAMBDA4, _fdtd_devices
    order = int(eng.get("fdtd_order", 4))
    request = gpuplan.parse_request(gpus)
    counts = mem.mesh_counts(np.asarray(mesh[0])[np.asarray(mesh[1])], fc, c,
                             is_open=open_scene, volume_m3=volume_m3)
    lam = _LAMBDA4 if order == 4 else _LAMBDA
    n_steps = int(float(duration or 1.0) * c / (lam * counts["dx"])) + 8

    def need_on(n_dev):
        return mem.wave_bytes(counts, order=order, aniso=bool(eng.get("fdtd_conformal_aniso")),
                              dense_empty=bool(gpu), n_dev=n_dev, n_steps=n_steps,
                              n_rec=n_probes, on_gpu=bool(gpu))
    cap = int(eng.get("fdtd_max_cells") or 0)
    devs = _fdtd_devices()
    plan = None
    if gpu and not devs:
        plan = _gpu_plan(counts, n_steps, need_on, request, wave_time, cap)
        devs = plan.pop("_ordinals")
    elif gpu:
        plan = {"request": request, "fixed_by": "AURALIS_FDTD_GPUS", "n_gpus": len(set(devs)),
                "auto_n_gpus": None, "available": None, "options": [], "devices": [],
                "reason": "set by AURALIS_FDTD_GPUS=%s" % ",".join(str(d) for d in devs)}
    n_dev = len(set(devs)) if devs else 1
    need = need_on(n_dev)
    bud = mem.budget(bool(gpu), devs)
    if cap > 0:
        why = ("%d cells, above the fixed limit of %d (AURALIS_FDTD_MAX_CELLS)"
               % (counts["n_cells"], cap)) if counts["n_cells"] > cap else ""
    else:
        why = mem.fits(need, bud, bool(gpu))
    gb = 1e9
    return {"cells": counts["n_cells"], "air_cells": counts["n_air"],
            "gpu_gb": round(need["gpu"] / gb, 2) if gpu else None,
            "host_gb": round(need["host"] / gb, 2), "n_gpus": n_dev,
            "gpu_usable_gb": None if bud["gpu"] is None else round(bud["gpu"] / gb, 2),
            "host_usable_gb": None if bud["host"] is None else round(bud["host"] / gb, 2),
            "fixed_cap": cap or None,
            "fc_fit_hz": round(mem.largest_fitting_fc(fc, need, bud, bool(gpu)))
            if why and not cap else None,
            "refusal": why or None, "gpu_plan": plan,
            "note": "from the mesh: air of an open scene counted as the whole box (an upper "
                    "bound); model error about %d %%" % round(100 * mem.FIT_ERROR)}


def _gpu_plan(counts, n_steps, need_on, request, wave_time, cap):
    """The GPU choice of a wave run on this machine's visible GPUs (memory.visible_gpus), with
    '_ordinals' the CUDA ordinals of the chosen ones (None: no GPU listed, the default one).
    Each count takes the GPUs with the most free memory (gpuplan.gpu_env sets them)."""
    from . import gpuplan
    from . import memory as mem
    gpus = mem.visible_gpus()
    avail = len(gpus)
    if isinstance(request, int) and request > max(avail, 1):
        raise ValueError("%d GPUs asked for, this machine shows %d" % (request, avail))
    setup_s, solver_s = wave_time if wave_time else (0.0, None)
    if solver_s is None:
        solver_s = n_steps * gpuplan.step_seconds(1, counts["n_air"])
    fits, times, options = {}, {}, []
    for n in [k for k in gpuplan.SPLIT_COUNTS if k <= max(avail, 1)]:
        pick = gpuplan.best_gpus(gpus, n) if gpus else []
        ords = [g["ordinal"] for g in pick] or None
        need = need_on(n)
        bud = mem.budget(True, ords)
        fits[n] = cap > 0 or not mem.fits(need, bud, True)
        times[n] = setup_s + solver_s / gpuplan.split_speedup(n, counts["n_air"])
        options.append({"n": n, "gpu_gb": round(need["gpu"] / 1e9, 2),
                        "usable_gb": None if bud["gpu"] is None else round(bud["gpu"] / 1e9, 2),
                        "fits": bool(fits[n]), "wave_s": round(times[n], 1),
                        "devices": [g["ordinal"] for g in pick]})
    auto, reason = gpuplan.choose_gpu_count(fits, times)
    if request == "auto":
        n = auto or max(fits)
        if auto is None:
            reason += ": %d GPU%s, the most this machine has" % (n, "" if n == 1 else "s")
    else:
        n = request
        reason = "asked for %d (automatic: %s)" % (n, auto if auto else "none fits")
    pick = next(o for o in options if o["n"] == n)["devices"]
    chosen = [g for g in gpus if g["ordinal"] in pick]
    return {"request": request, "fixed_by": None, "n_gpus": n, "auto_n_gpus": auto,
            "available": avail, "options": options, "reason": reason,
            "devices": [{"ordinal": g["ordinal"], "index": g["index"], "uuid": g["uuid"],
                         "name": g["name"], "free_gb": round(g["free"] / 1e9, 1),
                         "total_gb": round(g["total"] / 1e9, 1)} for g in chosen],
            "_ordinals": pick or None}


def results_bytes(settings, eng, n_pairs, ir_length_s):
    """Disk use of the pairs' IRs (float32): binaural, ambisonic, and the omni IR of each
    solver when the wave band is fused."""
    if not n_pairs or not ir_length_s:
        return 0.0
    ch = 2 + ambi_channels(ambisonic_order(settings))
    if eng["fdtd"] and not eng.get("wave_only"):
        ch += 2
    return 4.0 * ch * 48000 * float(ir_length_s) * n_pairs
