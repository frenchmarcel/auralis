# -*- coding: utf-8 -*-
"""Simulation document to engine manifest, and the checks made before a run."""
from __future__ import annotations

import numpy as np

from auralis.engine.presets import (AMBI_ORDERS, BAND63_HZ, COST, MODES,  # noqa: F401
                                    PERFORATED_KEYS, WEATHER_LIMITS, ambi_channels,
                                    ambisonic_order, clean_weather, direction, pair_seconds,
                                    results_bytes, uses_wave, wave_gcells, wave_only,
                                    wave_runs_of)
from auralis.engine import presets
from auralis.engine.parameters import mask_wave_only  # noqa: F401
from . import heads
from . import meshcheck
from . import trajectory as trajlib

MIN_SURFACE_DIST = 0.10    # m; the wave band also asks for one cell (see validate)
MIN_SRC_RCV_DIST = 0.50    # m


def is_open_scene(settings, geometry):
    """Declared open scene: honoured unless the model closes topologically (a model
    closed only at the voxel scale may be a hill under open-air seats, not a room)."""
    method = geometry["check"].get("closure", {}).get("method", "topology")
    return bool(settings.get("open_scene")) and (not geometry["check"]["watertight"]
                                                 or method == "voxels")


def engine_settings(settings, open_scene=False):
    """App settings -> (engine dict of BakeConfig fields, duration or None): the engine's
    presets.engine_settings with the app's head."""
    return presets.engine_settings(settings, open_scene,
                                   heads.hrtf_path(settings.get("head", "model")))


def ir_length_for_decay(sim, mesh, library, volume_m3, decay_db):
    """IR length (s) for a decay of `decay_db` + 10 dB of margin in every band
    (presets.ir_length_for_decay with the simulation's materials)."""
    verts, faces, _face_layer, _closed, _names = mesh
    face_mat, alphas = absorption_groups(sim, mesh, library)
    return presets.ir_length_for_decay(verts, faces, face_mat, alphas, volume_m3, decay_db)


def _surface_entries(sim, mesh, library):
    """(layer, surface entry, material or None, mesh triangle indices or None, problem or None)
    for every per-surface material of the simulation, in layer order."""
    _verts, _faces, face_layer, _closed, names = mesh
    for li, name in enumerate(names):
        surfs = (sim["layers"].get(name) or {}).get("surfaces") or []
        if not surfs:
            continue
        layer_tris = np.flatnonzero(face_layer == li)
        for s in surfs:
            label = s.get("label") or s.get("key") or "?"
            m = library.get(s.get("material_id")) if s.get("material_id") else None
            idx = np.asarray(s.get("triangles") or [], dtype=np.int64)
            problem = None
            if m is None:
                problem = ("layer '%s', %s: unknown material '%s'"
                           % (name, label, s.get("material_id")))
            elif idx.size == 0 or idx.min() < 0 or idx.max() >= len(layer_tris):
                problem = ("layer '%s', %s: its triangles no longer match the geometry "
                           "(reassign it)" % (name, label))
            yield name, s, m, (None if problem else layer_tris[idx]), problem


def surface_issues(sim, mesh, library):
    """Why some per-surface materials cannot be built (empty list when all are fine)."""
    return [p for *_x, p in _surface_entries(sim, mesh, library) if p]


def surface_assignments(sim, mesh, library):
    """Per-surface materials as presets.build_manifest takes them: [(manifest material name,
    library material, scattering override, triangle indices into the mesh)]. The name is
    "<layer> / <surface label>", made unique against the layers and the other surfaces."""
    taken = set(mesh[4])
    out = []
    for layer, s, m, tris, problem in _surface_entries(sim, mesh, library):
        if problem:
            raise ValueError(problem)
        base = "%s / %s" % (layer, s.get("label") or s.get("key"))
        name, k = base, 2
        while name in taken:
            name, k = "%s (%d)" % (base, k), k + 1
        taken.add(name)
        out.append((name, m, s.get("scattering"), tris))
    return out


def absorption_groups(sim, mesh, library):
    """(material index per triangle, octave alphas of each material): the layers' materials,
    then the per-surface ones."""
    face_layer, names = mesh[2], mesh[4]
    alphas = [library.get(sim["layers"][n]["material_id"])["absorption"] for n in names]
    surfs = surface_assignments(sim, mesh, library)
    if not surfs:
        return face_layer, alphas
    face_mat = np.array(face_layer, dtype=np.int32, copy=True)
    for _name, m, _sc, tris in surfs:
        face_mat[tris] = len(alphas)
        alphas.append(m["absorption"])
    return face_mat, alphas


def build_manifest(sim, mesh, library, open_scene=False):
    """Engine manifest of a simulation, in the BRAS bench format, so that the app and the
    bench share auralis.engine.project.

    One manifest material per layer (layer-level scattering overrides), plus one per surface
    that has its own material."""
    from .library import perforated_spec
    verts, faces, face_layer, _closed, names = mesh
    mats, scat = {}, {}
    for name in names:
        entry = sim["layers"].get(name) or {}
        mid = entry.get("material_id")
        if not mid:
            raise ValueError("layer '%s' has no material" % name)
        m = library.get(mid)
        if m is None:
            raise ValueError("layer '%s': unknown material '%s'" % (name, mid))
        mats[name], scat[name] = m, entry.get("scattering")
    st = sim["settings"]
    return presets.build_manifest(sim["id"], st, verts, faces, face_layer, names, mats, scat,
                                  open_scene, heads.hrtf_path(st.get("head", "model")),
                                  perforated_spec,
                                  surfaces=surface_assignments(sim, mesh, library) or None)


def point_inside(pts, geometry, mesh, closure, settings):
    """True where a point is in the air volume (always, around an open model)."""
    verts, faces, _fl, closed, _names = mesh
    tri = verts[faces]
    watertight = bool(geometry["check"]["watertight"])
    if watertight and is_open_scene(settings, geometry):
        return np.ones(len(pts), dtype=bool)
    if watertight and closure is not None:
        # enclosed air at the voxel scale, minus the inside of closed objects
        return meshcheck.inside_grid(pts, closure) & ~meshcheck.inside(pts, tri[closed])
    if watertight:
        return meshcheck.inside(pts, tri[closed])
    # open scene (single panel, wedge, object in free field): positions
    # around the model are valid, only the distance to surfaces is checked
    return np.ones(len(pts), dtype=bool)


def point_checks(pts, geometry, mesh, closure, settings):
    """(inside the air volume, distance to the nearest surface) for each point."""
    tri = mesh[0][mesh[1]]
    return (point_inside(pts, geometry, mesh, closure, settings),
            meshcheck.distance_to_surfaces(pts, tri))


def validate_paths(sim, geometry, mesh, closure=None):
    """Per moving point: the whole path must stay in the air volume, MIN_SURFACE_DIST
    from the surfaces (same rule as a static point, sampled every 0.1 m)."""
    out = []
    for item in sim["sources"] + sim["receivers"]:
        if not item.get("path"):
            continue
        info = trajlib.path_info(item)
        pts = trajlib.path_points(item)
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        ins, dist = point_checks(pts, geometry, mesh, closure, sim["settings"])
        reasons = []
        if not ins.all():
            k = int(np.argmin(ins))
            reasons.append("leaves the air volume %.1f m along the path, at (%.2f, %.2f, %.2f)"
                           % ((cum[k],) + tuple(pts[k])))
        if dist.min() < MIN_SURFACE_DIST:
            k = int(np.argmin(dist))
            reasons.append("passes %.2f m from a surface %.1f m along the path (min %.2f m)"
                           % (dist[k], cum[k], MIN_SURFACE_DIST))
        tid = item["path"].get("target_id")
        ids = {x["id"] for x in sim["sources"] + sim["receivers"]}
        if tid and (tid not in ids or tid == item["id"]):
            reasons.append("its target '%s' is not another source or receiver" % tid)
        out.append(dict(info, id=item["id"], valid=not reasons, reasons=reasons))
    return out


def validate_motion(sim, geometry, mesh, library, closure, receiver_id, source_ids,
                    duration_s=None):
    """Checks before an animated render of `source_ids` at `receiver_id`."""
    blocking, warnings = [], []
    names = mesh[4]
    unassigned = [n for n in names
                  if not (sim["layers"].get(n) or {}).get("material_id")
                  or library.get(sim["layers"][n]["material_id"]) is None]
    if unassigned:
        blocking.append("%d layer(s) without material" % len(unassigned))
    blocking.extend(surface_issues(sim, mesh, library))
    rcv = next((r for r in sim["receivers"] if r["id"] == receiver_id), None)
    by_id = {x["id"]: x for x in sim["sources"] + sim["receivers"]}
    srcs = [by_id[s] for s in source_ids if s in by_id and s not in
            {r["id"] for r in sim["receivers"]}]
    if rcv is None:
        blocking.append("unknown receiver '%s'" % receiver_id)
    if not srcs:
        blocking.append("no source with a sound to render")
    vib = [x["name"] for x in srcs if x.get("surface_layer")]
    if vib:
        blocking.append("vibrating layer source(s) %s: animated renders need point sources "
                        "(the geometrical solver)" % ", ".join(vib))
    involved = srcs + ([rcv] if rcv else [])
    involved_ids = {x["id"] for x in involved}
    moving = [x for x in involved if x.get("path")]
    if involved and not moving:
        blocking.append("nothing moves: give a trajectory to the receiver or to a playing "
                        "source (or use Render to WAV for a static scene)")
    paths = {p["id"]: p for p in validate_paths(sim, geometry, mesh, closure)}
    fixed = [x for x in involved if not x.get("path")]
    if fixed:
        ins, dist = point_checks([x["position"] for x in fixed], geometry, mesh, closure,
                                 sim["settings"])
        for x, i, d in zip(fixed, ins, dist):
            if not i:
                blocking.append("%s: not in the air volume" % x["name"])
            if d < MIN_SURFACE_DIST:
                blocking.append("%s: %.2f m from a surface (min %.2f m)"
                                % (x["name"], d, MIN_SURFACE_DIST))
    for x in moving:
        p = paths[x["id"]]
        if not p["valid"]:
            blocking.append("%s: %s" % (x["name"], "; ".join(p["reasons"])))
        tid = x["path"].get("target_id")
        if tid and tid in by_id and tid not in involved_ids:
            warnings.append("%s aims at %s, which is not part of this render"
                            % (x["name"], by_id[tid]["name"]))
    t_path = max([trajlib.end_time(x) for x in involved] + [0.0])
    duration = float(duration_s) if duration_s else t_path
    if not 0.5 <= duration <= trajlib.MAX_DURATION_S:
        blocking.append("render length must be within 0.5-%.0f s" % trajlib.MAX_DURATION_S)
    if rcv is not None:
        for s in srcs:
            d, t = trajlib.closest_approach(s, rcv, duration)
            if d < MIN_SRC_RCV_DIST:
                blocking.append("%s comes %.2f m from %s at t = %.2f s (min %.2f m)"
                                % (s["name"], d, rcv["name"], t, MIN_SRC_RCV_DIST))
    fast = [(x["name"], paths[x["id"]]["max_speed_mps"]) for x in moving
            if paths[x["id"]]["max_speed_mps"] > 60.0]
    for name, v in fast:
        warnings.append("%s moves at up to %.0f m/s: the Doppler shift is large and the late "
                        "field is only updated every key frame" % (name, v))
    if uses_wave(sim["settings"]) and rcv is not None and rcv.get("path") and \
            any(x.get("path") for x in srcs):
        warnings.append("a source and the receiver both move: the wave band (FDTD) takes two "
                        "runs per key frame of the receiver (a static receiver or static "
                        "sources take 1-2 wave runs in all)")
    return {"ok": not blocking, "blocking": blocking, "warnings": warnings,
            "duration_s": round(duration, 3), "path_end_s": round(t_path, 3),
            "paths": [paths[x["id"]] for x in moving]}


def validate(sim, geometry, mesh, library, closure=None):
    """Checks shown before Run; ok_to_run gates the run endpoint. `closure`: the
    model's voxel closure when its edges do not close topologically."""
    verts, faces, face_layer, closed, names = mesh
    tri = verts[faces]
    blocking = []
    unassigned = [n for n in names
                  if not (sim["layers"].get(n) or {}).get("material_id")
                  or library.get(sim["layers"][n]["material_id"]) is None]
    if unassigned:
        blocking.append("%d layer(s) without material" % len(unassigned))
    bad_surfaces = surface_issues(sim, mesh, library)
    blocking.extend(bad_surfaces)
    # what needs every material: the transition, the warnings and the estimates below
    materials_ok = not unassigned and not bad_surfaces
    watertight = bool(geometry["check"]["watertight"])
    settings = sim["settings"]
    head = next((h for h in heads.listing() if h["id"] == settings.get("head", "model")), None)
    if head is not None and not head["available"]:
        # a store made on another machine: say so before Run rather than fail in the run
        blocking.append("the %s head is not installed on this machine: choose the spherical "
                        "model head in Settings (or install it, see data_hrtf/README.md)"
                        % head["name"])
    open_scene = is_open_scene(settings, geometry)
    if uses_wave(settings) and not (watertight or open_scene):
        blocking.append("the model is not closed: fix its open edges, or declare it an "
                        "open scene (object in free field) in Settings")
    vib = [s["name"] for s in sim["sources"] if s.get("surface_layer")]
    if vib and not wave_only(settings):
        blocking.append("vibrating layer source(s) %s: they radiate in the wave band only - "
                        "Settings: Advanced, Wave solver only" % ", ".join(vib))
    if vib and open_scene:
        blocking.append("vibrating layer source(s) %s need a closed model" % ", ".join(vib))
    if wave_only(settings) and sim.get("receiver_grids"):
        blocking.append("receiver grids need the geometrical solver: not available with the "
                        "wave solver only")
    srcs, rcvs = sim["sources"], sim["receivers"]
    if not srcs:
        blocking.append("no source")
    if not rcvs and not sim.get("receiver_grids"):
        blocking.append("no receiver")

    pts = [s["position"] for s in srcs] + [r["position"] for r in rcvs]
    min_dist, why_min = MIN_SURFACE_DIST, ""
    if uses_wave(settings) and (watertight or open_scene) and materials_ok:
        # the wave solver samples the field on its grid: a point must lie at least one
        # cell inside the air (the engine refuses points within ~half a cell)
        fc = (float(settings["transition_hz"]) if settings.get("mode") == "advanced"
              and settings.get("transition_hz") else suggested_transition(sim, mesh, library,
                                                                           open_scene))
        dx = 343.0 / (13.5 * fc)
        if dx > min_dist:
            min_dist, why_min = dx, " = one wave-solver cell at %.0f Hz" % fc
    if pts:
        ins, dist = point_checks(pts, geometry, mesh, closure, settings)
    out_items = []
    for k, item in enumerate(srcs + rcvs):
        reasons = []
        if not ins[k]:
            reasons.append("not in the air volume (outside the room or inside an object)"
                           + ("; if this is an open-air model whose ground forms a closed "
                              "solid, declare it an open scene in Settings"
                              if closure is not None else ""))
        if dist[k] < min_dist:
            reasons.append("%.2f m from a surface (min %.2f m%s)" % (dist[k], min_dist, why_min))
        out_items.append(reasons)
    for i, s in enumerate(srcs):
        for j, r in enumerate(rcvs):
            d = float(np.linalg.norm(np.subtract(s["position"], r["position"])))
            if d < MIN_SRC_RCV_DIST:
                msg = "%.2f m from %s (min %.2f m)"
                out_items[i].append(msg % (d, r["name"], MIN_SRC_RCV_DIST))
                out_items[len(srcs) + j].append(msg % (d, s["name"], MIN_SRC_RCV_DIST))
    src_v = [{"id": s["id"], "valid": not out_items[i], "reasons": out_items[i]}
             for i, s in enumerate(srcs)]
    rcv_v = [{"id": r["id"], "valid": not out_items[len(srcs) + j],
              "reasons": out_items[len(srcs) + j]} for j, r in enumerate(rcvs)]
    if any(not x["valid"] for x in src_v + rcv_v):
        blocking.append("invalid source or receiver position")
    from . import grids as gridlib
    grid_v = []
    for gr in sim.get("receiver_grids", []):
        try:
            p, valid, _why, _a = gridlib.points(gr, sim, geometry, mesh, closure)
            grid_v.append({"id": gr["id"], "n_points": int(len(p)), "n_valid": int(valid.sum()),
                           "error": None})
            if not valid.any():
                blocking.append("receiver grid %s has no valid point" % gr["name"])
        except ValueError as exc:
            grid_v.append({"id": gr["id"], "n_points": None, "n_valid": 0, "error": str(exc)})
            blocking.append(str(exc))

    warnings = []
    if wave_only(settings):
        warnings.append("wave solver only: results in the octaves below the transition only "
                        "(the others are -), and the IR stops at the transition: it sounds "
                        "muffled. No STI, J_LF or overall level (they need every octave)")
    if uses_wave(settings) and materials_ok:
        rigid = [n for n in names
                 if library.get(sim["layers"][n]["material_id"])["absorption"][0] < 0.03]
        rigid += [name for name, m, _sc, _t in surface_assignments(sim, mesh, library)
                  if m["absorption"][0] < 0.03]
        if rigid:
            warnings.append("near-rigid materials in the wave band (alpha < 0.03 at 125 Hz): %s. "
                            "Their wall filters are checked and made passive when needed (log); "
                            "if the wave solver still becomes unstable, the affected sources fall "
                            "back to the geometrical solver (reported)."
                            % ", ".join(rigid[:5]) + (" ..." if len(rigid) > 5 else ""))
    volume = geometry.get("volume_m3")
    surface = geometry["surface_m2"]
    rt = None
    rt_note = None
    if open_scene or (volume is not None and volume <= 0):
        # sound leaves an open model: no reverberant field, no statistical decay (the signed
        # volume of an open mesh can even come out negative: -2367 m3 for the street example)
        rt_note = ("no statistical estimate for an open scene: the sound leaves the model "
                   "(run the simulation for its decay)")
    elif materials_ok:
        V = volume if volume else float(np.prod(np.ptp(tri.reshape(-1, 3), axis=0)))
        face_mat, alphas = absorption_groups(sim, mesh, library)
        if len(alphas) == len(names):
            areas = {l["name"]: l["area_m2"] for l in geometry["layers"]}
            group_areas = [areas[n] for n in names]
        else:
            # per-surface materials split the layers: areas from the triangles
            tri_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
                                            axis=1)
            group_areas = np.bincount(face_mat, weights=tri_area, minlength=len(alphas)).tolist()
        sab, eyr = presets.rt_estimate(group_areas, alphas, V, surface)
        rt = {"sabine": sab.round(3).tolist(), "eyring": eyr.round(3).tolist()}
    return {"ok_to_run": not blocking, "blocking": blocking, "warnings": warnings,
            "unassigned_layers": unassigned,
            "sources": src_v, "receivers": rcv_v, "rt_estimate": rt, "rt_note": rt_note,
            "volume_m3": volume, "surface_m2": surface,
            "suggested_transition_hz": suggested_transition(sim, mesh, library, open_scene) if (
                (watertight or open_scene) and materials_ok) else None,
            "wave_available": watertight or open_scene,
            "watertight": watertight, "open_scene": open_scene,
            "closure_method": geometry["check"].get("closure", {}).get("method", "topology"),
            "paths": validate_paths(sim, geometry, mesh, closure), "grids": grid_v}


def suggested_transition(sim, mesh, library, open_scene=False):
    """Same rule as pipeline.precompute_low_bands (budget + Schroeder), for display only."""
    from auralis.engine.air import speed_of_sound, config_speed_of_sound
    from auralis.engine.fdtd import auto_crossover
    from auralis.engine.ir_synthesis import _n_samples
    from auralis.engine.pipeline import _scene_volume_hint, estimate_max_time, eyring_time_hint
    from auralis.engine.project import build_config, build_scene
    # the head plays no part in the transition: the model keeps a missing head from failing here
    s = dict(sim, settings=dict(sim["settings"], mode="default", head="model"))
    man = build_manifest(s, mesh, library, open_scene)
    scene = build_scene(man, "")
    cfg = build_config(man)
    c = config_speed_of_sound(cfg)
    max_time = float(cfg.max_time or estimate_max_time(scene, c))
    n_bins = max(8, int(np.ceil(max_time / cfg.bin_dt)))
    duration = _n_samples(n_bins, cfg.bin_dt, cfg.fs) / float(cfg.fs)
    vol = _scene_volume_hint(scene)
    f_sch = 2000.0 * np.sqrt(max(eyring_time_hint(scene, c) / 1.5, 0.05) / vol)
    fc, _ = auto_crossover(vol, duration, c, f_sch, order=int(cfg.fdtd_order),
                           budget_gcell=float(cfg.fdtd_budget_gcell),
                           fcross_max=float(cfg.fdtd_fcross_max))
    return round(float(fc), 1)


def wave_runs(s, root, fc):
    """FDTD runs of an app source: 2 when it is directional below ~2 fc (monopole and
    dipole, as pipeline.wave_source_pattern), else 1."""
    from . import directivities as dirlib
    name = s.get("directivity") or "omni"
    try:
        return wave_runs_of(dirlib.engine_directivity(root, name) if root
                            else (None if name == "omni" else name), fc)
    except (ValueError, OSError, KeyError):
        return 1


def wave_run_counts(sim, root, fc):
    """(direct, reciprocal) wave runs of the point receivers, as pipeline.wave_plan counts them
    for the app's output: one or two runs per source, or one per receiver probe (the two ears
    and the ambisonic centre) plus the direct runs of vibrating surfaces. The run takes the
    reciprocal path when it has fewer runs."""
    surf = [s for s in sim["sources"] if s.get("surface_layer")]
    direct = sum(1 if s.get("surface_layer") else wave_runs(s, root, fc) for s in sim["sources"])
    points = len(sim["sources"]) - len(surf)
    return direct, (3 * len(sim["receivers"]) if points else 0) + len(surf)


def estimate_runtime(sim, geometry, mesh, library, gpu=True, closure=None, root=None,
                     gpus="auto"):
    """Rough run time (s) from the measured unit costs: pairs, wave grids, grids. On a GPU,
    `gpus` ('auto' or 1, 2, 4) is the GPU count of the wave runs (memory.gpu_plan); the wave
    time is that of the chosen count."""
    from . import grids as gridlib
    from auralis.engine.air import speed_of_sound_cramer
    st = sim["settings"]
    eng, duration = engine_settings(st, is_open_scene(st, geometry))
    n_s, n_r = len(sim["sources"]), len(sim["receivers"])
    c = speed_of_sound_cramer(eng["temperature_c"], eng["humidity_percent"])
    fc, dur = None, None
    if n_r or (eng["fdtd"] and sim.get("receiver_grids")):
        # the IR length the run will use: fixed, from the decay criterion, or automatic
        man = build_manifest(sim, mesh, library, is_open_scene(st, geometry))
        if man.get("duration"):
            dur = float(man["duration"])
        else:
            from auralis.engine.pipeline import estimate_max_time
            from auralis.engine.project import build_scene
            dur = estimate_max_time(build_scene(man, ""), c)
    t_pair = pair_seconds(eng, dur, gpu)
    out = {"pairs_s": n_s * n_r * t_pair, "wave_s": 0.0, "grids_s": 0.0}
    memory = None
    wave_one = 0.0                    # one wave grid per source (point receivers, or a grid)
    if eng["fdtd"] and (n_r or sim.get("receiver_grids")):
        fc = suggested_transition(sim, mesh, library, is_open_scene(st, geometry)) \
            if not eng["fdtd_fcross"] else eng["fdtd_fcross"]
        V = geometry.get("volume_m3") or float(np.prod(np.ptp(mesh[0], axis=0)))
        gcells = wave_gcells(V, dur, c, fc)
        rate = COST["fdtd_gcell_per_s_gpu" if gpu else "fdtd_gcell_per_s_cpu"]
        setup = COST["fdtd_setup_s"]
        one_runs = sum(wave_runs(s, root, fc) for s in sim["sources"])
        n_probes = 2 * max(n_r, 1)
        n_dir, n_rec = wave_run_counts(sim, root, fc)
        # the pairs take the reciprocal path when it has fewer runs (one grid for all of them)
        pair_t = ((len(sim["sources"]) * setup, one_runs * gcells / rate) if n_rec >= n_dir
                  else (setup, n_rec * gcells / rate))
        memory = wave_memory_estimate(mesh, fc, c, dur, eng, is_open_scene(st, geometry),
                                      geometry.get("volume_m3"), gpu, n_probes, gpus=gpus,
                                      wave_time=pair_t if n_r else None)
        speed = 1.0
        if memory.get("gpu_plan"):
            from auralis.engine.gpuplan import split_speedup
            speed = split_speedup(memory["n_gpus"], memory["air_cells"])
        wave_one = len(sim["sources"]) * setup + one_runs * gcells / rate / speed
        out["wave_s"] = pair_t[0] + pair_t[1] / speed if n_r else 0.0
    for g in sim.get("receiver_grids", []):
        try:
            _p, valid, _w, _a = gridlib.points(g, sim, geometry, mesh, closure)
        except ValueError:
            continue
        out["grids_s"] += n_s * int(valid.sum()) * COST["grid_point_s"] * (
            st.get("grid_rays", 50000) / 50000.0) ** 0.5
        if valid.any():
            out["grids_s"] += wave_one        # G and SPL of the grid take the wave band
    total = sum(out.values())
    return dict({k: round(v, 1) for k, v in out.items()}, total_s=round(total, 1),
                transition_hz=fc, gpu=bool(gpu), ir_length_s=None if dur is None else round(dur, 2),
                results_mb=round(results_bytes(st, eng, n_s * n_r, dur) / 1e6, 1),
                ambisonic_order=ambisonic_order(st), memory=memory,
                note="rough: from unit costs measured once on a reference %s" % ("GPU" if gpu else "CPU"))


def wave_memory_estimate(mesh, fc, c, duration, eng, open_scene, volume_m3, gpu, n_probes=2,
                         gpus="auto", wave_time=None):
    """The engine's estimate (auralis.engine.presets.wave_memory_estimate), under its app name."""
    return presets.wave_memory_estimate(mesh, fc, c, duration, eng, open_scene, volume_m3, gpu,
                                        n_probes, gpus=gpus, wave_time=wave_time)


def launch_refusal(est, settings):
    """Why a run must not start for its memory (None: it may start), with what to do.

    The engine lowers an automatic transition to the largest one that fits (60 Hz at least)
    and runs; a fixed transition, or one that cannot come down far enough, would lose its wave
    band: that is refused here, before the run."""
    mem = est.get("memory") or {}
    why = mem.get("refusal")
    if not why or mem.get("fixed_cap"):
        return None
    fc_fit = mem.get("fc_fit_hz") or 0.0
    automatic = not (settings.get("mode") == "advanced" and settings.get("transition_hz"))
    if automatic and fc_fit >= 60.0:
        return None
    plan = mem.get("gpu_plan") or {}
    tips = []
    if fc_fit >= 30.0:
        tips.append("lower the transition frequency to about %.0f Hz" % fc_fit)
    else:
        tips.append("lower the transition frequency")
    n, avail = mem.get("n_gpus") or 1, plan.get("available") or 0
    if "host memory" in why:
        tips.append("use a machine with more memory")
    elif mem.get("gpu_gb") is not None:
        more = [o["n"] for o in plan.get("options", []) if o["n"] > n and o["fits"]]
        if more:
            tips.append("use %d GPUs (this machine has %d)" % (more[0], avail))
        tips.append("use a GPU with more memory" + (
            ", or a machine with more GPUs" if n < 4 and avail <= n else ""))
    return ("The wave solver does not fit in memory: it %s. To run it, %s." % (
        why, ", or ".join(tips)))
