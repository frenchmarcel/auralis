# -*- coding: utf-8 -*-
"""Per-source tracks of an animated render, remixed with new gains without rendering again."""
from __future__ import annotations

import json
import math
import os

import numpy as np

from auralis.engine import write_wav

TRACKS = "tracks.npz"
TRACKS_META = "tracks.json"
REMIX = "remix.wav"
REMIX_META = "remix.json"
# Above this the tracks are not kept (a loud note says so): long renders of big ensembles.
MAX_TRACK_BYTES = 2 * 1024 ** 3
PEAK = 0.891                    # -1 dBFS, as the renders themselves


def save_tracks(rdir, strips, tracks, bed, n, fs, master_db):
    """Store each source's stereo render (and the noise bed) beside render.wav; True if kept."""
    size = 4 * 2 * n * (len(tracks) + (bed is not None))
    if size > MAX_TRACK_BYTES:
        print("[Auralis] WARNING: the per-source tracks (%.1f GB) are not kept: changing a "
              "gain of this render will need a new render." % (size / 1024 ** 3), flush=True)
        return False
    arrays = {"track_%d" % i: np.asarray(t, np.float32) for i, t in enumerate(tracks)}
    if bed is not None:
        arrays["bed"] = np.asarray(bed, np.float32)
    np.savez(os.path.join(rdir, TRACKS), **arrays)
    meta = {"fs": int(fs), "n": int(n), "master_db": float(master_db), "bed": bed is not None,
            "tracks": [{"source_id": s["source_id"], "sound_id": s.get("sound_id"),
                        "gain_db": float(s.get("gain_db", 0.0))} for s in strips]}
    with open(os.path.join(rdir, TRACKS_META), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return True


def tracks_meta(rdir):
    """What the stored tracks were rendered with, or None (older render, or not kept)."""
    p = os.path.join(rdir, TRACKS_META)
    if not (os.path.exists(p) and os.path.exists(os.path.join(rdir, TRACKS))):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def remix(rdir, strips, master_db):
    """Write remix.wav: the stored tracks with new gains, mutes and master gain.

    `strips`: [{"source_id", "gain_db", "muted", "sound_id"?}]. A rendered source absent
    from `strips` keeps its gain. A source that was not rendered, or a new sound, needs a
    new render (ValueError).
    """
    meta = tracks_meta(rdir)
    if meta is None:
        raise ValueError("this render kept no per-source tracks (made before they were kept, "
                         "or too large): render it again")
    by_id = {}
    for st in strips or []:
        if not isinstance(st, dict) or not isinstance(st.get("source_id"), str):
            raise ValueError("strips: a list of {source_id, gain_db, muted}")
        by_id[st["source_id"]] = st
    rendered = {t["source_id"]: t for t in meta["tracks"]}
    for sid, st in by_id.items():
        t = rendered.get(sid)
        if t is None:
            if st.get("muted") or not st.get("sound_id"):
                continue
            raise ValueError("source '%s' was not in this render: render again to add it" % sid)
        if st.get("sound_id") and t.get("sound_id") and st["sound_id"] != t["sound_id"]:
            raise ValueError("source '%s' has another sound now: render again to hear it" % sid)
    if not math.isfinite(float(master_db)):
        raise ValueError("master_db must be a number")
    n = int(meta["n"])
    mix = np.zeros((n, 2))
    gains = []
    with np.load(os.path.join(rdir, TRACKS)) as z:
        for i, t in enumerate(meta["tracks"]):
            st = by_id.get(t["source_id"], {})
            g_db = float(st.get("gain_db", t["gain_db"]))
            if not math.isfinite(g_db):
                raise ValueError("gain_db must be a number")
            muted = bool(st.get("muted", False))
            gains.append({"source_id": t["source_id"], "gain_db": g_db, "muted": muted})
            if muted:
                continue
            y = z["track_%d" % i].astype(np.float64)
            # The track already carries the gain it was rendered with: apply the difference.
            mix[:len(y)] += y[:n] * 10 ** ((g_db - t["gain_db"]) / 20.0)
        if meta.get("bed"):
            mix += z["bed"].astype(np.float64)[:n]
    mix *= 10 ** (float(master_db) / 20.0)
    peak = float(np.abs(mix).max())
    if peak == 0:
        raise ValueError("every source of this render is muted: nothing to hear")
    norm = PEAK / peak
    mix *= norm
    write_wav(os.path.join(rdir, REMIX), mix.astype(np.float32), int(meta["fs"]))
    out = {"master_db": float(master_db), "gains": gains,
           "normalization_db": round(20 * math.log10(norm), 2)}
    with open(os.path.join(rdir, REMIX_META), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def public(rdir):
    """What the UI needs about a render's tracks: the gains they were rendered with, and the last remix."""
    meta = tracks_meta(rdir)
    if meta is None:
        return {"remixable": False}
    out = {"remixable": True, "tracks": meta["tracks"], "master_db": meta["master_db"]}
    p = os.path.join(rdir, REMIX_META)
    if os.path.exists(p) and os.path.exists(os.path.join(rdir, REMIX)):
        with open(p, encoding="utf-8") as fh:
            out["remix"] = dict(json.load(fh), mtime=int(os.path.getmtime(os.path.join(rdir, REMIX))))
    return out
