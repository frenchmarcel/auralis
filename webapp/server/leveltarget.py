# -*- coding: utf-8 -*-
"""Target level at a listener: the gain that brings sources to N dB(A) at a receiver."""
from __future__ import annotations

import json
import os

import numpy as np

from auralis.engine.level import A_WEIGHT_DB, C_WEIGHT_DB

WEIGHTS = {"A": A_WEIGHT_DB, "C": C_WEIGHT_DB, "Z": np.zeros(len(A_WEIGHT_DB))}
# the editor's gain field range
GAIN_MIN_DB, GAIN_MAX_DB = -60.0, 40.0


def _results_meta(store, mid):
    p = os.path.join(store.results_dir(mid), "meta.json")
    if not os.path.exists(p):
        raise KeyError("results of %s (run the simulation first)" % mid)
    with open(p) as fh:
        return json.load(fh)


def level_target(store, mid, source_ids, receiver_id, target_db, weighting="A"):
    """Gains that give `target_db` (weighted) at `receiver_id` for the sources together.

    The sources add in energy (incoherent sum of their octave SPL from the last run) and all
    get the same gain change, so their balance is kept. Levels scale exactly with a source's
    gain, so a new run with these gains gives the target. Nothing is saved: the caller sets
    the gains."""
    weighting = str(weighting or "A").upper()
    if weighting not in WEIGHTS:
        raise ValueError("weighting must be A, C or Z")
    try:
        target_db = float(target_db)
    except (TypeError, ValueError):
        raise ValueError("target level must be a number (dB)") from None
    if not np.isfinite(target_db):
        raise ValueError("target level must be a finite number")
    ids = [str(x) for x in (source_ids or [])]
    if not ids:
        raise ValueError("choose at least one source")
    if len(set(ids)) != len(ids):
        raise ValueError("a source is listed twice")
    m = store.get_simulation(mid)
    known = {s["id"]: s for s in m["sources"]}
    for sid in ids:
        if sid not in known:
            raise KeyError("source %s" % sid)
    if receiver_id not in {r["id"] for r in m["receivers"]}:
        raise KeyError("receiver %s" % receiver_id)
    meta = _results_meta(store, mid)
    pairs = {(p["source_id"], p["receiver_id"]): p for p in meta.get("pairs", [])}
    bands = list(meta.get("bands_hz") or [125, 250, 500, 1000, 2000, 4000, 8000])
    notes = []
    spl = []
    for sid in ids:
        p = pairs.get((sid, receiver_id))
        if p is None:
            raise ValueError("the last run has no result for %s at %s: run the simulation again"
                             % (known[sid]["name"], receiver_id))
        spl.append([np.nan if v is None else float(v) for v in p["metrics"]["SPL_db"]])
    spl = np.asarray(spl, float)                                 # (n_sources, 7)
    ok = np.all(np.isfinite(spl), axis=0)
    if not ok.any():
        raise ValueError("the last run gives no level in any octave at this receiver")
    if not ok.all():
        notes.append("octaves without a level in the results are left out: %s Hz"
                     % ", ".join("%g" % f for f, k in zip(bands, ok) if not k))
    energy = (10.0 ** (spl[:, ok] / 10.0)).sum(axis=0)          # incoherent sum per octave
    w = WEIGHTS[weighting][ok]
    current = float(10.0 * np.log10(np.sum(energy * 10.0 ** (w / 10.0))))
    delta = target_db - current
    # the results hold the gains of the run they come from
    run_gains = meta.get("source_gains_db")
    gains = {}
    for sid in ids:
        if isinstance(run_gains, dict) and sid in run_gains:
            g0 = float(run_gains[sid])
        else:
            g0 = float(known[sid].get("gain_db", 0.0))
            if m.get("results_stale"):
                notes.append("the results do not record the gain of %s at the run, and they are "
                             "stale: the change is applied to its current gain"
                             % known[sid]["name"])
        gains[sid] = round(g0 + delta, 2)
    out_of_range = [known[s]["name"] for s, g in gains.items()
                    if not GAIN_MIN_DB <= g <= GAIN_MAX_DB]
    if out_of_range:
        raise ValueError("the target needs a gain outside %g to %+g dB for %s"
                         % (GAIN_MIN_DB, GAIN_MAX_DB, ", ".join(out_of_range)))
    if len(ids) > 1:
        notes.append("the sources add in energy (incoherent sum); a coherent sum of identical "
                     "signals can be up to 3 dB louder per doubling")
    return {"receiver_id": receiver_id, "source_ids": ids, "weighting": weighting,
            "current_db": round(current, 2), "target_db": round(target_db, 2),
            "gain_change_db": round(delta, 2), "gains_db": gains,
            "bands_used_hz": [f for f, k in zip(bands, ok) if k],
            "stale": bool(m.get("results_stale")), "notes": notes}
