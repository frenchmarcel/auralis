#!/usr/bin/env python3
"""Room bench run with BakeConfig overrides, saving each pair's wave and geometrical parts."""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import bras_bench as bb                                  # noqa: E402
from auralis.engine import rirmetrics as rm             # noqa: E402



DETAILS = """\
Runs bras_bench on a manifest with engine fields overridden from the command line
(--set fdtd_fcross=710 --set fdtd_conformal_aniso=1), so a variant needs no copy of the
manifest. Besides the bench outputs, it writes for each pair the omni wave band (unfiltered)
and the omni geometrical part (parts_<label>.npz), their octave metrics (parts.csv), and the
wall time of each stage (timing.json).
Usage: bras_variant.py MANIFEST -o OUT [--set KEY=VALUE ...]
"""

def _parse_value(text):
    """JSON value when it parses (numbers, true/false, null, lists), else the raw string."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def apply_overrides(cfg, overrides):
    """Set BakeConfig fields; an unknown field is an error, never ignored."""
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError("--set %s: unknown BakeConfig field" % key)
        cur = getattr(cfg, key)
        if isinstance(cur, bool):
            val = bool(val)
        elif isinstance(cur, (int, float)) and val is not None:
            val = type(cur)(val)
        setattr(cfg, key, val)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=DETAILS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a BakeConfig field (repeatable)")
    ap.add_argument("--no-parts", action="store_true", help="do not save the npz parts")
    args = ap.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, _, val = item.partition("=")
        overrides[key.strip()] = _parse_value(val.strip())
    os.makedirs(args.out, exist_ok=True)

    timing = {"overrides": overrides, "low_bands_s": [], "pairs_s": {}}
    orig_cfg, orig_low, orig_bake = bb.build_config, bb.source_low_bands, bb.bake_pair

    def build_config(man):
        cfg = apply_overrides(orig_cfg(man), overrides)
        timing["config"] = {k: getattr(cfg, k) for k in overrides}
        return cfg

    def source_low_bands(scene, src, rcvs, cfg):
        t0 = time.time()
        out = orig_low(scene, src, rcvs, cfg)
        timing["low_bands_s"].append(time.time() - t0)
        return out

    rows = []

    def bake_pair(scene, src, rcv, cfg, low=None):
        t0 = time.time()
        res = orig_bake(scene, src, rcv, cfg, low)
        label = rcv.name[:-4] if rcv.name.endswith("-rcv") else rcv.name
        timing["pairs_s"][label] = time.time() - t0
        timing["stats_" + label] = {k: v for k, v in res.stats.items()
                                    if isinstance(v, (int, float))}
        parts = res.omni_parts
        if parts is not None:
            if not args.no_parts:
                np.savez_compressed(os.path.join(args.out, "parts_%s.npz" % label),
                                    geo=parts["geo"].astype(np.float32),
                                    wave=parts["wave"].astype(np.float32),
                                    fc=parts["fc"], fs=res.fs)
            for name in ("geo", "wave"):
                m = rm.band_metrics(np.asarray(parts[name], dtype=np.float64), res.fs)
                for b, lab in enumerate(rm.LABELS):
                    rows.append({"pair": label, "part": name, "band": lab,
                                 "T20": m["T20"][b], "T30": m["T30"][b], "EDT": m["EDT"][b],
                                 "C80": m["C80"][b], "Ts": m["Ts"][b],
                                 "level_db": float(m["level_db"][b])})
        else:
            print("[bras_variant] WARNING: pair %s has no omni parts (no wave band?)" % label)
        return res

    bb.build_config, bb.source_low_bands, bb.bake_pair = build_config, source_low_bands, bake_pair
    t_all = time.time()
    try:
        rc = bb.run_bench(args.manifest, args.out)
    finally:
        bb.build_config, bb.source_low_bands, bb.bake_pair = orig_cfg, orig_low, orig_bake
    timing["total_s"] = time.time() - t_all
    with open(os.path.join(args.out, "timing.json"), "w") as fh:
        json.dump(timing, fh, indent=1, default=str)
    if rows:
        with open(os.path.join(args.out, "parts.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    print("[bras_variant] total %.1f s, wave band %s s"
          % (timing["total_s"], [round(x, 1) for x in timing["low_bands_s"]]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
