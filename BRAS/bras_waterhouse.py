#!/usr/bin/env python3
"""Hybrid G per octave against the geometrical solver alone, without and with the Waterhouse
correction. Usage: bras_waterhouse.py manifest.json [...] [-o out] [--aniso] [--published]"""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from auralis.engine import rirmetrics as rm  # noqa: E402
from auralis.engine.directivity import Directivity  # noqa: E402
from auralis.engine.pipeline import (ReceiverDef, SourceDef, bake_pair,  # noqa: E402
                                     source_low_bands)
from auralis.engine.project import build_config, build_scene  # noqa: E402
from auralis.engine.wavio import read_wav  # noqa: E402

LABELS = list(rm.LABELS)


def source_spec(man, base_dir):
    """(directivity or None, forward axis) of the manifest's source, as in bras_bench."""
    sdef = man.get("source", {})
    if not sdef.get("directivity_json"):
        return None, np.array([0.0, 0.0, -1.0])
    with open(os.path.join(base_dir, sdef["directivity_json"])) as fh:
        dj = json.load(fh)
    return (Directivity(np.asarray(dj["table"], dtype=float), name=dj.get("name", "measured")),
            np.asarray(sdef.get("forward", [0.0, 0.0, 1.0]), dtype=float))


def omni_metrics(res):
    """G from the result (what the app reports), G and T30 of the omni IR."""
    w = np.asarray(res.ambi[:, 0], dtype=np.float64)
    m = rm.band_metrics(w, res.fs)
    return {"G": [float(x) for x in res.metrics["g_bands"]],
            "G_ir": rm.strength_db(w, res.fs, list(rm.CENTERS)),
            "T30": m["T30"], "EDT": m["EDT"], "C80": m["C80"]}


def published_rows(name, base_dir, pairs):
    """G (from the IR) and T30 of the hybrid responses of the published run next to the
    manifest (reference_run/<label>_sim.wav, the omni IR in the absolute convention)."""
    rows = []
    for pr in pairs:
        x, fs = read_wav(os.path.join(base_dir, "reference_run", "%s_sim.wav" % pr["label"]))
        x = np.asarray(x, dtype=np.float64)
        x = x if x.ndim == 1 else x.mean(axis=1)
        g = rm.strength_db(x, fs, list(rm.CENTERS))
        m = rm.band_metrics(x, fs)
        for b, lab in enumerate(LABELS):
            rows.append({"room": name, "variant": "hybrid_published", "pair": pr["label"],
                         "band": lab, "G": g[b], "G_ir": g[b], "T30": m["T30"][b],
                         "EDT": m["EDT"][b], "C80": m["C80"][b], "fc": None})
    return rows


def run(path, out_dir, variants, n_pairs, rays=0, fc=0.0, published=False, max_cells=0):
    base_dir = os.path.dirname(os.path.abspath(path))
    man = json.load(open(path))
    name = man.get("name", os.path.basename(path))
    scene = build_scene(man, base_dir)
    cfg = build_config(man)
    cfg.ambisonic_order = max(1, int(cfg.ambisonic_order))
    if rays:
        cfg.n_rays = int(rays)
    if fc:
        cfg.fdtd_fcross = float(fc)
    if max_cells:
        cfg.fdtd_max_cells = int(max_cells)
    dirv, fwd = source_spec(man, base_dir)
    pairs = man["pairs"][:n_pairs] if n_pairs else man["pairs"]
    cfgs = {"geo": replace(cfg, fdtd=False, waterhouse=False),
            "geo_wh": replace(cfg, fdtd=False, waterhouse=True)}
    for v in variants:
        cfgs["hybrid_" + v] = replace(cfg, fdtd=True, waterhouse=False,
                                      fdtd_conformal_aniso=(v == "aniso"))
    rows, wh_db = [], None
    if published:
        rows += published_rows(name, base_dir, pairs)
    for key, c in cfgs.items():
        t0 = time.time()
        low = {}
        if c.fdtd:
            groups = {}
            for pr in pairs:
                groups.setdefault(tuple(np.round(pr["source"], 6)), []).append(pr)
            for sk, prs in groups.items():
                src_b = SourceDef("batch-src", np.asarray(sk, dtype=float), directivity=dirv,
                                  forward=fwd)
                rcvs = [ReceiverDef(p["label"] + "-rcv", np.asarray(p["receiver"], dtype=float))
                        for p in prs]
                low[sk] = source_low_bands(scene, src_b, rcvs, c)[0]
        for pr in pairs:
            src = SourceDef(pr["label"] + "-src", np.asarray(pr["source"], dtype=float),
                            directivity=dirv, forward=fwd)
            rcv = ReceiverDef(pr["label"] + "-rcv", np.asarray(pr["receiver"], dtype=float))
            res = bake_pair(scene, src, rcv, c, low.get(tuple(np.round(pr["source"], 6))))
            m = omni_metrics(res)
            if res.metrics.get("waterhouse_db") is not None:
                wh_db = res.metrics["waterhouse_db"]
            for b, lab in enumerate(LABELS):
                rows.append({"room": name, "variant": key, "pair": pr["label"], "band": lab,
                             "G": m["G"][b], "G_ir": m["G_ir"][b], "T30": m["T30"][b],
                             "EDT": m["EDT"][b], "C80": m["C80"][b],
                             "fc": res.stats.get("fdtd_fc")})
        print("%s %s: %d pairs, %.0f s" % (name, key, len(pairs), time.time() - t0), flush=True)
    with open(os.path.join(out_dir, "%s_waterhouse.csv" % name), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    return name, rows, wh_db


def summary(name, rows, wh_db):
    """Energy mean of G over the pairs and mean T30, per variant and octave."""
    lines = ["== %s  (Waterhouse correction applied: %s dB)"
             % (name, "none" if wh_db is None else " ".join("%.2f" % x for x in wh_db))]
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    head = "%-16s %-5s" % ("variant", "") + "".join("%8s" % b for b in LABELS)
    lines.append(head)
    gm = {}
    for v in variants:
        g, t = [], []
        for lab in LABELS:
            sel = [r for r in rows if r["variant"] == v and r["band"] == lab]
            g.append(10 * np.log10(np.mean([10 ** (r["G"] / 10) for r in sel])))
            tt = [r["T30"] for r in sel if r["T30"] is not None]
            t.append(np.mean(tt) if tt else np.nan)
        gm[v] = np.array(g)
        lines.append("%-16s %-5s" % (v, "G") + "".join("%8.2f" % x for x in g))
        lines.append("%-16s %-5s" % ("", "T30") + "".join("%8.2f" % x for x in t))
    for v in variants:
        if v.startswith("hybrid"):
            fcs = [r["fc"] for r in rows if r["variant"] == v and r["fc"]]
            if fcs:
                whole = [lab for lab, c in zip(LABELS, rm.CENTERS) if c * 2 ** 0.5 <= min(fcs)]
                lines.append("%-16s transition %.0f Hz: octaves wholly in the wave band: %s"
                             % (v, min(fcs), ", ".join(whole) or "none"))
            for gv in ("geo", "geo_wh"):
                lines.append("%-16s %-5s" % ("%s-%s" % (gv, v[7:]), "dG")
                             + "".join("%8.2f" % x for x in gm[gv] - gm[v]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("-o", "--out", default="waterhouse_out")
    ap.add_argument("--aniso", action="store_true",
                    help="also the hybrid with the anisotropic conformal correction")
    ap.add_argument("--pairs", type=int, default=0, help="first N pairs only (0: all)")
    ap.add_argument("--rays", type=int, default=0, help="rays per pair (0: the manifest's)")
    ap.add_argument("--fc", type=float, default=0.0,
                    help="wave band transition in Hz (0: the manifest's)")
    ap.add_argument("--max-cells", type=float, default=0,
                    help="largest wave grid (0: the manifest's); a high --fc needs more")
    ap.add_argument("--published", action="store_true",
                    help="the hybrid from the published run (reference_run/ next to the "
                         "manifest) instead of a new wave band")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    variants = ([] if a.published else ["default"]) + (["aniso"] if a.aniso else [])
    texts = []
    for path in a.manifests:
        texts.append(summary(*run(path, a.out, variants, a.pairs, a.rays, a.fc,
                                  a.published, a.max_cells)))
        print(texts[-1], flush=True)
    with open(os.path.join(a.out, "summary.txt"), "w") as fh:
        fh.write("\n\n".join(texts) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
