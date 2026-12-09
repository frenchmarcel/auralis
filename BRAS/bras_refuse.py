#!/usr/bin/env python3
"""Fuse the saved parts of a bras_variant run again, at another crossover or with air in the waves."""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from bras_bench import load_reference                           # noqa: E402
from auralis.engine import rirmetrics as rm                     # noqa: E402
from auralis.engine.air import apply_air_to_ir, config_speed_of_sound  # noqa: E402
from auralis.engine.fdtd import fuse_low_high                   # noqa: E402
from auralis.engine.project import build_config                 # noqa: E402

COLS = ["paire", "bande", "T20_sim", "T30_sim", "EDT_sim", "C50_sim", "C80_sim", "D50_sim",
        "Ts_sim", "L_sim", "T20_ref", "T30_ref", "EDT_ref", "C50_ref", "C80_ref", "D50_ref",
        "Ts_ref", "L_ref", "dT30", "dC50", "dTs", "dL"]



DETAILS = """\
A bras_variant run keeps, per pair, the omni geometrical part and the omni wave band
(parts_<label>.npz). Fusing a fine-grid wave band at a lower crossover separates the effect of
the grid (what the wave band resolves) from that of the crossover (how much of the spectrum
it covers). --air applies the air's absorption to the wave band (air.apply_air_to_ir), as
BakeConfig.wave_air does. Writes report.csv in the bench format (bras_jnd.py reads it).
Usage: bras_refuse.py RUN_DIR MANIFEST -o OUT [--fc HZ] [--air]
"""

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=DETAILS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("manifest")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--fc", type=float, default=0.0, help="crossover (0: the run's own)")
    ap.add_argument("--air", action="store_true", help="air absorption on the wave band")
    args = ap.parse_args(argv)
    man = json.load(open(args.manifest))
    base = os.path.dirname(os.path.abspath(args.manifest))
    cfg = build_config(man)
    c = config_speed_of_sound(cfg)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for pair in man["pairs"]:
        label = pair["label"]
        p = np.load(os.path.join(args.run_dir, "parts_%s.npz" % label))
        fs = int(p["fs"])
        fc = args.fc if args.fc > 0 else float(p["fc"])
        wave = np.asarray(p["wave"], dtype=np.float64)
        if args.air:
            wave = apply_air_to_ir(wave, fs, c, cfg.temperature_c, cfg.humidity_percent,
                                   cfg.pressure_kpa)
        geo = np.asarray(p["geo"], dtype=np.float64)
        ir = fuse_low_high(geo[:, None], wave[:len(geo)], fc, fs)[:, 0]
        m_sim = rm.band_metrics(ir, fs)
        ir_ref, _note = load_reference(os.path.join(base, pair["reference_wav"]), fs)
        m_ref = rm.band_metrics(ir_ref, fs)
        d = rm.compare_metrics(m_sim, m_ref)
        for b in range(rm.N_BANDS):
            rows.append({"paire": label, "bande": rm.LABELS[b],
                         "T20_sim": m_sim["T20"][b], "T30_sim": m_sim["T30"][b],
                         "EDT_sim": m_sim["EDT"][b], "C50_sim": m_sim["C50"][b],
                         "C80_sim": m_sim["C80"][b], "D50_sim": m_sim["D50"][b],
                         "Ts_sim": m_sim["Ts"][b], "L_sim": round(float(m_sim["level_db"][b]), 2),
                         "T20_ref": m_ref["T20"][b], "T30_ref": m_ref["T30"][b],
                         "EDT_ref": m_ref["EDT"][b], "C50_ref": m_ref["C50"][b],
                         "C80_ref": m_ref["C80"][b], "D50_ref": m_ref["D50"][b],
                         "Ts_ref": m_ref["Ts"][b], "L_ref": round(float(m_ref["level_db"][b]), 2),
                         "dT30": d["dT30"][b], "dC50": d["dC50"][b], "dTs": d["dTs"][b],
                         "dL": round(float(d["dLevel"][b]), 2)})
    with open(os.path.join(args.out, "report.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)
    print("[bras_refuse] %d pairs, crossover %s, air %s -> %s"
          % (len(man["pairs"]), args.fc or "as run", args.air, args.out))


if __name__ == "__main__":
    main()
