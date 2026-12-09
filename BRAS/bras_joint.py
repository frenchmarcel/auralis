#!/usr/bin/env python3
"""Per-band level, T30 and EDT of several bench runs of one room, for checking the hybrid joint."""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from bras_bench import load_reference                    # noqa: E402
from auralis.engine import rirmetrics as rm              # noqa: E402
from auralis.engine.wavio import read_wav                # noqa: E402

THIRDS = 1000.0 * 2.0 ** (np.arange(-13, 4) / 3.0)      # 50 Hz - 2 kHz



DETAILS = """\
Reads the <label>_sim.wav of each run (all in the engine's absolute convention) and the
measured responses, and writes one long CSV: octave T30, EDT and absolute level, and
third-octave levels (energy by Parseval). Compare hybrids at several crossovers with a
wave-only run that covers the same octaves.
Usage: bras_joint.py MANIFEST -o OUT.csv NAME=RUN_DIR [NAME=RUN_DIR ...]
"""

def third_levels(ir, fs):
    """Third-octave energies in dB (Parseval on the whole response)."""
    X = np.abs(np.fft.rfft(ir)) ** 2
    f = np.fft.rfftfreq(len(ir), 1.0 / fs)
    out = []
    for fc in THIRDS:
        sel = (f >= fc * 2 ** (-1 / 6)) & (f < fc * 2 ** (1 / 6))
        out.append(10 * np.log10(max(2.0 * X[sel].sum() / len(ir), 1e-30)))
    return out


def rows_of(name, label, ir, fs):
    m = rm.band_metrics(ir, fs)
    bands = rm.octave_split(ir, fs, list(rm.CENTERS))
    out = []
    for b, lab in enumerate(rm.LABELS):
        out.append({"run": name, "pair": label, "kind": "octave", "band": lab,
                    "level_db": 10 * np.log10(max(float(np.sum(bands[b] ** 2)), 1e-30)),
                    "T30": m["T30"][b], "EDT": m["EDT"][b], "C80": m["C80"][b]})
    for fc, lv in zip(THIRDS, third_levels(ir, fs)):
        out.append({"run": name, "pair": label, "kind": "third", "band": "%.0f" % fc,
                    "level_db": lv, "T30": None, "EDT": None, "C80": None})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, epilog=DETAILS,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR")
    args = ap.parse_args(argv)
    man = json.load(open(args.manifest))
    base = os.path.dirname(os.path.abspath(args.manifest))
    rows = []
    for item in args.runs:
        name, _, d = item.partition("=")
        for pair in man["pairs"]:
            path = os.path.join(d, "%s_sim.wav" % pair["label"])
            if not os.path.exists(path):
                print("[bras_joint] WARNING: %s missing, skipped" % path)
                continue
            data, fs = read_wav(path)
            rows += rows_of(name, pair["label"], data.mean(axis=1).astype(np.float64), fs)
    for pair in man["pairs"]:
        fs = int(man.get("fs", 44100))
        ir, _n = load_reference(os.path.join(base, pair["reference_wav"]), fs)
        rows += rows_of("measured", pair["label"], ir, fs)
    with open(args.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("[bras_joint] %d rows -> %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
