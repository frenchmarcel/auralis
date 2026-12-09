#!/usr/bin/env python3
"""Room parameter errors in Treble's published format, from a bench report.csv.

For each source and octave, the simulated and the measured parameter are first averaged over
the source's microphones. The error is then |sim - ref| / ref in % (T30, EDT, Ts, T20) or the
signed difference sim - ref (C80, C50 in dB, D50), averaged over the octaves and the sources.
Usage: bras_treble_metrics.py report.csv [--bands 125,250,500,1k,2k,4k] [--per-pair] [--signed]"""
import argparse
import csv
import sys

import numpy as np

PERCENT = ("T30", "EDT", "Ts", "T20")
DIFF = ("C80", "C50", "D50")
DEFAULT_BANDS = ("125", "250", "500", "1k", "2k", "4k")


def read_report(path):
    """{(pair, band): {param: (sim, ref)}} from a bench report.csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vals = {}
            for p in PERCENT + DIFF:
                try:
                    vals[p] = (float(row[p + "_sim"]), float(row[p + "_ref"]))
                except (KeyError, TypeError, ValueError):
                    continue
            out[(row["paire"], row["bande"])] = vals
    return out


def source_of(pair):
    """Source label of a pair label such as 'LS1-MP3'."""
    return pair.split("-")[0]


def errors(rows, bands=DEFAULT_BANDS, per_pair=False):
    """{param: {source: [error per band]}}: per-band errors of the microphone-mean parameters.

    per_pair=True skips the microphone mean: each pair is its own group."""
    groups = {}
    for (pair, band), vals in rows.items():
        if band not in bands:
            continue
        key = pair if per_pair else source_of(pair)
        groups.setdefault(key, {}).setdefault(band, []).append(vals)
    out = {p: {} for p in PERCENT + DIFF}
    for key, by_band in sorted(groups.items()):
        for p in PERCENT + DIFF:
            errs = []
            for band in bands:
                pairs = [v[p] for v in by_band.get(band, []) if p in v]
                if not pairs:
                    continue
                sim, ref = np.mean(pairs, axis=0)
                if p in PERCENT:
                    errs.append(100.0 * (sim - ref) / ref)
                else:
                    errs.append(sim - ref)
            if errs:
                out[p][key] = errs
    return {p: v for p, v in out.items() if v}


def summary(err):
    """{param: mean error over sources and octaves}: absolute % for times, signed for levels."""
    res = {}
    for p, by_key in err.items():
        flat = np.concatenate([np.asarray(v, float) for v in by_key.values()])
        res[p] = float(np.mean(np.abs(flat)) if p in PERCENT else np.mean(flat))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("report", help="report.csv of bras_bench.py")
    ap.add_argument("--bands", default=",".join(DEFAULT_BANDS),
                    help="octaves to average (labels of report.csv)")
    ap.add_argument("--per-pair", action="store_true",
                    help="no microphone mean: one group per pair")
    ap.add_argument("--signed", action="store_true",
                    help="also print the signed error per group and octave")
    a = ap.parse_args(argv)
    bands = tuple(b.strip() for b in a.bands.split(",") if b.strip())
    err = errors(read_report(a.report), bands, a.per_pair)
    if not err:
        print("no rows for the octaves %s in %s" % (", ".join(bands), a.report))
        return 1
    s = summary(err)
    print("%s, octaves %s%s" % (a.report, "-".join((bands[0], bands[-1])),
                                ", per pair" if a.per_pair else ", mean of the microphones"))
    print("  " + "  ".join("%s %s" % (p, ("%.1f %%" % s[p]) if p in PERCENT else
                                      ("%+.2f" % s[p] + ("" if p == "D50" else " dB")))
                           for p in ("T30", "EDT", "Ts", "C80", "T20", "C50", "D50") if p in s))
    if a.signed:
        print("signed error per group and octave (% for times, dB or fraction for levels)")
        print("%-10s %-8s" % ("param", "group") + "".join("%8s" % b for b in bands))
        for p, by_key in err.items():
            for key, v in by_key.items():
                fmt = "%+8.0f" if p in PERCENT else "%+8.2f"
                print("%-10s %-8s" % (p, key) + "".join(fmt % x for x in v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
