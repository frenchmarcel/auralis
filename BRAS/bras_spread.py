"""Spatial spread and Treble-format errors of a room bench report.
Usage: python BRAS/bras_spread.py report.csv [...]"""
import csv
import sys

import numpy as np

BANDS = ("125", "250", "500", "1k", "2k", "4k", "8k")
PARAMS = ("EDT", "T30", "C50", "D50", "Ts", "L")
TREBLE_BANDS = ("125", "250", "500", "1k", "2k", "4k")


def load(path):
    """{(param, 'sim'|'ref', band): values over the pairs} from a report.csv."""
    out = {}
    for r in csv.DictReader(open(path)):
        for p in PARAMS:
            for s in ("sim", "ref"):
                v = r.get("%s_%s" % (p, s), "")
                if v not in ("", None):
                    out.setdefault((p, s, r["bande"]), []).append(float(v))
    return out


def spread(d, p, s, b):
    """Standard deviation over the pairs (n - 1), or nan."""
    v = d.get((p, s, b), [])
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def treble_errors(d):
    """Error of the mean over the pairs, averaged over 125 Hz-4 kHz: EDT and Ts in %,
    C50 in dB and D50 as a fraction (absolute values)."""
    def mean(p, s, b):
        return float(np.mean(d[(p, s, b)]))
    out = {}
    for p in ("EDT", "Ts"):
        out[p] = float(np.mean([100.0 * abs(mean(p, "sim", b) / mean(p, "ref", b) - 1.0)
                                for b in TREBLE_BANDS]))
    for p in ("C50", "D50"):
        out[p] = float(np.mean([abs(mean(p, "sim", b) - mean(p, "ref", b)) for b in TREBLE_BANDS]))
    return out


def report(path):
    d = load(path)
    bands = [b for b in BANDS if ("EDT", "sim", b) in d]
    n = len(d.get(("EDT", "sim", bands[0]), [])) if bands else 0
    print("%s (%d pairs)" % (path, n))
    print("spatial standard deviation, simulated / measured (EDT, T30 s; C50, L dB; Ts ms)")
    print("        " + "".join("%15s" % b for b in bands))
    for p in PARAMS:
        fmt = "%6.3f/%6.3f  " if p in ("EDT", "T30", "D50") else "%6.2f/%6.2f  "
        print("  %-4s  " % p + "".join(fmt % (spread(d, p, "sim", b), spread(d, p, "ref", b))
                                       for b in bands))
    e = treble_errors(d)
    print("Treble format (125 Hz-4 kHz): EDT %.1f %%, Ts %.1f %%, C50 %.2f dB, D50 %.3f"
          % (e["EDT"], e["Ts"], e["C50"], e["D50"]))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        report(path)
