#!/usr/bin/env python3
"""How much of a late field's interaural coherence its low-order directional moments carry, for a measured HRTF set."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine.bands import CENTERS  # noqa: E402
from auralis.engine.hrtf_sofa import HrtfSet  # noqa: E402
from auralis.engine.late_field import sh_orthonormal  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HRTF = os.path.join(HERE, "..", "data_hrtf", "fabian", "fabian_measured_hato0.npz")


def truncate(p, w, Y, order):
    """Projection of a density p (M,) on the harmonics up to `order`."""
    n = (order + 1) ** 2
    c = (4 * np.pi * w * p) @ Y[:, :n]
    return Y[:, :n] @ c


def coherence(p, w, K):
    num = (w * p) @ K[0]
    return num / np.sqrt(((w * p) @ K[1]) * ((w * p) @ K[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hrtf", default=DEFAULT_HRTF)
    a = ap.parse_args()
    hs = HrtfSet(a.hrtf, 44100)
    K, units, w = hs.direction_kernels()
    K = np.asarray(K)
    Y = sh_orthonormal(units, 5)
    deg = np.floor(np.sqrt(np.arange(Y.shape[1]))).astype(int)
    print("HRTF set %s, %d directions" % (hs.name, len(w)))
    print("\nEnergy of the band coherence kernel Re(S_LR)(direction) per SH degree, share of degrees >= 1")
    print("band    l=1    l=2    l=3    l=4    l=5   (l>=6 rest)")
    for b, fc in enumerate(CENTERS):
        c = (4 * np.pi * w * K[0, :, b]) @ Y
        tot = (4 * np.pi * w * K[0, :, b] ** 2).sum()
        e = np.array([np.sum(c[deg == l] ** 2) for l in range(6)])
        aniso = tot - e[0]
        print("%5d  " % fc + " ".join("%5.2f " % (e[l] / aniso) for l in range(1, 6))
              + "  %5.2f" % (1 - e[1:].sum() / aniso))
    print("\nCoherence of Watson fields p ~ exp(kappa (u.axis)^2) (head frame): full field,"
          " truncated at order 2 and 4, and the diffuse value")
    axes = {"front-back": np.array([1.0, 0, 0]), "vertical": np.array([0, 0, 1.0]),
            "ear axis": np.array([0, 1.0, 0])}
    print("axis         kappa  band:" + "".join("%8d" % c for c in CENTERS))
    iso = coherence(np.ones(len(w)), w, K)
    print("%-12s %5s  diff " % ("-", "-") + "".join("%8.2f" % v for v in iso))
    cases = [(n, ax, k) for n, ax in axes.items() for k in (2.0, 5.0, 10.0)]
    # negative kappa about the ear axis: a girdle in the median plane (front, back, ceiling, floor)
    cases += [("median girdle", axes["ear axis"], k) for k in (-5.0, -10.0, -30.0)]
    for name, ax, kappa in cases:
        if True:
            p = np.exp(kappa * ((hs.units @ ax) ** 2 - (1 if kappa > 0 else 0)))
            p /= (w * p).sum()
            for lab, q in (("full", p), ("ord2", truncate(p, w, Y, 2)),
                           ("ord4", truncate(p, w, Y, 4))):
                print("%-13s %5.0f  %-4s " % (name, kappa, lab)
                      + "".join("%8.2f" % v for v in coherence(q, w, K)))
    print("\nMixture: share s of the energy in a front-back Watson lobe (kappa 10), the rest diffuse")
    ax = axes["front-back"]
    lobe = np.exp(10.0 * ((hs.units @ ax) ** 2 - 1))
    lobe /= (w * lobe).sum()
    for s in (0.2, 0.4, 0.6):
        p = s * lobe + (1 - s)
        for lab, q in (("full", p), ("ord2", truncate(p, w, Y, 2)),
                       ("ord4", truncate(p, w, Y, 4))):
            print("s=%.1f %-4s " % (s, lab) + "".join("%8.2f" % v for v in coherence(q, w, K)))


if __name__ == "__main__":
    main()
