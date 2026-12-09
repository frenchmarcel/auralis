#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RS1 - single entry point: replays the published configuration (anisotropic conformal
correction, converged grid: low tier fc 1600, high tier fc 4000, factor-3 subgrid) for both
differences, with the scene-description heights of each condition and the source at the
Genelec woofer. --quick: one pair per condition."""
import argparse
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(_HERE, "..", "..", "data_bras", "1 Scene descriptions",
                     "RS1 single reflection (infinite plate)")
PAIRS = ["LS2-MP4", "LS1-MP1", "LS2-MP1", "LS3-MP1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/out_rs1"))
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--quick", action="store_true", help="one pair (chain check)")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild the report and figures from the npz cache")
    a, extra = ap.parse_known_args()
    if not os.path.isdir(a.scene):
        sys.exit("RS1 scene not found: %s\n(is the data_bras dump in place?)" % a.scene)
    # The grid must be converged: at fc 800 / 2000 (the configuration published until 2026-12)
    # the three conformal corrections disagree, at fc 1600 / 4000 they come together (README).
    # The factor-3 subgrid needs more than the default 450 M subcells.
    env = dict(os.environ)
    env.update({"AURALIS_FDTD_CONFORMAL": "1", "AURALIS_FDTD_CONFORMAL_ANISO": "1",
                "AURALIS_SUBGRID_MAX": env.get("AURALIS_SUBGRID_MAX", "100000")})
    cmd = [sys.executable, os.path.join(_HERE, "rs1_reflection.py"), a.scene,
           "--pairs"] + (["LS1-MP1"] if a.quick else PAIRS) + [
           "--conditions", "Rigid", "Absorbing", "Diffuse",
           "--two-tier", "--lf-fc", "1600", "--fc", "4000", "--fmax", "2000",
           "--max-cells", "2000000000", "--margin", "1.3", "--out", a.out,
           # below 3 kHz only the Genelec woofer radiates, 44 mm below the BRAS point along the
           # loudspeaker vertical (bras_simple.GENELEC_WOOFER_DZ, as in RS5-RS7);
           # RS1_SRC_DZ=0 restores the BRAS point
           "--src-dz", env.get("RS1_SRC_DZ", "-0.044")]
    if a.report_only:
        cmd.append("--report-only")
    # any other option goes to the harness (bras_simple.py --help), e.g. a comparison
    # run with --slat-alpha wooden-chair in its own --out folder
    cmd += extra
    print("$ " + " ".join(x if " " not in x else '"%s"' % x for x in cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        sys.exit("failed (code %d)" % rc)
    print("\n=== RS1 done: %s/report.txt ===" % a.out)


if __name__ == "__main__":
    main()
