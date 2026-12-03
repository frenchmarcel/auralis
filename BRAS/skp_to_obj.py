#!/usr/bin/env python3
"""SketchUp .skp to OBJ for the bench: runs auralis/io/skp.py, usable in a Python with OpenSKP only."""
import os
import runpy
import sys

SKP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "auralis", "io",
                   "skp.py")

if __name__ == "__main__":
    sys.argv[0] = SKP
    runpy.run_path(SKP, run_name="__main__")
