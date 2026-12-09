"""Absorbing area of walls oblique to the wave grid, and the exact references of oblique_wall_check."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

pytest.importorskip("scipy")
import oblique_wall_check as O  # noqa: E402


@pytest.mark.parametrize("deg", [0.0, 30.0])
def test_absorbing_area_and_volume_turned_box(deg):
    """The face weights of every wall treatment add up to the true area of each material, and
    the conformal volumes to the true volume, whatever the box's angle to the grid. The
    staircase loses about one layer of cells, in volume and area alike (its V/A stays close)."""
    rows = {r["variant"]: r for r in O.area_case(0.169, deg, ["stair", "default", "aniso"])}
    for v in ("default", "aniso"):
        assert max(abs(e) for e in rows[v]["A_err_pct"]) < 2.0
        assert abs(rows[v]["V_err_pct"]) < 2.5
    assert abs(rows["stair"]["VoverA_err_pct"]) < 11.0


def test_modal_reference_decay_rate():
    """modal_ir: a single axial mode decays at delta = c beta (2 A_x + A_y + A_z) / V."""
    beta, fs = 0.02, 2000
    src, rcv = np.array([0.1, 1.5, 1.25]), [np.array([3.9, 1.5, 1.25])]
    h, n = O.modal_ir(src, rcv, beta, fs, 1.0, 50.0)       # only the (1, 0, 0) mode
    assert n == 1
    env = np.abs(h[:, 0])
    t = np.arange(len(env)) / fs
    pk = [i for i in range(1, len(env) - 1) if env[i] >= env[i - 1] and env[i] > env[i + 1]]
    slope = np.polyfit(t[pk], np.log(env[pk]), 1)[0]
    Lx, Ly, Lz = O.L
    exact = O.C * beta * (2 * Ly * Lz + Lx * Lz + Lx * Ly) / (Lx * Ly * Lz)
    assert abs(-slope / exact - 1) < 1e-3


def test_wvdp_limits():
    """Weyl-Van der Pol: Q = 1 on a rigid plane, Q -> Rp for a large k r2."""
    k = np.array([1.0, 50.0, 5000.0])
    assert np.allclose(O.wvdp(k, 2.0, 0.6, 0.0), 1.0)
    rp = (0.6 - 0.2) / (0.6 + 0.2)
    assert abs(O.wvdp(np.array([5e4]), 3.0, 0.6, 0.2)[0] - rp) < 1e-3
