# -*- coding: utf-8 -*-
"""Verification suites: dispersion of the schemes and rigid box eigenfrequencies."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import convergence_suite as CS  # noqa: E402
import verification_suite as VS  # noqa: E402


def test_the_second_order_scheme_has_no_dispersion_on_the_body_diagonal():
    """At the Courant limit 1/sqrt(3) the leapfrog and the 7-point stencil cancel exactly
    along (1, 1, 1), and only there."""
    v = CS.phase_speed([4.0, 6.0, 13.5], (1, 1, 1), 2)
    assert np.allclose(v, 1.0, atol=1e-9)
    assert CS.phase_speed([6.0], (1, 0, 0), 2)[0] < 0.97


@pytest.mark.parametrize("order", [2, 4])
def test_the_phase_speed_tends_to_c_on_a_fine_grid(order):
    for u in VS.DIRS.values():
        assert abs(CS.phase_speed([400.0], u, order)[0] - 1.0) < 1e-4


def test_the_fourth_order_scheme_is_slightly_fast_at_the_default_density():
    """13.5 points per wavelength (the transition with fdtd_ppw = 9): +0.20 to +0.23 %."""
    v = np.array([CS.phase_speed([13.5], u, 4)[0] for u in VS.DIRS.values()])
    assert np.all((v > 1.0019) & (v < 1.0023)), v


def test_a_frequency_the_grid_cannot_carry_is_nan():
    assert np.isnan(CS.phase_speed([1.5], (1, 0, 0), 4)[0])


def test_box_modes_are_the_rigid_box_eigenfrequencies():
    modes = VS.box_modes_exact(60.0)
    f = [m[0] for m in modes]
    assert f == sorted(f)
    assert modes[0][1] == (1, 0, 0) and abs(modes[0][0] - VS.C / 8.0) < 1e-12
    assert modes[1][1] == (0, 1, 0) and abs(modes[1][0] - VS.C / 6.0) < 1e-12
