"""RS1 source and microphone heights per condition, from the scene descriptions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "BRAS"))
import bras_simple  # noqa: E402


def _sofa_like():
    """Pairs with the heights of the Rigid SOFA file (receivers 0.24 m too high)."""
    ls = {1: (2.902, 1.500), 2: (3.379, 2.121), 3: (4.000, 2.598)}
    mp = {1: (8.098, 1.740), 2: (7.621, 2.361), 3: (7.000, 2.838), 4: (8.098, 1.813)}
    out = {}
    for i, (xs, zs) in ls.items():
        for j, (xm, zm) in mp.items():
            out["LS%d-MP%d" % (i, j)] = (np.array([xs, 2.985, zs]),
                                          np.array([xm, 2.985, zm]), np.zeros(4), 44100)
    return out


def test_rigid_heights_are_the_diagram():
    p = bras_simple.fix_scene1_positions(_sofa_like(), "Rigid")
    assert p["LS1-MP1"][0][2] == 1.500 and p["LS1-MP1"][1][2] == 1.500
    assert p["LS2-MP4"][0][2] == 2.121 and p["LS2-MP4"][1][2] == 1.573
    assert p["LS3-MP3"][1][2] == 2.598


def test_diffuse_is_lifted_by_the_high_slats():
    """The Diffuse diagram puts every transducer 240 mm higher (LS1 at 1740 mm)."""
    p = bras_simple.fix_scene1_positions(_sofa_like(), "Diffuse")
    assert np.isclose(p["LS1-MP1"][0][2], 1.740)
    assert np.isclose(p["LS3-MP1"][0][2], 2.838)
    assert np.isclose(p["LS2-MP4"][1][2], 1.813)
    assert np.isclose(p["LS2-MP3"][1][2], 2.838)
    # x and y are never touched
    assert p["LS2-MP1"][0][0] == 3.379 and p["LS2-MP1"][1][1] == 2.985


def test_absorbing_keeps_rigid_heights_and_no_lift_replays_old_geometry():
    """The Rockfon impedance sits on z = 0 (top of the layer), so the 20 mm lift of
    the Absorbing diagram cancels; --no-lift gives Rigid heights everywhere."""
    rigid = bras_simple.fix_scene1_positions(_sofa_like(), "Rigid")
    absorb = bras_simple.fix_scene1_positions(_sofa_like(), "Absorbing")
    old = bras_simple.fix_scene1_positions(_sofa_like(), "Diffuse", lift=False)
    for k in rigid:
        for i in (0, 1):
            assert np.array_equal(rigid[k][i], absorb[k][i])
            assert np.array_equal(rigid[k][i], old[k][i])


def test_woofer_offset_follows_the_tilted_loudspeaker():
    """The woofer sits 44 mm below the BRAS point along the loudspeaker vertical: LS1 is
    tilted 30 deg down, so the point moves 22 mm back (-x) and 38.1 mm down."""
    src = np.array([2.902, 2.985, 1.500])
    w = bras_simple.scene1_source_point(src, "LS1-MP1", bras_simple.GENELEC_WOOFER_DZ)
    assert np.allclose(w - src, [-0.022, 0.0, -0.044 * np.cos(np.radians(30))], atol=1e-9)
    w3 = bras_simple.scene1_source_point(src, "LS3-MP2", -0.044)
    assert np.allclose(w3 - src, [-0.044 * np.sin(np.radians(60)), 0.0, -0.022], atol=1e-9)
    assert np.array_equal(bras_simple.scene1_source_point(src, "LS2-MP1", 0.0), src)
