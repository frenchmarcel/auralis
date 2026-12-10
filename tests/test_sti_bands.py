# -*- coding: utf-8 -*-
"""STI qualification bands (IEC 60268-16) and the public-address speech level of the STI."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auralis.engine import speech  # noqa: E402
from auralis.engine.parameters import extra_metrics, mask_wave_only  # noqa: E402


def test_band_edges():
    """Each band starts at its lower limit (inclusive) and is 0.04 wide from J to A; the STI
    is taken as reported, rounded half up to two decimals."""
    cases = {1.0: "A+", 0.76: "A+", 0.754: "A", 0.72: "A", 0.714: "B", 0.68: "B",
             0.64: "C", 0.60: "D", 0.56: "E", 0.52: "F", 0.48: "G", 0.44: "H", 0.40: "I",
             0.36: "J", 0.354: "U", 0.0: "U"}
    for v, band in cases.items():
        assert speech.qualification_band(v) == band, v
    assert speech.qualification_band(None) is None
    assert speech.qualification_band(float("nan")) is None
    # reported to two decimals: 0.5995 is 0.60 (D), 0.5949 is 0.59 (E)
    assert speech.qualification_band(0.5995) == "D"
    assert speech.qualification_band(0.5949) == "E"
    assert speech.qualification_band(0.715) == "A"
    assert speech.qualification_band(0.72 - 1e-12) == "A"


def test_band_table_is_contiguous():
    labels = [b[0] for b in speech.QUALIFICATION_BANDS]
    assert labels == ["A+", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "U"]
    lows = [b[1] for b in speech.QUALIFICATION_BANDS[:-1]]
    assert np.allclose(-np.diff(lows), 0.04)
    for label, low, nominal in speech.QUALIFICATION_BANDS:
        if nominal is not None:
            assert abs(nominal - (low + 0.02)) < 1e-12
            assert speech.qualification_band(nominal) == label


def test_standard_cases_fall_in_their_bands():
    """IEC 60268-16 C.3.2 (uniform modulation depth m): the STI the standard gives, and the
    band it falls in."""
    for m, sti, band in ((0.2, 0.30, "U"), (0.3, 0.38, "J"), (0.4, 0.44, "H"), (0.5, 0.50, "G"),
                         (0.6, 0.56, "E"), (0.7, 0.62, "D"), (0.8, 0.70, "B"), (0.9, 0.82, "A+")):
        got = speech.sti(np.full((7, 14), m))["sti"]
        assert abs(got - sti) < 0.01, (m, got)
        assert speech.qualification_band(got) == band, (m, got)


def test_signal_levels_talker_and_source():
    g = np.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0])
    spl = np.full(7, 70.0)
    talker = speech.signal_levels("talker", g_db=g, spl_db=spl, effort="raised")
    # the formula the results always used, bit for bit
    assert np.array_equal(talker, speech.speech_levels_1m("raised") + g - 20.0)
    assert np.array_equal(speech.signal_levels("source", g_db=g, spl_db=spl), spl)
    with pytest.raises(ValueError):
        speech.signal_levels("loud", g_db=g)
    with pytest.raises(ValueError):
        speech.signal_levels("source", g_db=g)


def _fake_result(spl_db):
    fs, bin_dt = 8000, 0.001
    t = np.arange(int(0.6 * fs)) / fs
    rng = np.random.default_rng(1)
    ir = rng.standard_normal(len(t)) * np.exp(-6.91 * t / 0.6)
    ir[0] = 4.0
    n_bins = 600
    hist = np.tile(np.exp(-6.91 * np.arange(n_bins) * bin_dt / 0.6), (7, 1))
    res = SimpleNamespace(
        fs=fs, hist=hist, dirs=np.zeros((n_bins, 3)), events=[],
        config=SimpleNamespace(bin_dt=bin_dt),
        metrics={"g_bands": [5.0] * 7, "spl_bands": list(spl_db)})
    return res, ir


def test_pair_sti_modes_and_band():
    src = SimpleNamespace(position=[0.0, 0.0, 1.5])
    rcv = SimpleNamespace(position=[4.0, 1.0, 1.2])
    res, ir = _fake_result(np.full(7, 75.0))
    noise = {"background_noise": "NC-40"}
    talker = extra_metrics(res, ir, src, rcv, dict(noise))
    same = extra_metrics(res, ir, src, rcv, dict(noise, sti_mode="talker"))
    assert talker == same                                  # the default is the talker
    assert np.allclose(talker["STI_signal_db"], speech.speech_levels_1m("normal") + 5.0 - 20.0)
    pa = extra_metrics(res, ir, src, rcv, dict(noise, sti_mode="source"))
    assert np.allclose(pa["STI_signal_db"], 75.0)
    # a loud loudspeaker beats a talker at 1 m in the same noise
    assert pa["STI"] > talker["STI"]
    for m in (talker, pa):
        assert m["STI_band"] == speech.qualification_band(m["STI"])
    # a quiet loudspeaker in the same noise loses intelligibility
    res_q, _ = _fake_result(np.full(7, 30.0))
    quiet = extra_metrics(res_q, ir, src, rcv, dict(noise, sti_mode="source"))
    assert quiet["STI"] < pa["STI"] and quiet["STI_band"] == "U"
    masked = mask_wave_only(dict(pa, T30=[1.0] * 7), 300.0)
    assert masked["STI"] is None and masked["STI_band"] is None
