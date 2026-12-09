"""Late-field statistics options: tail_seed (independent noise per position) and tail_match."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from auralis.engine import rirmetrics as rm  # noqa: E402
from auralis.engine.ir_synthesis import (synthesize_ambisonic, synthesize_binaural,  # noqa: E402
                                         synthesize_mono, synthesize_stereo)
from auralis.engine.ism import AcousticEvent  # noqa: E402
from auralis.engine.pipeline import BakeConfig, synthesis_seed, tail_match_mode  # noqa: E402

FS = 16000
DT = 0.001


def _scene(n_bins=1500, t60=1.2):
    t = (np.arange(n_bins) + 0.5) * DT
    hist = np.zeros((7, n_bins))
    env = np.where(t > 0.006, np.exp(-13.8155 * t / t60), 0.0)
    hist[:] = env / env.sum() * 4.0
    ev = [AcousticEvent(time=0.004, amps=np.ones(7), direction=np.array([1.0, 0.0, 0.0]),
                        order=0, kind="direct")]
    return ev, hist, np.zeros((n_bins, 3))


def test_defaults_are_one_realisation_per_position():
    cfg = BakeConfig()
    assert cfg.tail_seed == "position" and cfg.tail_match == "expected"
    assert synthesis_seed(cfg, [1.0, 2.0, 3.0], [0.0, 0.0, 1.0]) != \
        synthesis_seed(cfg, [-4.0, 2.0, 3.0], [5.0, 0.0, 1.0])


def test_fixed_seed_is_shared_by_every_position():
    cfg = BakeConfig(tail_seed="fixed")
    assert synthesis_seed(cfg, [1.0, 2.0, 3.0], [0.0, 0.0, 1.0]) == cfg.seed ^ 0x5DEECE66D
    assert synthesis_seed(cfg, [1.0, 2.0, 3.0], [0.0, 0.0, 1.0]) == \
        synthesis_seed(cfg, [-4.0, 2.0, 3.0], [5.0, 0.0, 1.0])


def test_position_seed_is_reproducible_and_distinct():
    cfg = BakeConfig(tail_seed="position")
    a = synthesis_seed(cfg, [0.931, -2.547, 0.723], [-0.993, 1.426, 1.23])
    assert a == synthesis_seed(cfg, [0.931, -2.547, 0.723], [-0.993, 1.426, 1.23])
    assert a == synthesis_seed(cfg, [0.9312, -2.547, 0.723], [-0.993, 1.426, 1.23])
    assert a != synthesis_seed(cfg, [0.931, -2.547, 0.723], [-0.993, 1.427, 1.23])
    assert a != synthesis_seed(cfg, [-0.993, 1.426, 1.23], [0.931, -2.547, 0.723])
    assert 0 <= a < 2 ** 32


def test_unknown_values_are_refused():
    with pytest.raises(ValueError):
        synthesis_seed(BakeConfig(tail_seed="random"), [0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError):
        tail_match_mode(BakeConfig(tail_match="bin"))
    ev, hist, dirs = _scene(200)
    with pytest.raises(ValueError):
        synthesize_mono(ev, hist, DT, FS, match="bin")


def _tail_energy(x):
    k = int(0.02 * FS)
    return float(np.sum(np.asarray(x)[k:] ** 2))


def test_expected_match_keeps_the_energy_on_average():
    """Same total tail energy as the window match, within the chi-square scatter."""
    ev, hist, dirs = _scene()
    for fn in (lambda m, s: synthesize_mono(ev, hist, DT, FS, seed=s, match=m),
               lambda m, s: synthesize_ambisonic(ev, hist, dirs, DT, FS, order=1, seed=s,
                                                 match=m)[:, 0],
               lambda m, s: synthesize_binaural(ev, hist, dirs, DT, FS, 343.0, seed=s,
                                                normalize=False, match=m)[0],
               lambda m, s: synthesize_stereo(ev, hist, dirs, DT, FS, 343.0, seed=s,
                                              match=m)[0]):
        r = [_tail_energy(fn("expected", s)) / _tail_energy(fn("window", s)) for s in range(4)]
        assert abs(np.mean(r) - 1.0) < 0.08, r


def test_expected_match_restores_the_decay_fluctuations():
    """With independent seeds, the window match scatters the EDT about half as much as a
    Gaussian field (Schroeder 1962). In a 1 kHz octave at T = 1.2 s, the
    scatter of a 10 dB decay is a few percent."""
    ev, hist, dirs = _scene()

    def edt_1k(match, seed):
        ir = synthesize_ambisonic(ev, hist, dirs, DT, FS, order=1, seed=seed, match=match)[:, 0]
        return rm.band_metrics(ir, FS)["EDT"][3]

    win = np.array([edt_1k("window", s) for s in range(16)])
    exp = np.array([edt_1k("expected", s) for s in range(16)])
    assert np.std(exp) > 1.5 * np.std(win)
    assert 0.01 < np.std(exp) / 1.2 < 0.15
    assert abs(np.mean(exp) / np.mean(win) - 1.0) < 0.08
