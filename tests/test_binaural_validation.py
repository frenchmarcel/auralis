"""Binaural validation harness: its interaural estimators on synthetic signals (no data)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "BRAS", "CR2"))
import binaural_validation as BV  # noqa: E402

FS = 44100


def _pair(delay_s, gain_r=1.0, n=8192, k0=2000):
    """A band-limited click at k0 on the left ear, delayed by delay_s and scaled on the right."""
    f = np.fft.rfftfreq(n, 1.0 / FS)
    spec = np.exp(-2j * np.pi * f * k0 / FS) * (f < 16000)
    left = np.fft.irfft(spec, n)
    right = gain_r * np.fft.irfft(spec * np.exp(-2j * np.pi * f * delay_s), n)
    return np.stack([left, right], axis=1), k0


def test_itd_sign_and_size():
    x, k0 = _pair(200e-6)                 # right ear late: source on the left, ITD > 0
    assert abs(BV.itd_xcorr(x, FS, k0) - 200.0) < 3.0
    assert abs(BV.itd_onset(x, FS, k0) - 200.0) < 15.0
    x, k0 = _pair(-120e-6)
    assert abs(BV.itd_xcorr(x, FS, k0) + 120.0) < 3.0


def test_ild_and_coherence():
    x, k0 = _pair(0.0, gain_r=0.5)
    ild = BV.spectrum_bands(BV.direct_window(x, FS, k0), FS, BV.DIRECT_THIRDS)
    assert np.allclose(BV.db(ild[:, 0]) - BV.db(ild[:, 1]), 20 * np.log10(2), atol=1e-6)
    assert np.allclose(BV.coherence_bands(x, FS, [500, 1000, 4000]), 1.0, atol=1e-9)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((1 << 17, 2))
    assert np.all(np.abs(BV.coherence_bands(noise, FS, [1000, 4000])) < 0.1)


def test_iacc_bounds():
    x, _k0 = _pair(300e-6)
    assert abs(BV.iacc(x) - 1.0) < 2e-3          # fractional lag: 0.955 at integer lags
    rng = np.random.default_rng(2)
    assert BV.iacc(rng.standard_normal((1 << 16, 2))) < 0.05


def test_band_split_keeps_energy():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(1 << 15)
    bands = BV.band_split(x, FS, BV.THIRDS, 3)
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    X = np.abs(np.fft.rfft(x)) ** 2
    inside = X[(f >= 63 / 2 ** (1 / 6)) & (f < 16000 * 2 ** (1 / 6))].sum() / X.sum()
    ratio = (bands ** 2).sum() / (x ** 2).sum()
    assert abs(ratio - inside) < 0.02
