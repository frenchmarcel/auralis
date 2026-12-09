"""In-band air absorption of the late noise (BakeConfig.air_in_band, air.air_subbands)."""
import numpy as np

from auralis.engine import rirmetrics as rm
from auralis.engine.air import air_attenuation_db_per_m, air_subbands, masked_noise
from auralis.engine.bands import CENTERS, band_masks
from auralis.engine.ir_synthesis import synthesize_mono
from auralis.engine.pipeline import BakeConfig

FS, BIN = 32000, 0.001
AIR = dict(temperature_c=18.2, humidity_percent=47.6, speed_of_sound=342.0)


def _reverberant_hist(seconds=3.0, alpha=0.016, V=121.5, S=186.0):
    """Echogram of a diffuse room decaying at Eyring's rate with the band-centre air."""
    t = (np.arange(int(seconds / BIN)) + 0.5) * BIN
    m = np.asarray(air_attenuation_db_per_m(CENTERS, 18.2, 47.6)) / (10 * np.log10(np.e))
    rate = AIR["speed_of_sound"] * (-S * np.log(1 - alpha) + 4 * m * V) / (4 * V)
    return np.exp(-np.outer(rate, t)) * BIN, rate


def test_default_off_and_band_split():
    assert BakeConfig().air_in_band is False
    f = np.fft.rfftfreq(1 << 16, 1.0 / FS)
    masks = band_masks(f, FS)
    assert air_subbands(f, masks[0], CENTERS[0], AIR, 0.1) is None     # below 0.1 dB
    low = air_subbands(f, masks[0], CENTERS[0], AIR, 3.0)
    assert max(abs(r) for _s, r in low) * 3.0 < 0.1                   # 125 Hz: < 1 dB in 3 s
    sub = air_subbands(f, masks[6], CENTERS[6], AIR, 3.0)
    assert sub is not None and len(sub) > 10
    # the twelfth octaves partition the band's support
    cover = np.sum([s for s, _r in sub], axis=0)
    assert np.array_equal(cover, (masks[6] > 0).astype(int))
    rates = np.array([r for _s, r in sub])
    assert rates.min() < 0.0 < rates.max()        # below the centre slower, above faster


def test_masked_noise_plain_part_is_the_band_noise():
    rng = np.random.default_rng(0)
    n = 4000
    f = np.fft.rfftfreq(n, 1.0 / FS)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * band_masks(f, FS)[6]
    plain, air = masked_noise(spec, n, n, FS, air_subbands(f, band_masks(f, FS)[6], 8000.0, AIR, 1.0))
    assert np.allclose(plain, np.fft.irfft(spec, n), atol=1e-12)
    assert np.allclose(air[:5], plain[:5], atol=1e-3 * np.abs(plain).max())
    a, b = masked_noise(spec, n, n, FS)
    assert a is b


def test_reverberant_8k_decay_follows_its_slowest_frequencies_not_the_band_mix():
    hist, rate = _reverberant_hist()
    off = rm.band_metrics(synthesize_mono([], hist, BIN, FS, seed=1), FS)["T30"]
    on = rm.band_metrics(synthesize_mono([], hist, BIN, FS, seed=1, air_model=AIR), FS)["T30"]
    centre = 3 * np.log(10) * 2 / rate                     # T60 = 13.8 / energy rate
    # 1 kHz: the air hardly changes within the octave
    assert abs(on[3] - off[3]) < 0.02 * off[3]
    # 8 kHz: the 4 kHz band's slow tail leaked into the octave without the correction
    assert off[6] > 1.7 * centre[6]
    assert centre[6] < on[6] < 0.8 * off[6]
