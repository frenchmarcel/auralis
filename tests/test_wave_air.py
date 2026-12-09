"""Air absorption applied to the wave band (air.apply_air_to_ir, BakeConfig.wave_air)."""
import numpy as np

from auralis.engine import air
from auralis.engine.air import air_attenuation_db_per_m, apply_air_to_ir


def test_frames_rebuild_the_signal_without_attenuation(monkeypatch):
    monkeypatch.setattr(air, "air_attenuation_db_per_m",
                        lambda f, *a, **k: np.zeros_like(np.asarray(f, dtype=float)))
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20000, 2))
    y = apply_air_to_ir(x, 44100, 343.0)
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < 1e-12


def test_tone_decays_as_iso9613():
    fs, f0, c = 44100, 2000.0, 343.0
    t = np.arange(int(1.5 * fs)) / fs
    x = np.sin(2 * np.pi * f0 * t)
    y = apply_air_to_ir(x, fs, c, temperature_c=20.0, humidity_percent=30.0)
    a = float(air_attenuation_db_per_m(np.array([f0]), 20.0, 30.0)[0])
    for tc in (0.3, 0.7, 1.2):
        k = int(tc * fs)
        win = slice(k - 441, k + 441)
        g = np.sqrt(np.mean(y[win] ** 2) / np.mean(x[win] ** 2))
        assert abs(20 * np.log10(g) + a * c * tc) < 0.02


def test_one_dimensional_input_keeps_its_shape():
    x = np.zeros(5000)
    x[100] = 1.0
    y = apply_air_to_ir(x, 44100, 343.0)
    assert y.shape == (5000,)
    assert abs(y.sum() - 1.0) < 1e-3


def test_wave_spectrum_applies_air_only_when_asked():
    from auralis.engine.pipeline import BakeConfig, SourceDef, _wave_spectrum
    from auralis.engine.air import config_speed_of_sound
    rng = np.random.default_rng(2)
    x = rng.standard_normal((8000, 2))
    src = SourceDef(name="s", position=np.zeros(3))
    off = BakeConfig(wave_air=False)
    assert _wave_spectrum(x, src, off, 300.0) is x
    on = BakeConfig(wave_air=True, temperature_c=18.0, humidity_percent=40.0)
    y = _wave_spectrum(x, src, on, 300.0)
    ref = apply_air_to_ir(x, on.fs, config_speed_of_sound(on), 18.0, 40.0, on.pressure_kpa)
    assert np.array_equal(y, ref)
