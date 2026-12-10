"""Air absorption above the top band centre (BakeConfig.air_above_8k): late noise and events."""
import numpy as np

from auralis.engine.air import (air_attenuation_db_per_m, air_subbands, event_air_db_per_s,
                                event_air_factor)
from auralis.engine.bands import CENTERS, band_masks
from auralis.engine.ir_synthesis import synthesize_ambisonic, synthesize_mono
from auralis.engine.pipeline import BakeConfig, synthesis_air_model
from auralis.engine.ism import AcousticEvent

FS, BIN = 48000, 0.001
T, H, C = 20.0, 50.0, 343.99
ABOVE = dict(temperature_c=T, humidity_percent=H, speed_of_sound=C,
             tail_from_hz=8000.0, events_above_hz=8000.0)


def _hist(seconds=2.0, alpha=0.1, V=200.0, S=210.0):
    """Echogram of a diffuse box: Eyring decay with the air of each band centre."""
    t = (np.arange(int(seconds / BIN)) + 0.5) * BIN
    m = np.asarray(air_attenuation_db_per_m(CENTERS, T, H)) / (10 * np.log10(np.e))
    rate = C * (-S * np.log(1 - alpha) + 4 * m * V) / (4 * V)
    return np.exp(-np.outer(rate, t)) * BIN, rate


def _third_t30(x, fc):
    """T30 of x in the third octave around fc (zero-phase brick-wall mask, padded)."""
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(n + FS)))
    f = np.fft.rfftfreq(nfft, 1.0 / FS)
    m = (f >= fc * 2 ** (-1 / 6)) & (f < fc * 2 ** (1 / 6))
    y = np.fft.irfft(np.fft.rfft(x, nfft) * m, nfft)[:n]
    e = np.cumsum((y ** 2)[::-1])[::-1]
    edc = 10 * np.log10(np.maximum(e / e[0], 1e-30))
    idx = np.nonzero((edc <= -5.0) & (edc >= -35.0))[0]
    slope = np.polyfit(idx / FS, edc[idx], 1)[0]
    return -60.0 / slope


def test_default_on_and_model():
    assert BakeConfig().air_above_8k is True
    cfg = BakeConfig(air_above_8k=False, air_in_band=False)
    assert synthesis_air_model(cfg, C) is None
    on = synthesis_air_model(BakeConfig(air_above_8k=True, air_in_band=False), C)
    assert on["tail_from_hz"] == 8000.0 and on["events_above_hz"] == 8000.0
    both = synthesis_air_model(BakeConfig(air_above_8k=True, air_in_band=True), C)
    assert "tail_from_hz" not in both and both["events_above_hz"] == 8000.0
    assert "events_above_hz" not in synthesis_air_model(BakeConfig(air_in_band=True, air_above_8k=False), C)


def test_top_band_split():
    f = np.fft.rfftfreq(1 << 16, 1.0 / FS)
    masks = band_masks(f, FS)
    for b in range(len(CENTERS) - 1):          # no band below the top reaches 8 kHz
        assert air_subbands(f, masks[b], CENTERS[b], ABOVE, 3.0) is None
    sub = air_subbands(f, masks[-1], CENTERS[-1], ABOVE, 3.0)
    cover = np.sum([s for s, _r in sub], axis=0)
    assert np.array_equal(cover, (masks[-1] > 0).astype(int))
    sel0, r0 = sub[0]
    assert r0 == 0.0 and f[sel0].max() < 8000.0
    rates = np.array([r for _s, r in sub[1:]])
    assert np.all(rates > 0.0) and np.all(np.diff(rates) > 0.0)
    # same rates as the full in-band correction above the centre
    full = air_subbands(f, masks[-1], CENTERS[-1], dict(ABOVE, tail_from_hz=None), 3.0)
    hi = {round(r, 12) for s, r in full if f[s].min() >= 8000.0}
    assert hi == {round(r, 12) for r in rates}


def test_late_field_above_8k_decays_at_the_iso_rate():
    hist, rate = _hist()
    off = synthesize_mono([], hist, BIN, FS, seed=3)
    on = synthesize_mono([], hist, BIN, FS, seed=3, air_model=ABOVE)
    a8 = air_attenuation_db_per_m([8000.0], T, H)[0]
    for fc in (10000.0, 12500.0, 16000.0):
        extra = (np.log(10) / 10) * (air_attenuation_db_per_m([fc], T, H)[0] - a8) * C
        expect = 6 * np.log(10) / (rate[-1] + extra)       # T60 = 13.8 / energy rate
        t_on = _third_t30(on, fc)
        assert abs(t_on / expect - 1) < 0.08, (fc, t_on, expect)
        assert _third_t30(off, fc) > 1.15 * expect
    # below 8 kHz nothing moves (the decaying sub-bands above leak a trace)
    for fc in (5000.0, 6300.0):
        assert abs(_third_t30(on, fc) / _third_t30(off, fc) - 1) < 1e-4


def test_events_lose_the_missing_air_over_their_path():
    f = np.fft.rfftfreq(512, 1.0 / FS)
    r = event_air_db_per_s(f, ABOVE)
    assert np.all(r[f <= 8000.0] == 0.0) and np.all(r[f > 8000.0] > 0.0)
    assert event_air_db_per_s(f, dict(ABOVE, events_above_hz=None)) is None
    assert event_air_db_per_s(f, None) is None
    d = 20.0
    k = np.argmin(np.abs(f - 16000.0))
    a = air_attenuation_db_per_m([f[k], 8000.0], T, H)
    assert np.isclose(20 * np.log10(event_air_factor(r, d / C)[k]), -(a[0] - a[1]) * d)
    # a direct sound at 20 m: the spectrum above 8 kHz drops by the ISO 9613-1 excess
    ev = AcousticEvent(time=d / C, amps=np.full(len(CENTERS), 1.0 / d),
                       direction=np.array([1.0, 0.0, 0.0]), order=0, kind="direct")
    hist = np.zeros((len(CENTERS), 64))
    n = 1 << 14
    base = np.abs(np.fft.rfft(synthesize_mono([ev], hist, BIN, FS), n))
    air = np.abs(np.fft.rfft(synthesize_mono([ev], hist, BIN, FS, air_model=ABOVE), n))
    fn = np.fft.rfftfreq(n, 1.0 / FS)
    for fc in (6000.0, 12000.0, 16000.0):
        j = np.argmin(np.abs(fn - fc))
        got = 20 * np.log10(air[j] / base[j])
        want = -(air_attenuation_db_per_m([fc], T, H)[0]
                 - air_attenuation_db_per_m([8000.0], T, H)[0]) * d if fc > 8000 else 0.0
        assert abs(got - want) < 0.15, (fc, got, want)


def test_off_is_bit_for_bit_and_on_keeps_the_bands_below():
    hist, _rate = _hist(seconds=0.6)
    rng = np.random.default_rng(5)
    dirs = rng.standard_normal((hist.shape[1], 3)) * 0.1
    evs = [AcousticEvent(time=t, amps=np.full(len(CENTERS), 0.1),
                         direction=np.array([0.0, 1.0, 0.0]), order=o, kind=k)
           for t, o, k in ((0.01, 0, "direct"), (0.02, 1, "specular"), (0.03, 2, "specular"))]
    a = synthesize_ambisonic(evs, hist, dirs, BIN, FS, order=1, seed=9, match="expected")
    b = synthesize_ambisonic(evs, hist, dirs, BIN, FS, order=1, seed=9, match="expected",
                             air_model=None)
    assert np.array_equal(a, b)
    c = synthesize_ambisonic(evs, hist, dirs, BIN, FS, order=1, seed=9, match="expected",
                             air_model=ABOVE)
    n = 1 << int(np.ceil(np.log2(len(a))))
    fa = np.fft.rfft(a[:, 0], n)
    fc_ = np.fft.rfft(c[:, 0], n)
    f = np.fft.rfftfreq(n, 1.0 / FS)
    low = f < 4000.0
    # the 129-tap window of the event FIRs leaks the change below 8 kHz at about -90 dB
    assert np.allclose(fa[low], fc_[low], atol=1e-4 * np.abs(fa).max())
    hi = f > 12000.0
    assert np.sum(np.abs(fc_[hi]) ** 2) < 0.9 * np.sum(np.abs(fa[hi]) ** 2)
