#!/usr/bin/env python3
"""Binaural validation against the measured BRIRs of BRAS: FABIAN at MP6, QSC-K8 at LS3-LS7, rooms CR2-CR4."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import listening_test as LT  # noqa: E402
from auralis.engine import rirmetrics as rm  # noqa: E402
from auralis.engine.bands import CENTERS, band_edges  # noqa: E402
from auralis.engine.directivity import Directivity  # noqa: E402
from auralis.engine.pipeline import (ReceiverDef, SourceDef, bake_pair, wave_ear_half,  # noqa: E402
                                     source_low_bands)
from auralis.engine.project import build_config, build_scene  # noqa: E402
from auralis.engine.wavio import read_wav, write_wav  # noqa: E402

SCENES = os.path.join(REPO, "data_bras", "1 Scene descriptions")
ROOMS = {
    "CR2": ("CR2 small room (seminar room)", os.path.join(REPO, "BRAS", "CR2"),
            "cr2_dodecahedron_fitted31_dir.json"),
    "CR3": ("CR3 medium room (chamber music hall)", os.path.join(REPO, "BRAS", "CR3"),
            "cr3_dodecahedron_fitted31_dir.json"),
    "CR4": ("CR4 large room (auditorium)", os.path.join(REPO, "BRAS", "CR4"),
            "cr4_dodecahedron_fitted31_dir.json"),
}
OCT = [125, 250, 500, 1000, 2000, 4000, 8000]
THIRDS = [63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
          2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]
DIRECT_THIRDS = [t for t in THIRDS if t >= 1600]
# BakeConfig fields set from the command line (--set KEY=VALUE) on top of each manifest
ENGINE_SET = {}
# just noticeable differences used for the shares
JND = {"IACC": 0.075, "ILD": 1.0, "ITD_us": 20.0, "T30": 0.05, "EDT": 0.05, "C50": 1.0,
       "level": 1.0}
EARLY_S = 0.080
# --engine KEY=VALUE: BakeConfig fields set on top of the room's manifest (they tag the WAV names)
ENGINE = {}
SPECTRUM_EARLY_S = 0.050
# windows of the late IACC per octave, seconds after the onset
LATE_WINDOWS_S = ((0.080, 0.200), (0.200, 0.500), (0.500, 1.000))


# ---------------------------------------------------------------- data
def measured(room):
    """Measured BRIRs at the neutral head orientation: ({LS: (n, 2) left first},
    {LS: emitter position}, head position, fs)."""
    import h5py
    folder = ROOMS[room][0]
    path = os.path.join(SCENES, folder, "BRIRs", "%s_BRIRs.sofa" % room)
    with h5py.File(path, "r") as f:
        m = int(np.argmin(np.abs(np.array(f["ListenerView"])[:, 0])))
        ir = np.array(f["Data.IR"][m], dtype=np.float64)                # (2, E, N)
        ids = np.array(f["EmitterID"]).ravel().astype(int)
        em = np.array(f["EmitterPosition"], dtype=np.float64)[:, :, 0]
        head = np.array(f["ListenerPosition"], dtype=np.float64)[0]
        ears_y = np.array(f["ReceiverPosition"], dtype=np.float64)[:, 1, 0]
        fs = int(np.array(f["Data.SamplingRate"]).ravel()[0])
    if ears_y[0] < ears_y[1]:                                            # SOFA: +y = left
        ir = ir[::-1]
    names = ["LS%d" % i for i in ids]
    return ({n: ir[:, e].T.copy() for e, n in enumerate(names)},
            {n: em[e] for e, n in enumerate(names)}, head, fs)


def positions(room, out_dir):
    """({LS: emitter position}, head position) of the BRIR set, from the SOFA file, kept
    in <out_dir>/<room>_positions.json so that a machine without the 480 MB SOFA file can
    simulate."""
    path = os.path.join(out_dir, "%s_positions.json" % room)
    sofa = os.path.join(SCENES, ROOMS[room][0], "BRIRs", "%s_BRIRs.sofa" % room)
    if os.path.exists(sofa):
        _m, em, head, _fs = measured(room)
        with open(path, "w") as fh:
            json.dump({"emitters": {k: v.tolist() for k, v in em.items()},
                       "head": head.tolist()}, fh, indent=1)
    elif not os.path.exists(path):
        raise SystemExit("%s: neither %s nor %s" % (room, sofa, path))
    with open(path) as fh:
        d = json.load(fh)
    return {k: np.asarray(v) for k, v in d["emitters"].items()}, np.asarray(d["head"])


def measured_omni(room):
    """Omni RIRs of the dodecahedron session: list of (n,) responses, fs."""
    import h5py
    folder = ROOMS[room][0]
    path = os.path.join(SCENES, folder, "RIRs", "%s_RIRs_Dodecahedron.sofa" % room)
    with h5py.File(path, "r") as f:
        ir = np.array(f["Data.IR"], dtype=np.float64)                    # (M, R, E, N)
        fs = int(np.array(f["Data.SamplingRate"]).ravel()[0])
    return [ir[0, r, e] for r in range(ir.shape[1]) for e in range(ir.shape[2])], fs


def horizontal(v):
    v = np.array([v[0], v[1], 0.0])
    return v / np.linalg.norm(v)


def head_forward(emitters, head):
    """FABIAN faces LS7 at ListenerView 0 (BRAS documentation, 2.1): the horizontal
    direction from the head to LS7."""
    return horizontal(emitters["LS7"] - head)


# ---------------------------------------------------------------- simulation
def simulate(room, out_dir, emitters, head, dalpha=None, allow=True):
    """Raw simulated responses {LS: (n, 3)} (left, right, omni W): published configuration
    of the room, FABIAN head, QSC-K8 aimed as measured, plus dalpha per octave when given.
    One float32 WAV per source, so a rerun resumes; allow=False refuses to simulate."""
    _folder, base, manifest = ROOMS[room]
    man = json.load(open(os.path.join(base, manifest)))
    tag = ""
    if dalpha is not None:
        man = LT.with_extra_absorption(man, np.asarray(dalpha))
        tag = "_fit" + "_".join("%03d" % round(1000 * a) for a in dalpha)
    if ENGINE:
        man = dict(man, engine=dict(man.get("engine", {}), **ENGINE))
        tag += "".join("_%s%s" % (k, v) for k, v in sorted(ENGINE.items()))
    scene = build_scene(man, base)
    cfg = build_config(man)
    for key, val in ENGINE_SET.items():
        if not hasattr(cfg, key):
            raise SystemExit("--set %s: unknown BakeConfig field" % key)
        setattr(cfg, key, val)
    if not os.path.exists(LT.HRTF):
        raise SystemExit("FABIAN head missing: %s (see data_hrtf/README.md)" % LT.HRTF)
    cfg.hrtf_path = LT.HRTF
    if int(getattr(cfg, "ambisonic_order", 0)) < 1:
        cfg.ambisonic_order = 1            # W: the omni response at the head position
    dirv = Directivity(np.asarray(LT.qsc()["table"]), name="QSC_K8")
    fwd_head = head_forward(emitters, head)
    rcv = ReceiverDef("MP6", position=head, forward=fwd_head)
    sims = {}
    for ls, pos in sorted(emitters.items()):
        path = os.path.join(out_dir, "%s_%s%s_sim.wav" % (room, ls, tag))
        if not os.path.exists(path):
            if not allow:
                raise SystemExit("%s missing and --no-simulate given" % path)
            t0 = time.time()
            # LS3-LS6 were turned and tilted towards the head, LS7 (on a stand) was not
            fwd = (-fwd_head if ls == "LS7" else (head - pos) / np.linalg.norm(head - pos))
            src = SourceDef(ls, pos, directivity=dirv, forward=fwd)
            low = None
            if cfg.fdtd:
                low, err = source_low_bands(scene, src, [rcv], cfg)
                if err:
                    raise SystemExit("wave band of %s %s failed: %s" % (room, ls, err))
            res = bake_pair(scene, src, rcv, cfg, low)
            if res.fs != 44100:
                raise SystemExit("simulated at %d Hz, the BRIRs are at 44100" % res.fs)
            out = np.concatenate([res.ir, res.ambi[:, :1]], axis=1)
            write_wav(path, out.astype(np.float32), res.fs)
            print("  %s %s%s simulated in %.0f s (wave-band ears at +-%.3f m)"
                  % (room, ls, tag, time.time() - t0, wave_ear_half(cfg)), flush=True)
        x, _fs = read_wav(path)
        sims[ls] = np.asarray(x, dtype=np.float64)
    return sims, scene


def prepare(raw, meas, fs, eq):
    """BRAS processing on the simulated set: speaker on-axis response and band-pass, one
    delay (LS7 onsets aligned) and one gain (BRAS rule on LS7's ears) for all speakers.
    The omni channel W gets the same delay and gain."""
    n = len(meas["LS7"])
    sim = {ls: LT.chain(ir, fs, eq) for ls, ir in raw.items()}
    d = LT.onset(meas["LS7"], fs) - LT.onset(sim["LS7"][:, :2], fs)
    sim = {ls: LT.shift(ir, d, n) for ls, ir in sim.items()}
    g = LT.bras_gain(meas["LS7"], fs) / LT.bras_gain(sim["LS7"][:, :2], fs)
    return {ls: ir * g for ls, ir in sim.items()}, d, g


def t20_ears(irs, fs):
    """T20 per octave, mean over the speakers and the two ears."""
    v = [rm.band_metrics_at(ir[:, e], fs, OCT)["T20"] for ir in irs.values() for e in (0, 1)]
    return np.array([np.mean([x[b] for x in v if x[b] is not None]) for b in range(len(OCT))])


def session_fit(room, out_dir, emitters, head, meas, fs, eq, scene, allow=True):
    """LABELLED EXCEPTION, secondary result only: a uniform absorption per octave that
    brings the simulated T20 of the BRIR set to the measured T20 of the BRIR session
    (Sabine increment, two passes). Returns (prepared set, added alpha)."""
    t_meas = t20_ears(meas, fs)
    sim, _d, _g = prepare(simulate(room, out_dir, emitters, head, allow=allow)[0], meas, fs, eq)
    fit = np.zeros(len(OCT))
    for _ in range(2):
        inc, _vol, _area = LT.sabine_increment(scene, t20_ears(sim, fs), t_meas)
        fit = np.round(fit + inc, 3)
        sim, _d, _g = prepare(simulate(room, out_dir, emitters, head, fit, allow)[0],
                              meas, fs, eq)
        if np.abs(t20_ears(sim, fs) / t_meas - 1).max() < 0.03:
            break
    return sim, fit


# ---------------------------------------------------------------- analysis tools
def band_split(x, fs, centers, frac):
    """(len(centers), n): x filtered in 1/frac-octave bands, zero-phase raised-cosine masks
    (as rirmetrics.octave_split), with one second of silence in front against the
    pre-ringing of the zero-phase filters."""
    pad = int(fs)
    x = np.concatenate([np.zeros(pad), np.asarray(x, dtype=np.float64)])
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(n + fs)))
    X = np.fft.rfft(x, nfft)
    f = np.maximum(np.fft.rfftfreq(nfft, 1.0 / fs), 1e-6)
    half = 2.0 ** (0.5 / frac)
    tr = 0.18 if frac == 1 else 0.06
    out = np.empty((len(centers), n - pad))
    for i, fc in enumerate(centers):
        lo, hi = fc / half, fc * half
        wl, wh = tr * lo, tr * hi
        m = np.ones_like(f)
        m[f < lo - wl] = 0.0
        r = (f >= lo - wl) & (f < lo + wl)
        m[r] = np.sqrt(0.5 * (1 + np.sin(np.pi * (f[r] - lo) / (2 * wl))))
        m[f > hi + wh] = 0.0
        r = (f > hi - wh) & (f <= hi + wh)
        m[r] *= np.sqrt(0.5 * (1 - np.sin(np.pi * (f[r] - hi) / (2 * wh))))
        out[i] = np.fft.irfft(X * m, nfft)[pad:n]
    return out


def db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def lowpass(x, fs, fc):
    """Zero-phase low-pass (raised-cosine ramp over +-20 % of fc) along axis 0."""
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(n + fs)))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    m = np.clip(0.5 * (1 - np.sin(np.pi * (f - fc) / (2 * 0.2 * fc))), 0, 1)
    m[f < 0.8 * fc] = 1.0
    m[f > 1.2 * fc] = 0.0
    return np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * m[:, None], nfft, axis=0)[:n]


def direct_window(ir, fs, k0, pre=0.0003, post=0.0012, ramp=0.00015):
    """The direct sound only: pre/post seconds around the onset, flat with raised-cosine
    ramps of `ramp` seconds at both ends. A Hann window over the whole span would weigh
    the two ears differently for a lateral source (up to 3 dB for 0.2 ms of ITD). The
    floor reflection arrives 1.4 ms or more after the direct sound in every pair."""
    a, b = max(k0 - int(round(pre * fs)), 0), k0 + int(round(post * fs))
    w = np.ones(b - a)
    r = int(round(ramp * fs))
    edge = 0.5 * (1 - np.cos(np.pi * (np.arange(r) + 0.5) / r))
    w[:r] *= edge
    w[len(w) - r:] *= edge[::-1]
    return ir[a:b] * w[:, None]


def itd_xcorr(ir, fs, k0):
    """ITD (microseconds, > 0 when the left ear leads) from the interaural cross-correlation
    of the direct sound below 1.5 kHz, lag resolution fs / 32."""
    x = lowpass(ir[:, :2], fs, 1500.0)
    w = direct_window(x, fs, k0, pre=0.0005, post=0.0015)
    up = 32
    nfft = 1 << int(np.ceil(np.log2(4 * len(w))))
    L, R = np.fft.rfft(w[:, 0], nfft), np.fft.rfft(w[:, 1], nfft)
    cc = np.fft.irfft(np.conj(L) * R, nfft * up) * up
    m = int(0.001 * fs * up)
    lags = np.concatenate([np.arange(0, m + 1), np.arange(-m, 0)])
    vals = np.concatenate([cc[:m + 1], cc[-m:]])
    return float(lags[int(np.argmax(vals))] / (fs * up) * 1e6)


def itd_onset(ir, fs, k0, thr_db=-10.0):
    """ITD (microseconds) from the onset of each ear: causal 4th-order Butterworth low-pass
    at 3 kHz (a zero-phase filter rings before the onset and moves the threshold crossing),
    upsampled 32 times, first crossing of thr_db below that ear's peak."""
    x = np.asarray(ir[:, :2], dtype=np.float64)
    nfft = 1 << int(np.ceil(np.log2(len(x) + fs)))
    H = LT.butter_response(np.fft.rfftfreq(nfft, 1.0 / fs), fs, 3000.0, False)
    x = np.fft.irfft(np.fft.rfft(x, nfft, axis=0) * H[:, None], nfft, axis=0)[:len(x)]
    w = direct_window(x, fs, k0, pre=0.0005, post=0.0015)
    up = 32
    n = len(w) * up
    y = np.fft.irfft(np.fft.rfft(w, axis=0), n, axis=0)
    t = []
    for e in (0, 1):
        a = np.abs(y[:, e])
        t.append(int(np.argmax(a >= a.max() * 10 ** (thr_db / 20))))
    return float((t[1] - t[0]) / (fs * up) * 1e6)


def spectrum_bands(seg, fs, centers, nfft=8192):
    """Energy per band (centers, third octaves) of a short windowed segment (n, 2)."""
    X = np.abs(np.fft.rfft(seg, nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    h = 2 ** (1 / 6)
    return np.array([X[(f >= c / h) & (f < c * h)].sum(axis=0) for c in centers])


def iacc(x, fs=44100, up=4):
    """Max over |tau| <= 1 ms of the normalised interaural cross-correlation, evaluated
    `up` times finer than the sampling: at integer lags, a fractional ITD would lower the
    IACC of the direct sound (to 0.84 at 8 kHz for half a sample)."""
    l, r = x[:, 0], x[:, 1]
    nfft = 1 << int(np.ceil(np.log2(2 * len(l))))
    cc = np.fft.irfft(np.fft.rfft(l, nfft) * np.conj(np.fft.rfft(r, nfft)), nfft * up) * up
    m = int(round(0.001 * fs * up))
    lags = np.concatenate([cc[:m + 1], cc[-m:]])
    den = np.sqrt(np.sum(l * l) * np.sum(r * r))
    return float(np.max(np.abs(lags)) / den) if den > 0 else float("nan")


def coherence_bands(x, fs, centers):
    """Interaural coherence per band, Re(sum X_L X_R*) / sqrt(sum |X_L|^2 sum |X_R|^2)
    (the definition the engine uses for the diffuse field of an HRTF set)."""
    nfft = int(2 ** np.ceil(np.log2(len(x))))
    L, R = np.fft.rfft(x[:, 0], nfft), np.fft.rfft(x[:, 1], nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    h = 2 ** (1 / 6)
    out = []
    for c in centers:
        s = (f >= c / h) & (f < c * h)
        out.append(float(np.sum((L[s] * np.conj(R[s])).real)
                         / np.sqrt(np.sum(np.abs(L[s]) ** 2) * np.sum(np.abs(R[s]) ** 2))))
    return out


def fabian_coherence(fs, centers):
    """Diffuse-field interaural coherence of the FABIAN set: per third octave on the
    same definition, and per engine band as the engine uses it for the tail."""
    from auralis.engine.hrtf_sofa import HrtfSet
    hs = HrtfSet(LT.HRTF, fs)
    f, sll, srr, slr = hs._diffuse_spectra(8192)
    h = 2 ** (1 / 6)
    third = []
    for c in centers:
        s = (f >= c / h) & (f < c * h)
        third.append(float(slr.real[s].sum() / np.sqrt(sll[s].sum() * srr[s].sum())))
    lo, hi = band_edges(fs)
    band = hs.band_coherence()
    step = [float(band[int(np.clip(np.searchsorted(hi, c), 0, len(CENTERS) - 1))])
            for c in centers]
    return third, step, hs.wave_ear_half()


# ---------------------------------------------------------------- per-response analysis
def analyse(ir, fs, k0):
    """Every binaural quantity of one response (n, 2+), onset k0."""
    ears = ir[:, :2]
    out = {}
    a = max(k0 - int(0.001 * fs), 0)
    thirds = np.stack([band_split(ears[:, e], fs, THIRDS, 3) for e in (0, 1)], axis=-1)
    full = (thirds ** 2).sum(axis=1)                                     # (bands, 2)
    early = (thirds[:, a:k0 + int(SPECTRUM_EARLY_S * fs)] ** 2).sum(axis=1)
    out["spec_full_db"] = db(full).tolist()
    out["spec_early_db"] = db(early).tolist()
    out["ild_full_db"] = (db(full[:, 0]) - db(full[:, 1])).tolist()
    dwin = direct_window(ears, fs, k0)
    dsp = spectrum_bands(dwin, fs, DIRECT_THIRDS)
    out["ild_direct_db"] = (db(dsp[:, 0]) - db(dsp[:, 1])).tolist()
    out["direct_db"] = db(dsp).tolist()
    out["itd_xcorr_us"] = itd_xcorr(ears, fs, k0)
    out["itd_onset_us"] = itd_onset(ears, fs, k0)
    octs = np.stack([rm.octave_split(ears[:, e], fs, OCT) for e in (0, 1)], axis=-1)
    ke = k0 + int(EARLY_S * fs)
    out["iacc_e"] = [iacc(octs[b, k0:ke], fs) for b in range(len(OCT))]
    out["iacc_l"] = [iacc(octs[b, ke:], fs) for b in range(len(OCT))]
    out["iacc_windows"] = [[iacc(octs[b, k0 + int(t0 * fs):k0 + int(t1 * fs)], fs)
                            for t0, t1 in LATE_WINDOWS_S] for b in range(len(OCT))]
    out["iacc_e_broad"] = iacc(ears[k0:ke], fs)
    out["iacc_l_broad"] = iacc(ears[ke:], fs)
    out["coh_late"] = coherence_bands(ears[ke:], fs, THIRDS)
    per_ear = []
    for e in (0, 1):
        m = rm.band_metrics(ears[:, e], fs)
        per_ear.append({"T30": m["T30"], "EDT": m["EDT"], "C50": m["C50"],
                        "level_db": db((octs[:, :, e] ** 2).sum(axis=1)).tolist()})
    out["ears"] = per_ear
    if ir.shape[1] > 2:
        m = rm.band_metrics(ir[:, 2], fs)
        w_oct = rm.octave_split(ir[:, 2], fs, OCT)
        out["omni"] = {"T30": m["T30"], "EDT": m["EDT"], "C50": m["C50"],
                       "level_db": db((w_oct ** 2).sum(axis=1)).tolist()}
    return out


def session_difference(room, meas, fs, scene):
    """T20 per octave of the BRIR session (both ears, five speakers) against the omni RIR
    session of the same room (every pair), and the equivalent absorption area the BRIR
    session has in excess (Sabine, the volume of the model)."""
    omni, fs_o = measured_omni(room)
    to = np.array([[x if x is not None else np.nan for x in rm.band_metrics_at(ir, fs_o, OCT)["T20"]]
                   for ir in omni])
    tb = np.array([[x if x is not None else np.nan for x in rm.band_metrics_at(ir[:, e], fs, OCT)["T20"]]
                   for ir in meas.values() for e in (0, 1)])
    _inc, vol, area = LT.sabine_increment(scene, np.ones(len(OCT)), np.ones(len(OCT)))
    mo, mb = np.nanmean(to, axis=0), np.nanmean(tb, axis=0)
    return {"volume_m3": vol, "area_m2": area,
            "t20_omni_mean": mo.tolist(), "t20_omni_min": np.nanmin(to, axis=0).tolist(),
            "t20_omni_max": np.nanmax(to, axis=0).tolist(), "n_omni": len(omni),
            "t20_brir_mean": mb.tolist(), "t20_brir_min": np.nanmin(tb, axis=0).tolist(),
            "t20_brir_max": np.nanmax(tb, axis=0).tolist(),
            "ratio": (mb / mo).tolist(),
            "extra_area_m2": (0.161 * vol * (1 / mb - 1 / mo)).tolist()}


# ---------------------------------------------------------------- one room
def run_room(room, out_dir, fit, allow=True):
    """Measured and simulated sets of one room, analysed: the result dict of report.json."""
    meas, emitters, head, fs = measured(room)
    eq = LT.on_axis_fir(LT.qsc(), fs)
    raw, scene = simulate(room, out_dir, emitters, head, allow=allow)
    sets = {}
    sim, d, g = prepare(raw, meas, fs, eq)
    sets["published"] = sim
    info = {"delay_samples": int(d), "gain_db": float(20 * np.log10(g)), "fs": fs,
            "head": head.tolist(), "emitters": {k: v.tolist() for k, v in emitters.items()}}
    if fit:
        sets["session_fit"], add = session_fit(room, out_dir, emitters, head, meas, fs, eq,
                                                       scene, allow)
        info["session_fit_alpha"] = add.tolist()
    k_meas = {ls: LT.onset(meas[ls], fs) for ls in meas}
    res = {"info": info, "measured": {ls: analyse(meas[ls], fs, k_meas[ls]) for ls in sorted(meas)}}
    t0m = k_meas["LS7"]
    for name, s in sets.items():
        res[name] = {}
        for ls in sorted(s):
            k = LT.onset(s[ls][:, :2], fs)
            r = analyse(s[ls], fs, k)
            r["arrival_ms"] = ((k - LT.onset(s["LS7"][:, :2], fs)) - (k_meas[ls] - t0m)) / fs * 1e3
            res[name][ls] = r
        res[name + "_t20"] = t20_ears(s, fs).tolist()
    res["measured_t20"] = t20_ears(meas, fs).tolist()
    res["session"] = session_difference(room, meas, fs, scene)
    fwd = head_forward(emitters, head)
    left = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
    res["azimuth_deg"] = {ls: float(np.degrees(np.arctan2(np.dot(p - head, left), np.dot(p - head, fwd))))
                          for ls, p in emitters.items()}
    return res


# ---------------------------------------------------------------- summary
def errors(res, name):
    """Per-room error arrays of a simulated set against the measured one."""
    M, S = res["measured"], res[name]
    lss = sorted(M)
    out = {}
    for key in ("spec_early_db", "spec_full_db", "direct_db"):
        out[key] = np.array([np.array(S[ls][key]) - np.array(M[ls][key]) for ls in lss])
    for key in ("ild_direct_db", "ild_full_db", "iacc_e", "iacc_l", "coh_late"):
        out[key] = np.array([np.array(S[ls][key], dtype=float) - np.array(M[ls][key], dtype=float)
                             for ls in lss])
    for key in ("itd_xcorr_us", "itd_onset_us", "iacc_e_broad", "iacc_l_broad"):
        out[key] = np.array([S[ls][key] - M[ls][key] for ls in lss])
    for key in ("T30", "EDT", "C50", "level_db"):
        rows = []
        for ls in lss:
            for e in (0, 1):
                s = np.array([np.nan if v is None else v for v in S[ls]["ears"][e][key]], float)
                m = np.array([np.nan if v is None else v for v in M[ls]["ears"][e][key]], float)
                rows.append(s / m - 1 if key in ("T30", "EDT") else s - m)
        out[key] = np.array(rows)                       # (2 x speakers, octaves), left first
    return out


def share(x, jnd):
    x = np.abs(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    return float(np.mean(x <= jnd)) if len(x) else float("nan")


def summary_lines(all_res, name):
    """Text summary of one simulated set over the rooms."""
    lines = []
    errs = {room: errors(r, name) for room, r in all_res.items()}
    pool = {k: np.concatenate([np.ravel(e[k]) for e in errs.values()]) for k in errs[next(iter(errs))]}
    lines.append("Within-JND shares over %s (%d pairs):" % (", ".join(all_res), 5 * len(all_res)))
    for key, jnd, lab in (("iacc_e", JND["IACC"], "IACC_E per octave (0.075)"),
                          ("iacc_l", JND["IACC"], "IACC_L per octave (0.075)"),
                          ("ild_direct_db", JND["ILD"], "ILD direct, third octaves 1.6-16 kHz (1 dB)"),
                          ("ild_full_db", JND["ILD"], "ILD full response, third octaves (1 dB)"),
                          ("itd_xcorr_us", JND["ITD_us"], "ITD cross-correlation (20 us)"),
                          ("itd_onset_us", JND["ITD_us"], "ITD onset (20 us)"),
                          ("T30", JND["T30"], "T30 per ear and octave (5 %)"),
                          ("EDT", JND["EDT"], "EDT per ear and octave (5 %)"),
                          ("C50", JND["C50"], "C50 per ear and octave (1 dB)"),
                          ("level_db", JND["level"], "level per ear and octave (1 dB)")):
        lines.append("  %-48s %5.1f %%   mean |error| %.3g" % (lab, 100 * share(pool[key], jnd),
                                                             np.nanmean(np.abs(pool[key]))))
    lines.append("  %-48s %5.1f %%" % ("ITD cross-correlation within 10 us",
                                       100 * share(pool["itd_xcorr_us"], 10.0)))
    for key, lab in (("spec_early_db", "early spectrum (direct + 50 ms)"),
                     ("spec_full_db", "full-response spectrum")):
        lines.append("  %-48s %5.1f %% within 1 dB, %5.1f %% within 3 dB, mean |error| %.2f dB"
                     % (lab, 100 * share(pool[key], 1.0), 100 * share(pool[key], 3.0),
                        np.nanmean(np.abs(pool[key]))))
    return lines


def room_lines(room, res, name):
    """Per-room tables of one simulated set."""
    M, S = res["measured"], res[name]
    e = errors(res, name)
    L = ["", "=== %s, %s ===" % (room, name)]
    if name == "published":
        L.append("set: delay %+d samples, gain %+.2f dB"
                 % (res["info"]["delay_samples"], res["info"]["gain_db"]))
    else:
        L.append("added alpha per octave: %s" % res["info"]["session_fit_alpha"])
    L.append("T20 ears (s)  measured / simulated: " + "  ".join(
        "%d: %.2f/%.2f" % (c, a, b) for c, a, b in zip(OCT, res["measured_t20"], res[name + "_t20"])))
    L.append("arrival sim - measured re LS7 (ms): " + "  ".join(
        "%s %+.2f" % (ls, S[ls]["arrival_ms"]) for ls in sorted(S)))
    L.append("azimuth (deg, + = left): " + "  ".join(
        "%s %+.1f" % (ls, res["azimuth_deg"][ls]) for ls in sorted(S)))
    L.append("ITD (us)       xcorr meas / sim     onset meas / sim")
    for ls in sorted(S):
        L.append("  %s   %7.1f / %7.1f      %7.1f / %7.1f" % (
            ls, M[ls]["itd_xcorr_us"], S[ls]["itd_xcorr_us"], M[ls]["itd_onset_us"],
            S[ls]["itd_onset_us"]))
    L.append("IACC_E / IACC_L per octave %s, mean of speakers, measured -> simulated:" % OCT)
    for key in ("iacc_e", "iacc_l"):
        mm = np.mean([M[ls][key] for ls in M], axis=0)
        ss = np.mean([S[ls][key] for ls in S], axis=0)
        L.append("  %s  " % key + "  ".join("%.2f->%.2f" % (a, b) for a, b in zip(mm, ss)))
    L.append("  broadband IACC_E %.2f -> %.2f, IACC_L %.2f -> %.2f" % (
        np.mean([M[ls]["iacc_e_broad"] for ls in M]), np.mean([S[ls]["iacc_e_broad"] for ls in S]),
        np.mean([M[ls]["iacc_l_broad"] for ls in M]), np.mean([S[ls]["iacc_l_broad"] for ls in S])))
    L.append("ILD direct (dB) third octaves %s, mean |sim - meas| over speakers:" % DIRECT_THIRDS)
    L.append("  " + " ".join("%.1f" % v for v in np.mean(np.abs(e["ild_direct_db"]), axis=0)))
    L.append("ILD full response (dB), mean |sim - meas| per third octave %s:" % THIRDS)
    L.append("  " + " ".join("%.1f" % v for v in np.mean(np.abs(e["ild_full_db"]), axis=0)))
    for key, lab in (("spec_early_db", "early (direct + 50 ms)"), ("spec_full_db", "full")):
        L.append("spectrum %s, sim - meas (dB) per third octave, mean over speakers and ears:" % lab)
        L.append("  " + " ".join("%+.1f" % v for v in np.mean(e[key], axis=(0, 2))))
    L.append("per-ear parameters, mean signed error per octave %s (left | right):" % OCT)
    for key, unit in (("T30", "%"), ("EDT", "%"), ("C50", "dB"), ("level_db", "dB")):
        k = 100 if unit == "%" else 1
        left, right = e[key][0::2], e[key][1::2]
        L.append("  %-8s " % key + " ".join("%+5.1f" % (k * v) for v in np.nanmean(left, axis=0))
                 + " | " + " ".join("%+5.1f" % (k * v) for v in np.nanmean(right, axis=0)))
    if "omni" in S[next(iter(S))]:
        L.append("simulated ear minus simulated omni W at the head, mean (chain bias):")
        for key in ("T30", "EDT", "C50"):
            rows = []
            for ls in S:
                w = np.array([np.nan if v is None else v for v in S[ls]["omni"][key]], float)
                for ee in (0, 1):
                    s = np.array([np.nan if v is None else v for v in S[ls]["ears"][ee][key]], float)
                    rows.append(s / w - 1 if key != "C50" else s - w)
            k = 1 if key == "C50" else 100
            L.append("  %-8s " % key + " ".join("%+5.1f" % (k * v) for v in np.nanmean(rows, axis=0))
                     + ("  dB" if key == "C50" else "  %"))
    return L


def session_lines(room, res):
    """Text table of the BRIR session against the omni session of one room."""
    s = res["session"]
    L = ["", "=== %s: BRIR session against the omni RIR session (measured both) ===" % room,
         "V %.0f m3, S %.0f m2; omni: %d pairs" % (s["volume_m3"], s["area_m2"], s["n_omni"])]
    L.append("  octave        " + " ".join("%7d" % c for c in OCT))
    for key, lab in (("t20_omni_mean", "T20 omni"), ("t20_omni_min", "  min"),
                     ("t20_omni_max", "  max"), ("t20_brir_mean", "T20 BRIR"),
                     ("t20_brir_min", "  min"), ("t20_brir_max", "  max"),
                     ("ratio", "ratio"), ("extra_area_m2", "extra A m2")):
        L.append("  %-13s " % lab + " ".join("%7.2f" % v for v in s[key]))
    return L


# ---------------------------------------------------------------- figures
def figures(all_res, fig_dir, coh_ref):
    """The figures of the docs page, one PNG each."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib missing, figures NOT written", flush=True)
        return
    os.makedirs(fig_dir, exist_ok=True)
    INK, GRID = "#191919", "#d9d9d9"
    MEAS, SIM, FIT, REF = "#191919", "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "legend.frameon": False})
    rooms = list(all_res)

    def logx(ax, ticks):
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(["%g" % (t / 1000) + "k" if t >= 1000 else "%d" % t for t in ticks])
        ax.minorticks_off()
        ax.grid(True, color=GRID, linewidth=0.6)

    # 1. spectra
    fig, axs = plt.subplots(len(rooms), 2, figsize=(9, 2.4 * len(rooms)), sharex=True, sharey=True,
                            squeeze=False)
    for i, room in enumerate(rooms):
        for j, (key, lab) in enumerate((("spec_early_db", "direct + 50 ms"),
                                        ("spec_full_db", "full response"))):
            ax = axs[i, j]
            ax.axhline(0, color="#999999", linewidth=1)
            ax.axhspan(-1, 1, color="#eeeeee", zorder=0)
            runs = [("published", SIM)]
            if "session_fit" in all_res[room]:
                runs.append(("session_fit", FIT))
            for name, col in runs:
                e = errors(all_res[room], name)[key]
                for ee, ls_ in ((0, "-"), (1, "--")):
                    ax.plot(THIRDS, np.mean(e[:, :, ee], axis=0), ls_, color=col,
                            linewidth=2 if name == "published" else 1.2,
                            label="%s, %s ear" % ("published" if name == "published"
                                                  else "session fit", ("left", "right")[ee]))
            ax.set_title("%s, %s" % (room, lab), fontsize=9, loc="left")
            logx(ax, [63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
            if j == 0:
                ax.set_ylabel("simulated - measured (dB)")
    axs[0, 0].set_ylim(-8, 8)
    axs[0, 1].legend(fontsize=7, loc="lower left")
    for ax in axs[-1]:
        ax.set_xlabel("third octave (Hz)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "spectra.png"), dpi=110)
    plt.close(fig)

    # 2. ITD and direct ILD
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    ax = axs[0]
    for m, room in zip("osD", rooms):
        r = all_res[room]
        xm = [r["measured"][ls]["itd_xcorr_us"] for ls in sorted(r["measured"])]
        xs = [r["published"][ls]["itd_xcorr_us"] for ls in sorted(r["published"])]
        ax.plot(xm, xs, m, color=SIM, markersize=7, markeredgecolor="white", label=room)
    lim = [-250, 250]
    ax.plot(lim, lim, color="#999999", linewidth=1)
    ax.fill_between(lim, [lim[0] - 20, lim[1] - 20], [lim[0] + 20, lim[1] + 20], color="#eeeeee",
                    zorder=0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("measured ITD (us)")
    ax.set_ylabel("simulated ITD (us)")
    ax.set_title("ITD of the direct sound (+ = left ear leads)", fontsize=9, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.legend(fontsize=8, loc="upper left")
    ax = axs[1]
    for m, room in zip("osD", rooms):
        r = all_res[room]
        xm = np.ravel([r["measured"][ls]["ild_direct_db"] for ls in sorted(r["measured"])])
        xs = np.ravel([r["published"][ls]["ild_direct_db"] for ls in sorted(r["published"])])
        ax.plot(xm, xs, m, color=SIM, markersize=5, markeredgecolor="white", alpha=0.8, label=room)
    lim = [-12, 12]
    ax.plot(lim, lim, color="#999999", linewidth=1)
    ax.fill_between(lim, [lim[0] - 1, lim[1] - 1], [lim[0] + 1, lim[1] + 1], color="#eeeeee", zorder=0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("measured ILD (dB)")
    ax.set_ylabel("simulated ILD (dB)")
    ax.set_title("ILD of the direct sound, third octaves 1.6-16 kHz", fontsize=9, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "itd_ild.png"), dpi=110)
    plt.close(fig)

    # 3. IACC
    fig, axs = plt.subplots(len(rooms), 2, figsize=(9, 2.4 * len(rooms)), sharex=True, sharey=True,
                            squeeze=False)
    for i, room in enumerate(rooms):
        r = all_res[room]
        for j, (key, lab) in enumerate((("iacc_e", "IACC_E, 0-80 ms"), ("iacc_l", "IACC_L, 80 ms-end"))):
            ax = axs[i, j]
            m = np.array([r["measured"][ls][key] for ls in sorted(r["measured"])])
            ax.fill_between(OCT, m.min(axis=0), m.max(axis=0), color=MEAS, alpha=0.12, linewidth=0)
            ax.plot(OCT, m.mean(axis=0), "o-", color=MEAS, markersize=5, label="measured")
            s = np.array([r["published"][ls][key] for ls in sorted(r["published"])])
            ax.plot(OCT, s.mean(axis=0), "s-", color=SIM, markersize=5, label="simulated")
            ax.set_title("%s, %s" % (room, lab), fontsize=9, loc="left")
            logx(ax, OCT)
            ax.set_ylim(0, 1)
    axs[0, 0].legend(fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("octave (Hz)")
    for ax in axs[:, 0]:
        ax.set_ylabel("IACC")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "iacc.png"), dpi=110)
    plt.close(fig)

    # 4. late interaural coherence
    third, step, half = coh_ref
    fig, axs = plt.subplots(1, len(rooms), figsize=(3.3 * len(rooms), 3.2), sharey=True, squeeze=False)
    for i, room in enumerate(rooms):
        ax = axs[0, i]
        r = all_res[room]
        m = np.array([r["measured"][ls]["coh_late"] for ls in sorted(r["measured"])])
        s = np.array([r["published"][ls]["coh_late"] for ls in sorted(r["published"])])
        ax.axhline(0, color="#999999", linewidth=1)
        ax.plot(THIRDS, third, color=REF, linewidth=3, alpha=0.6, label="FABIAN diffuse field")
        ax.plot(THIRDS, m.mean(axis=0), "o-", color=MEAS, markersize=4, label="measured")
        ax.plot(THIRDS, s.mean(axis=0), "s-", color=SIM, markersize=4, label="simulated")
        ax.set_title("%s, after 80 ms" % room, fontsize=9, loc="left")
        logx(ax, [63, 250, 1000, 4000, 16000])
        ax.set_xlabel("third octave (Hz)")
        ax.set_ylim(-0.4, 1.05)
    axs[0, 0].set_ylabel("interaural coherence")
    axs[0, 0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "coherence.png"), dpi=110)
    plt.close(fig)

    # 5. per-ear parameters
    fig, axs = plt.subplots(len(rooms), 4, figsize=(11, 2.3 * len(rooms)), sharex=True, squeeze=False)
    for i, room in enumerate(rooms):
        e = errors(all_res[room], "published")
        for j, (key, lab, k, jnd) in enumerate((("T30", "T30 (%)", 100, 5), ("EDT", "EDT (%)", 100, 5),
                                                ("C50", "C50 (dB)", 1, 1), ("level_db", "level (dB)", 1, 1))):
            ax = axs[i, j]
            ax.axhspan(-jnd, jnd, color="#eeeeee", zorder=0)
            ax.axhline(0, color="#999999", linewidth=1)
            ax.plot(OCT, k * np.nanmean(e[key][0::2], axis=0), "o-", color=SIM, markersize=5,
                    label="left ear")
            ax.plot(OCT, k * np.nanmean(e[key][1::2], axis=0), "s--", color=FIT, markersize=5,
                    label="right ear")
            ax.set_title("%s, %s" % (room, lab), fontsize=9, loc="left")
            logx(ax, [125, 500, 2000, 8000])
    axs[0, 0].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("octave (Hz)")
    for ax in axs[:, 0]:
        ax.set_ylabel("simulated - measured")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "parameters.png"), dpi=110)
    plt.close(fig)
    print("figures written to %s" % fig_dir, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "run_binaural"),
                    help="folder for the simulated responses (WAV, reused) and the reports")
    ap.add_argument("--rooms", nargs="+", default=list(ROOMS), choices=list(ROOMS))
    ap.add_argument("--session-fit", nargs="*", default=[], choices=list(ROOMS), metavar="ROOM",
                    help="rooms that also get the labelled exception: a uniform absorption from "
                         "the T20 of their BRIR session (secondary result; CR2 only, the room "
                         "whose two sessions disagree)")
    ap.add_argument("--figures", default=os.path.join(REPO, "docs", "figures", "binaural"),
                    help="folder of the figures ('' = none)")
    ap.add_argument("--simulate-only", action="store_true",
                    help="only the simulated responses of the published configuration "
                         "(needs the positions, not the measured responses)")
    ap.add_argument("--no-simulate", action="store_true",
                    help="analysis of cached responses only: stop if one is missing")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a BakeConfig field of the published configuration (JSON "
                         "value, repeatable); use a separate --out")
    ap.add_argument("--engine", action="append", default=[], metavar="KEY=VALUE",
                    help="a BakeConfig field on top of the manifests (e.g. late_anisotropy=1, "
                         "seed=7); repeat for several. The WAV names carry them")
    a = ap.parse_args()
    for item in a.set:
        key, _, val = item.partition("=")
        try:
            ENGINE_SET[key.strip()] = json.loads(val)
        except ValueError:
            ENGINE_SET[key.strip()] = val
    for kv in a.engine:
        k, _, v = kv.partition("=")
        ENGINE[k] = json.loads(v) if v not in ("",) else v
    os.makedirs(a.out, exist_ok=True)
    if a.simulate_only:
        for room in a.rooms:
            simulate(room, a.out, *positions(room, a.out))
        return
    all_res = {}
    for room in a.rooms:
        print("%s ..." % room, flush=True)
        positions(room, a.out)
        all_res[room] = run_room(room, a.out, room in a.session_fit, not a.no_simulate)
    fs = all_res[a.rooms[0]]["info"]["fs"]
    coh = fabian_coherence(fs, THIRDS)
    lines = ["Binaural validation, measured BRIRs of BRAS (FABIAN, QSC-K8, LS3-LS7 -> MP6)",
             "rooms: %s; published configuration of each room, FABIAN in the simulation" % ", ".join(a.rooms),
             "", "FABIAN diffuse-field coherence per third octave %s:" % THIRDS,
             "  " + " ".join("%.2f" % v for v in coh[0]),
             "engine tail coherence (one value per octave band):",
             "  " + " ".join("%.2f" % v for v in coh[1]),
             "wave-band ears at +-%.3f m" % coh[2], "", "=== PUBLISHED configuration ==="]
    lines += summary_lines(all_res, "published")
    fitted = {room: r for room, r in all_res.items() if "session_fit" in r}
    if fitted:
        lines += ["", "=== SESSION FIT (labelled exception, secondary) ==="]
        lines += summary_lines(fitted, "session_fit")
    for room, r in all_res.items():
        lines += session_lines(room, r)
        lines += room_lines(room, r, "published")
        if "session_fit" in r:
            lines += room_lines(room, r, "session_fit")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "report.txt"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(a.out, "report.json"), "w") as fh:
        json.dump({"rooms": all_res, "thirds": THIRDS, "octaves": OCT, "direct_thirds": DIRECT_THIRDS,
                   "fabian_coherence_third": coh[0], "engine_coherence_step": coh[1],
                   "wave_ear_half": coh[2]}, fh)
    if a.figures:
        figures(all_res, a.figures, coh)


if __name__ == "__main__":
    main()
