"""Weather refraction in the bake: curved direct and ground paths, and the parabolic equation below a crossover."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from . import curved_rays, pe
from . import weather as _weather
from .air import air_energy_factor
from .bands import CENTERS
from .ism import AcousticEvent

# Beyond this fraction of the shadow-boundary range the parabolic equation takes the low band.
# Against it, the rays stay within 0.4 dB (63-500 Hz, point by point) up to 0.2 of that range
# and drift by 2 dB or more from 0.3 (upward refraction at 500 Hz) or 0.5 (downward).
PE_RANGE_FRACTION = 0.2
# Default crossover between the parabolic equation and the rays (Hz).
PE_HZ = 1000.0
_TILT_MAX_DEG = 5.0
_SAGITTA = 0.01                 # m: chords that stand for an arc in the occlusion tests
_HIT_TOL = 5e-3                 # m: a bounce must land on the ground within this
_EPS = 1e-4
_KEYS = ("gradient", "temperature_gradient", "wind_speed", "wind_height", "wind_toward_deg",
         "roughness", "profile", "pe_hz")
_TOLD = set()


def _say(key, msg):
    if key not in _TOLD:
        _TOLD.add(key)
        print("[Auralis] " + msg, flush=True)


def parse_spec(spec) -> dict:
    """BakeConfig.weather as a checked dict.

    A SoundSpeedProfile is used as is in every direction. A dict holds exactly one of:

    - "gradient": dc/dz in 1/s, a linear profile from the engine's speed of sound;
    - "temperature_gradient": dT/dz in K/m, with or without a neutral logarithmic wind
      ("wind_speed" in m/s at "wind_height" m, default 10, blowing towards
      "wind_toward_deg", the azimuth counterclockwise from +X, over a "roughness" length in
      m, default 0.1);
    - "profile": a SoundSpeedProfile.

    "pe_hz" sets the crossover to the parabolic equation. 0 keeps rays at every frequency."""
    if isinstance(spec, _weather.SoundSpeedProfile):
        return {"profile": spec}
    if not isinstance(spec, dict):
        raise ValueError("BakeConfig.weather must be a dict or a SoundSpeedProfile, not %r"
                         % type(spec).__name__)
    bad = sorted(set(spec) - set(_KEYS))
    if bad:
        raise ValueError("BakeConfig.weather: unknown key(s) %s (known: %s)"
                         % (", ".join(bad), ", ".join(_KEYS)))
    kinds = [k for k in ("profile", "gradient") if k in spec]
    if any(k in spec for k in ("temperature_gradient", "wind_speed")):
        kinds.append("weather data")
    if len(kinds) != 1:
        raise ValueError("BakeConfig.weather needs exactly one of a profile, a gradient or "
                         "weather data (temperature gradient, wind), got %s"
                         % (", ".join(kinds) or "none"))
    if "profile" in spec and not isinstance(spec["profile"], _weather.SoundSpeedProfile):
        raise ValueError("BakeConfig.weather['profile'] must be a SoundSpeedProfile")
    out = dict(spec)
    if float(out.get("pe_hz", PE_HZ)) < 0.0:
        raise ValueError("BakeConfig.weather['pe_hz'] must be >= 0")
    return out


def profile_for(spec: dict, c: float, temperature_c: float,
                azimuth_deg: float) -> _weather.SoundSpeedProfile:
    """Effective sound speed profile along one horizontal direction of propagation."""
    if "profile" in spec:
        return spec["profile"]
    if "gradient" in spec:
        return _weather.linear(c, float(spec["gradient"]))
    return _weather.effective(
        c_ground=c, temperature_c=temperature_c,
        lapse_rate=float(spec.get("temperature_gradient", 0.0)),
        wind_ref=float(spec.get("wind_speed", 0.0)),
        wind_height=float(spec.get("wind_height", 10.0)),
        roughness=float(spec.get("roughness", 0.1)),
        wind_angle_deg=float(spec.get("wind_toward_deg", 0.0)) - azimuth_deg)


@dataclass
class Ground:
    """Flat ground under a source and a receiver.

    normal is the unit normal towards the air, the plane is dot(normal, x) = d, and material
    is the one the parabolic equation uses."""
    normal: np.ndarray
    d: float
    material: int


def _tri_normal(tv, tri):
    v = tv[tri]
    n = np.cross(v[1] - v[0], v[2] - v[0])
    n = n / max(float(np.linalg.norm(n)), 1e-300)
    return n if n[2] >= 0.0 else -n


def find_ground(scene, tracer, src, rcv) -> Ground:
    """Surface straight below the source and the receiver.

    It must be one horizontal plane, within 5 degrees. Raises ValueError otherwise, since the
    refraction models need a flat ground with one impedance."""
    tv = np.asarray(scene.tri_verts, dtype=np.float64).reshape(-1, 3, 3)
    down = np.array([0.0, 0.0, -1.0])
    hits = []
    for name, p in (("source", src), ("receiver", rcv)):
        tri, t, _n = tracer.cast(np.asarray(p, dtype=np.float64), down, 1e6)
        if tri < 0:
            raise ValueError("weather refraction needs a flat ground: nothing lies below the %s"
                             % name)
        n = _tri_normal(tv, tri)
        tilt = float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
        if tilt > _TILT_MAX_DEG:
            raise ValueError("weather refraction needs a flat ground: the surface below the %s "
                             "is tilted by %.1f degrees (at most %.0f)"
                             % (name, tilt, _TILT_MAX_DEG))
        hits.append((int(tri), n, float(np.dot(n, tv[tri][0]))))
    (ts, ns, ds), (tr, nr, dr) = hits
    if float(np.dot(ns, nr)) < np.cos(np.radians(0.5)) or abs(ds - dr) > 0.01:
        raise ValueError("weather refraction needs one flat ground: the source and the receiver "
                         "stand over different surfaces (planes at %.2f and %.2f m)" % (ds, dr))
    mats = np.asarray(scene.tri_mat)
    mat = int(mats[ts])
    if int(mats[tr]) != mat:
        # The ground reflection happens around the specular point. The parabolic equation needs
        # a single impedance, so it takes the material found there.
        zs = float(np.dot(ns, src)) - ds
        zr = float(np.dot(ns, rcv)) - ds
        w = zs / max(zs + zr, 1e-9)
        foot = np.asarray(src, float) + w * (np.asarray(rcv, float) - np.asarray(src, float))
        foot = foot - (float(np.dot(ns, foot)) - ds - 0.5) * ns
        tri, _t, _n = tracer.cast(foot, down, 1.0)
        if tri >= 0:
            mat = int(mats[tri])
        _say(("ground-mats", int(mats[ts]), int(mats[tr])),
             "weather: the source and the receiver stand over different ground materials; the "
             "parabolic equation takes the one at the ground reflection point (material %d) "
             "for the whole path" % mat)
    return Ground(ns, ds, mat)


def ray_gradient(prof: _weather.SoundSpeedProfile, zs: float, zr: float, r: float):
    """(c0, g) of the linear profile the curved rays use.

    The profile itself when it is linear, else its least-squares fit from the ground to the
    top of the direct ray."""
    if prof.gradient is not None:
        return prof.c0, float(prof.gradient)
    top = max(zs, zr, 0.5)
    lin = _weather.linear_fit(prof, top)
    for _ in range(6):
        g = float(lin.gradient)
        new = max(zs, zr, 0.5)
        if g > 0.0:
            y0 = lin.c0 / g
            ys, yr = y0 + zs, y0 + zr
            xc = (r * r + yr * yr - ys * ys) / (2.0 * r)
            if 0.0 < xc < r:
                new = max(new, float(np.hypot(xc, ys)) - y0)
        if abs(new - top) <= 0.01 * top:
            break
        top = new
        lin = _weather.linear_fit(prof, top)
    return lin.c0, float(lin.gradient)


def shadow_range(c0: float, g: float, zs: float, zr: float) -> float:
    """Range scale sqrt(2 c0 / |g|) (sqrt(zs) + sqrt(zr)).

    It is the shadow boundary in upward refraction, and the range where several ground
    bounces and caustics start in downward refraction. Infinite in still air."""
    if g == 0.0:
        return np.inf
    return float(np.sqrt(2.0 * c0 / abs(g)) * (np.sqrt(max(zs, 0.0)) + np.sqrt(max(zr, 0.0))))


def lowpass(f, f_x: float):
    """Zero-phase crossover low-pass: 1 below f_x / sqrt(2), 0 above f_x sqrt(2), and a cos^2
    in log frequency between. With 1 - lowpass as the high-pass, the two sum to one exactly."""
    f = np.asarray(f, dtype=np.float64)
    f1 = f_x / np.sqrt(2.0)
    u = np.clip(np.log2(np.maximum(f, 1e-9) / f1), 0.0, 1.0)
    return np.where(u >= 1.0, 0.0, np.cos(0.5 * np.pi * u) ** 2)


class _Frame:
    """Ground frame of one pair: unit up, unit horizontal direction, heights and range."""

    def __init__(self, ground: Ground, src, rcv):
        self.n = np.asarray(ground.normal, dtype=np.float64)
        self.src = np.asarray(src, dtype=np.float64)
        self.rcv = np.asarray(rcv, dtype=np.float64)
        self.zs = float(np.dot(self.n, self.src)) - ground.d
        self.zr = float(np.dot(self.n, self.rcv)) - ground.d
        v = self.rcv - self.src
        hv = v - float(np.dot(self.n, v)) * self.n
        self.r = float(np.linalg.norm(hv))
        self.h = hv / self.r if self.r > 0.0 else np.array([1.0, 0.0, 0.0])
        self.foot = self.src - self.zs * self.n
        self.azimuth = float(np.degrees(np.arctan2(self.h[1], self.h[0])))

    def point(self, x, z):
        return self.foot + float(x) * self.h + float(z) * self.n

    def vector(self, elevation):
        return np.cos(elevation) * self.h + np.sin(elevation) * self.n


def _polyline(fr: _Frame, ray, c0: float, g: float):
    """Points along a ray, from the source to the receiver, and the indices of its bounces."""
    xb = list(ray.bounce_ranges)
    if g == 0.0:
        xs = [0.0] + xb + [fr.r]
        zs = [fr.zs] + [0.0] * len(xb) + [fr.zr]
    else:
        # Chords of at most a 1 cm sagitta on arcs of radius >= c_min / |g|.
        c_min = max(c0 - abs(g) * max(fr.zs, fr.zr), 1.0) if g < 0.0 else c0
        chord = np.sqrt(8.0 * (c_min / abs(g)) * _SAGITTA)
        n = int(np.clip(np.ceil(fr.r / chord), 1, 512))
        grid = np.linspace(0.0, fr.r, n + 1)
        xs = np.unique(np.concatenate([grid, xb]))
        zs = curved_rays.ray_heights(xs, ray.launch_angle, fr.zs, c0, g,
                                     n_max=ray.bounces + 2)
        zs = np.asarray(zs, dtype=np.float64)
        if not np.all(np.isfinite(zs)):
            return None, None
        zs[0], zs[-1] = fr.zs, fr.zr
        for x in xb:
            zs[np.argmin(np.abs(xs - x))] = 0.0
        xs, zs = list(xs), list(zs)
    pts = [fr.point(x, z) for x, z in zip(xs, zs)]
    pts[0], pts[-1] = fr.src.copy(), fr.rcv.copy()
    bounce_idx = [int(np.argmin(np.abs(np.asarray(xs) - x))) for x in xb]
    return pts, bounce_idx


def _transmission(tracer, scene, pts):
    """Per-band transmission through the surfaces the polyline crosses (direct sound)."""
    tau = None
    for a, b in zip(pts[:-1], pts[1:]):
        t, _n = tracer.segment_transmission(a, b, scene.transmission)
        t = np.asarray(t, dtype=np.float64)
        tau = t if tau is None else tau * t
    return tau


def _reflected_clear(tracer, ground: Ground, tri_plane, mats, pts, bounce_idx):
    """(material, patch) of each ground bounce of a ray.

    None when an obstacle cuts the ray or a bounce misses the ground."""
    tv_n = ground.normal
    marks = set(bounce_idx)
    out = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        d = d / L
        start = _EPS * 4 if i in marks else 0.0
        if (i + 1) in marks:
            tri, t, _n = tracer.cast(a + d * start, d, L - start + 0.01)
            hit = a + d * (start + t) if tri >= 0 else None
            if (tri < 0 or abs(start + t - L) > _HIT_TOL
                    or abs(float(np.dot(tv_n, hit)) - ground.d) > _HIT_TOL):
                return None
            out.append((int(mats[tri]), int(tri_plane[tri]) if tri_plane is not None else -1))
        else:
            tri, _t, _n = tracer.cast(a + d * start, d, L - 2.0 * start)
            if tri >= 0:
                return None
    return out


def _caustic_spectrum(caustics: int, hp: Optional[Callable]):
    """Extra spectral factor of a curved ray.

    A quarter period per caustic, times the crossover high-pass when the parabolic equation
    takes the low band."""
    if caustics == 0 and hp is None:
        return None
    ph = complex(1j ** int(caustics))

    def spec(f):
        f = np.asarray(f, dtype=np.float64)
        out = np.full(f.shape, ph, dtype=np.complex128)
        return out if hp is None else out * hp(f)
    return spec


def curved_events(scene, tracer, adm_table, ground: Ground, fr: _Frame, air, c0: float,
                  g: float, with_reflections: bool, tri_plane=None, hp=None):
    """Direct and ground-reflected eigenrays of a linear profile, as exact acoustic events.

    Returns (direct event, or None in a shadow zone; reflected events; the rays kept)."""
    from .reflection import band_R_mag, incoherent_energy
    rays = curved_rays.eigenrays(fr.r, fr.zs, fr.zr, c0, g,
                                 max_bounces=None if with_reflections else 0)
    mats = np.asarray(scene.tri_mat)
    direct, refl, kept = None, [], []
    for ray in rays:
        if not np.isfinite(ray.amplitude) or ray.amplitude <= 0.0:
            _say("caustic-ray", "weather: a ray sits on a caustic, where ray theory has no "
                 "finite amplitude: dropped")
            continue
        pts, bidx = _polyline(fr, ray, c0, g)
        if pts is None:
            _say("ray-nan", "weather: a ray could not be traced to the receiver: dropped")
            continue
        air_e = np.maximum(air_energy_factor(ray.length, air), 0.0)
        emit = fr.vector(ray.launch_angle)
        arrive = -fr.vector(ray.arrival_angle)
        spec = _caustic_spectrum(ray.caustics, hp)
        if ray.bounces == 0:
            tau = _transmission(tracer, scene, pts)
            amps = np.sqrt(np.maximum(tau * air_e, 0.0)) * ray.amplitude
            if spec is not None:
                amps = amps * np.abs(spec(CENTERS))
            direct = AcousticEvent(time=ray.travel_time, amps=amps.astype(np.float64),
                                   direction=arrive, order=0, kind="direct", emit_dir=emit,
                                   exact=True, spectrum=spec)
            kept.append(ray)
            continue
        if adm_table is None:
            continue
        hits = _reflected_clear(tracer, ground, tri_plane, mats, pts, bidx)
        if hits is None:
            continue
        mu = float(np.sin(ray.grazing_angle))
        bounces = [(m, mu, ray.length, c0) for m, _p in hits]
        amps = band_R_mag(bounces, adm_table) * np.sqrt(air_e) * ray.amplitude
        inc = incoherent_energy(bounces, adm_table)
        if inc is not None:
            inc = inc * air_e * ray.amplitude ** 2
        if spec is not None:
            sc = np.abs(spec(CENTERS))
            amps = amps * sc
            if inc is not None:
                inc = inc * sc * sc
        refl.append(AcousticEvent(time=ray.travel_time, amps=amps.astype(np.float64),
                                  direction=arrive, order=ray.bounces, kind="specular",
                                  emit_dir=emit, bounces=bounces,
                                  points=[pts[i].copy() for i in bidx],
                                  planes=tuple(p for _m, p in hits), exact=True,
                                  incoherent=inc, spectrum=spec))
        kept.append(ray)
    return direct, refl, kept


def ground_admittance(adm_table, mat: int):
    """Admittance of a material against frequency, as the spherical-wave reflections use it.

    The exact model of a physical material, else the fitted one without its per-band anchor,
    which only a plane-wave energy reflection can carry."""
    from .reflection import _gamma_of, exact_gamma
    spec = adm_table.get("phys", [None] * (mat + 1))[mat]
    if spec:
        return lambda f: exact_gamma(spec, np.atleast_1d(np.asarray(f, dtype=np.float64)))
    gi, A, l = adm_table["gi"][mat], adm_table["A"][mat], adm_table["l"][mat]
    _say(("pe-fit", mat), "weather: material %d has no physical model; the parabolic equation "
         "uses its fitted admittance" % mat)
    return lambda f: _gamma_of(np.atleast_1d(np.asarray(f, dtype=np.float64)), gi, A, l)


def pe_spectrum(prof, beta, fr: _Frame, t0: float, spread: float, f_x: float):
    """Low band of the direct sound and the ground together, by the parabolic equation.

    Returns a function of frequency, lowpass(f) P(f) exp(j 2 pi f t0), and the number of
    frequencies solved. P is the pressure of a unit source without air absorption.

    P is solved on a grid of step 1 / T, with T four times the spread of the arrivals plus
    50 ms (0.1 to 0.4 s). It is turned into a kernel over [-T/4, 3T/4] around t0, whose
    transform interpolates the grid exactly for a response shorter than T. Below three
    wavelengths of range, where the method does not hold, P exp(j 2 pi f t0) keeps its value
    at that frequency. The field there is close to its still-air form."""
    period = float(np.clip(4.0 * spread + 0.05, 0.1, 0.4))
    df = 1.0 / period
    f2 = f_x * np.sqrt(2.0)
    k_max = int(np.ceil(f2 / df)) + 1
    fk = np.arange(k_max + 1) * df
    f_valid = max(3.0 * prof.c0 / max(fr.r, 1e-3), df)
    lo = int(np.ceil(f_valid / df - 1e-9))
    solve = fk[lo:]
    p = pe.transfer_function(solve, fr.zs, fr.r, fr.zr, prof, beta)
    h = np.empty(len(fk), dtype=np.complex128)
    h[lo:] = p * np.exp(2j * np.pi * solve * t0)
    h[:lo] = h[lo]
    s_k = lowpass(fk, f_x) * h
    s_k[0] = s_k[0].real
    n_t = 2 * k_max
    kern = np.roll(np.fft.irfft(s_k, n_t), n_t // 4)
    t_n = (np.arange(n_t) - n_t // 4) / (n_t * df)
    f_nyq = 0.5 * n_t * df

    def spec(f):
        f = np.asarray(f, dtype=np.float64)
        out = np.zeros(f.shape, dtype=np.complex128)
        m = f <= min(f2, f_nyq)
        if np.any(m):
            out[m] = np.exp(-2j * np.pi * np.outer(f[m], t_n)) @ kern
        return out
    spec.support = (0.25 * period, 0.75 * period)
    return spec, len(solve)


def apply(events: List[AcousticEvent], scene, tracer, adm_table, tri_plane, src, rcv, air,
          c: float, cfg, stats: dict) -> List[AcousticEvent]:
    """Replace the straight direct sound and the ground's image source by curved eigenrays.

    At long range the parabolic-equation low band is added too. Other events are kept."""
    spec = parse_spec(cfg.weather)
    if adm_table is None:
        raise ValueError("weather refraction needs the complex reflections "
                         "(BakeConfig.complex_reflection)")
    ground = find_ground(scene, tracer, src, rcv)
    fr = _Frame(ground, src, rcv)
    if fr.r < 0.01:
        _say("vertical", "weather: the receiver stands straight above the source: straight paths")
        return events
    prof = profile_for(spec, c, float(cfg.temperature_c), fr.azimuth)
    c0, g = ray_gradient(prof, fr.zs, fr.zr, fr.r)
    f_x = float(spec.get("pe_hz", PE_HZ))
    r_s = shadow_range(c0, g, fr.zs, fr.zr)
    use_pe = f_x > 0.0 and fr.r >= PE_RANGE_FRACTION * r_s
    r1 = float(np.linalg.norm(fr.rcv - fr.src))
    if use_pe:
        u = (fr.rcv - fr.src) / r1
        tri, _t, _n = tracer.cast(fr.src + u * (4.0 * _EPS), u, r1 - 8.0 * _EPS)
        if tri >= 0:
            _say(("pe-blocked",), "weather: an obstacle stands between a source and a receiver: "
                 "the parabolic equation (open flat ground only) is skipped, rays only")
            use_pe = False
    hp = (lambda f: 1.0 - lowpass(f, f_x)) if use_pe else None
    with_refl = int(cfg.ism_order) > 0
    direct, refl, rays = curved_events(scene, tracer, adm_table, ground, fr, air, c0, g,
                                       with_refl, tri_plane, hp)
    if direct is None:
        # Shadow zone: a silent direct event keeps the time origin of the parameters.
        emit = (fr.rcv - fr.src) / max(r1, 1e-9)
        direct = AcousticEvent(time=r1 / c0, amps=np.zeros(len(CENTERS)), direction=-emit,
                               order=0, kind="direct", emit_dir=emit, exact=True)
    # The curved rays stand in for the image source of the flat ground.
    out, at = [], None
    for k, ev in enumerate(events):
        if k == 0 and ev.kind == "direct":
            out.append(direct)
            continue
        if (ev.kind == "specular" and ev.order == 1 and ev.points
                and abs(float(np.dot(ground.normal, ev.points[0])) - ground.d) < _HIT_TOL):
            if at is None:
                at = len(out)
            continue
        out.append(ev)
    if at is None:
        at = 1
    pe_ev = []
    n_solved = 0
    if use_pe:
        t_ref = direct.time
        times = [r.travel_time for r in rays] or [t_ref]
        spread = max(max(times) - t_ref, (np.hypot(fr.r, fr.zs + fr.zr) - r1) / c0)
        beta = ground_admittance(adm_table, ground.material)
        sfun, n_solved = pe_spectrum(prof, beta, fr, t_ref, spread, f_x)
        length = rays[0].length if rays and rays[0].bounces == 0 else r1
        amps = np.sqrt(np.maximum(air_energy_factor(length, air), 0.0)) * np.abs(sfun(CENTERS))
        pe_ev = [AcousticEvent(time=t_ref, amps=amps.astype(np.float64),
                               direction=direct.direction, order=0, kind="pe",
                               emit_dir=direct.emit_dir, exact=True, spectrum=sfun)]
    out = out[:1] + pe_ev + out[1:at] + sorted(refl, key=lambda e: e.time) + out[at:]
    stats.update({"weather_gradient": g, "weather_c0": c0, "weather_range": fr.r,
                  "weather_shadow_range": r_s if np.isfinite(r_s) else 0.0,
                  "weather_rays": float(len(rays)), "weather_pe": 1.0 if use_pe else 0.0,
                  "weather_pe_hz": f_x if use_pe else 0.0,
                  "weather_pe_freqs": float(n_solved)})
    return out
