"""Effective sound speed profiles of the lower atmosphere, from temperature and wind."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

KAPPA = 0.41          # von Karman constant


class SoundSpeedProfile:
    """Effective sound speed c(z) in m/s against height z above the ground in m.

    Call it with heights to get speeds. kind and params say how it was built. gradient is the
    constant dc/dz of a linear profile (None otherwise): curved rays use it."""

    def __init__(self, func: Callable, kind: str = "custom", params: Optional[dict] = None,
                 gradient: Optional[float] = None):
        self._func = func
        self.kind = kind
        self.params = dict(params or {})
        self.gradient = None if gradient is None else float(gradient)

    def __call__(self, z):
        z = np.asarray(z, dtype=np.float64)
        return np.asarray(self._func(np.maximum(z, 0.0)), dtype=np.float64)

    @property
    def c0(self) -> float:
        """Sound speed at the ground."""
        return float(self(0.0))

    def dcdz(self, z, h: float = 1e-3):
        """Vertical gradient by central differences (one-sided at the ground)."""
        z = np.asarray(z, dtype=np.float64)
        lo = np.maximum(z - h, 0.0)
        return (self(z + h) - self(lo)) / (z + h - lo)

    def __repr__(self):
        return "SoundSpeedProfile(%s, %s)" % (self.kind, self.params)


def homogeneous(c0: float = 343.0) -> SoundSpeedProfile:
    """Still, uniform air."""
    c0 = float(c0)
    return SoundSpeedProfile(lambda z: np.full(np.shape(z), c0), "homogeneous", {"c0": c0}, 0.0)


def linear(c0: float, gradient: float) -> SoundSpeedProfile:
    """c(z) = c0 + g z. g > 0 bends sound down (downwind, inversion), g < 0 up."""
    c0, g = float(c0), float(gradient)
    return SoundSpeedProfile(lambda z: c0 + g * z, "linear", {"c0": c0, "gradient": g}, g)


def logarithmic(c0: float, b: float, z0: float = 0.1) -> SoundSpeedProfile:
    """c(z) = c0 + b ln(1 + z / z0): the usual fit of a near-neutral surface layer.

    b > 0 bends sound down, b < 0 up. z0 is the roughness length in m."""
    c0, b, z0 = float(c0), float(b), float(z0)
    if not z0 > 0.0:
        raise ValueError("roughness length must be positive")
    return SoundSpeedProfile(lambda z: c0 + b * np.log1p(z / z0), "logarithmic",
                             {"c0": c0, "b": b, "z0": z0})


def piecewise_linear(heights, speeds) -> SoundSpeedProfile:
    """Linear between the given (height, speed) points, constant above the last one."""
    h = np.asarray(heights, dtype=np.float64)
    s = np.asarray(speeds, dtype=np.float64)
    if h.ndim != 1 or h.shape != s.shape or len(h) < 1 or np.any(np.diff(h) <= 0.0):
        raise ValueError("heights must increase and match speeds")
    if h[0] > 0.0:
        h, s = np.concatenate([[0.0], h]), np.concatenate([[s[0]], s])
    return SoundSpeedProfile(lambda z: np.interp(z, h, s), "piecewise_linear",
                             {"heights": h.tolist(), "speeds": s.tolist()})


def wind_speed(z, u_ref: float, z_ref: float = 10.0, z0: float = 0.1):
    """Neutral logarithmic wind profile u(z) = (u_f / kappa) ln(1 + z / z0), u_f the friction
    velocity, scaled so that u(z_ref) = u_ref."""
    z = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
    return float(u_ref) * np.log1p(z / float(z0)) / np.log1p(float(z_ref) / float(z0))


def effective(c_ground: float = 343.0, temperature_c: float = 20.0,
              lapse_rate: float = -0.0098, temperature_log: float = 0.0,
              wind_ref: float = 0.0, wind_height: float = 10.0, roughness: float = 0.1,
              wind_angle_deg: float = 0.0) -> SoundSpeedProfile:
    """Effective sound speed c_eff(z) = c(T(z)) + u(z) cos(phi) from weather data.

    T(z) = T_ground + lapse_rate z + temperature_log ln(1 + z / roughness) (degC; the dry
    adiabatic lapse rate is -0.0098 K/m, an inversion has lapse_rate > 0). c(T) scales the
    ground value with sqrt(T / T_ground) in kelvin, so the engine's own speed of sound (dry or
    humid) can be given as c_ground. u(z) is the neutral logarithmic wind profile through
    wind_ref at wind_height. wind_angle_deg is the angle between the wind direction (where it
    blows to) and the direction of propagation: 0 downwind, 180 upwind, 90 crosswind."""
    t0 = float(temperature_c) + 273.15
    cg, a, bt = float(c_ground), float(lapse_rate), float(temperature_log)
    z0 = float(roughness)
    if not z0 > 0.0:
        raise ValueError("roughness length must be positive")
    cphi = float(np.cos(np.radians(wind_angle_deg)))
    uref, zr = float(wind_ref), float(wind_height)

    def c_eff(z):
        tk = t0 + a * z + bt * np.log1p(z / z0)
        return cg * np.sqrt(tk / t0) + cphi * wind_speed(z, uref, zr, z0)

    params = {"c_ground": cg, "temperature_c": float(temperature_c), "lapse_rate": a,
              "temperature_log": bt, "wind_ref": uref, "wind_height": zr, "roughness": z0,
              "wind_angle_deg": float(wind_angle_deg)}
    return SoundSpeedProfile(c_eff, "effective", params)


def linear_fit(profile: SoundSpeedProfile, z_max: float, n: int = 200) -> SoundSpeedProfile:
    """Least-squares linear profile over 0..z_max, anchored at the ground value. It lets the
    circular-arc rays stand in for a weakly curved profile near the ground."""
    z = np.linspace(0.0, float(z_max), int(n))
    c = profile(z)
    c0 = float(c[0])
    g = float(np.sum((c - c0) * z) / np.sum(z * z))
    return linear(c0, g)
