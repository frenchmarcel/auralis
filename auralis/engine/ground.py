"""Point source above a locally reacting plane: the spherical-wave reflection coefficient."""
from __future__ import annotations

import numpy as np

_N = 32
_M = 2 * _N
_L = np.sqrt(_N / np.sqrt(2.0))


def _weideman_coeffs():
    k = np.arange(-_M + 1, _M)
    t = _L * np.tan(k * np.pi / (2.0 * _M))
    f = np.concatenate([[0.0], np.exp(-t * t) * (_L * _L + t * t)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * _M)
    return np.flipud(a[1:_N + 1])


_A = _weideman_coeffs()


def faddeeva(z):
    """w(z) = exp(-z^2) erfc(-i z) for complex z, without scipy.

    Weideman's rational approximation (SIAM J. Numer. Anal. 31, 1994) with 32 terms in the
    upper half-plane, and w(z) = 2 exp(-z^2) - w(-z) below it.
    """
    z = np.asarray(z, dtype=np.complex128)
    lower = z.imag < 0.0
    zu = np.where(lower, -z, z)
    den = _L - 1j * zu
    p = np.polyval(_A, (_L + 1j * zu) / den)
    w = 2.0 * p / den ** 2 + 1.0 / (np.sqrt(np.pi) * den)
    return np.where(lower, 2.0 * np.exp(-z * z) - w, w)


def spherical_reflection(f, beta, cos_theta, r2, c):
    """Reflection coefficient Q(f) of a point source above a locally reacting plane.

    Weyl-Van der Pol: Q = Rp + (1 - Rp) F(w), with Rp the plane-wave coefficient, F the
    boundary loss factor and w the numerical distance. beta is the normalised surface
    admittance rho c / Zs at each frequency, cos_theta the cosine of the incidence angle from
    the normal, and r2 the length of the reflected path (image source to receiver). The
    engine uses exp(+j w t). The textbook form in exp(-i w t) (Attenborough et al., Predicting
    Outdoor Sound) is applied to the conjugate and conjugated back. Accurate for k r2 >> 1,
    the usual outdoor case.
    """
    f = np.asarray(f, dtype=np.float64)
    b = np.conj(np.asarray(beta, dtype=np.complex128))
    k = 2.0 * np.pi * f / float(c)
    mu = float(np.clip(cos_theta, 0.0, 1.0))
    rp = (mu - b) / (mu + b)
    w = np.sqrt(0.5j * k * float(r2)) * (mu + b)
    F = 1.0 + 1j * np.sqrt(np.pi) * w * faddeeva(w)
    return np.conj(rp + (1.0 - rp) * F)


# Impedance classes of ground surfaces in Nord2000: representative effective flow resistivity
# (Pa.s/m2) and description. Jonasson and Storeheier, "Nord 2000. New Nordic prediction method
# for rail traffic noise", SP Rapport 2001:11, Table 3.1, after Nordtest NT ACOU 104. They go
# with the Delany-Bazley model on a semi-infinite ground.
GROUND_CLASSES = {
    "A": (12.5e3, "Very soft (snow or moss-like)"),
    "B": (31.5e3, "Soft forest floor (short, dense, heather-like or thick moss)"),
    "C": (80e3, "Uncompacted, loose ground (turf, grass, loose soil)"),
    "D": (200e3, "Normal uncompacted ground (forest floors, pasture field)"),
    "E": (500e3, "Compacted field and gravel (compacted lawns, park area)"),
    "F": (2000e3, "Compacted dense ground (gravel road, parking lot)"),
    "G": (20000e3, "Hard surface (dense asphalt, concrete, water)"),
}


_ABT2011 = ("Attenborough, Bashir and Taherzadeh, Outdoor ground impedance models, "
            "J. Acoust. Soc. Am. 129 (2011), ")
_EMBLETON = ("Embleton, Piercy and Daigle, J. Acoust. Soc. Am. 74 (1983), as tabulated in "
             "Attenborough, Li and Horoshenkov, Predicting Outdoor Sound (2007), Table 4.9")


def _two_param(group, table, rows):
    """Presets from published two-parameter fits.

    Each row is (key, label, sigma_e in kPa.s/m2, alpha_e in 1/m, fit error in dB)."""
    return {key: {"label": label, "group": group, "model": "variable_porosity",
                  "sigma": round(sigma * 1e3, 3), "alpha_e": alpha_e, "fit_error_db": err,
                  "source": _ABT2011 + table}
            for key, label, sigma, alpha_e, err in rows}


def _db_range(rows):
    """Presets at both ends of published Delany-Bazley ranges, rows (key, label, low, high).

    low and high are in kPa.s/m2. high None gives a single preset."""
    out = {}
    for key, label, lo, hi in rows:
        ends = [("", lo)] if hi is None else [("-low", lo), ("-high", hi)]
        for suffix, s in ends:
            out[key + suffix] = {
                "label": label if hi is None else "%s, %s end of %g-%g kPa.s/m2" % (
                    label, "low" if suffix == "-low" else "high", lo, hi),
                "group": "Delany-Bazley (Embleton et al. 1983)", "model": "delany_bazley",
                "sigma": round(s * 1e3, 3), "alpha_e": None, "fit_error_db": None,
                "source": _EMBLETON}
    return out


# Published ground parameters by site or ground type. The two-parameter (variable porosity)
# fits of level difference spectra go with poromat.variable_porosity. A negative alpha_e means
# a porosity that grows with depth. The fit error (Eq. 12a of the paper, in dB) says how well
# the model followed the measurement: a large error means the model suits that ground poorly.
GROUND_PRESETS = {
    **_two_param("Two-parameter: grassland (Nordtest data)", "Table II", [
        ("grass-1", "Lawn, site 1", 75.3, 46.8, 6.3),
        ("grass-7", "Arable, site 7", 21.7, 17.2, 12.6),
        ("grass-8", "Urban, site 8", 67.2, 25.0, 10.2),
        ("grass-9", "Urban, site 9", 20.9, 0.2, 13.4),
        ("grass-12", "Bare, site 12", 366.55, -48.8, 6.1),
        ("grass-16", "Lawn, site 16", 39.4, 17.2, 6.8),
        ("grass-17", "Arable, site 17", 44.5, 81.2, 4.5),
        ("grass-18", "Arable, site 18", 138.55, 27.9, 4.0),
        ("grass-19", "Pasture, site 19", 383.4, 42.6, 7.0),
        ("grass-20", "Long grass, site 20", 167.2, 47.6, 7.0),
        ("grass-21", "Pasture, site 21", 277.9, 12.4, 5.0),
        ("grass-22", "Pasture, site 22", 227.4, 68.0, 7.9),
        ("grass-23", "Pasture, site 23", 814.8, -403.8, 5.3),
        ("grass-24", "Arable, site 24", 1296.9, -199.7, 4.3),
        ("grass-25", "Arable, site 25", 1720.0, -490.4, 3.3),
        ("grass-26", "Pasture, site 26", 824.6, 60.8, 4.9),
        ("grass-27", "Long grass, site 27", 140.1, 1.0, 10.7),
        ("grass-28", "Sports field, site 28", 987.6, -266.2, 5.4),
        ("grass-30", "Lawn, site 30", 366.5, -75.9, 6.9),
        ("grass-31", "Lawn, site 31", 60.1, 14.5, 7.1),
        ("grass-39", "Pasture, site 39", 25.5, 34.1, 5.5),
        ("grass-40", "Pasture, site 40", 338.4, 46.4, 4.7),
        ("grass-41", "Long grass, site 41", 799.3, -9.2, 9.1),
        ("grass-42", "Pasture, site 42", 357.5, 80.2, 6.2),
        ("grass-43", "Heath, site 43", 114.2, 17.4, 4.9),
        ("grass-44", "Heath, site 44", 51.9, 32.7, 4.2),
    ]),
    **_two_param("Two-parameter: grass, narrow band", "Table V", [
        ("grass-ou1", "Grass, Open University site 1", 65.8, 77.7, 10.6),
        ("grass-ou2", "Grass, Open University site 2", 57.9, 157.6, 12.3),
        ("grass-nrc", "Institutional grass, NRC", 101.0, -53.1, 10.2),
    ]),
    **_two_param("Two-parameter: pine forest floors", "Table VI", [
        ("pine-2", "Pine forest, site 2", 44.1, -80.9, 13.5),
        ("pine-3", "Pine forest, site 3", 23.9, -27.3, 12.5),
        ("pine-4", "Pine forest, site 4", 66.7, -75.1, 6.9),
        ("pine-5", "Pine forest, site 5", 47.9, -88.1, 9.5),
        ("pine-6", "Pine forest, site 6", 28.5, -18.3, 10.3),
    ]),
    **_two_param("Two-parameter: pine forest floors", "Table VII", [
        ("pine-10", "Pine forest, site 10", 30.6, 10.6, 21.7),
        ("pine-11", "Pine forest, site 11", 9.84, 31.0, 24.2),
        ("pine-13", "Pine forest, site 13", 192.6, 91.6, 3.3),
        ("pine-14", "Pine forest, site 14", 35.9, -35.4, 6.0),
        ("pine-15", "Pine forest, site 15", 56.6, -59.1, 23.8),
    ]),
    **_two_param("Two-parameter: beech wood floors", "Table VIII", [
        ("beech-34", "Beech wood, site 34", 26.2, -117.3, 22.4),
        ("beech-35", "Beech wood, site 35", 55.6, -147.7, 25.0),
        ("beech-36", "Beech wood, site 36", 75.6, -129.4, 27.1),
    ]),
    **_db_range([
        ("db-new-snow", "Dry snow, new fallen 0.1 m over about 0.4 m older snow", 10, 30),
        ("db-sugar-snow", "Sugar snow", 25, 50),
        ("db-forest", "In forest, pine or hemlock", 20, 80),
        ("db-grass", "Grass: rough pasture, airport, public buildings", 150, 300),
        ("db-roadside", "Roadside dirt, ill-defined small rocks up to 0.1 m mesh", 300, 800),
        ("db-sandy-silt", "Sandy silt, hard packed by vehicles", 800, 2500),
        ("db-asphalt", "Asphalt, sealed by dust and light use, about 30000 kPa.s/m2", 30000,
         None),
    ]),
}


# Terrain roughness classes of Nord2000: standard deviation of the random height variations, m.
# Plovsing and Kragh, Nord2000 Part 1 (DELTA report AV 1849/00, revised 2006), Table 2.
ROUGHNESS_CLASSES = {"N": 0.0, "S": 0.25, "M": 0.5, "L": 1.0}


def roughness_coherence(f, sigma_r, sin_grazing, c):
    """Coherence coefficient Fr of a reflection on terrain with random height variations.

    sigma_r is their standard deviation in m. Nord2000 Part 1, Eqs. 148-150:
    X = k sigma_r sin(psi) and Fr = exp(g(X) / 2). Fr is 1 on a smooth ground and falls
    towards 0 as X grows."""
    X = 2.0 * np.pi * np.asarray(f, dtype=np.float64) / float(c) * float(sigma_r) \
        * float(sin_grazing)
    g = np.zeros_like(X)
    mid = (X > 0.026686) & (X < 0.115448)
    g[mid] = 0.55988 * (0.115448 - X[mid]) - 0.049696
    hi = X >= 0.115448
    x = X[hi]
    g[hi] = -0.066 + 1.066 * x - 8.543 * x ** 2 + 4.71 * x ** 3 - 0.83 * x ** 4
    return np.exp(0.5 * g)


def _sigma_of(ground):
    if isinstance(ground, str):
        key = ground.strip().upper()
        if key not in GROUND_CLASSES:
            raise ValueError("unknown ground class %r (A-G)" % ground)
        return GROUND_CLASSES[key][0]
    sigma = float(ground)
    if not sigma > 0.0:
        raise ValueError("flow resistivity must be positive")
    return sigma


def ground_spec(ground, roughness=None, alpha_e=None, bosses=None) -> dict:
    """Physical material of a ground.

    ground is a Nord2000 class letter, an effective flow resistivity in Pa.s/m2, or a key of
    GROUND_PRESETS, which then gives alpha_e too. Without alpha_e the ground follows the
    Delany-Bazley model on a semi-infinite layer, as the Nord2000 classes do. alpha_e, in 1/m,
    is the effective rate at which the porosity falls with depth (negative if it grows). With
    it, the ground follows Attenborough's two-parameter variable porosity model.

    roughness is a Nord2000 roughness class (N, S, M, L) or the standard deviation of the
    height variations in m. It makes the reflection partly incoherent, in spherical-wave
    reflections only. bosses describes small hemispheres or semi-cylinders on the surface
    (poromat.boss_parameters), which change the admittance itself."""
    if isinstance(ground, str) and ground.strip() in GROUND_PRESETS:
        preset = GROUND_PRESETS[ground.strip()]
        ground = preset["sigma"]
        if alpha_e is None:
            alpha_e = preset["alpha_e"]
    sigma = _sigma_of(ground)
    if alpha_e is None:
        layer = {"model": "delany_bazley", "sigma": sigma, "semi_infinite": True}
    else:
        layer = {"model": "variable_porosity", "sigma": sigma, "alpha_e": float(alpha_e)}
    spec = {"layers": [layer]}
    if bosses:
        from .poromat import boss_parameters
        b = {"shape": str(bosses.get("shape", "")).strip().lower(),
             "radius": float(bosses.get("radius", 0.0)),
             "spacing": float(bosses.get("spacing", 0.0)),
             "arrangement": str(bosses.get("arrangement", "random")).strip().lower(),
             "porosity": float(bosses.get("porosity", 0.0))}
        boss_parameters(b)                        # refuses an impossible layout
        spec["bosses"] = b
    if roughness is not None:
        if isinstance(roughness, str):
            key = roughness.strip().upper()
            if key not in ROUGHNESS_CLASSES:
                raise ValueError("unknown roughness class %r (N, S, M, L)" % roughness)
            sr = ROUGHNESS_CLASSES[key]
        else:
            sr = float(roughness)
            if sr < 0.0:
                raise ValueError("roughness must be >= 0")
        if sr > 0.0:
            spec["roughness"] = sr
    return spec
