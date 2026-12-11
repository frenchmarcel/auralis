# Weather and refraction

The speed of sound in air changes with height. Temperature changes it, and
wind adds its own speed along the path. When the speed grows with height, sound
bends back down to the ground. This happens downwind, or at night over cool
ground. When the speed falls with height, sound bends up and leaves a shadow
zone near the ground. This happens upwind, or on a sunny afternoon. Beyond about
100 m these effects change levels by 10 dB or more.

Auralis has three tools for this, in three modules:

- `auralis.engine.weather` builds sound speed profiles.
- `auralis.engine.pe` solves the parabolic equation. It is a wave method for long
  ranges and low frequencies.
- `auralis.engine.curved_rays` finds the curved rays of a linear profile. It is
  fast and works best at high frequencies.

They work as standalone functions, and `bake` uses them in open scenes through
`BakeConfig.weather` (see the end of this page).

## Sound speed profiles

Auralis uses the effective sound speed. It is the speed of sound at the local
temperature plus the wind component along the path:

c_eff(z) = c(T(z)) + u(z) cos(φ)

Here φ is the angle between the wind and the direction of propagation. This
approximation is the usual one for outdoor sound. It holds when the wind is
much slower than sound.

| Function | Profile |
|---|---|
| `homogeneous(c0)` | Still, uniform air |
| `linear(c0, g)` | c0 + g z |
| `logarithmic(c0, b, z0)` | c0 + b ln(1 + z / z0) |
| `piecewise_linear(heights, speeds)` | Linear between points, constant above |
| `effective(...)` | From temperature, lapse rate and a logarithmic wind profile |

A positive gradient bends sound down. A negative one bends it up. The
logarithmic form fits the lowest tens of metres of a windy atmosphere. Its
parameter z0 is the roughness length of the terrain.

```python
from auralis.engine import weather

downwind = weather.effective(c_ground=343.0, temperature_c=15.0,
                             lapse_rate=-0.0098, wind_ref=5.0, wind_height=10.0,
                             roughness=0.1, wind_angle_deg=0.0)
night = weather.linear(343.0, 0.1)          # strong inversion
print(downwind([0.0, 10.0, 100.0]))
```

## The parabolic equation

`pe.gfpe` computes the sound field of a point source over a flat ground, for
one frequency. It works in two dimensions, range and height, and assumes the
field is the same in every direction around the source. It marches the field
outwards in range steps.

Each step has two parts. The first part propagates the field over the ground as
if the air were uniform. This part is exact at all angles. It uses Fourier
transforms for the direct and reflected waves, and adds the surface wave of the
ground. The second part applies the sound speed profile as a phase shift at
each height. This is the Green's function parabolic equation (GFPE) of Gilbert
and Di (JASA 94, 1993), as described by Salomons (*Computational Atmospheric
Acoustics*, 2001).

- **Ground.** Any locally reacting ground of the engine: a Nord2000 class, a flow
  resistivity, a material from `poromat`, or a complex admittance.
- **Starter.** The field starts as a Gaussian beam at the source, plus its image
  in the ground. The default is Salomons' wide-angle starter.
- **Top of the grid.** An absorbing layer, 50 wavelengths thick, takes the sound
  that leaves upwards.
- **Phase screen.** By default each height advances by k(z) − k_a. This is exact
  for a wave that travels horizontally, as at a turning point. The classical
  form (k² − k_a²) / 2k_a is available as `screen="quadratic"`. Against exact
  modes it drifts more in strong gradients (see below).
- **Output.** The pressure of a unit source at each range and output height. The
  level re free field and the level re 1 m follow from it.
  `pe.transfer_function` loops over frequencies and returns the complex
  pressure at one receiver.

Two details keep the solver accurate over many steps:

- The FFT period adapts to the ground. Over a nearly rigid ground, the
  reflected wave carries a slowly decaying tail. A period too short makes it
  wrap around. Without this, the class G ground at 100 Hz has 0.9 dB of error.
- The transforms over height get an end correction. The field obeys the ground
  condition at z = 0, so the error term of the trapezoidal rule is known. Without
  it, the error grows with the number of steps (0.8 dB at 200 m with 0.5 m steps
  at 100 Hz, 0.03 dB with it).

```python
import numpy as np
from auralis.engine import pe, weather

res = pe.gfpe(100.0, source_height=5.0, max_range=2000.0, heights=[1.5],
              profile=weather.linear(343.0, 0.1), ground="D",
              air_db_per_m=2.2e-4)
level = res.level_re_free_field()[:, 0]     # dB, one value per range step
```

The defaults are a height step of λ/10 and a range step of 5 λ. The first output
height lies on the grid exactly. Keep receivers at least three wavelengths from
the source. The method is valid for sound within about 30° of the horizontal.

## Curved rays

In a linear profile c(z) = c0 + g z, every ray is an arc of a circle. The circle
is centred on the height where the speed would fall to zero. `curved_rays.eigenrays`
finds every ray from a source to a receiver over a flat ground:

- the direct ray, the circle through both points
- in downward refraction, rays with one or many ground bounces, four families
  for each number of bounces (up or down at the source, at the receiver)
- in upward refraction, at most one reflected ray, and no ray at all in the
  shadow zone

Each ray has its launch and arrival angles, its grazing angle at the ground,
its length, its travel time and its amplitude. The travel time has a closed
form: t = arccosh(1 + g² D² / (2 c1 c2)) / |g|, with D the straight distance
between two points of the same arc. The amplitude comes from the ray tube. Rays
that touched a caustic carry a quarter-period phase shift for each one.

`curved_rays.pressure` sums the rays at a set of frequencies. Each bounce gets
the spherical-wave reflection coefficient of the ground at the ray's grazing
angle (see {doc}`outdoor-ground`).

```python
from auralis.engine import curved_rays

rays = curved_rays.eigenrays(1000.0, zs=5.0, zr=1.0, c0=343.0, gradient=0.1)
for ray in rays:
    print(ray.bounces, ray.travel_time, ray.amplitude, ray.caustics)
p = curved_rays.pressure(rays, [500.0, 1000.0], ground="D")
```

## Validation

`tools/outdoor_refraction_check.py` reproduces every number below. Run it with
`--part homogeneous`, `modes`, `benchmark` or `rays`.

### Uniform air, against the exact ground reflection

In still air, the parabolic equation must give the same field as the exact
spherical-wave reflection of the engine. The table shows the largest
difference in level re free field. Ranges go from 20 m (or three wavelengths)
to 1 km, with the source at 5 m and the receiver at 1 m, or to 300 m with 1 m
and 1.5 m.

| Ground | 10 to 250 Hz | 500 Hz | 1 and 2 kHz |
|---|---|---|---|
| Rigid | 0.10 dB | 0.42 dB | 0.2 to 7 dB in deep nulls, mean 0.01 dB |
| Class A (snow) | 0.14 dB, 0.6 dB at 1.5 m over 300 m | 0.26 dB | 0.8 to 1.1 dB |
| Class C (grass) | 0.17 dB | 0.22 dB | 0.4 dB |
| Class D | 0.10 dB | 0.29 dB | 0.4 dB |
| Class G (asphalt) | 0.05 dB | 0.30 dB | 0.2 to 1.3 dB |

The mean difference stays within 0.02 dB at 1 and 2 kHz. The largest gaps sit
in interference nulls, where a tiny phase error moves the level a lot. The
other gap comes from the starter. Its image source uses one plane-wave
reflection factor. With the source within a fraction of a wavelength of a soft
ground, this is off. Over class A at 100 Hz, the mean gap is 0.38 dB with the
source at 1 m, and 0.06 dB at 2 m. Over class C it is 0.14 dB at 1 m and 0.03 dB
at 2 m.

### Refracting air, against exact modes

For a profile where k² grows or falls linearly with height, the field has an
exact form as a sum of modes built on Airy functions. These are Eqs. 10 and 11
of the benchmark paper below. The tool computes them with SciPy and compares the
energy over 1 km windows, from 200 m to 3 km. The gradient is ±0.1 s⁻¹, the
ground that of the benchmark.

| Case | Frequency | Default screen | Quadratic screen |
|---|---|---|---|
| Downward, 87 modes | 10 Hz | −0.07, −0.10, −0.23 dB | −0.10, −0.13, −0.55 dB |
| Downward, 687 modes | 100 Hz | −0.06, −0.43, +0.17 dB | −0.07, −0.88, +0.46 dB |
| Upward (shadow zone) | 10 Hz | 0.19 dB rms | 0.29 dB rms |
| Upward (shadow zone) | 100 Hz | 0.44 dB rms | 0.38 dB rms |

In upward refraction the rms is taken where the level is above −80 dB re 1 m.
This comparison sets the default phase screen.

### The 1995 benchmark cases

Attenborough et al., *Benchmark cases for outdoor sound propagation models*
(JASA 97, 1995), define four atmospheres over one ground. The source is at 5 m,
the receiver at 1 m, and results are given at 10, 100 and 1000 Hz, to 200 m and
to 10 km. The cases are uniform air (case 1), a gradient of +0.1 s⁻¹ (case 2),
−0.1 s⁻¹ (case 3), and a duct, +0.1 s⁻¹ up to 100 m then −0.1 s⁻¹ up to 300 m
(case 4). The ground impedance is the paper's table. Air absorption follows
ISO 9613-1 at 20 °C and 70 % humidity. The paper's curves come from two
independent methods, which agree.

The reference values were read from the scanned figures by an automatic trace
of the curves. The reading error is about 0.3 to 0.5 dB on smooth curves. Case 1
measures it: the exact solution differs from the traced curves by as much as
the parabolic equation does. On steep curves, like case 1 at 1 kHz over 1 km,
it reaches 1 dB.

Differences are the parabolic equation minus the reference, as mean and rms:

| Case | 10 Hz, 200 m | 100 Hz, 200 m | 1 kHz, 200 m | 10 Hz, 10 km | 100 Hz, 10 km |
|---|---|---|---|---|---|
| 1 | −0.29, 0.32 | +0.09, 0.19 | +0.48, 0.49 | −0.01, 0.21 | +0.01, 0.23 |
| 1, exact solution | −0.35, 0.38 | +0.08, 0.18 | +0.47, 0.49 | −0.02, 0.21 | 0.00, 0.22 |
| 2 | +0.63, 0.63 | +0.01, 0.09 | +0.29, 0.31 | see below | not read |
| 3 | −0.18, 0.22 | +0.32, 0.38 | +0.11, 0.34 | +1.62, 1.77 | +1.02, 1.10 |
| 4 | +0.48, 0.50 | +0.46, 0.58 | +0.26, 0.29 | −0.14, 0.22 | see below |

- **Case 2 at 10 Hz over 10 km** has deep interference. Point by point, the
  differences reach 18 dB in the nulls. Over 1 km windows, the energy is
  0.1 to 0.4 dB below the reference up to 9 km, and 1.0 dB above in the last
  window.
- **Case 4 at 100 Hz over 3 km**: windows within ±0.9 dB. At 1 kHz, windows of
  +0.5 and +1.2 dB until the level falls below −77 dB.
- **Case 3 at long range** is 1 to 1.6 dB above the reference in the shadow zone.
  The paper gives an exact residue series (its Eq. 11) for a nearly identical
  profile, where k² is linear in height. The parabolic equation matches that
  series within 0.2 dB rms (table above). The traced curve sits about 2 dB below
  the series at 1 km. This gap is not resolved.
- **Not compared.** Case 2 at 100 Hz and 1 kHz over 10 km are small low-resolution
  inserts in the scan. Case 3 at 1 kHz over 10 km falls below −77 dB within
  200 m.

### Curved rays

Against a numerical integration of the ray equations (fourth-order Runge-Kutta,
exact bounces), the eigenrays reach the receiver within 4 nm and their travel
times agree within 3 ps. Their ray-tube amplitudes agree within 1.4 × 10⁻⁶,
including rays that crossed one or two caustics. Next to the shadow boundary the
check itself limits the agreement: it falls from 10⁻³ to 10⁻⁶ as its finite
differences shrink.

Against the parabolic equation at 1 kHz, over the benchmark ground:

| Case | Ranges | Level difference |
|---|---|---|
| Downward, 2 rays | 40 to 200 m | 0.07 dB rms |
| Downward, 2 to 14 rays | 200 m to 1.5 km | +0.09 dB in energy, 3.2 dB rms point by point |
| Upward, 2 rays | 40 to 150 m | 0.22 dB rms |
| Upward, near the shadow boundary (268 m) | 150 to 240 m | +3.7 dB in energy |

Without the caustic phase shifts, the long-range rms doubles to 6.0 dB. Near the
shadow boundary, and inside the shadow zone, ray theory fails. Diffraction
carries sound there, and the parabolic equation handles it.

## Weather in the bake

`BakeConfig.weather` turns refraction on. It is `None` by default, and then
nothing changes. It takes a sound speed profile, used in every direction, or a
dict:

| Key | Meaning |
|---|---|
| `gradient` | dc/dz in 1/s: a linear profile from the engine's speed of sound |
| `temperature_gradient` | dT/dz in K/m (an inversion is positive) |
| `wind_speed`, `wind_height` | Wind speed in m/s at that height (10 m by default) |
| `wind_toward_deg` | Azimuth the wind blows towards, counterclockwise from +X |
| `roughness` | Roughness length of the wind profile, 0.1 m by default |
| `profile` | A `weather` profile object |
| `pe_hz` | Crossover to the parabolic equation, 1000 Hz by default (0: rays only) |

The temperature and the wind build `weather.effective` for each pair, with the
angle between the wind and the horizontal direction from the source to the
receiver.

```python
from auralis.engine.pipeline import BakeConfig

cfg = BakeConfig(weather={"temperature_gradient": -0.01, "wind_speed": 5.0,
                          "wind_toward_deg": 90.0})
```

**Where it acts.** Only in an open scene, found with the same test rays as the
spherical-wave reflection. In a closed room the option is ignored with a message.
Forcing `spherical_reflection=False` with a weather is an error.

**The ground.** The engine casts a ray straight down from the source and from
the receiver. Both must land on the same plane, horizontal within 5 degrees.
Otherwise the bake stops with a message. Heights are measured from that plane.
If the two points stand over different materials, the parabolic equation takes
the material at the ground reflection point, and says so. A material with a
physical model uses it. One given by its absorption alone uses its fitted
admittance.

**Curved rays.** The eigenrays of the profile replace the straight direct sound
and the image source of that ground. Each ray brings its travel time, its
spreading, its arrival direction (for the binaural and ambisonic synthesis), its
launch direction (for the source directivity) and its grazing angle. Each bounce
gets the spherical-wave coefficient with the ray's length, and each caustic a
quarter-period phase shift. Rays are cut into chords to test for obstacles. A
profile that is not linear uses its least-squares linear fit from the ground to
the top of the direct ray. With a zero gradient the bake equals the straight one
within 2e-12 of the peak.

**The parabolic equation.** Beyond a fifth of the range scale
r_s = sqrt(2 c0 / |g|) (sqrt(zs) + sqrt(zr)), the parabolic equation gives the
direct sound and the ground together below the crossover. r_s is the shadow
boundary in upward refraction, and where multiple bounces and caustics start in
downward refraction. Against the parabolic equation, the rays stay within
0.4 dB up to 0.2 r_s from 63 to 500 Hz, and drift by 2 dB or more from 0.3 r_s.
The two parts are joined by a zero-phase crossover, a cos² in log frequency
over one octave around `pe_hz`, whose two halves sum to one. The parabolic
equation is solved on a frequency grid fine enough for the spread of the
arrivals, and uses the full profile. It also fills the shadow zone. It is skipped,
with a message, when an obstacle cuts the straight line from the source to the
receiver. It costs about 2 s per pair at 100 m, 5 s at 250 m and 10 s at
500 m on the test machine.

**What stays straight.** Facades, screens, reflections of higher order, the
scattered energy of the ray tracer, the wave band, receiver grids and animated
renders. Each of the last three says so when a weather is set.

### Validation in the bake

`tools/outdoor_weather_bake_check.py` reproduces every number here.

- **Weather off.** Binaural, stereo and ambisonic bakes of a room, of an open
  ground with a facade and of a screen on a ground are bit-identical to bakes
  without the weather code. A room with a weather set is bit-identical too.
- **Zero gradient.** Against the straight open-scene bake: largest difference
  1.9e-12 of the peak, same levels.
- **Against the standalone solvers.** Ground class D, source at 2 m, receiver at
  1.5 m, gradients ±0.1 and ±0.03 s⁻¹, from 0.1 to 1.2 r_s. Below the crossover
  the bake's level is within 0.1 dB of the parabolic equation, at 63 to 500 Hz.
  Above it, it equals the curved rays. Near the crossover it lies between both.
  Near the shadow boundary the rays are 2 to 10 dB above the parabolic equation
  at 1 and 2 kHz. Raise `pe_hz` there.
- **The 1995 benchmark cases**, through the whole bake (source at 5 m, receiver at
  1 m, 25 to 200 m, the paper's ground). Differences to the traced curves, mean and
  rms in dB:

  | Case | 10 Hz | 100 Hz | 1 kHz |
  |---|---|---|---|
  | 1 | −0.49, 0.50 | −0.05, 0.14 | +0.34, 0.47 |
  | 2 | +0.18, 0.22 | −0.04, 0.12 | +0.17, 0.29 |
  | 3 | −0.02, 0.25 | +0.27, 0.40 | +0.38, 0.68 |
  | 4 | +0.11, 0.23 | +0.41, 0.54 | +0.12, 0.25 |

  These match the standalone results above within a few tenths of a dB. At
  10 Hz the event filters are not checked below 40 Hz, which costs about
  0.15 dB. Case 3 at 1 kHz goes through the rays, which are 1.6 dB high next to the shadow boundary.
  At 100 Hz and longer ranges the bake follows the standalone parabolic equation
  (case 3 at 500 m: +1.0 dB, case 4 from 0.5 to 2 km: within ±1.2 dB). Beyond
  800 m, case 3 falls below the lowest level of the figure, so it cannot be read.
- **Deep shadow.** There the field depends on the top of the grid. At 100 Hz and
  2 km, tops from 200 to 800 m agree within 1 dB, but higher tops reach a profile
  where the sound speed has fallen by half, and give other values. The bake keeps
  the default top.
- **Long ranges in still air.** Case 1 at 100 Hz is within 0.7 dB to 1.5 km, and
  6 dB low at 2 km. This comes from the length cap of the event filters of the
  spherical-wave reflection (341 ms), not from the weather.

## Limits

- The ground is flat and its impedance does not change with range.
- The atmosphere is stratified: the profile is the same at every range.
- The profile is smooth. Turbulence scatters sound into the shadow zone and
  makes levels fluctuate. The benchmark paper itself notes that measurements do
  not show the deep shadow zones these models predict. See
  {doc}`outdoor-turbulence`.
- The effective sound speed ignores the vector nature of wind. A true moving
  medium needs other equations.
- Curved rays need a linear profile: the bake uses a linear fit of the others.
- In the bake, the parabolic equation ignores the roughness of the ground.

## Equations and references

The works cited on this page are listed in {ref}`bib-outdoor`.
