# Turbulence

The air is never quite still. Eddies of wind and warm air drift through it, and
the speed of sound changes a little from one eddy to the next. Sound that
crosses them arrives with a phase and a level that wander. This has three
effects that matter outdoors:

- The direct sound and its ground reflection no longer interfere perfectly. The
  deep dips of the ground effect fill in.
- Some sound is scattered into shadow zones, behind screens and in upward
  refraction. The shadow is never as deep as the still-air models predict.
- Levels flicker over time. A distant road or aircraft sounds alive, not frozen.

`auralis.engine.turbulence` models the three. The bake uses the first two
through `BakeConfig.turbulence`. The third is a time series for renders.
Everything is off by default. With it off, the results are bit-identical to
an engine without the turbulence code.

## Describing the turbulence

The models describe the fluctuation μ of the index of refraction along a path
by its variance and its length scale. The variance has two parts:

- temperature: σ_T² / (4 T0²), with σ_T the standard deviation of the
  temperature in K
- wind: (σ_u / c0)², with σ_u the standard deviation of the wind component
  along the path in m/s

Typical values of the total lie between 2 × 10⁻⁶ and 10⁻⁴. The length scale is
of the order of metres. A typical value is the height of the source.

| Key | Meaning |
|---|---|
| `mu2` | Variance of the temperature part |
| `mu2_wind` | Variance of the wind part, with the correlations of a wind field |
| `sigma_t`, `sigma_wind` | The same from standard deviations in K and m/s |
| `scale` | Length scale in m, 1 m by default |
| `spectrum` | `"gaussian"` (default) or `"von_karman"` |
| `half_separation` | Halve the path separation (see below) |
| `shadow_floor` | Add the energy scattered into shadow zones |
| `cn2`, `cv2` | Structure parameters for the shadow floor |
| `ground_image_energy` | Energy reflection of the ground for scattered paths, 1 by default |

```python
from auralis.engine.pipeline import BakeConfig

cfg = BakeConfig(turbulence={"mu2": 1e-6, "scale": 1.0})
cfg = BakeConfig(weather={"gradient": -0.1},
                 turbulence={"sigma_wind": 0.5, "scale": 2.0, "shadow_floor": True})
```

Turbulence acts only in an open scene, like the spherical-wave reflection. In a
closed room it is ignored with a message. Receiver grids and animated renders
ignore it too, and say so.

## Loss of coherence

Each path from the source to the receiver crosses its own eddies. Two paths
close together cross nearly the same ones and stay coherent. Two paths far
apart do not. The model is that of Clifford and Lataitis (JASA 73, 1983) as
given by Attenborough, Li and Horoshenkov, *Predicting Outdoor Sound* (2007),
section 10.5.3. The mean-square pressure of the direct and reflected waves keeps
their two energies, but their cross term is multiplied by a coherence factor

T = exp(−σ² (1 − ρ))

- σ² is the variance of the phase along the path. It grows with the square of
  the frequency, with the range R and with the length scale. For the Gaussian
  spectrum, σ² = A √π ⟨μ²⟩ k² R L0. The coefficient A is 0.5 when R > k L0², and 1
  below. In the first case half of the fluctuation goes into the amplitude.
- ρ is the correlation of the phase of the two paths. It depends on their
  largest separation h. For a direct and a ground-reflected path,
  1/h = (1/hs + 1/hr) / 2. Daigle found that half of h agrees better with
  measurements: `half_separation=True` uses it.

When the paths touch (h → 0) or the air is still, T = 1. When they are far apart,
T falls towards exp(−σ²) and the dips fill in.

**Spectra.** The Gaussian spectrum gives closed forms. The von Karman spectrum
is closer to real turbulence: it has more small eddies. Auralis computes its
correlations from Bessel functions, averaged along the path for a point source.
With the same variance and integral length, the von Karman spectrum gives more
coherence at short separations. At 600 m, 1 kHz and ⟨μ²⟩ = 10⁻⁶ with a 1 m scale,
T = 0.92 for the Gaussian and 0.95 for the von Karman spectrum.

**Wind.** The wind part uses the correlations of a wind field, which differ from
those of temperature (Ostashev and Goedecke). Its formula for the Gaussian
spectrum is that of the book's Eq. 10.23, with the variance of the book's
procedure, σ_w² cos²α / c0². As printed, the temperature term of Eq. 10.23 does
not reach T = 1 when h → 0, and its wind coefficient differs by a factor of four
from that procedure. Auralis derives both terms again from the correlations, and
they match Eqs. 10.17 to 10.22 for temperature.

**In the bake.** Every exact path other than the direct sound is split in two:

- a coherent part, scaled by T(f), which interferes with the direct sound
- an incoherent part of energy (1 − T²) times its own, rendered as noise spread
  over 10 ms after its arrival, like the diffuse share of a rough ground

The separation of each path from the direct sound is the largest distance
between their polylines at equal fractions of their lengths. For a ground
reflection this is exactly the h above. Curved rays of the weather count as the
chords through their bounce points. The parabolic equation holds the direct and
ground waves together, so its band stays coherent, with a message. Below 1 kHz,
T is close to 1 anyway for usual turbulence. When the direct sound is blocked, the
reference is the strongest exact path. Between two paths other than the
reference, the cross term is taken as T1 T2.

## Scattering into shadow zones

Behind a screen and in upward refraction no ray reaches the receiver. Turbulence
scatters some sound in from the lit air above. Auralis computes this floor with
single scattering in the volume that the source and the receiver both see:

⟨p²⟩ = ∫ σ(θ) / (r1² r2²) dV

for a unit source, with r1 and r2 the distances from the source and to the
receiver. The cross-section σ(θ) for the scattering angle θ is Eq. 10.30 of the
book, for Kolmogorov turbulence:

σ(θ) = 1.52 k^(1/3) cos²θ [0.13 C_n² + C_v² / (4 c0²) cos²(θ/2)] (2 sin(θ/2))^(−11/3)

C_n² and C_v² are the structure parameters of the index of refraction and of the
wind. Give them as `cn2` (m^(−2/3)) and `cv2` (m^(4/3) s^(−2)), or let Auralis
derive them from `mu2`, `mu2_wind` and `scale` through the inertial range of a von
Karman spectrum, C² = 1.91 σ² scale^(−2/3).

This cross-section grows without bound at small angles, because the Kolmogorov
spectrum has eddies of every size. With `spectrum="von_karman"` the eddies stop
growing beyond `scale`: the Bragg wavenumber q = 2k sin(θ/2) then sees
(q² + 1/scale²)^(−11/6) instead of q^(−11/3). This lowers the floor at low
frequencies and small angles.

- The source and the receiver have ground images. Paths that bounce on the
  ground carry `ground_image_energy`, 1 by default (a rigid ground, an upper
  bound).
- Paths are straight and lose air absorption over r1 + r2. Each scattered path
  lands in the echogram at its own arrival time, from its own direction.
- **Behind a screen**: when the direct sound is blocked and an edge diffracts,
  the obstacle becomes a thin screen across the whole width, its top at the
  strongest diffracting edge.
- **Upward refraction** (with `BakeConfig.weather`): the lit air lies above the
  limiting ray that grazes the ground, a parabola of radius c0 / |g|. The floor
  starts at twice the shadow-boundary range. Closer to the boundary, the common
  volume reaches the direct line, where small-angle scattering grows without
  bound and single scattering is not valid. The bake says so.
- Elsewhere there is no floor: the direct and reflected paths set the level.

The integral uses a stretched grid over four times the range around the pair.
Refining the grid changes it by less than 0.05 dB, and a domain twice as large
by less than 0.2 dB, except next to the shadow boundary (see below). It takes a
few seconds per pair.

## Fluctuations in time

The phase of a path is k times the integral of μ along it. Its fluctuation is
therefore a fluctuation of the travel time, the same at every frequency, with
variance A 2 R ⟨μ²⟩ L / c² (L the integral length of the correlation).
`turbulence.fluctuation_series` draws these delays for a set of paths, seeded:

- The eddies drift across the paths with the wind (`advection` in m/s). Two
  paths at separation h and a time lag τ have the correlation of the model above
  with an extra offset of `advection` × τ.
- The space-time covariance is sampled exactly by circulant embedding.
- At zero lag the ensemble mean of the cross term of two paths is the coherence
  factor T above. Averaged over time, the fluctuating render has the mean
  spectrum of the coherent bake.
- A common log-amplitude χ makes the level flicker. Its variance is the share
  1 − A of the phase variance at `ref_hz` (1 kHz by default). Strong scattering
  saturates it at a 5.6 dB standard deviation. Being common to all paths, it
  leaves T intact. The gain exp(χ − σ_χ²) has a mean energy of one.

`turbulence.render_fluctuating` plays a dry signal through the exact events of a
static bake. Each event goes through a variable delay line that follows its
travel time, and the common gain scales the sum. The late tail is added
unmodulated. Bake without `BakeConfig.turbulence` for this, or the loss of
coherence would count twice.

```python
from auralis.engine import turbulence as tb
from auralis.engine.ir_synthesis import synthesize_mono
from auralis.engine.reflection import build_admittance_table

res = bake(scene, src, rcv, BakeConfig())
events = [ev for ev in res.events if ev.amps.max() > 0]
paths = tb.event_paths(events, src.position, rcv.position)
fl = tb.fluctuation_series(paths, tb.Turbulence(mu2=1e-5, scale=1.0), 30.0, 343.0,
                           advection=2.0, seed=1)
adm = build_admittance_table(scene.absorption, scene.mat_phys)
tail = synthesize_mono([], res.hist, res.config.bin_dt, res.fs, seed=1)
y = tb.render_fluctuating(dry, res.fs, events, adm, fl, tail=tail)
```

**Animated renders.** `motion.render_moving` rebuilds the events of each hop. The
same series would plug in there: each event, keyed by its kind and its planes,
reads its delay and the common gain at the time of the hop, and the direct path
adds its delay to its variable delay line. This is not wired in.

## Validation

`tools/turbulence_check.py` reproduces every number below.

### The book's figure

Fig. 10.14 of the book shows the level of a source at 1.8 m and a receiver at
1.5 m, 600 m apart over a ground of effective flow resistivity 30 000 N s m⁻⁴, for
⟨μ²⟩ = 0, 10⁻⁷ and 10⁻⁶. The figure does not give the length scale. Its curves
were traced from the scan (0.15 dB per pixel).

- **Still air.** The dip lies at 255 Hz and −88.6 dB, against 269 Hz and −89.7 dB
  in the figure. Up to 300 Hz the curves agree within 1 dB. Above 500 Hz the model
  is 3 to 4 dB above the figure. Here the ground reflects almost totally, so the
  level depends only on the path difference. The figure's levels match a path
  difference about 0.6 times the stated geometry. This gap comes before any
  turbulence and is not resolved.
- **Turbulence.** With the scale equal to the source height (the book's typical
  value) and the full separation, the model is within 0.4 dB rms of the figure
  for ⟨μ²⟩ = 10⁻⁶ (dip −78.0 dB at 173 Hz, figure −78.1 dB at 182 Hz) and within
  1.6 dB rms for 10⁻⁷ (dip −84.6 dB at 220 Hz, figure −84.8 dB at 245 Hz). With a
  1 m scale: 0.9 and 1.9 dB rms. The half separation fills the dips less: 1.0 to
  3.1 dB rms. Nothing was fitted. The four variants are the book's own options.

### The time series

Over 4000 s of a series at 20 samples per second, the time mean of
cos(ω (τ1 − τ2)) for the direct and reflected paths of the figure equals T within
0.01 from 250 Hz to 4 kHz, for the Gaussian and von Karman spectra and for wind.
The level standard deviation is the one asked for (3.67 dB here), and the mean
energy of the gain is one within 0.5 %.

### Through the bake

The same geometry over the same ground, baked with air absorption, compared in
third octaves from 125 Hz to 8 kHz with Eq. 10.15 (level re the direct sound,
the noise of the incoherent part averaged over 16 seeds):

| Range | ⟨μ²⟩ | Mean | rms | Largest |
|---|---|---|---|---|
| 100 m | 0 | −0.01 dB | 0.03 dB | 0.08 dB |
| 100 m | 10⁻⁶ | −0.05 dB | 0.25 dB | 0.81 dB |
| 100 m | 10⁻⁵ | +0.02 dB | 0.42 dB | 1.50 dB |
| 600 m | 0 | 0.00 dB | 0.12 dB | 0.41 dB |
| 600 m | 10⁻⁶ | +0.03 dB | 0.67 dB | 1.53 dB |
| 600 m | 10⁻⁵ | +0.14 dB | 0.72 dB | 1.85 dB |

A single seed scatters by a few dB in the bands where the incoherent part
dominates, as one 10 ms burst of noise does.

### A render

`--part demo` bakes a source at 3 m and a receiver at 1.5 m, 300 m apart over
ground class D, and plays 20 s of pink noise and a 90 Hz hum through it: still,
with ⟨μ²⟩ = 10⁻⁶ and with 10⁻⁵ (1 m scale, eddies drifting at 2 m/s). The travel
times wander by 48 and 150 μs. Against the still render, in 250 ms windows, the
octave levels wander by 2.4 to 6 dB and 5.3 to 6.9 dB (standard deviation). The
second case is saturated. No listening test has been run on these renders.

### Closed forms and limits

The tests check the Gaussian closed forms against quadrature, the von Karman and
wind correlations against direct integration of the point correlations, the
integral length and the structure parameter of the von Karman field, Eqs. 10.17 to
10.22 written out, and the limits of the book (T = 1 when h → 0, L0 → 0, L0 → ∞
or ⟨μ²⟩ = 0). The floor is linear in the structure parameters, follows k^(1/3)
without air, is reciprocal within 3 %, and in the bake equals the standalone
integral. With the option off, bakes of a room, of an open ground with a facade
and of a screen on a ground are bit-identical to bakes without the turbulence
code.

### The shadow floor

There is no worked example in the book. The tool prints the floor, re free field
per octave from 125 Hz to 8 kHz, for three turbulences: ⟨μ²⟩ = 10⁻⁶ with a 1 m
scale, a light daytime wind (C_v² = 0.1), and a strong wind (C_v² = 1).

- Behind a 4 m screen, with the source at 0.5 m and the receiver 40 m or 195 m
  behind it, the floor lies 30 to 46 dB below free field. The smallest scattering
  angle is 23 to 36 degrees. Usual screens give 15 to 25 dB, so the floor matters
  only for strong turbulence at high frequencies.
- In upward refraction (−0.1 s⁻¹, source at 5 m, receiver at 1 m, shadow boundary
  at 268 m, ground class D), the floor at 1 km lies 11 to 17 dB below free field
  for ⟨μ²⟩ = 10⁻⁶, and 1.5 to 7 dB below it for a strong wind. Without turbulence
  the parabolic equation gives 54 to 110 dB below free field from 250 Hz to 2 kHz,
  so the floor sets the level there. At 2 km the floor lies 19 to 22 dB below free
  field. Harmonoise caps the excess attenuation in shadow zones at 15 dB, and
  measurements rarely show deeper shadows. The von Karman cut with a 1 m scale
  lowers the floor at 1 km by 9 dB at 125 Hz and by less than 1 dB from 1 kHz.
- At 500 m, just past the boundary, the smallest angle is 0.7 degrees. The integral
  then changes by 1.6 dB with the grid and by 4.5 dB with the domain, and reaches
  free field, above the parabolic equation without turbulence at 125 Hz. This is
  why the floor starts at twice the boundary range.

These numbers are plausible, not validated. No measurement or reference
computation was compared.

## Limits

- The coherence model is the classical one for two straight paths in
  homogeneous turbulence. Refraction changes the paths, and the bake uses chords.
- The turbulence is the same everywhere. Near the ground it is not.
- The parabolic-equation band of the weather stays coherent. Random fields in the
  parabolic equation would handle it, at many solves per pair.
- The shadow floor is single scattering, with straight paths and a rigid ground
  for the scattered paths by default. It is not validated against measurements.
- The time series are not wired into the animated renders.

## Equations and references

The works cited on this page are listed in {ref}`bib-outdoor`.
