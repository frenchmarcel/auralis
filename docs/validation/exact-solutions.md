# Verification against exact solutions

The BRAS comparisons check the whole chain against measurements. This page
checks the solvers themselves. Each case is a problem with an exact or
analytic solution. The engine solves the same problem, and the page gives the
difference.

A good result here does not prove that a room simulation is right. The input
data (materials, geometry, source) matter as much. But a solver that fails on
these cases cannot be trusted in a room. The cases cover the wave solver, the
geometrical solver and the joint between them.

All numbers and figures on this page come from one script:

```bash
OMP_NUM_THREADS=1 python tools/verification_suite.py edge_bem --jobs 14 --out verification_out
python tools/verification_suite.py --out verification_out
```

It runs each case, saves its numbers as JSON and draws its figure into
`docs/figures/verification/`. A case that is already saved is not run again
(`--force` reruns it), so the second command skips the edge diffraction case.
Each case takes from a few seconds to five minutes on 32 CPU cores. The edge
diffraction reference takes about two minutes with one process per frequency
(`--jobs`), and much longer in a single process.

## Summary

| Case | Solver | Exact solution | Largest error |
|---|---|---|---|
| [Point source in free field](#point-source-in-free-field) | Wave | 1/r and r/c | 0.07 dB and 8 mm at 4 m, up to the transition |
| [Modes of a rigid box](#modes-of-a-rigid-box) | Wave | Eigenfrequencies of a box | 0.7 % (anisotropic), −5.6 % (default) at dx = 10 cm |
| [Point source over an impedance plane](#point-source-over-an-impedance-plane) | Wave | Weyl-Van der Pol | 0.44 dB up to 500 Hz |
| [Ground effect](#ground-effect) | Both | Weyl-Van der Pol | 0.23 dB (image sources), 0.77 dB (wave, to 400 Hz) |
| [Edge diffraction](#edge-diffraction) | Geometrical | Boundary elements | 0.75 dB |
| [Helmholtz resonance through a slot](#helmholtz-resonance-through-a-slot) | Wave | Lumped Helmholtz resonator | −2.7 % |
| [Image sources and radiosity](#image-sources-and-radiosity) | Geometrical | Image sources of all orders, radiosity | C50 0.17 dB, EDT 5.5 % |
| [Reciprocity](#reciprocity) | Wave | Source and receiver swapped | 0.026 % |
| [Level at the joint](#level-at-the-joint-between-the-solvers) | Both | Wave band as reference | 0.6 dB (no correction) |

The wave solver runs as the engine runs it (`run_low_band`), unless the case
says otherwise. Its grid step follows the transition frequency fc:
dx = c / (13.5 fc), that is 13.5 points per wavelength at fc and 9 at 1.5 fc.

## Point source in free field

**Setup.** An empty grid at the step of a 500 Hz transition (dx = 5.08 cm),
10.2 million cells. The engine's source pulse and its free-field calibration
are applied, as in every run. The calibration is a Wiener filter computed once
on an axis, 12 cells from the source. Receivers sit on grid nodes at 0.5, 1, 2
and 4 m, along an axis, a face diagonal and a body diagonal.

**Exact solution.** A point source in free field. With the engine's level
convention, the impulse response at distance r is

$$
h(t) = \frac{\delta(t - r/c)}{r}.
$$

**Result.** The table gives the level of r h against 1, and the path error:
how much longer (+) or shorter (−) the simulated path is than r.

| Direction, distance | Level at 125 Hz | Level at fc | Path at 250 Hz | Path at fc |
|---|---|---|---|---|
| Axis, 1.0 m | −0.016 dB | −0.067 dB | −0.21 mm | −0.8 mm |
| Axis, 4.0 m | −0.016 dB | −0.066 dB | −1.9 mm | −6.8 mm |
| Face diagonal, 4.0 m | −0.016 dB | −0.058 dB | −1.9 mm | −7.6 mm |
| Body diagonal, 4.0 m | −0.016 dB | −0.059 dB | −1.9 mm | −7.6 mm |

```{figure} ../figures/verification/free_field.png
:alt: Level and path error of the calibrated free-field response against frequency
:width: 100%

Level (left) and path error (right) of the calibrated response at 4 m.
```

- The level follows 1/r to 0.07 dB up to fc, at every distance and in every
  direction.
- The path error grows with distance. It is the dispersion of the grid: waves
  travel 0.2 % too fast at fc (see {doc}`convergence`). The crossover keeps
  only the part below fc.
- Above fc the level drops: the calibration only keeps the band where the
  source pulse has energy. At 1.5 fc the level is −6.4 dB. This is above the
  crossover and never reaches the output.

## Modes of a rigid box

**Setup.** A rigid box of 4 × 3 × 2.5 m, made of triangles. The wave band
runs at fc = 250 Hz (dx = 10.2 cm, 22 points per wavelength at 150 Hz).

- With the anisotropic correction, a source and a receiver near opposite
  corners excite every mode. A 6 s response gives the spectrum. Each mode at
  least 3 % from any other below 150 Hz is compared (12 modes).
- With each of the three wall corrections, the first three axial modes are
  measured one at a time. The source sits on the nodal planes of the other
  low modes, so that a shift of a few percent cannot be mistaken for a
  neighbouring mode. These runs last 1.6 s. Their frequency resolution is
  about 0.7 %.

**Exact solution.** The eigenfrequencies of a rigid box of sides Lx, Ly, Lz
(Kuttruff 2017) are

$$
f_{lmn} = \frac{c}{2}\sqrt{\left(\frac{l}{L_x}\right)^2 + \left(\frac{m}{L_y}\right)^2 + \left(\frac{n}{L_z}\right)^2}.
$$

**Result.** Anisotropic correction, every isolated mode:

| Mode (l, m, n) | Exact (Hz) | Error |
|---|---|---|
| (1, 0, 0) | 42.9 | −0.38 % |
| (0, 1, 0) | 57.2 | +0.31 % |
| (0, 0, 1) | 68.6 | +0.42 % |
| (1, 1, 0) | 71.5 | +0.23 % |
| (1, 0, 1) | 80.9 | +0.24 % |
| (2, 0, 0) | 85.8 | −0.30 % |
| (0, 1, 1) | 89.3 | +0.60 % |
| (1, 1, 1) | 99.1 | +0.59 % |
| (2, 1, 0) | 103.1 | +0.05 % |
| (2, 0, 1) | 109.8 | +0.03 % |
| (0, 2, 0) | 114.3 | +0.72 % |
| (3, 0, 0) | 128.6 | −0.17 % |

The three wall corrections, axial modes:

| Correction | (1, 0, 0) | (0, 1, 0) | (0, 0, 1) |
|---|---|---|---|
| Anisotropic | +0.35 % | +1.09 % | +0.40 % |
| Default | −5.57 % | −4.26 % | −4.33 % |
| Staircase | +3.59 % | +5.44 % | +6.98 % |

```{figure} ../figures/verification/box_modes.png
:alt: Spectrum of a rigid box with the exact eigenfrequencies, and the error of each mode
:width: 100%

Top: spectrum with the anisotropic correction. Grey lines are the exact
eigenfrequencies. Bottom: error of each mode.
```

- The anisotropic correction gives every mode within 0.72 %. In an aligned
  box its walls are at their true place, and the cut cells keep their true
  conductance along the wall.
- The default correction gives the cut cells their true volume but not that
  conductance. Waves along the walls slow down and the modes fall by 4 to 6 %
  at this grid step. This is the default for closed rooms, chosen on the BRAS
  rooms. The error shrinks with the grid step (see {doc}`convergence`).
- The staircase puts each wall up to half a cell from its true place. Here the
  box is too small, and the modes are 3.6 to 7 % too high.

## Point source over an impedance plane

**Setup.** A plane wall on a face of the grid, with a real normalised
admittance β (β = ρc / Z). The wall runs through the absorbing layer, so it
acts as an infinite plane. A point source is 1 m above it, a receiver 1.5 m
above it and 4 m away. The angle of incidence is 58° from the normal. The
grid step is that of a 500 Hz transition (dx = 5.08 cm). The bench is
`tools/wall_order4_check.py`. It runs the grid with the fourth-order stencil up
to the wall (the engine default with the anisotropic correction and the
staircase) and with second-order cells near it.

**Exact solution.** The field of a point source over a locally reacting
plane is the direct sound plus an image source weighted by the spherical-wave
reflection coefficient Q (Weyl-Van der Pol, see Attenborough et al. 2007 and
{doc}`../engine/outdoor-ground`):

$$
p = \frac{e^{-jkr_1}}{r_1} + Q\,\frac{e^{-jkr_2}}{r_2},\qquad
Q = R_p + (1 - R_p)\,F(w),\qquad
R_p = \frac{\cos\theta - \beta}{\cos\theta + \beta}.
$$

r1 is the direct path, r2 the path from the image source and θ the angle of
incidence. F(w) is the boundary loss factor of the numerical distance w. The
exact response is built from the grid's own free-field run, so the two share
the same source spectrum. Both go through the same 25 ms time gate.

**Result.** Level error of the total field and error of the reflected field
(magnitude and phase), in third octaves. Fourth-order stencil up to the wall:

| β | 250 Hz | 500 Hz | 750 Hz |
|---|---|---|---|
| 0 (rigid) | −0.14 dB, +0.7 %, −2.2° | +0.02 dB, −0.06 %, −0.01° | +0.44 dB, +1.6 %, +3.3° |
| 0.2 | −0.03 dB, +1.8 %, −4.4° | +0.08 dB, +2.3 %, −2.8° | −0.20 dB, +6.1 %, −0.2° |
| 1.0 | −0.03 dB, +1.6 %, +13.0° | +0.44 dB, +5.1 %, +23.8° | −0.63 dB, +7.7 %, +35.1° |

```{figure} ../figures/verification/wall_reflection.png
:alt: Level re free field over a plane of admittance 0, 0.2 and 1, grid against exact
:width: 100%

Level re free field over the plane, grid against the exact solution.
```

- A rigid face of the grid is an exact image plane. The rigid row therefore
  measures the bench itself: at 750 Hz (9 points per wavelength), the image
  path is 0.69 m longer than the direct one and carries the grid's dispersion.
- Below 200 Hz the bench's domain (1 m of air around the source and the
  receiver before the absorbing layer) is too small. All three walls,
  the rigid one too, are then off by 18 % in the reflected field. Those bands
  are left out of the table.
- The admittance walls are within 0.44 dB up to 500 Hz (13.5 points per
  wavelength). The phase of the reflection is the weak point of a strongly
  absorbing wall: 24° at 500 Hz for β = 1. The wall filter acts on the first
  cell, which is accurate to first order in the grid step.
- With second-order cells near the wall (the setting of the default
  correction), the errors are of the same size: at most 0.38 dB up to 500 Hz and
  0.58 dB at 750 Hz.

## Ground effect

**Setup.** A point source 1 m and a receiver 1.5 m above a porous ground of
the Nord2000 classes (Delany-Bazley model, semi-infinite). Class D at 10 m and
class C at 50 m. The bench is `tools/ground_effect_check.py`.

- The geometrical solver uses image sources with the plane-wave or the
  spherical-wave reflection coefficient.
- The wave solver runs at fc = 600 Hz (dx = 4.2 cm, 30.1 million cells, 258 s on
  32 cores) over a plate of 26.5 × 24.5 m. The plate's edges are heard only
  after a 40 ms time gate, so it acts as an infinite ground. The exact solution
  goes through the same gate. The anisotropic correction is used, as in the
  app's open scenes.

**Exact solution.** The same Weyl-Van der Pol field as above, with the
admittance of the ground model at each frequency. The figure gives it in
third octaves, as the level re free field.

**Result.** Largest difference with the exact solution:

| Case | Image sources, spherical wave | Image sources, plane wave | Wave solver |
|---|---|---|---|
| Class D, 10 m | 0.04 dB (50 Hz to 5 kHz) | 2.37 dB | 0.77 dB to 400 Hz, 1.87 dB at 500 Hz |
| Class C, 50 m | 0.23 dB (50 Hz to 5 kHz) | 9.91 dB | not run |

```{figure} ../figures/verification/ground_effect.png
:alt: Excess attenuation over two grounds, image sources and wave solver against exact
:width: 100%

Level re free field over the ground. The dotted line is the exact solution
behind the wave solver's time gate.
```

- The spherical-wave coefficient is what makes the image sources right. The
  plane-wave coefficient misses the low frequencies by up to 10 dB at 50 m.
- The wave solver follows the exact solution within 0.77 dB up to 400 Hz. At
  500 Hz (16 points per wavelength, along a 10 m grazing path) the dip is 1.87 dB
  too deep. Long grazing paths need more points per wavelength: see
  `fdtd_ppw` in {doc}`convergence`.

## Edge diffraction

**Setup.** A long rigid screen, 3 m high, on a rigid ground, 5 m from a point
source 0.5 m high. The receiver is 1.5 m high at 10 m. Two screens: a thin one
(2 cm) and one 1 m thick. The bench is `tools/edge_bem_reference.py`.

- The geometrical solver sums its edge paths coherently. These are the paths
  over one edge, with their ground reflections before and after the edge, and,
  for the thick screen, the paths over two edges (`diffraction_order2`). It
  uses the uniform theory of diffraction (UTD, Kouyoumjian and Pathak 1974),
  and for two edges the uniform coefficient of Albani et al. (1997).
- The exact field comes from boundary elements. A 2D solution with the
  half-space Green function makes the ground exact. CHIEF points remove the
  interior resonances (Schenck 1968). The 2D solutions are summed over the
  wavenumber along the screen, which gives the 3D field of the point source
  (Duhamel 1996).

**Result.** Level re free field (dB):

| Hz | 63 | 80 | 100 | 125 | 160 | 200 | 250 |
|---|---|---|---|---|---|---|---|
| Thin, exact | −4.22 | −7.30 | −15.28 | −14.59 | −10.09 | −8.86 | −13.52 |
| Thin, UTD | −3.96 | −8.04 | −14.53 | −14.86 | −9.55 | −9.01 | −13.64 |
| Thick, exact | −6.75 | −11.11 | −17.31 | −13.05 | −10.94 | −12.08 | −20.08 |
| Thick, UTD over two edges | −6.58 | −11.63 | −16.79 | −13.21 | −10.57 | −12.19 | −20.28 |

```{figure} ../figures/verification/edge_bem.png
:alt: Level behind a thin and a thick screen, UTD against boundary elements
:width: 100%

Level re free field behind the screens. Behind the thick screen there is no
path over one edge only.
```

- Thin screen: within 0.75 dB from 63 to 250 Hz.
- Thick screen: within 0.53 dB with the paths over two edges. Without them,
  the receiver gets no diffracted sound at all, as no single edge sees both
  the source and the receiver. The paths over two edges are off by default,
  because over rows of seats (BRAS RS7) they need higher orders as well. Turn
  them on with `diffraction_order2 = True` for thick screens and walls.

## Helmholtz resonance through a slot

**Setup.** Two closed rooms of 1 × 0.8 × 0.8 m, joined by a full-height slot
through a partition. The slot is 3 or 5 cm wide, narrower than the 10 cm cell.
Without care, the voxels close it. The engine joins the two rooms by links that
carry the slot's conductance, computed on a fine local grid (see
{doc}`../engine/wave-solver`). The test is in `tests/test_subcell_openings.py`.

**Exact solution.** Two volumes V1 and V2 joined by a neck resonate at
(Kinsler et al. 2000)

$$
f = \frac{c}{2\pi}\sqrt{G\left(\frac{1}{V_1} + \frac{1}{V_2}\right)},\qquad
G = \frac{gH}{L + 2d},\qquad
d = \frac{g}{\pi}\left(1 - \ln\frac{\pi g}{2W}\right).
$$

g is the slot width, H its height, L the partition thickness, W the width of
the rooms and d the end correction of a slit opening into a channel of width W.

**Result.**

| Slot (width × length) | Exact | Simulated | Error |
|---|---|---|---|
| 3 cm × 0.3 m | 24.47 Hz | 24.05 Hz | −1.74 % |
| 3 cm × 0.5 m | 19.75 Hz | 19.45 Hz | −1.49 % |
| 5 cm × 0.5 m | 24.80 Hz | 24.12 Hz | −2.72 % |

```{figure} ../figures/verification/helmholtz.png
:alt: Spectrum of two rooms joined by a slot, with the exact Helmholtz frequency
:width: 80%

Spectrum in the far room. The dotted lines are the exact frequencies. The
first and the third slot resonate within 0.3 % of each other.
```

The conductance of a slot a few fine cells wide has an uncertainty of 10 to
15 % (see {doc}`../engine/wave-solver`). That is 5 to 8 % in the resonance
frequency. The errors measured here are smaller.

## Image sources and radiosity

**Setup.** A box of 20 × 15 × 8 m at 1 kHz, with air absorption (20 °C, 50 %).
Two absorption cases: 0.15 everywhere, or an absorbing floor (0.80) with
0.05 elsewhere, like an audience. The geometrical solver runs with 300 000 rays,
on surfaces of infinite size (its estimator alone, without the scattering due to
the finite size of surfaces). The bench is `tools/ga_reference_box.py`.

**Exact solutions.**

- Specular walls (scattering 0): image sources of all orders (Allen and
  Berkley 1979), up to 6 s. The energy arriving at time t is the sum of
  ∏(1 − α) e^(−m d) / d² over the images at distance d = c t.
- Lambertian walls (scattering 1): time-domain acoustical radiosity on patches
  of 1.34 m, with form factors integrated on 4 × 4 points per patch (Kuttruff
  2017, Nosal et al. 2004).

**Result.**

| Case | Solver | T30 (s) | EDT (s) | C50 (dB) | Ts (ms) | Energy (dB) |
|---|---|---|---|---|---|---|
| α 0.15, specular | Image sources | 2.576 | 2.131 | −3.83 | 152.0 | 0 |
| | Engine | 2.561 | 2.131 | −4.00 | 152.5 | +0.03 |
| α 0.15, Lambertian | Radiosity | 1.985 | 2.025 | −5.43 | 157.5 | −0.44 |
| | Engine | 2.005 | 2.045 | −5.38 | 158.2 | −0.42 |
| Absorbing floor, specular | Image sources | 6.422 | 3.538 | −3.36 | 215.9 | 0 |
| | Engine | 6.297 | 3.343 | −3.28 | 211.9 | −0.02 |
| Absorbing floor, Lambertian | Radiosity | 1.043 | 1.075 | −1.36 | 81.6 | −2.79 |
| | Engine | 1.050 | 1.076 | −1.30 | 81.4 | −2.79 |

```{figure} ../figures/verification/ga_exact.png
:alt: Energy decay curves of the engine against image sources and radiosity
:width: 100%

Energy decay at 1 kHz. Black: exact image sources. Grey: exact radiosity.
```

- Diffuse walls: T30, EDT and Ts within 1 %, C50 within 0.06 dB.
- Specular walls: within 1 % and 0.17 dB with uniform absorption. With the
  absorbing floor, the decay is not exponential (grazing paths along the floor
  live long). The engine's T30 and EDT are then 2 % and 5.5 % short.
- The Eyring formula gives 1.94 s and 1.15 s for these two rooms. With
  concentrated absorption, the scattering decides the decay: from 1.04 s
  (Lambertian) to 6.4 s (specular) for the same absorption.

## Reciprocity

**Setup.** A room of 5 × 4 × 2.7 m with a box inside and absorbing walls
(α = 0.1), aligned with the grid or turned by 30°. A source 0.35 m from a
corner and a receiver near the opposite corner, both close to walls. The grid
runs at fc = 250 Hz for 0.25 s. The source and the receiver are then swapped.

**Exact solution.** The continuous problem is reciprocal: the response from A
to B equals the response from B to A (Morse and Ingard 1968).

**Result.** Relative difference ‖h(S→R) − h(R→S)‖ / ‖h(S→R)‖:

| Grid | Aligned | Turned by 30° |
|---|---|---|
| Default correction | 0.020 % | 0.026 % |
| Anisotropic correction | 0.000 % | 0.001 % |
| Staircase | 0.000 % | 0.001 % |
| Second order everywhere | 0.000 % | 0.000 % |

```{figure} ../figures/verification/reciprocity.png
:alt: Impulse responses with the source and the receiver swapped
:width: 100%

The two responses, source and receiver swapped, in the aligned room.
```

Every wall correction is reciprocal to better than 0.03 %. The grids with the
fourth-order closure at the walls are reciprocal to rounding. The ensemble mode
of the wave solver relies on this (see {doc}`../engine/wave-solver`).

## Level at the joint between the solvers

Below the transition, the result is the wave band. Above it, it is the
geometrical band. Both must give the same level for the same room. The wave
band is exact in the limit of a fine grid, so it is the reference here.

**Setup.** A room of 6 × 5 × 3 m of one material (α = 0.12, scattering 0.3).
A bare box, and the same room with its corners moved by up to 0.4 m and four
boxes inside. Two or three sources and twelve receivers, at least 1 m from the
walls (31 and 28 pairs). The wave band runs at fc = 400 Hz with the
anisotropic correction. The bench is `tools/waterhouse_check.py`.

**The correction.** Near a wall, the incident and reflected waves interfere,
and the wall holds more energy than the diffuse-field theory gives it
(Waterhouse 1955). Far from the walls, the energy density is then lower by the
factor

$$
\frac{1}{1 + \dfrac{S c}{8 V f}},
$$

with S the wall area and V the volume. The geometrical solver does not see
this. The `waterhouse` setting applies the factor to its diffuse energy, but
only when the wave solver is off.

**Result.** Strength G of the geometrical solver minus that of the wave band,
energy mean over the pairs:

| Room | Correction | 125 Hz | 250 Hz |
|---|---|---|---|
| Bare box (90 m³) | none | −0.32 dB | −0.48 dB |
| | Waterhouse (−1.66 / −0.91 dB) | −1.56 dB | −1.18 dB |
| Irregular room (95 m³) | none | +0.41 dB | +0.60 dB |
| | Waterhouse (−1.79 / −0.99 dB) | −0.83 dB | −0.10 dB |

```{figure} ../figures/verification/waterhouse.png
:alt: Strength of the geometrical solver minus the wave band, with and without the Waterhouse correction
:width: 70%

Geometrical minus wave strength at 125 Hz.
```

- Without the correction, the two solvers agree within 0.6 dB in both rooms.
- The correction overshoots in these two rooms. The wave band decays more
  slowly than the rays in a bare box, which raises its level by about as much
  as the correction removes. This is why the correction is an option and not
  the default.

## References

- Albani, M., Capolino, F., Maci, S. and Tiberio, R. (1997). Diffraction at a
  thick screen including corrugations on the top face. *IEEE Transactions on
  Antennas and Propagation* 45(2), 277-283.
- Allen, J. B. and Berkley, D. A. (1979). Image method for efficiently
  simulating small-room acoustics. *Journal of the Acoustical Society of
  America* 65(4), 943-950.
- Attenborough, K., Li, K. M. and Horoshenkov, K. (2007). *Predicting Outdoor
  Sound*. Taylor & Francis, London.
- Delany, M. E. and Bazley, E. N. (1970). Acoustical properties of fibrous
  absorbent materials. *Applied Acoustics* 3(2), 105-116.
- Duhamel, D. (1996). Efficient calculation of the three-dimensional sound
  pressure field around a noise barrier. *Journal of Sound and Vibration*
  197(5), 547-571.
- Jonasson, H. G. and Storeheier, S. (2001). *Nord 2000. New Nordic prediction
  method for rail traffic noise*. SP Rapport 2001:11, Borås.
- Kinsler, L. E., Frey, A. R., Coppens, A. B. and Sanders, J. V. (2000).
  *Fundamentals of Acoustics*, 4th edition. Wiley, New York.
- Kouyoumjian, R. G. and Pathak, P. H. (1974). A uniform geometrical theory of
  diffraction for an edge in a perfectly conducting surface. *Proceedings of
  the IEEE* 62(11), 1448-1461.
- Kuttruff, H. (2017). *Room Acoustics*, 6th edition. CRC Press, Boca Raton.
- Morse, P. M. and Ingard, K. U. (1968). *Theoretical Acoustics*. McGraw-Hill,
  New York.
- Nosal, E.-M., Hodgson, M. and Ashdown, I. (2004). Improved algorithms and
  methods for room sound-field prediction by acoustical radiosity in arbitrary
  polyhedral rooms. *Journal of the Acoustical Society of America* 116(2),
  970-980.
- Schenck, H. A. (1968). Improved integral formulation for acoustic radiation
  problems. *Journal of the Acoustical Society of America* 44(1), 41-58.
- Waterhouse, R. V. (1955). Interference patterns in reverberant sound fields.
  *Journal of the Acoustical Society of America* 27(2), 247-258.
