# Convergence and dispersion

A numerical solver has errors that depend on its resolution: the grid step of
the wave solver, and the number of rays of the geometrical solver. This page
measures them. It says how fast each error falls when the resolution grows,
and what the default settings give.

All numbers and figures come from one script:

```bash
python tools/convergence_suite.py --out convergence_out
```

It saves the numbers of each case as JSON and draws the figures into
`docs/figures/convergence/`. The whole run takes about one hour on 32 CPU
cores. Most of it is the grid of 2.1 cm.

## Numerical dispersion of the wave solver

### The scheme

The wave solver updates the pressure p on a cubic grid of step Δx, with time
step Δt. In time, it uses the classic leapfrog step:

$$
p^{n+1} = 2p^n - p^{n-1} + \lambda^2 \sum_{a \in \{x,y,z\}} D_a\, p^n,
\qquad \lambda = \frac{c\,\Delta t}{\Delta x}.
$$

λ is the Courant number. $D_a$ is a second difference along axis a. Auralis
has two of them:

- **second order:** $D p_i = p_{i+1} - 2 p_i + p_{i-1}$, with λ = 1/√3 (0.577),
  the stability limit of this scheme in 3D.
- **fourth order:** $D p_i = (-p_{i+2} + 16 p_{i+1} - 30 p_i + 16 p_{i-1} - p_{i-2}) / 12$,
  with λ = 0.499, just below its stability limit of 1/2.

The interior of the grid uses the fourth-order stencil. This is the engine
default (`fdtd_order = 4`).

### The dispersion relation

A plane wave exp(j(ωt − k·x)) solves the scheme when

$$
\sin^2\!\left(\frac{\omega\,\Delta t}{2}\right)
= \lambda^2 \sum_{a \in \{x,y,z\}} \left[ s_a + \frac{s_a^2}{3} \right],
\qquad s_a = \sin^2\!\left(\frac{k_a\,\Delta x}{2}\right),
$$

for the fourth-order stencil. For the second-order stencil, drop the $s_a^2/3$
term. For small k Δx the right side tends to (λ k Δx / 2)², and the waves
travel at c. On a coarse grid they do not: the phase speed ω / |k| depends on
the number of points per wavelength and on the direction (Trefethen 1982,
Kowalczyk and van Walstijn 2011, Hamilton and Bilbao 2017).

Two known properties follow:

- At λ = 1/√3, the second-order scheme has no dispersion at all along the
  body diagonal of the cube. Along the axes it is the slowest.
- The fourth-order scheme makes the spatial error very small. What remains is
  the error of the leapfrog step in time, which makes waves a little too fast.

### Check with a pulse

**Setup.** An empty grid (Δx = 5 cm), a pulse at a grid node, two receivers on
grid nodes 20 and 120 cells away along the same line. The phase of the ratio
of their spectra gives the phase speed between them. This is done along an
axis, a face diagonal and a body diagonal, for both stencils.

```{figure} ../figures/convergence/dispersion.png
:alt: Phase speed error against points per wavelength for the second and fourth order schemes
:width: 100%

Phase speed error. Lines: the dispersion relation. Circles: measured with the
pulse. fc and 1.5 fc mark the points per wavelength at the transition and at
the top of the grid band, with the default `fdtd_ppw`.
```

| Stencil, direction | 6 ppw | 9 ppw | 13.5 ppw | 20 ppw |
|---|---|---|---|---|
| Order 2, axis | −3.36 (−3.35) | −1.41 (−1.41) | −0.61 (−0.63) | −0.28 (−0.32) |
| Order 2, face diagonal | −0.80 (−0.81) | −0.35 (−0.35) | −0.15 (−0.15) | −0.07 (−0.09) |
| Order 2, body diagonal | 0.00 (+0.01) | 0.00 (−0.00) | 0.00 (+0.01) | 0.00 (+0.00) |
| Order 4, axis | +0.54 (+0.54) | +0.38 (+0.39) | +0.20 (+0.20) | +0.10 (+0.10) |
| Order 4, face diagonal | +0.99 (+0.99) | +0.48 (+0.48) | +0.22 (+0.22) | +0.10 (+0.10) |
| Order 4, body diagonal | +1.08 (+1.08) | +0.49 (+0.49) | +0.22 (+0.22) | +0.10 (+0.10) |

Phase speed error in %, from the dispersion relation, with the value measured
with the pulse in brackets. ppw = points per wavelength, c / (f Δx).

The grid follows its dispersion relation to 0.05 % or better. With the
default settings, the fourth-order scheme is 0.2 % fast at the transition and
0.5 % fast at 1.5 times the transition, in the worst direction. The
second-order scheme would be up to 1.4 % slow at 1.5 fc, along the axes.

## Room modes against the grid step

**Setup.** A rigid box of 4 × 3 × 2.5 m, made of triangles. It is aligned with
the grid or turned by 30° about the vertical. The wave band runs as in the
engine at three grid steps: 16.9, 8.5 and 4.2 cm (transitions of 150, 300 and
600 Hz). The first two axial modes (42.9 and 57.2 Hz) are measured one at a
time, with the source on the nodal planes of the other low modes. The third
axial mode is left out: on the coarse grids the default correction moves it
out of the search window of the bench. The exact frequencies are those of
{doc}`exact-solutions`.

```{figure} ../figures/convergence/modes.png
:alt: Error of the first two axial modes against the grid step, for three wall corrections
:width: 100%

Mean error of the first two axial modes. The dotted line is the dispersion of
the interior scheme alone. It is below 0.05 % here.
```

Error of the (1, 0, 0) and (0, 1, 0) modes, in %:

| Grid step | Default, aligned | Default, turned | Anisotropic, aligned | Anisotropic, turned | Staircase, aligned | Staircase, turned |
|---|---|---|---|---|---|---|
| 16.9 cm | −11.8 / −9.6 | −12.7 / −11.0 | +0.1 / +0.5 | −4.4 / −3.1 | +7.6 / +11.0 | +5.8 / +9.1 |
| 8.5 cm | −4.9 / −3.5 | −6.1 / −5.3 | −0.0 / +0.6 | −2.5 / −1.9 | +2.7 / +4.2 | +2.9 / +4.4 |
| 4.2 cm | −1.7 / −1.9 | −2.8 / −2.4 | −0.0 / +0.0 | −1.3 / −1.0 | +1.7 / +1.3 | +1.4 / +2.2 |

- At these resolutions (more than 35 points per wavelength), the error of the
  modes comes from the walls, not from the dispersion of the interior.
- The **staircase** walls sit up to half a cell from the true ones. The box is
  too small and the modes are too high. The error falls about as fast as the
  grid step.
- The **default correction** gives the cut cells their true volume but not
  their conductance along the wall. Waves along the walls slow down, and the
  modes are too low. It also falls about as fast as the grid step.
- The **anisotropic correction** is within 0.6 % in the aligned box at every
  step. In the turned box it converges like the others, from −4.4 % to −1.3 %.

## Decay time against the grid step

**Setup.** The same box with α = 0.12 on every wall, aligned or turned by 30°.
The grid steps are 16.9, 8.5, 4.2 and 2.1 cm (transitions of 150 to 1 200 Hz).
T20 per octave is the mean of four receivers. An octave counts only when it is
below the transition of its grid. This is the bench of
`tools/conformal_convergence.py`, run through the engine's wave band.

There is no exact T20 for this room. The reference is the finest grid (2.1 cm,
3.1 million cells) of the aligned box, where the staircase and the anisotropic
correction agree within 2 %. The reference is their mean: T20 = 0.862, 0.794, 0.800 and 0.685 s at 63, 125,
250 and 500 Hz. The turned box is the same room, so it has the same reference.

```{figure} ../figures/convergence/decay.png
:alt: T20 error against the grid step at 125 and 250 Hz, for three wall corrections
:width: 100%

T20 error against the reference, at 125 Hz (solid) and 250 Hz (dashed).
```

T20 error in %, at 125 Hz / 250 Hz:

| Grid step | Default, aligned | Default, turned | Anisotropic, aligned | Anisotropic, turned | Staircase, aligned | Staircase, turned |
|---|---|---|---|---|---|---|
| 8.5 cm | −13.2 / - | −13.7 / - | +2.0 / - | −8.3 / - | −7.5 / - | −11.4 / - |
| 4.2 cm | −5.0 / −16.0 | −9.7 / −13.4 | +1.3 / +5.6 | −10.0 / −5.9 | −0.3 / +6.6 | −4.5 / −11.0 |
| 2.1 cm | −4.1 / −8.1 | −6.2 / −8.5 | +0.1 / +0.9 | −4.0 / −12.7 | −0.1 / −0.9 | −1.7 / −5.9 |

What this shows:

- **The default correction converges slowly on T20.** In the aligned box it is
  still 4 % short at 125 Hz and 8 % short at 250 Hz on the 2.1 cm grid, that is
  65 points per wavelength at 250 Hz. On the 4.2 cm grid it is 16 % short at
  250 Hz. Its slow wall layer absorbs too much. The default for closed rooms is
  still this correction, because it scores best against the BRAS rooms (see
  {doc}`../engine/wave-solver` and {doc}`index`). Part of that score may come
  from this bias: the BRAS "fitted" absorption data are tuned with the Eyring
  formula, which the low end of these rooms does not follow.
- **In the aligned box, the anisotropic correction and the staircase converge**
  to within 1 % of each other.
- **In the turned box, no correction has converged at 2.1 cm.** The errors are
  still 2 to 13 % at 125 and 250 Hz, and at 500 Hz +9.6 % (default), +8.6 %
  (anisotropic) and −3.9 % (staircase). The modes of the turned box do converge
  (previous section), so the walls are at the right place. What remains is
  how much an absorbing wall oblique to the grid absorbs. T20 per octave in a
  small room depends on a few modes, so it is a sensitive test.

At 63 Hz, every correction and grid is within 7.3 % of the reference.

### Why the turned box converges slowly

`tools/oblique_wall_check.py` takes the turned box apart, one effect at a time:

- **Area and volume are exact.** The open faces of the conformal corrections
  match the true wall area within 0.1 % in the turned box at 4.2 cm.
- **Absorption at low frequency is exact.** The decay of the first three axial
  modes (43 to 69 Hz) matches perturbation theory within 1.8 %, and turning the
  box changes it by less than 0.8 %.
- **Specular reflection is right up to 250 Hz.** Against the exact spherical-wave
  reflection, the staircase is within about 3 % at 2.1 cm, at every wall angle.
  Above 250 Hz, the two conformal corrections absorb too little. Their wall
  cells hold extra volume. In the turned box this gives the +9 to +11 % of T20
  at 500 Hz.
- **Grazing waves are absorbed too much on oblique walls.** With the source
  0.25 m from the wall, a wall turned by 30° absorbs 1.10 to 1.19 times what an
  aligned wall absorbs at 4.2 cm (staircase, 250 and 500 Hz), and 1.28 to 1.49
  times with the anisotropic correction. The excess shrinks in proportion to
  the grid step. The slow grazing modes rule the late decay of a box with
  specular walls, so its T20 is much more sensitive than one reflection.

Against an exact modal sum of the same box (a fixed wall admittance, same
source signal), the staircase converges at first order in the turned box. The
anisotropic correction is exact on aligned walls only. On walls that are truly
oblique, the staircase is the treatment that depends least on the angle.

This does not change the published BRAS rooms much. The walls of CR2 are within
0.9° of the grid. In CR1, about 9 % of the chamber and 14 % of the laboratory
are 4 to 6° off the grid. The grazing excess there makes the decay a few
percent shorter, not longer.

## Rays of the geometrical solver

**Setup.** The box of 20 × 15 × 8 m of {doc}`exact-solutions` at 1 kHz, with two
exact references:

- Lambertian walls (scattering 1) and an absorbing floor (0.80, 0.05 elsewhere),
  against radiosity: T30 = 1.043 s, EDT = 1.075 s, C50 = −1.36 dB.
- Specular walls (scattering 0) and α = 0.15 everywhere, against image sources
  of all orders: T30 = 2.576 s, EDT = 2.131 s, C50 = −3.83 dB.

The responses are 3 s long. Each number of rays runs with eight seeds. The
tables give the mean and the standard deviation over the seeds.

```{figure} ../figures/convergence/rays.png
:alt: T30, EDT and C50 against the number of rays, with the exact references
:width: 100%

Mean and one standard deviation over eight seeds. Dashed: the exact reference.
```

| Rays | Lambertian T30 (s) | Lambertian EDT (s) | Lambertian C50 (dB) | Specular T30 (s) | Specular EDT (s) | Specular C50 (dB) |
|---|---|---|---|---|---|---|
| 1 000 | 1.108 ± 0.127 | 1.070 ± 0.024 | −1.31 ± 0.14 | 2.558 ± 0.495 | 2.336 ± 0.421 | −3.86 ± 1.41 |
| 10 000 | 1.060 ± 0.031 | 1.076 ± 0.012 | −1.33 ± 0.06 | 2.509 ± 0.081 | 2.202 ± 0.165 | −3.87 ± 0.38 |
| 100 000 | 1.049 ± 0.009 | 1.079 ± 0.003 | −1.32 ± 0.02 | 2.569 ± 0.048 | 2.150 ± 0.047 | −3.70 ± 0.11 |
| 200 000 (default) | 1.052 ± 0.005 | 1.080 ± 0.002 | −1.32 ± 0.01 | 2.566 ± 0.023 | 2.145 ± 0.027 | −3.73 ± 0.08 |
| 1 000 000 | 1.051 ± 0.002 | 1.080 ± 0.001 | −1.33 ± 0.01 | 2.579 ± 0.006 | 2.134 ± 0.013 | −3.71 ± 0.04 |

- The spread falls roughly as one over the square root of the number of rays.
- With the default 200 000 rays, it is below 1 % on T30, about 1 % on EDT and
  below 0.1 dB on C50. That is less than a fifth of one just noticeable
  difference (5 % and 1 dB).
- What remains with a million rays is a bias of the estimator: +0.8 % on T30
  and +0.5 % on EDT with diffuse walls, +0.12 dB on C50 with specular walls.

### Receiver size

The scattered energy reaches the receiver by a diffuse rain from each wall hit
(Vorländer 2008). It does not depend on the size of the receiver. The specular
energy beyond the order of the image sources is counted by a sphere around the
receiver (`rcv_radius`, 0.3 m by default). So the size matters only for
specular walls.

```{figure} ../figures/convergence/receiver_radius.png
:alt: T30, EDT and C50 against the receiver radius with specular walls
:width: 100%

Specular walls, 200 000 rays, eight seeds.
```

| Radius | T30 (s) | EDT (s) | C50 (dB) |
|---|---|---|---|
| 0.1 m | 2.538 ± 0.074 | 2.157 ± 0.072 | −3.73 ± 0.44 |
| 0.2 m | 2.550 ± 0.053 | 2.135 ± 0.043 | −3.72 ± 0.16 |
| 0.3 m (default) | 2.566 ± 0.023 | 2.145 ± 0.027 | −3.73 ± 0.08 |
| 0.5 m | 2.570 ± 0.017 | 2.129 ± 0.020 | −3.75 ± 0.08 |
| 1.0 m | 2.568 ± 0.008 | 2.123 ± 0.012 | −3.74 ± 0.03 |
| Exact | 2.576 | 2.131 | −3.83 |

A smaller sphere is hit by fewer rays, so its result spreads more. A larger one
blurs the arrival times of the rays it counts. Here the bias stays within 1.5 %
from 0.1 to 1 m, and 0.3 m keeps the spread at about 1 %.

## What this means for your settings

### Simulation modes

| Mode | What runs | Expected numerical error |
|---|---|---|
| Survey | Geometrical solver, 200 000 rays, image sources of order 2 | Ray noise below 1 % on T30, about 1 % on EDT and below 0.1 dB on C50. This is the noise of the solver, not the error of its model of the room. |
| Default | Hybrid. The wave solver below an automatic transition, with `fdtd_ppw = 9` | As Survey above the transition. Below it: phase speed +0.2 % at fc. The walls dominate. In a closed room the default correction is used: in the 30 m³ box above, modes 2 to 6 % low and T20 4 to 16 % short at transitions of 300 to 1 200 Hz. |
| Advanced | Every setting | Same as Default for the same settings. A higher transition gives a finer grid and smaller errors, at a cost that grows as fc⁴. |

### The grid density `fdtd_ppw`

`BakeConfig.fdtd_ppw` sets the points per wavelength at 1.5 times the
transition (9 by default, so 13.5 at fc). The app does not expose it. In a
script, a higher value refines the grid without moving the transition.

| `fdtd_ppw` | ppw at fc | Phase speed error at fc | Path error over 10 m at fc | Error at 1.5 fc | Cost |
|---|---|---|---|---|---|
| 6 | 9 | 0.49 % | 49 mm | 1.08 % | 0.2 × |
| 9 (default) | 13.5 | 0.22 % | 22 mm | 0.49 % | 1 × |
| 12 | 18 | 0.13 % | 13 mm | 0.28 % | 3.2 × |
| 15 | 22.5 | 0.08 % | 8 mm | 0.18 % | 7.7 × |

Worst direction of the fourth-order scheme. The cost grows as `fdtd_ppw`⁴:
eight times the cells for twice the density, and twice the time steps.

- In a room, the default is enough for the dispersion: 22 mm over 10 m is a
  small part of a wavelength at fc. The walls matter more. A finer grid helps
  the default correction most (modes, T20).
- Outdoors, a long grazing path over the ground needs more: the ground effect
  case of {doc}`exact-solutions` is within 0.8 dB up to 400 Hz but 1.9 dB off at
  500 Hz with the default density at fc = 600 Hz.

## References

- Hamilton, B. and Bilbao, S. (2017). FDTD methods for 3-D room acoustics
  simulation with high-order accuracy in space and time. *IEEE/ACM
  Transactions on Audio, Speech, and Language Processing* 25(11), 2112-2124.
- Kowalczyk, K. and van Walstijn, M. (2011). Room acoustics simulation using
  3-D compact explicit FDTD schemes. *IEEE Transactions on Audio, Speech, and
  Language Processing* 19(1), 34-46.
- Kuttruff, H. (2017). *Room Acoustics*, 6th edition. CRC Press, Boca Raton.
- Trefethen, L. N. (1982). Group velocity in finite difference schemes. *SIAM
  Review* 24(2), 113-136.
- Vorländer, M. (2008). *Auralization: Fundamentals of Acoustics, Modelling,
  Simulation, Algorithms and Acoustic Virtual Reality*. Springer, Berlin.
