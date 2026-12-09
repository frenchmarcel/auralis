# Outdoor ground

Outdoors, the ground is often the only surface near the sound path. The sound
reflected by the ground meets the direct sound and interferes with it. This is
the **ground effect**. It raises the low frequencies and digs a dip, often
between 200 Hz and 1 kHz over grass.

## Why a plane wave is not enough

A reflection factor for plane waves assumes a source far away. A real source is
a point. Near grazing incidence over a soft ground, the difference is large.
Over grass at 50 m, the plane-wave factor is 10 dB off at 50 Hz.

Auralis uses the **spherical-wave reflection coefficient** of Weyl and Van der
Pol. It depends on the ground, the angle of incidence and the path length. When
the ground is hard or the path is steep, it tends to the plane-wave factor.

## What the engine does

- Image sources use the spherical-wave coefficient when
  `BakeConfig.spherical_reflection` is on. By default (`None`) it turns itself
  on in an open scene, when test rays from the source escape the model, and
  off in a closed room. In a room it changes little: CR2 gives 1.10 JND with
  it, 1.09 without. The web app follows the scene's open flag.
- A material with a physical model uses the model itself. This covers the
  ground classes below, porous layers and measured tables. An α-only material
  uses its fitted admittance. Its phase is then an assumption.
- A higher-order reflection uses the full unfolded path length. This is exact
  when the other walls are rigid, for example a ground and a hard facade.
- These reflections and the direct sound get a long filter: 43 ms or more,
  until the reflection is within 0.1 % from 40 Hz to 1 kHz. The usual short
  event filters would smooth away the low-frequency detail.
- Behind a screen, edge diffraction also takes the paths that bounce on the
  ground before or after the edge. See {ref}`screens-on-a-ground`.

## Ground classes

The material library has the seven ground classes of Nord2000, in the category
**Outdoor ground**. Each one is an effective flow resistivity used with the
Delany-Bazley model on a semi-infinite ground.

| Class | Flow resistivity (kPa·s/m²) | Ground |
|---|---|---|
| A | 12.5 | Very soft (snow or moss-like) |
| B | 31.5 | Soft forest floor (short, dense, heather-like or thick moss) |
| C | 80 | Uncompacted, loose ground (turf, grass, loose soil) |
| D | 200 | Normal uncompacted ground (forest floors, pasture field) |
| E | 500 | Compacted field and gravel (compacted lawns, park area) |
| F | 2000 | Compacted dense ground (gravel road, parking lot) |
| G | 20000 | Hard surface (dense asphalt, concrete, water) |

Source: Jonasson and Storeheier, *Nord 2000. New Nordic prediction method for
rail traffic noise*, SP Rapport 2001:11, Table 3.1, after Nordtest NT ACOU 104.
The same table, and the Delany-Bazley coefficients used with it, are in the
Nord2000 model report (Plovsing and Kragh, DELTA AV 1849/00, Table 1 and
Appendix B).

### Two-parameter grounds

When a ground's parameters come from a two-parameter fit, give the effective
rate of porosity change with depth too (`alpha_e`, in 1/m). Auralis then uses
Attenborough's variable porosity model instead of Delany-Bazley. It describes
a porous ground whose porosity changes with depth, at low frequency and high
flow resistivity. With the time factor exp(−iωt), the normalised impedance is

Z = (1 + i) √(σe / (π γ ρ0 f)) + i c0 αe / (8 π γ f)

that is 0.436 (1 + i) √(σe / f) + 9.74 i αe / f. This is Eq. 10 of
Attenborough, Bashir and Taherzadeh, *Outdoor ground impedance models*, JASA 129
(2011), and Eq. 3.38 of Attenborough, Li and Horoshenkov, *Predicting Outdoor
Sound* (2007). The engine uses exp(+jωt), so it takes the complex conjugate.
A negative αe means a porosity that grows with depth.

Other texts print other constants. The first paper (Attenborough, *J. Sound
Vib.* 99, 1985, Eq. 31) has 0.218 and 9.74, with a flow resistivity four times
larger for the same ground. Some texts print 19.48 or 19.74 for the second
constant. Always use a pair of values with the formula of its own source. The
presets below come from the 2011 paper, so they match the formula above. The
1985 paper fits Z = 2.2 + 3.6i at 580 Hz with its own pair (59069 Pa·s/m² and
83 m⁻¹). With a quarter of that flow resistivity, Auralis gives 2.19 + 3.59i.

### Published presets

The ground builder of the app has a preset list, and `ground.GROUND_PRESETS`
holds the same values for scripts. Each preset keeps its source.

- Two-parameter fits from Attenborough, Bashir and Taherzadeh (JASA 129, 2011):
  26 grassland sites (Table II), three grass sites measured in narrow bands
  (Table V), ten pine forest floors (Tables VI and VII) and three beech wood
  floors (Table VIII). Each one has the fitting error printed with it. A large
  error, say above 10 dB, means the model followed that ground poorly.
- Delany-Bazley flow resistivities by type of surface, from Embleton, Piercy and
  Daigle (JASA 74, 1983), as tabulated in *Predicting Outdoor Sound*, Table 4.9.
  The table gives ranges, so there is one preset for each end of a range.

The same book has a few more two-parameter fits (Table 4.10). They are left out
because the book prints its formula with two different constants (Eqs. 2.69 and
3.38), so the matching αe is not certain.

### Small bosses

Small irregularities on the surface, much smaller than the wavelength, change
the ground's admittance itself. Nord2000 (Part 1, Appendix C) writes this as
βr = βs − i (C + D f), with constants from a report that is not public. Auralis
uses the boss models of *Predicting Outdoor Sound* (section 3.3.2) instead. They
give the same form, with an extra loss term for random semi-cylinders.

- **Semi-cylinders** of radius a and mean spacing b, with their axes across the
  sound path (Twersky, book Eqs. 3.44 and 3.59). The raised area per unit length
  is V = π a² / (2 b). The admittance gains −i k V (δ − 1 + γ Ω) at grazing
  incidence, plus (k³ b V² / 2)(1 + δ² / 2) for random spacing. This last part
  is the incoherent scatter. δ = 2 for random spacing. For periodic spacing
  δ = 2 / (1 + (π a)² / (3 b²)) and the incoherent part vanishes.
- **Hemispheres** of radius a, one per b² of ground (Tolstoy, book Eqs.
  3.52 to 3.56). The volume per unit area is V = (2/3) π a³ / b². The admittance
  gains −i k V (3 / (2 ν) − 1 + γ Ω). ν = 1 for random spacing, and
  ν = 1 + π² a³ / (4 b³) for a regular array. The book gives no incoherent
  part for hemispheres.

Ω is the air-filled porosity of the ground the bosses are made of. Use 0 for a
hard ground. The bosses have the same rigid porous material as the ground. The
γ Ω term is the low-frequency, high flow resistivity limit, as in the book.
Auralis applies the grazing-incidence value at every angle, since ground
reflections outdoors are close to grazing.

The model holds while k b stays under 1, that is below c0 / (2 π b). Above it,
Auralis fades the added admittance out over one octave, so the ground returns to
its smooth value. Nord2000 also limits the effect to the low frequencies. The
fade is the engine's own choice: the sources say nothing about higher
frequencies.

Checks against values printed in the book:

| Case | Book | Auralis |
|---|---|---|
| Coupling δ of hard semi-cylinders, radius 7.5 mm, spacing 30 mm (Fig. 3.6) | 1.66 | 1.659 |
| Effective volume of close-packed hemispheres of radius 0.08 m (section 11.3.3) | 0.0077 m | 0.0071 m |

The second case uses a hexagonal packing (spacing 2a). One boss per b² gives
0.0061 m. The book does not say which packing it used. Tolstoy's closed form for
semi-cylinders (Eq. 3.48) gives the same values as Twersky's periodic case.
No outdoor measurement checks the boss model here.

### Roughness

Terrain with random height variations makes part of each ground reflection
incoherent. Auralis follows Nord2000: the coherent part is multiplied by a
coherence coefficient Fr, which depends on k σr sin ψ. The share it loses,
(1 − Fr²) times the random-incidence reflection, becomes diffuse noise just
after the reflection. The roughness classes are those of Nord2000 (Table 2):

| Class | σr (m) | Height range |
|---|---|---|
| N | 0 | ±0.25 m |
| S | 0.25 | ±0.5 m |
| M | 0.5 | ±1 m |
| L | 1 | ±2 m |

Nord2000 notes that no outdoor measurement over rough terrain was available to
validate this part. Neither is one here.

In a script:

```python
from auralis.engine import ground, poromat

spec = ground.ground_spec("C")          # or a flow resistivity in Pa·s/m²
# ground.ground_spec("C", roughness="M", alpha_e=10.0) for a rough two-parameter ground
# ground.ground_spec("grass-1") for a published preset (ground.GROUND_PRESETS)
# ground.ground_spec("D", bosses={"shape": "semicylinder", "radius": 0.01, "spacing": 0.04,
#                                 "arrangement": "random", "porosity": 0.4})
alpha = poromat.alpha_bands(spec)       # random-incidence α for the rays
# SceneData(..., absorption=alpha[None], mat_phys=[spec])
# BakeConfig(..., spherical_reflection=True)
```

## Checked against the exact solution

`tools/ground_effect_check.py` compares the engine with the analytic solution
for a point source over a flat ground, in third octaves from 50 Hz to 4 kHz.
The source is at 1 m and the receiver at 1.5 m, unless noted.

| Case | Deepest dip | Spherical (engine) | Plane wave (engine) |
|---|---|---|---|
| Class D, 10 m | −7.2 dB at 400 Hz | 0.1 dB | 2.3 dB |
| Class D, 25 m | −7.1 dB at 500 Hz | 0.0 dB | 4.0 dB |
| Class C, 50 m | −13.6 dB at 400 Hz | 0.1 dB | 9.9 dB |
| Class A, 200 m, source at 0.5 m | −31.6 dB at 200 Hz | 0.7 dB | 14.8 dB |
| Class G, 50 m | −9.9 dB at 2.5 kHz | 0.1 dB | 0.7 dB |

The last two columns give the largest deviation from the analytic solution.
A two-parameter ground (class D with αe = 5.5 m⁻¹) is within 0.1 dB too. A
rough ground (class D, roughness M, at 10 and 25 m) matches Nord2000's own
formula within 0.3 dB in octaves, as an average over eight noise draws.
Animated renders follow it too, Doppler path included: 0.1 dB over grass at
25 m, 0.4 dB over snow at 200 m.

(screens-on-a-ground)=
## Screens on a ground

Behind a screen, the sound reaches the receiver over the top edge by four
paths. The path can bounce on the ground before the edge, after it, both or
neither. This is the four-path model. With `spherical_reflection` on, Auralis
adds the three ground paths to the usual edge path. It uses any plane that the
image sources use, so a facade works too. Each ground bounce gets its
spherical-wave coefficient. Each path keeps the complex UTD coefficient, so the
four paths interfere with their true phases.

`tools/screen_ground_check.py` compares this with the wave solver. The screen
is 2 m high and 5 m from the source. The source is at 0.5 m and the receiver at
1.5 m, 10 m away. Levels are re free field in third octaves.

| Ground | Range | One edge path | Four paths |
|---|---|---|---|
| Class D | 100 to 400 Hz | up to 7.0 dB | up to 1.5 dB (mean 1.1 dB) |
| Class G | 100 to 400 Hz | up to 8.2 dB | up to 1.2 dB |

Above 400 Hz the wave solver is near the top of its band. A finer grid moves it
toward the four paths: at 630 Hz over class G, from −5.4 to −7.6 dB, with
−10.6 dB for the four paths.

(thick-screens)=
## Thick screens and two screens

A thick screen has two top edges. So do a wall, a building seen from the side
and the top of an embankment. Behind it, no single edge sees both the source and
the receiver, so first-order diffraction finds no path at all. Two screens in a
row give the same problem. The sound reaches the receiver over both edges.

On request, Auralis adds these paths over two parallel edges. Each one can
also bounce on the ground before the first edge, after the second, or both, as
for a single screen. Between two screens, it can bounce on the ground in between
too. That makes eight paths per pair of screens, and four over a thick screen.

**The coefficient.** Auralis uses the uniform double diffraction of Albani,
Capolino, Maci and Tiberio (IEEE Transactions on Antennas and Propagation 45(2),
1997), with rigid faces. The plain product of two UTD coefficients is wrong when
one edge lies in the transition zone of the other. This happens when the screen
is thin compared with the wavelength, and when the source or the receiver is
near the plane of the top. Over a screen 10 cm thick, the product is up to 7 dB
too low. It even goes to zero as the screen gets thinner. The uniform
coefficient tends to the half-plane instead. A screen thinner than 6 cm is still
one half-plane edge. Rays oblique to the edges get the 1/sin β of each edge's
coefficient.

**Checked against an exact solution.** `tools/edge_bem_reference.py` solves the
problem with boundary elements: a long rigid screen 3 m high on a rigid ground,
source at 0.5 m, receiver at 1.5 m and 10 m. With a line source, in third
octaves from 63 to 630 Hz, the largest deviations are:

| Case | Product of two UTD coefficients | Uniform coefficient |
|---|---|---|
| Thick screen, 10 cm | 7.0 dB | 0.3 dB |
| Thick screen, 50 cm | 3.3 dB | 0.8 dB |
| Thick screen, 2 m | 0.6 dB | 0.7 dB |
| Thick screen, 1 m, source and receiver near the top | 7.7 dB | 0.4 dB |
| Two screens, 1 m apart | 3.6 dB | 2.3 dB |
| Two screens, 3 m apart | 2.3 dB | 2.1 dB |
| Two screens, 8 m apart | 5.6 dB | 5.2 dB |

With a point source, the engine's paths over the screen 1 m thick are within
0.5 dB of the exact solution from 63 to 250 Hz. With the receiver 8 m along the
screen, they are within 0.8 dB. Without the 1/sin β, they were 2.6 to 4.1 dB
too low there.

`tools/screen_ground_check.py` compares the same paths with the wave solver: a
screen 2 m high, 1 m thick or two of them 3 m apart, the ground running through
the absorbing layer (`--box 4 --fc 600`). Largest deviations from 100 to 315 Hz,
where the wave solver is converged:

| Case | Ground D | Rigid ground |
|---|---|---|
| Thin screen (four paths over one edge) | 1.4 dB | 1.4 dB |
| Thick screen, 1 m | 0.9 dB | 1.4 dB |
| Two screens, 3 m apart | 4.9 dB (mean 1.5) | 2.4 dB (mean 1.0) |

Without these paths, nothing at all reached the receiver behind a thick screen
or two screens. Two screens close together come out 1 to 2 dB low at low
frequencies: the sound also goes back and forth between the two tops, and that
needs more orders. Over the five cases of two screens above, the bounce on the
ground between them lowers the mean error from 1.6 to 1.5 dB and the worst from
5.7 to 5.2 dB.

**Off by default.** Over the rows of seats of BRAS RS7, the paths over two
edges make the geometrical control worse (raw transfer-function correlation
0.32 to 0.24): rows of seats need many orders. Over the thick body of RS6 they
help (0.36 to 0.60). Turn them on with `BakeConfig.diffraction_order2 = True`,
or `None` to follow `spherical_reflection` (on in an open scene, off in a
closed room).

## The wave solver outdoors

The wave solver handles the ground as a wall with the same model.

- **An infinite ground.** Give `BakeConfig.fdtd_box`, the corners of the wave
  domain, and a ground larger than the box. The ground then runs through the
  absorbing layer and has no edge to diffract. The cells of the layer that touch
  it get the layer's damping as a volume loss. The other cells of the layer keep
  a plain cell volume, which the layer's equations assume. This keeps the run
  stable with every conformal correction. The box needs a margin of about one
  wavelength at the lowest frequency, and a thicker absorbing layer helps (28
  cells). With a 6 m margin, a rigid ground at 10 m is within 0.2 dB of the exact
  solution from 50 to 500 Hz.
- **Use the anisotropic conformal correction** (`fdtd_conformal_aniso`). The web
  app does it in open scenes, and a domain box turns it on. The default
  correction slows waves that graze a wall, which moves the ground dip. Over a
  class D ground at 5 m (source at 1 m, receiver at 1.5 m, transition at 300 Hz,
  3 m margin), the largest error up to 315 Hz is 0.2 dB with the anisotropic
  correction, 3.5 dB with the plain staircase and 10.2 dB with the default one.
  `tools/ground_effect_check.py --box 3 --pml 28 --conformal default` runs this
  comparison.
- **Grazing paths need points per wavelength.** The cells next to a wall run at
  second order. At grazing incidence their reflection is too strong, and the
  error falls as dx². At 25 m (0.1 rad grazing) it is 9 % at 20 points per
  wavelength, 15 % at 18 and 25 % at 13. Raise `BakeConfig.fdtd_ppw` (9 by
  default, at 1.5 times the transition) for long grazing paths, or keep the
  transition low: the rays above it are exact.
- **Fourth-order walls remove the cause.** With `BakeConfig.fdtd_wall_order4`,
  the stencil stays at fourth order up to the ground, and a rigid ground on a
  grid face is an exact image plane of the grid. Over such a ground at 25 m,
  the default reflection differs from it by 16 to 18 % and 22 to 25° of phase
  at 11 points per wavelength, and by 19 to 23 % and 41° at 9. At 600 Hz the
  phase error is 41°, 20° and 15° at 9, 12 and 13.5 points per wavelength. Over
  a ground between two grid faces with the anisotropic conformal correction,
  the default differs from the option by 17 % and 22° at 11 points per
  wavelength and by 18 % and 39° at 9.

## Limits

- The ground is flat and locally reacting.
- The image sources and the wave solver assume still, uniform air. Refraction
  by wind and temperature matters beyond about 100 m. The standalone tools of
  {doc}`outdoor-weather` handle it. Turbulence is in {doc}`outdoor-turbulence`.
- Edge diffraction goes up to two edges per path, with the ground bounces
  around them. Only parallel edges make a pair. Three edges or more (back and
  forth between two close screens, or rows of seats) are left out: a pair whose
  path grazes a third edge on the way is not used.

## Equations and references

The works cited on this page are listed in {ref}`bib-outdoor`.
