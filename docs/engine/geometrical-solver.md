# Geometrical solver

The geometrical solver follows sound as rays and image sources. It covers the
whole audible range. In a hybrid run, its result is used above the transition
frequency.

## Image sources

An image source is the mirror image of the source in a wall. Each one gives
an exact specular reflection with its arrival time and direction.

- The default order is 2. Higher orders cost much more and gave no gain on
  the validation rooms.
- Each image source carries only the **specular part** of the reflection.
  For each wall it hits, it keeps (1 − s) of the energy, where s is the
  scattering. The rays carry the rest.
- With a physical or measured material, the reflection uses the complex
  reflection factor at the true angle of incidence. This gives the right phase
  for the early reflections.
- In an open scene, image sources use the spherical-wave reflection
  coefficient of a point source. This gives the ground effect outdoors. See
  {doc}`outdoor-ground`.

## Edge diffraction

Sound bends around edges. Auralis computes first-order diffraction with the
Uniform Theory of Diffraction (UTD). It matters behind obstacles and near the
edges of balconies, screens and buildings. In an open scene, the paths that
bounce on the ground before or after the edge are added too. On request
(`diffraction_order2`), so are the paths over two parallel edges: over a thick
screen, a wall or two screens in a row (see {doc}`outdoor-ground`).

Rays oblique to an edge get the 1/sin β of the coefficient (Kouyoumjian and
Pathak). An edge that lies on another surface does not diffract: the foot of a
box or a thin screen standing on a floor or a ground is a concave corner with it.

## Stochastic ray tracing

Many rays leave the source in random directions. At each wall a ray loses the
absorbed energy and splits into a specular part and a scattered part. Each
time a ray passes near a receiver, it leaves energy in a histogram over time,
per octave band and with its direction. This histogram is the **echogram**.

- **Size-dependent scattering.** A small surface scatters more than a large
  one, mostly at low frequencies. Auralis adds this effect at each reflection
  from the size of the surface hit, the angle of incidence and the distances.
  The material's own scattering then only describes its roughness.
- **Air absorption** follows ISO 9613-1, from the temperature and the
  humidity.
- **Number of bounces.** Rays keep going as long as the response needs them.
  Long reverberation therefore keeps its tail.
- **Repeatable results.** With the same seed, two runs give the same echogram,
  bit for bit, on the CPU and on the GPU. On the GPU, thousands of rays add
  their energy to the echogram at the same time, in an order that changes from
  run to run. So the GPU adds integers: each deposit becomes a 128-bit
  fixed-point number, and integer sums do not depend on their order. The scale
  comes from a bound on the largest deposit, so no sum can overflow. The
  resolution stays far finer than single precision, even 120 dB below the
  loudest part of the echogram. Inputs outside their physical range (negative
  absorption, scattering above 1) can break the bound. The GPU tracer then
  stops with an error instead of a wrong sum.

## Synthesis

The solver gives two things: a list of **events** (direct sound, image
sources, diffraction paths) and the **echogram**. The synthesis turns them
into impulse responses.

**Events.** Each event is placed at its exact arrival time, with a
fractional-delay filter. It gets the HRTF of its direction for binaural
output, and its spherical harmonics for Ambisonics output.

**Late part.** For each octave band, Auralis makes a noise whose energy
follows the echogram, millisecond by millisecond. With a measured head, the
late part takes the colour of the head in a diffuse field and the interaural
coherence of the HRTF set. Without this, the reverberation sounds dull.

**Statistics of the late part.** The echogram is a mean over many rays. It
gives the expected energy of the response, not one response. A measured
response is one realisation of a diffuse field: its energy fluctuates around
that mean, and two positions in a room fluctuate independently. The noise of
the late part decides how much of this the simulation keeps.

- `tail_seed` picks the noise. With `"fixed"`, every source and receiver gets
  the same noise. With `"position"`, the seed also depends on the source and
  receiver positions. The same pair always gives the same response, and two
  positions get independent late parts, as in a real room.
- `tail_match` sets how closely the noise follows the echogram. With
  `"window"`, its energy follows the echogram over short windows. This
  removes most of the natural fluctuation, and EDT and T30 then vary much
  less between positions than in a real room. With `"expected"`, the noise
  follows the echogram on average only, and each response keeps the
  fluctuations of a diffuse field.

The defaults are `"position"` and `"expected"`. See {doc}`../reference/settings`.

**Directions of the late part.** By default the tracer keeps one mean arrival
direction per millisecond. A field that runs along a hall, coming from the
stage and from the back, has a mean near zero, so it looks diffuse. With
`late_anisotropy` (off by default), the tracer also sums, per millisecond,
the fourth powers and products of the arrival directions (15 numbers). They
give the spread of the directions up to spherical harmonics of degree 4. The
binaural late part then gets the interaural coherence of that spread,
computed with the HRTF set, instead of the coherence of a diffuse field. The
Ambisonics channels of degrees 1 and 2 get its covariance. The energy and
the W channel do not change.

Degree 4 carries the coherence well up to the 1 kHz octave. At 2 kHz and
above, the coherence of a head depends on finer details of the directions,
so the late part stays close to diffuse there.

**Outputs.**

- Binaural, for headphones (two channels).
- Stereo, for a pair of loudspeakers.
- Ambisonics, ACN order with SN3D normalisation, from order 1 to 5.

## Low octaves and the walls (Waterhouse)

Near a wall, the sound that arrives and the sound that leaves interfere. The
ray model adds their energies and misses this. Waterhouse (1955) worked out
the diffuse field near a rigid wall. Its mean square pressure is
1 + j0(2kx) times the value far from the walls, with x the distance to the
wall, k the wave number and j0(u) = sin(u) / u. It doubles at the wall
(+3 dB). Near an edge and a corner, the images of the image add their own
terms: four times the energy in an edge, eight times in a corner. The pattern
dips by about 1 dB at 2kx ≈ 4.5 before it fades.

This has two effects on the ray model.

- **Near the walls.** A receiver within about a wavelength of a wall, an edge
  or a corner hears more than the rays give it. At 0.1 m from a corner, the
  wave band is 7 to 9 dB above its level in the middle of the room at 125 Hz
  and 250 Hz. The rays give the same level everywhere.
- **In the room.** The layer near the walls holds S λ / 8 more volume's worth
  of energy, with S the boundary area and λ the wavelength. For the same
  decay, the energy far from the walls is lower than the ray model's by the
  factor 1 / (1 + S c / (8 V f)), with V the volume, c the speed of sound and
  f the frequency. In a 6 × 5 × 3 m box it is −1.7 dB at 125 Hz and −0.9 dB at
  250 Hz. In the BRAS rooms it is −1.7, −1.4 and −0.9 dB at 125 Hz (CR2, CR3,
  CR4).

The setting `waterhouse` applies both when the geometrical solver runs alone.
It scales the echogram of the rays in each octave. The direct sound and the
image sources keep their energy. The impulse response, G, SPL and all the
parameters follow, and so do receiver grids and animated renders (the term
near the walls follows the receiver at each key).

- The room factor is averaged over the octave. Auralis measures V and S on a
  voxel grid of the air around the source. Thin panels count on both sides.
- The term near the walls sums 1 + w j0(k L) over the receiver's images in
  the walls it sees by a specular reflection, and over their images in the
  walls that meet them at 60 to 120 degrees (edges and corners). L is the
  distance from the receiver to the image. The weight w is 2 R / (1 + R²) per
  reflection, with R = √(1 − α), and a wall smaller than the first Fresnel
  zone of the path (area π λ L / 4) counts for its share of that zone. Images
  farther than 1.2 wavelengths are left out of a band. The term is averaged
  over the octave.

In an open scene, nothing changes. With the wave solver, the setting is
ignored, because the wave band gives the low octaves their level.

It is off by default. The checks against the wave band are in
{doc}`../validation/exact-solutions` (level at the joint). In short:

- Near walls, edges and corners, the term removes most of the error. At
  0.1 m from a corner, the rays alone are 8 to 9 dB below the wave band at
  125 Hz and 250 Hz, and within 2 dB with the correction.
- In the middle of the room, the room factor is right at equal decay. But the
  wave band also decays 13 to 39 % more slowly than the rays at 125 Hz, so part
  of the energy goes into a longer tail rather than a lower level. In bare
  boxes the correction then goes too far, by 0.5 to 2 dB at 125 Hz. In rooms
  with an irregular shape or furniture, it lands within about 1 dB.

**BRAS rooms** (measured materials, dodecahedron source, 10 pairs each), with
the wave band at a 400 Hz transition so that it holds the whole 125 Hz and
250 Hz octaves. The rays alone minus the hybrid, in G, with the room factor
alone. The term near the walls lowers these receivers by about 0.2 dB at
125 Hz (they are 1.2 m above the floor) and leaves 250 Hz unchanged.

| Room | Wave band | 125 Hz, without / with | 250 Hz, without / with | T30 at 125 Hz, hybrid / rays |
|---|---|---|---|---|
| CR2 | converged | +2.4 / +1.0 dB | +1.4 / +0.7 dB | 1.69 / 1.44 s |
| CR2 | default | +3.8 / +2.4 dB | +1.5 / +0.8 dB | 1.53 / 1.44 s |
| CR3 | converged | +1.7 / +0.6 dB | +1.4 / +0.9 dB | 1.54 / 1.82 s |
| CR3 | default | +2.3 / +1.3 dB | +1.9 / +1.3 dB | 1.50 / 1.82 s |
| CR4 | converged | +0.8 / +0.1 dB | +1.8 / +1.4 dB | 2.21 / 2.72 s |
| CR4 | default | +1.4 / +0.7 dB | +1.4 / +1.1 dB | 2.01 / 2.72 s |

Against the published hybrid (its own transition: 447, 187 and 142 Hz), the
gap at 125 Hz goes from +3.2, +3.6 and +3.4 dB to +1.9, +2.5 and +2.7 dB. The
gap that stays (0.1 to 1.0 dB at 125 Hz, 0.7 to 1.4 dB at 250 Hz against the
converged wave band) has no known cause.

`tools/waterhouse_check.py` runs the room measurements, and
`BRAS/bras_waterhouse.py` the BRAS rooms.

## Checked against exact references

The geometrical solver is compared with two exact references in a box:
image sources of all orders, and radiosity. C50 and EDT match them to the
second decimal. See {doc}`../validation/index`.

## Equations and references

The equations of the geometrical solver, as the code implements them, are in
part 2 of {doc}`equations`. The cited works are listed in {ref}`bib-ga`,
{ref}`bib-diffraction` and {ref}`bib-air`.
