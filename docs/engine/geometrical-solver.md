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

**Outputs.**

- Binaural, for headphones (two channels).
- Stereo, for a pair of loudspeakers.
- Ambisonics, ACN order with SN3D normalisation, from order 1 to 5.

## Low octaves far from the walls (Waterhouse)

Near a wall, the sound that arrives and the sound that leaves interfere. In the
low octaves this zone is a large part of the room, and it holds more energy
than the rest. For the same decay, the energy far from the walls is lower than
the diffuse-field value of the ray model. Waterhouse (1955) gave the factor
1 / (1 + S c / (8 V f)), with V the volume, S the area of the boundaries, c the
speed of sound and f the frequency. In a 6 × 5 × 3 m box it is −1.7 dB at
125 Hz and −0.9 dB at 250 Hz. In the BRAS rooms it is −1.7, −1.4 and −0.9 dB
at 125 Hz (CR2, CR3, CR4).

The setting `waterhouse` applies this factor when the geometrical solver runs
alone. It scales the echogram of the rays in each octave, with the factor
averaged over the octave. The direct sound and the image sources keep their
energy. The impulse response, G, SPL and all the parameters follow, and so do
receiver grids and animated renders. Auralis measures V and S on a voxel grid
of the air around the source. Thin panels count on both sides. In an open
scene, nothing changes. With the wave solver, the setting is ignored, because
the wave band gives the low octaves their level.

It is off by default. The measurements below say why.

**Rooms with the same material everywhere** (α = 0.12, scattering 0.3), bare
boxes and irregular rooms (corners moved by up to 8 % of the size, two to
eight boxes inside). Receivers are at least 1 m from the walls (0.8 m in the
smallest rooms, 1.5 m in the largest), with 16 to 36 source and receiver pairs
per room. The table gives the geometrical solver alone minus the wave band, in
G at 125 Hz and 250 Hz (energy mean over the pairs). The wave band uses the
anisotropic conformal correction, which gives the same result at two grid
sizes. Its grid holds the 250 Hz octave in the two smaller rooms only.

| Room | Without | With | T30 at 125 Hz, wave band / rays |
|---|---|---|---|
| Bare box, 30 m³ | +0.6 / +0.1 dB | −1.0 / −0.8 dB | 0.89 / 0.68 s |
| Bare box, 90 m³ | +0.1 / −0.2 dB | −1.1 / −0.9 dB | 1.23 / 0.96 s |
| Bare box, 320 m³ | +0.1 dB | −0.9 dB | 1.75 / 1.39 s |
| Bare box, 1150 m³ | −0.2 dB | −0.8 dB | 2.47 / 2.10 s |
| Irregular room, 29 m³ | +2.1 / +2.3 dB | +0.0 / +1.1 dB | 0.72 / 0.59 s |
| Irregular room, 89 m³ | +1.6 / +0.9 dB | +0.2 / +0.1 dB | 1.01 / 0.86 s |
| Irregular room, 321 m³ | +1.1 dB | +0.1 dB | 1.42 / 1.30 s |
| Irregular room, 1161 m³ | +0.6 dB | −0.0 dB | 2.12 / 2.04 s |

With the default conformal correction of closed rooms, the wave band is less
reliable here. It damps the low end, and its level moves with the grid by up
to 0.7 dB. Against it, the correction helps in 8 of the 12 comparisons and
goes too far in the other 4 (in the 90 m³ box, +1.1 → −0.1 dB at 125 Hz but
−1.5 → −2.2 dB at 250 Hz).

**BRAS rooms** (measured materials, dodecahedron source, 10 pairs each), with
the wave band at a 400 Hz transition so that it holds the whole 125 Hz and
250 Hz octaves. The rays alone minus the hybrid, in G:

| Room | Wave band | 125 Hz, without / with | 250 Hz, without / with | T30 at 125 Hz, hybrid / rays |
|---|---|---|---|---|
| CR2 | converged | +2.4 / +1.0 dB | +1.4 / +0.7 dB | 1.69 / 1.44 s |
| CR2 | default | +3.8 / +2.4 dB | +1.5 / +0.8 dB | 1.53 / 1.44 s |
| CR3 | converged | +1.7 / +0.6 dB | +1.4 / +0.9 dB | 1.54 / 1.82 s |
| CR3 | default | +2.3 / +1.3 dB | +1.9 / +1.3 dB | 1.50 / 1.82 s |
| CR4 | converged | +0.8 / +0.1 dB | +1.8 / +1.4 dB | 2.21 / 2.72 s |
| CR4 | default | +1.4 / +0.7 dB | +1.4 / +1.1 dB | 2.01 / 2.72 s |

Against the published hybrid (its own transition: 447, 187 and 142 Hz), the
gap at 125 Hz goes from +3.2, +3.6 and +3.4 dB to +1.9, +2.5 and +2.7 dB.

What this shows:

- In the irregular rooms, the correction brings the rays to within 0.2 dB of
  the wave band at 125 Hz, at every size.
- In the bare boxes, it goes too far by 0.8 to 1.1 dB. A bare box decays 20 to
  30 % more slowly in the wave band than with the rays: its modes along the
  walls lose little energy. For the same decay, the energy of the wave band
  still follows the factor (1.0 to 1.9 dB below the rays at 125 Hz in the 30,
  90 and 320 m³ boxes, against 1.2 to 2.2 dB from the formula). The slower
  decay raises the level by about as much.
- In the BRAS rooms, the correction brings the rays closer to the hybrid in
  every case, but a gap stays: 0.1 to 1.0 dB at 125 Hz against the converged
  wave band, 0.7 to 1.4 dB at 250 Hz. Its cause is not known.

So the correction helps in the rooms with an irregular shape or furniture,
and goes too far in bare rooms with parallel walls. It stays off by default.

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
