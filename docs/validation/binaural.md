# Binaural validation

BRAS has binaural room impulse responses (BRIRs) measured with the FABIAN head
and torso simulator. This page compares them with binaural responses simulated
by Auralis, with the same head. It checks the spectrum at each ear, the time
and level differences between the ears, the interaural cross-correlation, the
room parameters at each ear and the coherence of the late field.

## Setup

BRAS measured the same layout in three rooms. FABIAN sits at the receiver
position MP6 and faces loudspeaker LS7. A QSC-K8 loudspeaker was placed at
five positions, one after the other, to mimic a string quartet with a singer.
LS3 to LS6 stand on a chair on a box and point at the head. LS7 stands on a
tripod.

| Room | Volume | Head to LS7 | Source azimuths (+ = left) |
|---|---|---|---|
| CR2, seminar room | 145 m³ | 4.0 m | +20.5°, +8.3°, -8.2°, -20.6°, 0° |
| CR3, chamber music hall | 2350 m³ | 9.9 m | +8.7°, +3.8°, -3.8°, -8.7°, 0° |
| CR4, auditorium | 8650 m³ | 10.0 m | +8.5°, +3.8°, -3.8°, -8.5°, 0° |

That is 15 binaural pairs. CR1 also has two BRIRs. It is not part of this page.

The simulation uses the published configuration of each room: the same
manifest, materials, air and engine settings as the omni benchmark (see
{doc}`index`). On top of that:

- **Head.** The measured FABIAN HRTF set, at the neutral head orientation. It
  filters every reflection, and it gives the late field its diffuse-field
  colour and interaural coherence. In the wave band, the two ears are probes
  16.7 cm from the head centre. That spacing gives the diffuse-field coherence
  of the FABIAN set.
- **Source.** The BRAS directivity of the QSC-K8 per octave, and its on-axis
  response per third octave. The positions and aiming come from the BRAS SOFA
  file and documentation.
- **Processing.** The BRAS processing of the BRIRs is applied to the
  simulation: a band-pass from 50 Hz to 20 kHz, one delay for all speakers of a
  room, and one gain per room set on LS7 between 300 Hz and 1 kHz. So the level
  differences between the speakers and between the ears are simulated, not set.

Nothing is fitted to the binaural measurements. The only exception is a
secondary, labelled line for CR2, explained in
[the CR2 binaural session](#the-cr2-binaural-session).

As a geometry check, the arrival times of LS3 to LS6 relative to LS7 match
within 0.2 ms in CR2, 0.4 ms in CR3 and 0.5 ms in CR4.

## Method

All quantities are computed the same way on the measured and on the simulated
responses.

| Quantity | How | Just noticeable difference |
|---|---|---|
| Spectrum per ear | Third-octave energy, 63 Hz to 16 kHz, of the direct sound plus 50 ms, and of the full response | none (shares within 1 and 3 dB) |
| ITD | Lag of the interaural cross-correlation of the direct sound below 1.5 kHz. A threshold onset method is reported too. | 20 µs |
| ILD of the direct sound | Level difference per third octave, 1.6 to 16 kHz, in a 1.5 ms window | 1 dB |
| ILD of the full response | Level difference per third octave, 63 Hz to 16 kHz | 1 dB |
| IACC_E, IACC_L | Interaural cross-correlation, maximum within ±1 ms, per octave, 0-80 ms and 80 ms to the end | 0.075 |
| T30, EDT, C50, level | Per ear and per octave, 125 Hz to 8 kHz, ISO 3382 | 5 %, 5 %, 1 dB, 1 dB |
| Late coherence | Interaural coherence per third octave after 80 ms | none |

The direct-sound window starts 0.3 ms before the onset and ends 1.2 ms after
it, with short ramps. It ends before the floor reflection in every pair. A
window this short cannot resolve the spectrum below about 1.5 kHz, so the
direct ILD starts at 1.6 kHz. The IACC is evaluated between samples, so a
fractional ITD does not lower it.

## Results

Share of values within one just noticeable difference, published
configuration:

| | CR2 | CR3 | CR4 | All |
|---|---|---|---|---|
| ITD (cross-correlation) | 60 % | 100 % | 100 % | 87 % |
| ILD, direct sound | 45 % | 33 % | 42 % | 40 % |
| ILD, full response | 69 % | 54 % | 66 % | 63 % |
| IACC_E | 43 % | 49 % | 57 % | 50 % |
| IACC_L | 86 % | 69 % | 31 % | 62 % |
| T30 per ear | 11 % | 47 % | 4 % | 21 % |
| EDT per ear | 20 % | 20 % | 14 % | 18 % |
| C50 per ear | 63 % | 46 % | 31 % | 47 % |
| Level per ear | 53 % | 54 % | 21 % | 43 % |

The mean errors are 13 µs for the ITD, 2.1 dB for the direct ILD, 1.2 dB for
the full-response ILD, 0.11 for IACC_E and 0.09 for IACC_L. The third-octave
spectra are within 3 dB for 70 % of the bands in the early part and for 79 %
of the bands in the full response.

The room parameters per ear carry the same errors as the omni benchmark of
each room. In CR3 and CR4, the T30 is too long (see {doc}`index`). In CR2, the
binaural session itself decays faster than the session the materials come
from (see below).

### Spectra

![Simulated minus measured spectrum per ear, per room](../figures/binaural/spectra.png)

Mean over the five speakers. From 250 Hz to 8 kHz, the error stays mostly
within ±3 dB at both ears. Above 8 kHz, the simulation is too bright: +4 to
+10 dB at 12.5 and 16 kHz in the full response. See [what does not match](#what-does-not-match).

### ITD and ILD

![ITD and direct-sound ILD, simulated against measured](../figures/binaural/itd_ild.png)

ITD of the direct sound (cross-correlation below 1.5 kHz), measured and
simulated, in µs:

| Speaker | CR2 | CR3 | CR4 |
|---|---|---|---|
| LS3 | 162 / 179 | 53 / 62 | 58 / 54 |
| LS4 | 35 / 53 | 11 / 13 | 11 / 19 |
| LS5 | -105 / -80 | -51 / -65 | -58 / -38 |
| LS6 | -227 / -194 | -98 / -105 | -79 / -88 |
| LS7 | -30 / -18 | -19 / -26 | -22 / -13 |

In CR3 and CR4, all 10 ITDs are within 20 µs. In CR2, the simulated ITD is
larger than the measured one by 21 µs on average, for all five speakers. A
constant offset like this is what a head turned by about 2° would give. The
data does not say whether the head was turned. Auralis keeps the documented
orientation.

### IACC

![IACC per octave, early and late, measured against simulated](../figures/binaural/iacc.png)

Mean over the five speakers, measured / simulated:

| Octave | 125 | 250 | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|
| CR2, IACC_E | 0.92 / 0.91 | 0.67 / 0.69 | 0.36 / 0.33 | 0.36 / 0.14 | 0.42 / 0.28 | 0.36 / 0.32 | 0.19 / 0.18 |
| CR2, IACC_L | 0.91 / 0.89 | 0.56 / 0.65 | 0.14 / 0.21 | 0.11 / 0.06 | 0.08 / 0.07 | 0.07 / 0.07 | 0.07 / 0.06 |
| CR3, IACC_E | 0.94 / 0.96 | 0.79 / 0.63 | 0.46 / 0.38 | 0.40 / 0.23 | 0.65 / 0.47 | 0.55 / 0.53 | 0.31 / 0.30 |
| CR3, IACC_L | 0.95 / 0.93 | 0.74 / 0.62 | 0.20 / 0.21 | 0.14 / 0.10 | 0.11 / 0.09 | 0.10 / 0.07 | 0.07 / 0.08 |
| CR4, IACC_E | 0.96 / 0.94 | 0.87 / 0.64 | 0.84 / 0.67 | 0.78 / 0.68 | 0.87 / 0.80 | 0.88 / 0.87 | 0.47 / 0.55 |
| CR4, IACC_L | 0.92 / 0.89 | 0.73 / 0.53 | 0.33 / 0.13 | 0.35 / 0.08 | 0.30 / 0.06 | 0.27 / 0.07 | 0.12 / 0.07 |

The late field of CR2 is right. In CR4 the measured late field is much more
coherent than a diffuse field from 500 Hz up. The simulation is not. See
[what does not match](#what-does-not-match).

### Coherence of the late field

![Late interaural coherence per third octave](../figures/binaural/coherence.png)

The green curve is the diffuse-field coherence of the FABIAN set. Auralis gives
the late field of the geometrical solver this coherence, one value per octave
band. In CR2, the measured late field follows the diffuse-field curve, and so
does the simulation. Below 450 Hz the CR2 simulation comes from the wave band,
whose two ear probes give the same coherence. In CR3 and CR4 the measured late
field is more coherent than diffuse from 200 Hz to 400 Hz, and in CR4 up to
8 kHz.

### Parameters per ear

![Per-ear parameter errors per octave](../figures/binaural/parameters.png)

The errors are the same at both ears. To check that the binaural chain does not
bias the parameters, each simulated ear is compared with the omnidirectional
response of the same simulation at the head position (ear minus omni, mean of
the five speakers and two ears):

| T30 | 125 | 250 | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|
| CR2 | -0.2 % | 0.0 % | +0.1 % | -0.9 % | -0.7 % | -0.4 % | +12.7 % |
| CR3 | -1.9 % | +0.3 % | -0.3 % | -1.0 % | -1.0 % | -1.7 % | +8.3 % |
| CR4 | -0.4 % | +1.3 % | +0.1 % | -0.1 % | -1.5 % | -0.6 % | +13.6 % |

From 125 Hz to 4 kHz, the ears give the T30 of the omni response within 2 %.
The 8 kHz octave is the exception. Its third octaves at 5 and 6.3 kHz decay
more slowly than the rest of the octave in the simulation, and the ear
boosts them in a diffuse field (by up to 8 dB with FABIAN). The octave T30 then
leans towards their slower decay. Part of the effect may be real, since the
real decay also changes inside the octave. In CR2 the binaural session has the
same T20 at 8 kHz as the omni session. In CR3 it is 18 % longer.

## The CR2 binaural session

The binaural session of CR2 decays faster than the omni session that the
materials come from. Both are BRAS measurements. T20 per octave, mean of all
pairs (10 omni, 5 binaural with two ears):

| Octave | 125 | 250 | 500 | 1k | 2k | 4k | 8k |
|---|---|---|---|---|---|---|---|
| Omni session (min to max) | 1.34 (1.17-1.43) | 1.70 (1.43-1.92) | 2.00 (1.88-2.08) | 1.94 (1.88-1.99) | 1.74 (1.67-1.80) | 1.54 (1.52-1.57) | 1.09 (1.05-1.14) |
| Binaural session (min to max) | 1.35 (1.23-1.48) | 1.36 (1.26-1.43) | 1.75 (1.67-1.79) | 1.72 (1.65-1.75) | 1.54 (1.51-1.60) | 1.41 (1.36-1.45) | 1.08 (1.05-1.11) |
| Ratio | 1.01 | 0.80 | 0.87 | 0.89 | 0.88 | 0.92 | 0.99 |
| Extra absorption (Sabine) | -0.2 m² | 3.4 m² | 1.7 m² | 1.6 m² | 1.8 m² | 1.4 m² | 0.2 m² |

What the data shows:

- From 250 Hz to 4 kHz, even the longest binaural T20 is shorter than the
  shortest omni T20. The difference is not a matter of position.
- It is specific to CR2. In CR3 the two sessions agree within 3 % from 125 Hz
  to 2 kHz. In CR4 the binaural session is up to 8 % shorter, and the ratio
  changes sign from band to band. So it does not come from the binaural method
  or its processing.
- The extra absorption is nearly constant, about 1.6 m² from 500 Hz to 4 kHz.
  That looks like an opening, such as a door left ajar, more than like people
  or soft objects. BRAS does not document a change between the sessions. Its
  setup notes say the boxes, chairs and stands are rigid.

The primary results on this page keep the published materials. As a
secondary, labelled line, the CR2 simulation was also run with a uniform
absorption per octave added to every surface, computed from the T20 of the
binaural session (Sabine, two passes, +0.001 to +0.016). This is a fit to the
measurements, done only to separate the room from the binaural rendering. With
it, in CR2:

| Within one JND | Published | Session fit (secondary) |
|---|---|---|
| T30 per ear | 11 % | 66 % |
| EDT per ear | 20 % | 37 % |
| C50 per ear | 63 % | 67 % |
| Level per ear | 53 % | 56 % |
| IACC_E | 43 % | 40 % |
| IACC_L | 86 % | 86 % |
| ILD, full response | 69 % | 69 % |

The binaural quantities do not change. Only the decay-related ones do.

## What does not match

- **The late field of large halls is too diffuse.** In CR4 the measured late
  field is coherent: IACC 0.46 at 1 kHz from 80 to 200 ms, 0.23 from 200 to
  500 ms and 0.11 after 500 ms. The tables above give 0.06 to 0.09 at all
  times. The engine now gives the late field the spread of its arrival
  directions, not only their mean (`late_anisotropy`, on by default). It
  raises IACC_L in CR4 from 0.57 to 0.63 at 250 Hz and from 0.12 to 0.16 at
  500 Hz, and the late coherence at 400-630 Hz from 0.02-0.10 to 0.11-0.19
  (measured 0.17-0.46). At 1 kHz and above it changes nothing: the late field
  of the ray tracer is close to isotropic in all three rooms, so no
  bookkeeping of its directions can give 0.46. The cause is not found.
- **Early IACC is too low between 500 Hz and 2 kHz** (CR2 at 1 kHz: 0.14
  against 0.36). The early stochastic part is too diffuse as well. In the
  measurements, the box and chair under each speaker add a strong reflection
  right after the direct sound. The model does not have them.
- **Too bright above 8 kHz.** In the tables above, the geometrical solver used
  the air absorption of the 8 kHz band up to 22 kHz, while air absorbs about
  3 times more at 16 kHz than at 8 kHz. The simulated T30 was 30 to 78 % too
  long at 12.5 kHz and 70 to 165 % too long at 16 kHz. With the ISO 9613-1
  absorption of every frequency (`air_above_8k` and `air_in_band`, on by
  default), the T30 per ear at 10 / 12.5 / 16 kHz is within +5 / +4 / +2 % in
  CR2, −8 / −14 / −15 % in CR3 and +12 / +4 / +28 % in CR4. The full-response
  spectrum at 16 kHz goes from +9.5 to +5.8 dB (CR2), +6.6 to +2.4 dB (CR3)
  and +10.5 to +7.0 dB (CR4). The direct sound is still 1 to 11 dB too strong
  at 12.5 and 16 kHz, more at the right ear. That part comes from the
  transducer chain (HRTF set, microphones, loudspeaker above 10 kHz) and is
  not resolved.
- **Direct ILD above 8 kHz.** The errors are largest at 8 and 12.5 kHz (up to
  9 dB in CR4). These bands hold the notches of the pinna, which move with
  small changes of elevation. The HRTF is interpolated between measured
  directions, which smooths the notches. The measured and the simulated head
  may also differ by a degree or two.
- **The CR2 binaural session** decays faster than the omni session. See above.
- **The CR2 ITD offset** of about 21 µs, as above.
- **Coherence near 200 Hz in CR3 and CR4.** The simulated late coherence dips
  to 0.4-0.6 at 200 Hz, where the diffuse-field value is 0.75 and the
  measurement is 0.8. This band sits between two octave bands of the
  geometrical solver. The cause is not found.

## Late field of binaural responses

Two details of the binaural late field matter for these results.

- The noise of each octave band is matched to the echogram after its energy is
  smoothed over 41 bins of 1 ms, as in the Ambisonics synthesis. At low
  frequencies, 1 ms is shorter than one period. A match in every bin flattens
  the envelope of the noise, and the ears get different envelopes. In a test
  with a target coherence of 0.9 in the 125 Hz band, the tail gives 0.67 with
  a match per bin and 0.88 with the smoothing.
- The lateral balance of the late field uses the smoothed mean direction,
  weighted by how directional the field is. The mean direction of a single bin,
  scaled to unit length, is noise in a diffuse field and jumps from bin to bin.

Against a match per bin and the raw mean direction, the late coherence at 200
to 315 Hz in CR3 and CR4 rises from 0.14-0.49 to 0.38-0.67 (measured:
0.62-0.85), and IACC_L within one JND from 53 % to 62 %. The omnidirectional
responses do not depend on either detail, so the omni results are the same.

## Reproduce

The measured BRIRs are in the BRAS data (`data_bras/`). The FABIAN set goes in
`data_hrtf/` (see {doc}`../reference/data-licences`). One script runs the
simulations, the analysis and the figures of this page:

```bash
python3 BRAS/CR2/binaural_validation.py --session-fit CR2
```

It writes the simulated responses and `report.txt` / `report.json` to
`BRAS/CR2/run_binaural/`, and the figures to `docs/figures/binaural/`. Running
it again reuses the simulated responses. With `--simulate-only` it only
computes the responses, from the positions kept in `run_binaural/`. With
`--no-simulate` it only analyses responses that are already there.
