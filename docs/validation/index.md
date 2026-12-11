# Validation against BRAS

Auralis is checked against **BRAS**, the Benchmark for Room Acoustical
Simulation from TU Berlin. BRAS has measured impulse responses, room models
and measured material data for a set of scenes. Its data is free (CC BY-SA
4.0).

## The rules

- **No fitting to the target.** Materials come from the BRAS material data
  and documents. They are never tuned to get closer to the measured responses.
- **Report the strict reading too.** When a metric can be read in a kind way
  and a strict way, both are published.
- **Keep negative results.** What does not help is reported too.

## Rooms (CR scenes)

Each room result is the mean error over the source and receiver pairs and the
octave bands, in just noticeable differences (JND):

| Parameter | One JND |
|---|---|
| T30 | 5 % |
| C50 | 1 dB |
| Ts | 10 ms |
| Level per band | 1 dB |

A value of 1 JND means the error is just at the limit of what a listener can
hear. The parameters are computed on the omnidirectional response, like the
omni microphone of BRAS, in true octave bands.

| Scene | Room | Mean error | Share within 1 JND |
|---|---|---|---|
| CR2 | Seminar room | 1.14 JND | 62 % |
| CR3 | Chamber music hall | 1.50 JND | 41 % |
| CR4 | Auditorium | 1.84 JND | 34 % |
| CR1 | Coupled rooms, door at 30.4° | 2.81 JND | 27 % |
| CR1 | Coupled rooms, door at 4.1° | 3.75 JND | 22 % |

What is known about the remaining errors:

- **CR3 and CR4:** the simulated T30 is 10 to 16 % too long between 250 Hz
  and 2 kHz. The BRAS "fitted" materials were tuned with the Eyring formula,
  which assumes a diffuse field. With little scattering on the walls, the real
  decay depends on scattering that the data does not describe. Auralis does not
  add scattering to hide this.
- **All rooms, 2 kHz:** the level is 3 dB too high. The source data sheet and
  the direct sound of the room sessions do not agree at 2 kHz. Auralis keeps
  the data sheet.
- **CR1:** the coupling between the two rooms is right when the grid resolves
  it. The low end of the reverberant room is too long, for the same reason as
  CR3 and CR4. The decay of the laboratory is too slow because the BRAS model
  puts its equipment boxes 1 to 7 cm from the walls. 12 % of the laboratory's
  surface sits in these narrow gaps, where rays rarely go. The BRAS absorption
  was fitted with Eyring's formula over the whole area. Details:
  `BRAS/CR1/README.md`.

## Scenes with one object (RS scenes)

These scenes have a single condition. The metric is the **insertion loss**:
the response with the object against the free-field response. It removes the
response and the directivity of the loudspeaker. Auralis reports the Pearson
correlation with the measurement from 160 Hz to 2 kHz, in third-octave bands
and raw.

| Scene | Content | Insertion loss, third octaves | Raw transfer function |
|---|---|---|---|
| RS7 | Rows of seats (seat dip) | 0.901 | 0.770 |
| RS6 | A finite body (diffraction) | 0.888 | 0.671 |
| RS5 | A screen edge (hybrid wave and UTD) | 0.913 | 0.642 |

The loudspeaker of these scenes is a Genelec 8020. Below its 3 kHz crossover
only its woofer radiates, so the wave solver puts the source at the woofer.
The position comes from the maker's drawing: 44 mm below the BRAS reference
point. With the source at the reference point, the scores are 0.890 (RS7),
0.836 (RS6) and, for RS5, 0.71 in raw insertion loss (0.76 at the woofer).

## Reflection from a plane (RS1)

RS1 compares a rigid floor with an absorbing floor and with a diffuser. The
metric is the correlation of the transfer function differences between two
states.

| Difference | Correlation |
|---|---|
| Rigid against absorbing | 0.825 |
| Rigid against diffuser | 0.826 |

These numbers use the anisotropic wall correction, like the other open scenes,
on a converged grid. Two input details decide the diffuser score. With them
wrong, it drops to 0.263:

- In the diffuser state, BRAS raised every loudspeaker and microphone by
  240 mm, the height of the slats. Its diagrams and model show it, and the
  measured reflection arrives at the time the raised geometry predicts. The
  SOFA files mix up the heights of the three states and give those of the rigid
  floor.
- The source is the woofer of the loudspeaker, 44 mm below the BRAS reference
  point, as in RS5 to RS7. The loudspeakers of RS1 are tilted, so this changes
  the path difference between the direct sound and the reflection by about 2 cm.

Both come from the BRAS description and the maker's drawing, not from the
measured responses. Details: `BRAS/RS1/README.md`.

## Exact references for the geometrical solver

In a box, the geometrical solver is compared with image sources of all orders
and with radiosity. C50 and EDT match these exact references to the second
decimal.

## Verification of the solvers

The comparisons with BRAS test the whole chain against measurements. Two more
pages test the solvers alone: against exact solutions, and against their own
resolution (grid step, number of rays).

```{toctree}
:maxdepth: 1

exact-solutions
convergence
```

## Outdoor propagation

Outdoor sound has its own references. The ground reflection is checked against
the exact solution for a point source over an impedance plane (see
{doc}`../engine/outdoor-ground`). Refraction by weather is checked against
exact modes and against the 1995 benchmark cases of Attenborough et al. (see
{doc}`../engine/outdoor-weather`).

## Binaural responses

BRAS also has binaural responses measured with the FABIAN head in CR2, CR3 and
CR4. {doc}`binaural` compares them with simulated binaural responses: spectra
at each ear, time and level differences between the ears, IACC and the
coherence of the late field.

```{toctree}
:maxdepth: 1

binaural
```

## The transition frequency

{doc}`transition` runs CR1 and CR2 with the transition between the wave
solver and the rays at 250 Hz, automatic, 710 Hz and 1 kHz. It also compares
the hybrid with the wave solver alone up to 2 kHz, to check the joint.

```{toctree}
:maxdepth: 1

transition
```

## Reproduce the results

The BRAS data goes in `data_bras/`. Each scene has a README next to its
harness, with the exact commands:

| Scene | Harness |
|---|---|
| CR1 to CR4 | `BRAS/CR2/cr2_run.py <manifest>` |
| RS1 | `BRAS/RS1/run.py` |
| RS5, RS6, RS7 | `BRAS/RS5/run.py`, `BRAS/RS6/run.py`, `BRAS/RS7/run.py` |

For example:

```bash
python3 BRAS/CR2/cr2_run.py BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json -o out_cr2
python3 BRAS/bras_jnd.py out_cr2/report.csv
```

The harnesses keep their intermediate results. Running the same command again
resumes where it stopped.
