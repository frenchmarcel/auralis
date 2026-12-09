# Effect of the transition frequency

Auralis computes the low frequencies with the wave solver and the high
frequencies with the geometrical solver. The two bands meet at the transition
frequency fc (see {doc}`../engine/hybrid`). The wave solver handles modes,
diffraction and the coupling of rooms through an opening. The rays do not. So
a higher transition sounds like a safe choice. It is also expensive: the grid
step falls as 1/fc, so the number of cells grows as fc³ and the run time as
fc⁴.

This page checks two things in two BRAS rooms:

- Does a higher transition give results closer to the measurements?
- Is the joint between the two bands seamless?

## Setup

- **Rooms.** CR1 with the door open at 30.4° (a reverberation chamber coupled
  to a laboratory) and CR2 (a seminar room). Each room uses its published
  configuration: the same manifest, materials, air and engine settings as in
  {doc}`index`. That includes a lossless wave band and the late tail settings
  of those numbers (`wave_air = False`, `tail_seed = "fixed"`,
  `tail_match = "window"`). The parameters come from the omnidirectional
  response.
- **Transitions.** 250 Hz, automatic, 710 Hz and 1 kHz. The automatic rule
  takes fc from a budget of cell updates, the volume and the length of the
  response, and never goes below the Schroeder frequency. It gives 352 Hz in
  CR1, which is larger and has a longer response, and 447 Hz in CR2.
- **Grid.** The grid follows the transition: 9 points per wavelength at
  1.5 fc (`fdtd_ppw`). The step goes from 10.2 cm at 250 Hz to 2.5 cm at
  1 kHz.
- **Hardware.** One B200 GPU.

Two metrics are given:

- **Mean error in JND.** The metric of {doc}`index`: the mean of |error| / JND
  over all pairs and octaves, for T30, C50, Ts and the level per band, and the
  share of values within 1 JND.
- **Error of the microphone mean.** For each source and each octave from
  125 Hz to 4 kHz, the simulated and the measured parameter are first averaged
  over the microphones of that source. The error is then the relative
  difference of these means for T30, EDT and Ts, and the signed difference for
  C80. The tables give the mean over sources and octaves, of the absolute
  error for T30, EDT and Ts and of the signed error for C80. This format hides
  the spread between positions, so it is kinder than the first one.

## Results

**CR1, door at 30.4°**

| Transition | Mean error | Within 1 JND | T30 | EDT | Ts | C80 |
|---|---|---|---|---|---|---|
| 250 Hz | 3.08 JND | 28 % | 21.4 % | 37.2 % | 38.0 % | −2.45 dB |
| 352 Hz (automatic) | 3.00 JND | 26 % | 21.1 % | 30.5 % | 34.9 % | −2.64 dB |
| 710 Hz | 2.65 JND | 33 % | 17.1 % | 31.4 % | 30.4 % | −2.36 dB |
| 1 kHz | 2.69 JND | 34 % | 18.1 % | 29.8 % | 30.6 % | −2.13 dB |

**CR2**

| Transition | Mean error | Within 1 JND | T30 | EDT | Ts | C80 |
|---|---|---|---|---|---|---|
| 250 Hz | 1.05 JND | 66 % | 4.8 % | 7.7 % | 9.2 % | −0.70 dB |
| 447 Hz (automatic) | 1.09 JND | 67 % | 5.2 % | 7.1 % | 9.1 % | −0.76 dB |
| 710 Hz | 1.30 JND | 57 % | 8.7 % | 7.3 % | 6.6 % | −0.39 dB |
| 1 kHz | 1.31 JND | 55 % | 8.8 % | 6.5 % | 6.1 % | −0.24 dB |

The automatic rows are the published configuration, run again with the same
code as the other rows. CR1 gives 3.00 JND here and 3.01 JND in {doc}`index`.

```{figure} ../figures/transition/sweep_cr1_cr2.png
:alt: Mean error in JND and error of the microphone mean against the transition frequency, for CR1 and CR2
:width: 100%

Top: mean error in JND. Bottom: error of the microphone mean for T30, EDT and
Ts. Left: CR1. Right: CR2.
```

## What the sweep shows

### A higher transition is not better in general

CR1 gains 0.35 JND from the automatic transition to 710 Hz. CR2 loses
0.21 JND. Going on to 1 kHz changes neither room much.

### CR1: the gain comes from the finer grid

Two more runs keep the joint at the automatic 352 Hz but use a finer wave
grid:

| Run | Mean error | T30 | EDT | Ts |
|---|---|---|---|---|
| 352 Hz, automatic grid (7.2 cm) | 3.00 JND | 21.1 % | 30.5 % | 34.9 % |
| 352 Hz, grid twice as fine (`fdtd_ppw = 18`) | 2.77 JND | 17.0 % | 36.1 % | 36.1 % |
| 352 Hz, wave band of the 710 Hz grid (3.6 cm) | 2.64 JND | 15.9 % | 32.3 % | 33.0 % |
| 710 Hz | 2.65 JND | 17.1 % | 31.4 % | 30.4 % |

The wave band of the 710 Hz grid, joined at 352 Hz, scores as well as the
full 710 Hz run. So what helps CR1 is what the grid resolves, not how much of
the spectrum the wave band covers. The coupling of the two rooms goes through
the door, and the coarse grid of the automatic transition resolves it badly.
With that grid, the T30 at 125 Hz of the source in the laboratory is 90 % too
long. On a finer grid it is 45 to 49 % too long. Not every number improves:
the EDT at 125 Hz of the same source goes from 24 % to 60 to 74 % too long.

```{figure} ../figures/transition/cr1_variants.png
:alt: Signed error of T30 and EDT per octave and source in CR1, for five variants
:width: 100%

CR1, door at 30.4°: signed error of the microphone mean per octave, for each
source. LS1 is in the reverberation chamber, LS2 in the laboratory.
```

The figure also shows what the transition does not fix. At 2 and 4 kHz all
variants are the same, because the rays give that range. There the T30 of the
chamber source stays 16 to 17 % too long, and the EDT of the laboratory source
29 to 45 % too long. These errors come from the geometrical side, not from the
wave band.

### CR2: why a higher transition is worse

CR2 loses on T30 (5.2 % to 8.7 %), while Ts and C80 improve. The reason is in
the octaves from 250 to 500 Hz. Mean T30 of the 10 pairs:

| T30 (s) | 125 Hz | 250 Hz | 500 Hz | 1 kHz |
|---|---|---|---|---|
| Measured | 1.42 | 1.78 | 2.02 | 1.94 |
| Eyring, fitted absorption, with air | 1.33 | 1.47 | 1.99 | 1.95 |
| Rays alone | 1.44 | 1.63 | 2.08 | 2.02 |
| Wave solver alone, up to 2 kHz | 1.59 | 1.47 | 1.63 | 2.08 |
| Hybrid, 250 Hz | 1.54 | 1.66 | 2.08 | 2.02 |
| Hybrid, 447 Hz (automatic) | 1.51 | 1.56 | 2.05 | 2.02 |
| Hybrid, 710 Hz | 1.57 | 1.43 | 1.81 | 2.02 |
| Hybrid, 1 kHz | 1.48 | 1.42 | 1.74 | 2.09 |

- **At 250 Hz**, the wave solver on a fine grid gives 1.42 to 1.47 s. That is
  the Eyring value of the absorption data, 1.47 s. The measurement is 1.78 s.
  The BRAS "fitted" absorption was tuned with the Eyring formula, and the field
  of this room at 250 Hz decays more slowly than Eyring says. The rays give a
  longer decay (1.63 s), closer to the measurement but for no good reason. The
  more of this octave the wave band takes, the shorter the T30: 1.66 s with
  the transition at 250 Hz, 1.56 s at 447 Hz, 1.43 s at 710 Hz.
- **At 500 Hz**, the wave band decays faster than Eyring and than the rays,
  and more so on finer grids: 1.81 s with the transition at 710 Hz, 1.74 s at
  1 kHz and 1.63 s with the wave solver alone, against 1.99 s for Eyring. Part
  of this comes from the wall filters. Each has few branches, and over a wide
  band it cannot follow the bumpy absorption curves of the data. With a
  transition of 710 Hz or more, the walls absorb 9 to 12 % more than the
  target at 500 Hz. The rest is not explained yet. The decay of the wave
  solver in a closed room still depends on the wall correction (see
  {doc}`convergence`).

So in CR2 a higher transition moves T30 toward the Eyring value of the data,
and away from the measurement.

### The automatic rule is kept

The automatic transition stays as it is. A fixed, higher transition is not an
improvement in general: it helps one room and hurts the other, at a much
higher cost. Where the coupling of rooms through a small opening matters, a
finer grid helps. You can get one with a larger `fdtd_ppw` or a higher
transition in Advanced mode.

## Is the joint seamless?

To test the joint, CR2 was run once more with the wave solver alone up to
2 kHz (`wave_only`, 69.5 million air cells, step 1.27 cm). Each hybrid run is
compared with it in the octaves that both cover, 125 Hz to 1 kHz.

```{figure} ../figures/transition/joint_cr2.png
:alt: Level, T30 and EDT of the hybrid runs of CR2 against the wave solver alone
:width: 100%

CR2. Top left: octave level of each hybrid minus the wave-only run. Top right
and bottom left: T30 and EDT per octave. Bottom right: third-octave level
around the transition (dotted lines).
```

Octave level, hybrid minus the wave-only run (dB, energy mean of the 10
pairs):

| Transition | 125 Hz | 250 Hz | 500 Hz | 1 kHz |
|---|---|---|---|---|
| 250 Hz | −0.64 | +0.02 | +1.71 | +0.33 |
| 447 Hz (automatic) | −0.44 | +0.65 | +0.23 | +0.33 |
| 710 Hz | −0.18 | −0.20 | −0.18 | +0.03 |
| 1 kHz | −0.23 | −0.02 | +0.15 | −0.68 |

- With the joint at 447 Hz, every octave is within −0.44 to +0.65 dB of the
  wave-only run. With the joint at 710 Hz, within −0.20 to +0.03 dB.
- At 1 kHz the 447 Hz hybrid takes the whole octave from the rays. Rays and
  wave band agree there within 0.33 dB.
- At 500 Hz they do not. The 250 Hz hybrid, which takes this octave from the
  rays, is 1.71 dB above the wave-only run. This matches the shorter decay of
  the wave band at 500 Hz in the T30 table above.
- In third octaves the differences reach about ±1.4 dB. They are as large
  far below the transition (125 to 250 Hz with the joint at 447 Hz), where
  both runs are wave solutions on different grids. With the joint at 710 Hz,
  the largest one is −1.3 dB in the 800 Hz third, just above the joint. There
  the coarser grid of the hybrid is near the top of its band.

## Cost

The wave solver time is for both sources. The total also includes the rays,
the measured responses and the parameters. It varies between runs for reasons
that have nothing to do with the transition.

| Room | Transition | Air cells | Grid step | Wave solver | Total |
|---|---|---|---|---|---|
| CR1 | 250 Hz | 0.19 M | 10.2 cm | 8 s | 39 s |
| CR1 | 352 Hz (automatic) | 0.55 M | 7.2 cm | 9 s | 29 s |
| CR1 | 710 Hz | 4.7 M | 3.6 cm | 21 s | 40 s |
| CR1 | 1 kHz | 13.3 M | 2.5 cm | 101 s | 108 s |
| CR2 | 250 Hz | 0.12 M | 10.2 cm | 13 s | 108 s |
| CR2 | 447 Hz (automatic) | 0.74 M | 5.7 cm | 11 s | 57 s |
| CR2 | 710 Hz | 3.0 M | 3.6 cm | 17 s | 70 s |
| CR2 | 1 kHz | 8.6 M | 2.5 cm | 59 s | 157 s |
| CR2 | wave solver alone, 2 kHz | 69.5 M | 1.27 cm | 676 s | 773 s |

From 250 Hz to 1 kHz the number of cells grows about 70 times. These rooms are
small: CR2 has 145 m³, and CR1 is two rooms of 121 and 102 m³. One GPU still
handles them in two minutes at most. The cost also grows with the volume and
the length of the response. This is why the automatic rule takes fc from a
budget.

## Air in the wave band

The wave solver propagates in air without losses. The option `wave_air`, on
by default, adds the air absorption of ISO 9613-1 to the wave band, over the
distance c·t travelled by each arrival (see {doc}`../reference/settings`). The
runs above have no air in the wave band. The option matters in the
reverberation chamber of CR1. With the automatic transition, CR1 goes
from 3.00 to 2.94 JND, and from 2.69 to 2.47 JND with the transition at
1 kHz. CR2 does not change (1.09 JND).

## Reproduce

Each run is a bench run with engine settings overridden on the command line.
It keeps the wave band and the geometrical part of every pair:

```bash
python3 BRAS/bras_variant.py BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json \
    -o runs/sweep/cr2_fc710 --set fdtd_fcross=710
python3 BRAS/bras_variant.py BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json \
    -o runs/waveonly/cr2_wo2000 --set fdtd_fcross=2000 --set fdtd_fcross_max=2000 \
    --set wave_only=true
python3 BRAS/bras_variant.py BRAS/CR1/cr1_door3_dodecahedron_fitted31_dir.json \
    -o runs/q2/cr1_fc352_ppw18 --set fdtd_fcross=352 --set fdtd_ppw=18
```

`BRAS/bras_refuse.py` joins a saved wave band again at another transition, or
adds the air absorption to it. `BRAS/bras_joint.py` collects the levels and
decay times of several runs and of the measurements:

```bash
python3 BRAS/bras_refuse.py runs/sweep/cr1_fc710 BRAS/CR1/cr1_door3_dodecahedron_fitted31_dir.json \
    -o runs/refuse/cr1_fc710_at352_no --fc 352
python3 BRAS/bras_refuse.py runs/sweep/cr1_fc1000 BRAS/CR1/cr1_door3_dodecahedron_fitted31_dir.json \
    -o runs/refuse/cr1_fc1000_at0_air --air
python3 BRAS/bras_joint.py BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json \
    -o runs/joint/cr2_joint.csv wave_only_2000=runs/waveonly/cr2_wo2000 \
    hybrid_250=runs/sweep/cr2_fc250 hybrid_447=runs/sweep/cr2_fc0 \
    hybrid_710=runs/sweep/cr2_fc710 hybrid_1000=runs/sweep/cr2_fc1000
```

The tables and figures of this page then come from one script. It reads only
the small CSV and JSON files of the runs:

```bash
python3 BRAS/transition_figures.py runs docs/figures/transition
```

`BRAS/bras_jnd.py` and `BRAS/bras_treble_metrics.py` give the two metrics of
a single `report.csv`. The Eyring values come from `BRAS/bras_eyring.py`.
