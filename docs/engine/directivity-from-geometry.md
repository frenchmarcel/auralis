# Directivity from a loudspeaker's geometry

Auralis can compute the directivity of a loudspeaker from its shape. The
result is a table of the same kind as a measured directivity. Rays, image
sources and the wave band then use it like any other directivity.

## The model

- **Cabinet.** A closed rigid box with the maker's outer dimensions. Its edges
  can be rounded with a given radius.
- **Drivers.** Each driver is a flat circular piston in the front baffle. You
  give its effective diameter and the position of its centre. All points of a
  piston move with the same velocity.
- **Crossover.** Each driver is first made flat on the front axis. Then
  Linkwitz-Riley filters of order 4 split the signal at the crossover
  frequencies. Their low-pass and high-pass parts sum to a flat response on
  the axis. This is what a maker designs for. Away from the axis, the path
  differences between the drivers remain, so the lobes around the crossover
  are kept.

The forward axis is +x. The model does not know horns, waveguides or ports.
Above the frequency where these shape the sound, the result is only the
pattern of a flat piston in a flat baffle.

## How it is computed

1. The wave solver runs in free field around the cabinet, with absorbing
   layers (CPML) at the edges of the grid. Each driver is one run.
2. A piston injects on the air cells in front of the baffle. Each cell gets the
   exact share of its face that the disc covers. The piston keeps its true
   area and centre for any cell size.
3. The pressure is recorded on a closed box a few cells around the cabinet.
   The box has four layers of probes. They give the pressure on the surface
   and its normal derivative to fourth order.
4. The Kirchhoff integral turns these into the far field in every direction.
   A sphere of probes in the far field would need a much larger grid: about
   7 m of radius for a 0.4 m cabinet at 8 kHz.
5. Each octave is the energy averaged over its three third octaves, six
   frequencies each. The pattern is made flat on the axis first.
6. The engine's directivities are symmetric around the front axis. The table
   is the mean of each ring of directions around the axis. The spread of each
   ring, in dB, says how far the true pattern is from that symmetry.

The cell size sets the highest octave. By default the grid keeps ten cells per
wavelength. An octave above that limit takes the pattern of the highest
resolved octave, with a warning.

The staircase grid is the default here, with no conformal correction. Against
the closed form below, it is the most accurate at every octave. The
corrections make the rear of the pattern too strong.

## Using it

From Python:

```python
from auralis.engine import radiator

drivers = [radiator.Driver("woofer", 0.088, 0.0, -0.026, (None, 3000.0)),
           radiator.Driver("tweeter", 0.0235, 0.0, 0.062, (3000.0, None))]
directivity, record, far = radiator.cabinet_directivity(
    0.151, 0.230, 0.142, drivers, dx=0.002, edge_radius=0.015, name="My monitor")
```

From the command line, the tool writes a JSON file that the app imports in its
directivity library:

```bash
python tools/loudspeaker_directivity.py box --width 0.151 --height 0.230 \
    --depth 0.142 --edge-radius 0.015 --dx 0.002 \
    --driver woofer:0.088:0:-0.026:-:3000 --driver tweeter:0.0235:0:0.062:3000:- \
    --name "My monitor" --out my_monitor.json
```

Each `--driver` is `name:diameter:y:z:low:high`. The diameter is the
effective piston diameter in metres. A cone radiates up to about the middle of
its surround. `y` and `z` place the centre from the middle of the baffle, with
z up. `low` and `high` are the crossover frequencies in Hz, `-` for none.

`python tools/loudspeaker_directivity.py sphere-check` runs the check against
the closed form below.

## Accuracy

**Closed form.** A rigid sphere of radius 0.1 m, with a cap of 30 degrees
that vibrates. The far field is a Legendre series. Cell size 3 mm, so ten
cells per wavelength at 11.4 kHz:

| Octave (Hz) | 125 | 250 | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|---|---|
| RMS error over the sphere (dB) | 0.00 | 0.01 | 0.03 | 0.11 | 0.24 | 0.50 | 1.29 |
| Largest error (dB) | 0.00 | 0.02 | 0.10 | 0.26 | 0.63 | 1.20 | 4.38 |

The largest errors are behind the sphere, on the axis. At 8 kHz this point is
25 dB below the front. A whole sphere that pulsates comes out omnidirectional
within 0.3 dB in every octave.

**Measured loudspeakers.** Two sources of the BRAS database, rebuilt from their
makers' data only, then compared with the measured tables
(`BRAS/bras_source_directivity.py`). The error is the RMS over the sphere and
the largest error where the measured level is above -20 dB:

| Octave (Hz) | 125 | 250 | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|---|---|
| Genelec 8020, RMS (dB) | 0.16 | 0.38 | 0.37 | 1.19 | 0.86 | 5.2 | 5.2 |
| Genelec 8020, largest (dB) | 0.21 | 0.53 | 0.86 | 2.2 | 1.5 | 7.2 | 6.6 |
| QSC K8 woofer, RMS (dB) | 0.15 | 0.36 | 1.03 | 1.05 | 2.1 | 11.6 | 19.7 |
| QSC K8 woofer, largest (dB) | 0.20 | 0.53 | 1.53 | 1.71 | 3.2 | 15.1 | 23.2 |

- The Genelec model is a box with rounded edges, a woofer and a dome tweeter
  crossed at 3 kHz. It holds up to the 2 kHz octave. Above, the real tweeter
  sits in a waveguide that narrows its beam: the measured directivity index is
  about 9 dB, the flat dome gives about 5 dB. The measured table is
  omnidirectional below 200 Hz by construction, so the 125 Hz row says little.
- The K8 model is its woofer alone. It holds up to the 1 kHz octave. From
  2 kHz the horn takes over and keeps a constant coverage: the measured
  directivity index stays near 8 to 9.5 dB, while a woofer alone narrows to
  15 to 21 dB.
- In the front half, the rings around the axis spread by up to 1.4 dB for the
  Genelec up to 1 kHz and 4.2 dB at 2 kHz, where its two drivers interfere,
  and by up to 1.9 dB for the K8 up to 1 kHz. This is the asymmetry the
  engine's symmetric table drops.
