# Simulation settings

## Modes

| Mode | What it does |
|---|---|
| Survey | Geometrical solver only (image sources and rays). Fast. The response length comes from the estimated reverberation time. |
| Default | Hybrid. The wave solver runs below a proposed transition frequency, the geometrical solver above. Needs a closed model or an open scene. |
| Advanced | Full control over every setting below. |

Start with Survey to check your model and your materials. Then use Default or
Advanced for the final results.

```{figure} ../images/settings-tab.jpg
:alt: The Settings tab with the Survey, Default and Advanced modes
:width: 100%

The Settings tab of the BRAS seminar room. The engine suggests a transition
frequency of 451 Hz for this model. The air (here, as measured by BRAS), the
listener head and the speech level for the STI are set here too.
```

## Main settings

| Setting | Default | Meaning |
|---|---|---|
| Transition frequency | automatic | Below it, the wave solver. Above it, the geometrical solver. |
| IR length | automatic | Length of the impulse responses, in seconds |
| Stop decay | automatic | Or ask for a response long enough for every band to decay by this many dB |
| Solvers | both | Both (hybrid), wave solver only, or geometrical only |
| Image source order | 2 | Reflection order of the image sources |
| Rays | 200 000 | Number of rays per source |
| Diffraction | on | Edge diffraction (UTD), one edge per path |
| Conformal correction | on | True wall positions in the wave grid (see {doc}`../engine/wave-solver`) |
| Open scene | off | Declare an object in free field, a street or an outdoor space. Image sources then use spherical-wave reflections (see {doc}`../engine/outdoor-ground`). |
| Temperature, humidity | 20 °C, 50 % | Air absorption and speed of sound |
| Head | Model | The head for binaural output (Model or FABIAN) |
| Ambisonic order | 2 | Order of the Ambisonics responses, 1 to 5 (4 to 36 channels). See below. |
| Speech effort, background noise | normal, none | Used for the STI |
| Size-dependent scattering | on | See {doc}`materials` |

## The transition frequency

In automatic mode, Auralis takes the highest transition frequency that a
compute budget allows, up to 1 kHz. The budget keeps the run time and the
memory reasonable. The transition never goes below the Schroeder frequency of
the room, where the room modes start to overlap.

The grid step of the wave solver is about c / (13.5 fc). Twice the transition
frequency means eight times more cells and twice as many time steps. The
cost grows fast.

## Ambisonic order

The Ambisonics responses feed the exports and head tracking in the Auralizer. You
can choose their order, from 1 to 5. An order N response has (N + 1)² channels.

| Order | Channels | Size against order 2 |
|---|---|---|
| 1 | 4 | 0.4 times |
| 2 | 9 | 1 time (default) |
| 3 | 16 | 1.8 times |
| 4 | 25 | 2.8 times |
| 5 | 36 | 4 times |

A higher order keeps the cues between the ears up to higher frequencies. Head
tracking then sounds closer to the fixed head. It also makes the files larger and
each pair longer to compute. The Run dialog shows the disk space of the results.

The room parameters do not depend on the order. They come from the omni channel,
which is the same at every order. Changing the order marks the results stale.

## Weather

In Advanced mode, an open scene shows a Weather block. Turn on Refraction and give:

- the temperature gradient in K/m. A positive value is an inversion, as on a calm night.
  Sound then bends down to the ground. A negative value bends it up.
- the wind speed at 10 m height, in m/s.
- the azimuth the wind blows towards, in degrees, counterclockwise from +X. Downwind
  sound bends down. Upwind it bends up and leaves a shadow zone near the ground.

Each source and receiver pair then gets curved paths for its direct sound and its ground
reflections. Beyond some distance the parabolic equation gives their low band, and fills
the shadow zone. Each pair needs one flat ground under its source and its receiver, or the
run stops with a message. Facades, screens, receiver grids and animated renders keep
straight paths. See {doc}`../engine/outdoor-weather`.

## Wave solver only

In Advanced mode you can ask for the wave solver alone. The result is the wave
band through the low-pass of the crossover. This is useful for low-frequency
studies and modal analysis.

- Parameters exist only in the octave bands that lie fully below the
  transition frequency. The other bands are empty.
- There is no STI, no J_LF and no overall level, since they need every band.
- The impulse response stops at the transition frequency. It sounds muffled.
- Receiver grids are not available in this mode.

## Run time

Before a run, the app shows an estimate. It is based on measured costs of the
solvers on your machine. It also shows the GPU and host memory of the wave
solver, against what is free. If the wave solver would not fit, the dialog
says why and which transition frequency would fit. Only one run uses the GPU at a time. Other runs wait
in a queue. A run that stops in the middle resumes from the sources it already
finished.

Most of the time of a source and receiver pair is CPU work: the synthesis of
its responses. So the app computes several pairs at once, in separate
processes. The wave solver of the next source runs on the GPU meanwhile. The
results are the same as one pair at a time. A concert with 47 instruments and
2 seats runs about 3 times faster this way. See `AURALIS_PAIR_WORKERS` in
{doc}`../reference/environment`.

The wave solver normally runs once per source, twice for a directive one. With
many sources and few seats, the app runs it once per ear and centre of each
seat instead, by reciprocity, and records every source in the same runs. The
concert of 47 instruments and 2 seats then takes 6 wave runs instead of 82. The
app picks whichever needs fewer runs. See {doc}`../engine/wave-solver`.

## Before a run

The app checks the simulation. It blocks the run if something is wrong, for
example:

- a layer without material,
- no source or no receiver,
- a point inside a wall or too close to a surface,
- the wave solver on a model that is not closed and not declared open.

It also gives warnings that do not block, for example very rigid materials in
the wave band.
