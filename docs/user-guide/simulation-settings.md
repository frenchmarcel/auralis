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
| Speech level, speech effort, background noise | talker, normal, none | Used for the STI. See {doc}`results` |
| Size-dependent scattering | on | See {doc}`materials` |

## The transition frequency

In automatic mode, Auralis takes the highest transition frequency that a
compute budget allows, up to 1 kHz. The budget keeps the run time and the
memory reasonable. In a room, the transition never goes below the Schroeder
frequency, where the room modes start to overlap.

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

The acoustic parameters do not depend on the order. They come from the omni channel,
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
says why and which transition frequency would fit. Only one run uses the GPU
at a time. Other runs wait in a queue. A run that stops in the middle resumes from the sources it already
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

### Memory and refused runs

The memory comes from the model alone, before any grid is built. It counts the
bytes each air cell and each wall face takes on the GPU and on the host, as
measured on real runs. It is within about 10 % of the measured peaks. For an
open scene it counts the whole box as air, so it can be too high.

What happens when the wave solver does not fit:

- With an automatic transition, the run starts. The engine lowers the
  transition to the largest one that fits, and says so in the log.
- With a fixed transition (Advanced mode), the run is refused. The dialog
  explains why and what to do: lower the transition frequency (it gives a value
  that fits), use a GPU with more memory, or use more GPUs.
- **Run anyway** starts it all the same. The engine checks again on the real
  grid. If the grid really does not fit, the wave band is skipped, loudly, and
  the pairs use the geometrical solver only.

The free memory is read with `nvidia-smi` and from the system. The app never
opens a GPU itself to find it.

### Several GPUs

On a machine with several GPUs, the wave solver can split its grid over 2 or 4
of them. The result is the same, bit for bit, as on one GPU. The app chooses
the count in two steps:

1. First by memory: the fewest GPUs that hold the run.
2. Then by time: it takes the next count (2, then 4) while it saves at least
   10 % of the wave solver time, and at least 5 seconds.

It uses the GPUs with the most free memory. The **GPUs** row of the run dialog
shows the choice and the reason. You can pick 1, 2 or 4 instead. The estimate
and the memory follow your choice.

A split costs some time at every step, to exchange the edges of the slabs. It
pays off only on large grids. Measured on B200 GPUs, the solver time of one
wave run:

| Air cells | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| 1.2 million | 0.7 s | 1.3 s | 2.3 s |
| 9.9 million | 5.6 s | 4.5 s | 3.8 s |
| 81 million | 77 s | 41 s | 23 s |
| 159 million | 184 s | 96 s | 50 s |

So a small room stays on one GPU. A concert hall at a high transition, or a
street, takes 2 or 4. When `AURALIS_FDTD_GPUS` is set for the server, it fixes
the GPUs and the app does not choose (see {doc}`../reference/environment`).

## Before a run

The app checks the simulation. It blocks the run if something is wrong, for
example:

- a layer without material,
- no source or no receiver,
- a point inside a wall or too close to a surface,
- the wave solver on a model that is not closed and not declared open.

It also gives warnings that do not block, for example very rigid materials in
the wave band.
