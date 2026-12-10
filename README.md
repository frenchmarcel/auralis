<p align="center">
  <img src="figures/logo.svg" alt="Auralis logo" width="112">
</p>

<h1 align="center">Auralis</h1>

<p align="center">
  <a href="https://github.com/frenchmarcel/auralis/actions/workflows/tests.yml"><img src="https://github.com/frenchmarcel/auralis/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/frenchmarcel/auralis/actions/workflows/docs.yml"><img src="https://github.com/frenchmarcel/auralis/actions/workflows/docs.yml/badge.svg" alt="Docs build"></a>
  <a href="https://auralis.readthedocs.io"><img src="https://readthedocs.org/projects/auralis/badge/?version=latest" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT licence"></a>
</p>

Auralis simulates the sound of a room and lets you listen to it. It joins a
wave solver for the low frequencies and ray tracing for the high ones, and it
is checked against real measurements.

**Documentation: [auralis.readthedocs.io](https://auralis.readthedocs.io)**

<p align="center">
  <img src="docs/images/example-paris.jpg" alt="The Auralis web app showing a Paris street in 3D, with its sources" width="900">
</p>

## Features

- **Hybrid engine.** Below a transition frequency, a wave solver (FDTD)
  captures room modes, interference and diffraction. Above it, image sources
  and ray tracing cover the rest of the audible range. A crossover joins the
  two into one impulse response.
- **Listen.** Binaural responses with a measured head, Ambisonics up to order
  5, head tracking, and moving sources with the Doppler effect.
- **Measure.** ISO 3382 parameters in true octave bands (T20, T30, EDT, C50,
  C80, D50, Ts, G), STI, lateral parameters, maps and decay curves.
- **Models.** OBJ, Odeon, DXF, Rhino, IFC and SketchUp files, with a geometry
  check.
- **Materials.** Built-in libraries, porous and perforated absorbers from their
  physical data, and outdoor grounds.
- **Three ways to work.** A Python API, an `auralis` command and a local web
  app.
- **GPU or CPU.** The solvers run on NVIDIA GPUs, on several GPUs for large
  scenes, or on the CPU. Any fallback prints a warning.

## Install

Auralis installs from a clone of the repository. There is no release on PyPI
yet.

```bash
git clone https://github.com/frenchmarcel/auralis.git
cd auralis
pip install -e ".[app]"
auralis info
```

The install builds the native libraries when a C++ compiler is present, and
the GPU library when it finds `nvcc`. `auralis info` shows what it found. See
the [installation guide](https://auralis.readthedocs.io/en/latest/getting-started/installation.html).

## Quick start

**Python:**

```python
import auralis

room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials={
    "floor": "parquet", "ceiling": "acoustic_tile", "walls": "plaster"})
talker = auralis.Source((1.5, 2.5, 1.6), directivity="voice")
listener = auralis.Receiver((5.0, 2.0, 1.2), azimuth_deg=180)

results = auralis.Simulation(room, [talker], [listener], mode="survey").run()
print(results[0].table(["T30", "C50", "STI"]))
results.save("first_room")
```

**Command line:**

```bash
auralis params first_room/S1__R1_omni.wav      # ISO 3382 parameters of any response
auralis materials carpet                       # search the material library
auralis run BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode survey
```

**Web app:**

```bash
auralis app
```

Your browser opens <http://127.0.0.1:8765>. A guided tour starts on the first
visit, and the Meeting room example runs in a few seconds, even without a GPU.

**AI assistants:** `auralis mcp --root FOLDER` lets Claude or another MCP
client build rooms, run simulations and read the results
([setup](https://auralis.readthedocs.io/en/latest/scripting/mcp.html)).

**Tutorials:** the notebooks in [`examples/notebooks/`](examples/notebooks)
run on a CPU in a few minutes (`pip install -e ".[notebooks]"`):

| Notebook | What it shows |
|---|---|
| [01_first_room](examples/notebooks/01_first_room.ipynb) | A room, materials, a run, parameters, plots, listening, save and load |
| [02_bras_seminar_room](examples/notebooks/02_bras_seminar_room.ipynb) | A real room model against its measured reverberation time |
| [03_materials_and_wave_solver](examples/notebooks/03_materials_and_wave_solver.ipynb) | A porous absorber, and the wave solver against the rays at low frequency |
| [04_impulse_response_parameters](examples/notebooks/04_impulse_response_parameters.ipynb) | The parameters of any impulse response |

## Validated on BRAS

Auralis is checked against **BRAS**, the Benchmark for Room Acoustical
Simulation of TU Berlin. Materials come from the BRAS data. They are never
tuned to the measurements.

| Scene | Metric | Result |
|---|---|---|
| CR2, seminar room | Mean error over T30, C50, Ts and level | 1.14 JND, 62 % within 1 JND |
| CR3, chamber music hall | Same | 1.50 JND, 41 % within 1 JND |
| CR4, auditorium | Same | 1.84 JND, 34 % within 1 JND |
| CR1, coupled rooms, door at 30.4° | Same | 2.81 JND, 27 % within 1 JND |
| RS1, reflection from a plane | Transfer-function difference, absorber / diffuser | 0.825 / 0.826 |
| RS7, rows of seats | Insertion loss, third octaves (raw transfer function) | 0.901 (0.770) |
| RS6, a finite body | Same | 0.888 (0.671) |
| RS5, a screen edge | Same | 0.913 (0.642) |

A JND is the smallest audible difference: 5 % for T30, 1 dB for C50 and
level, 10 ms for Ts. The RS results are Pearson correlations with the
measurement from 160 Hz to 2 kHz. The
[validation page](https://auralis.readthedocs.io/en/latest/validation/index.html)
gives every result, the known errors and the commands to reproduce them. Each
scene also has a README next to its harness, for example
[BRAS/CR2/README.md](BRAS/CR2/README.md).

## How it works

![Auralis engine overview: a wave-based FDTD solver and a geometrical-acoustics solver joined by a crossover at the transition frequency](figures/engine_overview.svg)

The wave solver runs on a grid, on one or several GPUs, or on the CPU. The
geometrical solver traces rays on the GPU or with native CPU code. On a single
RTX 2000 Ada (70 W):

- Ray tracer: **×25** faster than the multithreaded CPU engine
  (400 k rays × 200 bounces in 80 ms).
- FDTD: **≈ 2 Gcell/s** sustained. A full 10-pair CR2 run with a 600 Hz
  wave band takes **13 minutes** (an hour on the CPU).

See [how the engine works](https://auralis.readthedocs.io/en/latest/engine/overview.html).

## Documentation

- [Your first simulation in 5 minutes](https://auralis.readthedocs.io/en/latest/getting-started/quickstart.html)
- [The web app](https://auralis.readthedocs.io/en/latest/getting-started/web-app.html)
- [Python API](https://auralis.readthedocs.io/en/latest/scripting/python-api.html)
  and [command line](https://auralis.readthedocs.io/en/latest/scripting/cli.html)
- [Validation](https://auralis.readthedocs.io/en/latest/validation/index.html)

## Licences and credits

The code is under the MIT licence ([LICENSE](LICENSE)). Data has its own
licences:

- **BRAS** (TU Berlin): the room models, materials and positions in `BRAS/`
  are derived from the BRAS database, under CC BY-SA 4.0
  ([BRAS/LICENSE.md](BRAS/LICENSE.md)).
- **FABIAN head** (TU Berlin): CC BY 4.0. It is not in the repository. Renders
  that use it carry its credit.
- **pyroomacoustics** material tables (EPFL-LCAV, from Vorländer's tables):
  MIT.
- **OpenStreetMap** geometry of the Paris street: ODbL, © OpenStreetMap
  contributors.
- **Freesound** recordings and **Poly Haven** models and textures: CC0.
- **Odeon** materials, models and recordings: local research use only, with
  an Odeon licence. They are never in the repository.

See the [data and licences page](https://auralis.readthedocs.io/en/latest/reference/data-licences.html).
