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

Auralis simulates how a room or an outdoor scene sounds, and lets you listen
to it. A wave solver handles the low frequencies and ray tracing the high ones.
The results are checked against real measurements.

**Documentation: [auralis.readthedocs.io](https://auralis.readthedocs.io)**

https://github.com/user-attachments/assets/4221f0a3-0ed5-4bc7-96c5-0cf7b4e9dc60

*Mozart, Symphony No. 40, in the Musikverein, Vienna, rendered by Auralis in binaural: listen with headphones.
Model and anechoic orchestra recordings: Odeon A/S (recordings from the Technical University of Denmark).*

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

The tutorial notebooks in [`examples/notebooks/`](examples/notebooks) run on a
CPU in a few minutes.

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
