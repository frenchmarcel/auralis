# Using Auralis from Python

The `auralis` package has two levels:

- The **high-level API**: `Room`, `Material`, `Source`, `Receiver`,
  `Simulation` and `Results`. It runs the same modes as the web app and gives
  the same parameters. This page describes it.
- The **engine**, `auralis.engine`. It gives full control over every setting
  and output. See {doc}`engine-api`.

`import auralis` is light. The engine loads the first time you use a class.

## A first simulation

```python
import auralis

room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials={
    "floor": "parquet", "ceiling": "acoustic_tile", "walls": "plaster"})
talker = auralis.Source((1.5, 2.5, 1.6), name="talker", directivity="voice")
listener = auralis.Receiver((5.0, 2.0, 1.2), name="listener", azimuth_deg=180)

sim = auralis.Simulation(room, [talker], [listener], mode="survey")
results = sim.run()
pair = results["talker", "listener"]
print(pair["T30"])
```

The rest of this page explains each step. The code samples follow each other:
later samples use the names defined earlier.

## Rooms

A `Room` is a triangle mesh. Each triangle belongs to a named **layer**, and
each layer has one material. Coordinates are in metres, with Z up.

**A rectangular room:**

```python
room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials={
    "floor": "parquet", "ceiling": "acoustic_tile", "walls": "plaster"})
print(room.layers)                 # ['floor', 'ceiling', 'walls']
```

With `split_walls=True`, each wall has its own layer: `wall_x0`, `wall_x1`,
`wall_y0` and `wall_y1`. One material name instead of a dict sets every layer.

**A model file:**

```python
room = auralis.Room.from_file("BRAS/CR2/CR2_RIR.obj")
print(room.layers)
print(room.missing_materials)      # every layer, until you set them
```

The layers come from the file: `usemtl` names in an OBJ file, CAD layers in a
DXF or Rhino file, element classes in an IFC file. Other options, like the unit
or the up axis, go to `auralis.io.load_model`. See {doc}`models`.

**A generated room:**

```python
from auralis.io import generate_room

model = generate_room("l", lx=10.0, ly=8.0, lz=3.0, cut_x=4.0, cut_y=3.0)
room = auralis.Room.from_model(model, materials="plaster")
print(room.layers)                 # ['floor', 'ceiling', 'walls']
```

The generator makes a box, a box with inclined walls, an L, T or U plan, or
any extruded polygon. The room is closed and its normals point into the room.
`Room.from_model` takes any `Model`, from a file or from the generator. See
{doc}`models` for the shapes and their parameters.

**An engine manifest:**

```python
room = auralis.Room.from_manifest("BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json")
```

The room keeps the materials of the manifest exactly as they are written. See
{doc}`manifests`.

**Your own mesh:** `auralis.Room(vertices, faces, face_layer, layer_names)`.
`vertices` is an (n, 3) array, `faces` an (m, 3) array of vertex indices and
`face_layer` the layer index of each face.

### Geometry

```python
room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials="plaster")
print(room.volume, room.area)      # 105.0 m3, 142.0 m2
print(room.layer_areas)            # {'floor': 35.0, 'ceiling': 35.0, 'walls': 72.0}
print(room.is_closed, room.bbox)
```

`volume` is `None` when the mesh is not closed. The sound then leaves the
model, which is right for a street or an object in free field.

### Reverberation estimate

```python
rt = room.reverberation_estimate()
print(rt["bands_hz"])
print(rt["sabine"])
print(rt["eyring"])
```

Sabine and Eyring use only the volume, the areas and the absorption. They are
the same estimates as the check of the web app before a run. They assume a
diffuse field. A real room, or a simulation, can differ a lot from them.

## Materials

A layer takes a material in three ways:

```python
room.set_material("floor", "carpet_heavy")                          # a library name
room.set_material("ceiling", auralis.Material.from_library("acoustic_tile"))
room.set_material("walls", auralis.Material(
    absorption=[0.10, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05],
    scattering=0.2, name="painted brick"))
```

`Material(absorption, scattering=0.1, transmission=0.0)` takes seven values,
one per octave band from 125 Hz to 8 kHz, or one value for all bands.
`absorption_63` adds a value at 63 Hz for the wave solver.

A porous absorber can be given by its physical data:

```python
wool = auralis.Material.porous(sigma=10000, thickness_mm=50, air_gap_mm=100)
print(wool.absorption)
```

`sigma` is the flow resistivity in Pa s/m², and the thicknesses are in mm. The
model is Miki by default, or JCA with `model="jca"`. The wave solver uses the
complex impedance of the model, the rays use its absorption.

Library names, licences and the local Odeon library are on
{doc}`materials-library`.

## Sources and receivers

```python
talker = auralis.Source((1.5, 2.5, 1.6), name="talker", directivity="voice",
                        azimuth_deg=0)
speaker = auralis.Source((0.5, 0.5, 2.5), name="speaker", directivity="speaker_2way",
                         forward=(1.0, 1.0, -0.5), gain_db=-3.0)
listener = auralis.Receiver((5.0, 2.0, 1.2), name="listener", azimuth_deg=180)
```

| Argument | Meaning |
|---|---|
| `position` | (x, y, z) in metres |
| `name` | Name in the results. The default is S1, S2 ... and R1, R2 ... |
| `directivity` | `None` or `"omni"`, a preset name or an `auralis.engine.Directivity` |
| `forward` | Front axis of a source, look direction of a receiver |
| `azimuth_deg`, `elevation_deg` | Or the same as angles. Azimuth 0 is +X, 90 is +Y. |
| `gain_db` | Level offset of a source, in dB |
| `spl_1m` | Level of a source at 1 m on its axis, in dB SPL (94 by default). It sets SPL, not G. |
| `head` | Head of a receiver: `"model"`, `"fabian"` (when installed) or the path of a head file |

The directivity presets are `auralis.engine.DIRECTIVITY_NAMES`: omni,
subcardioid, cardioid, supercardioid, hypercardioid, figure8, speaker_2way,
horn and voice.

The default front axis is +X, as in the web app.

## Simulations

```python
sim = auralis.Simulation(room, [talker, speaker], [listener], mode="survey",
                         temperature_c=22.0, humidity_percent=45.0)
```

The three modes are the modes of the web app:

| Mode | What it runs |
|---|---|
| `survey` | The geometrical solver only (image sources and rays). Fast on a CPU. |
| `default` | The wave solver below an automatic transition frequency, the geometrical solver above. The wave solver is much faster on a GPU. |
| `advanced` | Every setting as you give it: `transition_hz`, `ir_length` (s) and the settings below |

Other keywords:

- `pairs=[("talker", "listener")]` runs only these pairs. By default every
  source runs with every receiver.
- `ambisonic_order` (1 to 5, 2 by default) sets the order of the saved
  Ambisonics responses.
- `head` is the default head of the receivers.
- `open_scene` declares an open scene. `None`, the default, decides from the
  mesh: a mesh that is not closed is open.
- The settings of the web app, with the same meaning: `ism_order`, `n_rays`,
  `solvers`, `conformal`, `diffraction`, `rbs_scattering`, `waterhouse`,
  `weather`, `spherical_reflection`, `speech_effort`, `background_noise`,
  `sti_mode` and `stop_decay_db`. See {doc}`../user-guide/simulation-settings`. As in the app,
  some of them apply in the advanced mode only. Auralis prints a warning when
  it ignores one.
- Any field of `auralis.engine.BakeConfig`, for example `seed=7`. It overrides
  what the mode chose. `engine={"n_rays": 5000}` always wins, even over a
  setting of the mode.

```python
fast = auralis.Simulation(room, [talker], [listener], mode="survey",
                          engine={"n_rays": 20000}, seed=7)
```

### Estimate, then run

```python
print(sim.estimate())
results = sim.run()
```

`estimate` returns a rough run time in seconds (`total_s`, `pairs_s`,
`wave_s`), the transition frequency and the memory of the wave solver. It is
fast, but rough: the time of the wave solver on a CPU is the least sure.
`estimate(gpus=2)` gives the memory and time on 2 GPUs, and the default
`gpus="auto"` the automatic choice, in `memory["gpu_plan"]`. To split a run
over several GPUs, set `AURALIS_FDTD_GPUS` (for example `0,1`) before the run,
or use `auralis run --gpus` (see {doc}`cli`).

`run(progress=True)` prints the stages. `progress=False` is quiet, and a
function receives `(fraction, stage)`. Without a usable GPU, Auralis says so
and runs on the CPU.

### From a manifest or from the web app

```python
sim = auralis.Simulation.from_manifest(
    "BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json", mode="survey")
print(sim.sources, sim.receivers)
```

Without `mode`, the engine settings of the manifest run as they are. This is
the rule of the BRAS benchmark. With a mode, the settings of that mode run,
with the air of the manifest. Pair labels like `LS1-MP1` give the names of the
sources and receivers. This manifest has 10 pairs: 2 sources and 5 receivers.

`Simulation.from_app(simulation_id)` reads a simulation of the web app from its
project store. It runs the same manifest, sources, receivers and settings as
the app. It needs a clone of the repository, which holds the `webapp` package.

## Results

```python
pair = results["talker", "listener"]     # by names, or results[0]
for p in results:
    print(p.source, p.receiver, p["T30"])
```

A `PairResult` holds:

| Attribute | Content |
|---|---|
| `ir` | Binaural impulse response, shape (n, 2), left and right ear |
| `omni` | Omnidirectional response (n,), the Ambisonics W channel. The parameters are measured on it. |
| `ambisonic` | Ambisonics response (n, channels), ACN and SN3D |
| `fs` | Sample rate in Hz |
| `parameters` | The parameters as a dict, also available as `pair["T30"]` |
| `solver_omni` | `{"geo": ..., "wave": ...}`, the omni response of each solver before the crossover (hybrid runs only) |
| `transition_hz` | The transition frequency of a hybrid run |

### Parameters

Per-octave parameters have seven values, 125 Hz to 8 kHz. A value is `None`
where it is not defined.

| Key | Meaning | Unit |
|---|---|---|
| `T20`, `T30`, `EDT` | Reverberation times | s |
| `C50`, `C80` | Clarity | dB |
| `D50` | Definition | 0 to 1 |
| `Ts_ms` | Centre time | ms |
| `G_db` | Strength | dB |
| `SPL_db` | Sound pressure level, from `spl_1m` | dB |
| `JLF`, `LJ_db` | Lateral energy fraction, late lateral level | 0 to 1, dB |
| `decay_range_db` | Decay reached at the end of the response | dB |
| `STI` | Speech transmission index, one value | 0 to 1 |
| `STI_band` | Qualification band of the STI (IEC 60268-16), `"A+"` to `"U"` | text |
| `SPL_dbz`, `SPL_dba`, `SPL_dbc` | Overall levels, one value each | dB |

They are measured as in the web app: on the omni response, in true octave
bands (ISO 3382). In a hybrid run, the 63 Hz band comes from the wave solver.

### Tables, plots and files

```python
print(pair.table(["T30", "EDT", "C80"]))   # pandas DataFrame, or a list of dicts
print(results.table(["T30"]))              # every pair
pair.plot("T30")                           # needs matplotlib
pair.plot("decay")                         # Schroeder curves per octave
pair.plot("ir")                            # the omni response in dB
results.plot("C80")
```

`table` returns a pandas DataFrame when pandas is installed, else a list of
dicts. `plot` returns the matplotlib axes.

```python
results.save("my_results")                    # results.json, parameters.csv, WAV files
again = auralis.Results.load("my_results")
pair.save_wav("listener.wav")                 # binaural, 32-bit float
pair.save_wav("listener_omni.wav", which="omni")
```

The WAV files keep the level of the engine, so the levels of two pairs can be
compared. `Results.from_app(simulation_id)` reads the finished run of a web app
simulation.

### Listen

```python
from auralis.engine import make_test_signal

dry = make_test_signal(pair.fs, "speechish", duration=4.0)
wet = pair.auralize(dry, path="talker_at_listener.wav")
```

`auralize` takes a dry mono signal, as an array or a WAV path. A recording at
another sample rate is resampled. The result is normalized to a peak of 0.9.
With `which="omni"` or `which="ambisonic"` it uses the other responses.

## Parametric studies

`Simulation.sweep` runs a simulation once per value of one parameter, or of
two (a grid), and returns a `StudyResults`:

```python
from auralis import Vary

study = sim.sweep(Vary.receiver_position("listener", x=[3.0, 4.0, 5.0, 6.0]))
print(study.values("C80"))                 # one row per variant, one column per octave
study.plot("C80")
```

Variants that only move sources or receivers run as one simulation. The
others reuse the cached edges and wave-solver grids. See
{doc}`../user-guide/parametric-studies`.

## Any impulse response

`auralis.parameters` measures any impulse response, simulated or measured, with
the same code:

```python
p = auralis.parameters("BRAS/CR2/reference_run/LS1-MP1_sim.wav")
print(p["T30"], p["C50"])
```

It takes a WAV path, or an array with its sample rate:
`auralis.parameters(ir, fs)`. For a file with four or more channels, it measures
channel 0 (the W channel of Ambisonics). For a stereo file, it measures the mean
of the two channels and says so. Use `channel=` to choose one.

`auralis.auralize(ir, dry, fs=None)` convolves any impulse response with a dry
recording.

## Check the installation

```python
info = auralis.info()
print(info["version"], info["native"]["available"], info["cuda"]["gpu_available"])
```

`auralis.info()` lists the native libraries, the GPUs and the optional parts.
Set the environment variable `AURALIS_GPU=0` to force the CPU.

## Tutorials

The notebooks in `examples/notebooks/` show the API on complete cases. They are
also in these pages: {doc}`../tutorials/01_first_room`,
{doc}`../tutorials/02_bras_seminar_room`,
{doc}`../tutorials/03_materials_and_wave_solver` and
{doc}`../tutorials/04_impulse_response_parameters`.
