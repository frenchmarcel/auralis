# Command line

The `auralis` command runs the common tasks without writing Python. The
install (see {doc}`../getting-started/installation`) puts it on your `PATH`.
`python3 -m auralis` runs the same program.

```bash
auralis --help
auralis COMMAND --help
```

| Command | What it does |
|---|---|
| `info` | Version, native libraries and GPUs |
| `run MANIFEST` | Run every pair of a manifest |
| `estimate MANIFEST` | Rough run time and size of the wave solver |
| `params IR.wav` | ISO 3382 parameters of an impulse response |
| `auralize IR.wav DRY.wav -o OUT.wav` | Convolve a dry recording with an impulse response |
| `materials [QUERY]` | Search the material library |
| `check MODEL` | Check a model: closure, volume, layers, findings |
| `convert MODEL OUT.obj` | Convert a model to OBJ |
| `app` | Start the local web app |

## info

```bash
auralis info
auralis info --json
```

It prints the version of Auralis, Python and NumPy, the native CPU library and
its version, the CUDA library, whether a GPU answers, and which optional parts
are installed. Without the native CPU library, Auralis still works in pure
Python, but slowly.

## run

```bash
auralis run BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode survey -o cr2_survey
```

It runs every pair of the manifest (see {doc}`manifests`) and writes the
results folder: `results.json`, `parameters.csv` and the WAV files of the
responses. Then it prints a table of T30, EDT, C80, D50 and G.

| Option | Meaning |
|---|---|
| `-o, --output FOLDER` | The results folder. The default is the manifest name followed by `_results`. |
| `--mode survey/default/advanced` | Use the settings of this mode of the web app, with the air of the manifest. Without it, the engine settings of the manifest run as they are. |
| `--no-wav` | Write the parameters only |
| `-q, --quiet` | No progress and no table |

Read the folder back in Python with `auralis.Results.load(folder)`.

## estimate

```bash
auralis estimate BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode default
auralis estimate BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode default --gpu yes
```

It prints, as JSON, a rough run time in seconds, the transition frequency and
the memory of the wave solver. `--gpu yes` or `--gpu no` estimates for a GPU or
for the CPU. The default is this machine. The time of the wave solver on a CPU
is the least sure part of the estimate.

## params

```bash
auralis params BRAS/CR2/reference_run/LS1-MP1_sim.wav
auralis params room_ir.wav --csv room_ir_parameters.csv
```

It measures T20, T30, EDT, C50, C80, D50, Ts and the decay range per octave
band, from 125 Hz to 8 kHz. It uses the same code as the web app, so a
measured response and a simulated one are read the same way.

| Option | Meaning |
|---|---|
| `--channel N` | The channel to measure. By default: channel 0 (W) of a file with four or more channels, the mean of a stereo file. |
| `--csv FILE` | Write a CSV file |
| `--json` | Print JSON |

## auralize

```bash
auralis auralize first_room/S1__R1.wav my_dry_voice.wav -o voice_in_room.wav
```

It convolves a dry mono recording with an impulse response and writes a 32-bit
WAV file. A binaural response gives a binaural file, for headphones. A
recording at another sample rate is resampled. The result has a peak of 0.9,
unless you pass `--no-normalize`.

## materials

```bash
auralis materials
auralis materials "glass window"
auralis materials carpet --json
```

It lists the materials whose name or description contains every word of the
query, with their seven absorption values (125 Hz to 8 kHz) and their
scattering. See {doc}`materials-library`.

## check

```bash
auralis check BRAS/CR2/CR2_RIR.obj
auralis check hall.ifc --json
auralis check hall.dxf --unit mm --up y --transition-hz 500
```

It prints the geometry check of the web app: closure, volume, surface, the
area of each layer, and the open edges, overlapping faces and small gaps. It
exits with status 0 when the model is closed and 1 when it is not.

| Option | Meaning |
|---|---|
| `--unit m/cm/mm` | Unit of the coordinates in the file (default m) |
| `--up z/y` | Up axis of the file (default z). A Y-up model is turned to Z-up. |
| `--transition-hz F` | Judge short edges and small gaps against a quarter wavelength at this frequency |
| `--ifc-space GLOBALID` | IFC only: use the closed shell of this IfcSpace as the room |
| `--ifc-exclude CLASSES` | IFC only: classes to leave out, separated by commas |
| `--json` | Print the full report as JSON |

See {doc}`models` for the formats.

## convert

```bash
auralis convert hall.dxf hall.obj --unit mm --up y
```

It writes an OBJ file in metres with Z up, with one `usemtl` per layer. It
takes the same `--unit`, `--up`, `--ifc-space` and `--ifc-exclude` options as
`check`.

## app

```bash
auralis app
```

It starts the local web app and opens it in your browser. The options after
`app` go to the app launcher: `--port N`, `--no-browser` and `--rebuild`.
`bash webapp/start.sh` still works too.
See {doc}`../getting-started/web-app`.
