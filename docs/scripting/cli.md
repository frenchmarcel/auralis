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
| `study FILE --vary ...` | Parametric study: run a manifest once per value of one or two parameters |
| `estimate MANIFEST` | Rough run time and size of the wave solver |
| `params IR.wav` | ISO 3382 parameters of an impulse response |
| `auralize IR.wav DRY.wav -o OUT.wav` | Convolve a dry recording with an impulse response |
| `materials [QUERY]` | Search the material library |
| `check MODEL` | Check a model: closure, volume, layers, findings |
| `convert MODEL OUT.obj` | Convert a model to OBJ |
| `generate SHAPE ... -o OUT.obj` | Generate a room: box, inclined walls, L, T, U or polygon plan |
| `app` | Start the local web app |
| `mcp --root FOLDER` | Serve Auralis to an AI assistant (MCP) |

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
| `--gpus auto` or `--gpus 0,1` | The GPUs of the wave solver. `auto` takes the fewest GPUs that hold the run, then more while they make it at least 10 % faster. A list names the GPUs, as `nvidia-smi` numbers them. The default is one GPU, or `AURALIS_FDTD_GPUS` when it is set. |

Before a manifest with the wave solver runs, the command prints one line with
the memory of the wave solver: GPU memory on each GPU, host memory, the number
of grid cells, and what is free. If it does not fit, the line says so and gives
a transition frequency that fits. The results are the same on any number of
GPUs.

```bash
auralis run BRAS/CR3/cr3_dodecahedron_fitted31_dir.json --gpus auto
auralis run BRAS/CR3/cr3_dodecahedron_fitted31_dir.json --gpus 2,3
```

Read the folder back in Python with `auralis.Results.load(folder)`.

## study

```bash
auralis study room.json --vary layer=ceiling:thickness=12.5,25,50,100 --mode survey
auralis study room.json --vary source=S1:x=0.3..1.5/7 --vary receiver=R1:y=1,2,3 -o placement
auralis study study.json
```

It runs the manifest once for every value of the varied parameter, and writes
the study folder: `study.json`, `study.csv` (every variant, receiver and
parameter, with the mean of the receivers) and one results folder per variant.
Then it prints the mean of the receivers for each variant. Two `--vary` make a
grid of every combination. See {doc}`../user-guide/parametric-studies`.

| `--vary` | Varies |
|---|---|
| `layer=NAME:material=a,b,c` | The material of a layer (library names) |
| `layer=NAME:thickness=25,50,100` | The thickness of the layer's porous material, in mm |
| `layer=NAME:sigma=5000,20000` | Its flow resistivity, in Pa s/m² |
| `layer=NAME:scattering=0.1,0.5` | The scattering of the layer |
| `source=NAME:x=1,1.5,2` | One coordinate of a source (also `y`, `z`) |
| `receiver=NAME:positions=1,2,1.2;3,2,1.2` | Full positions of a receiver |
| `transition=250,500,1000` | The transition frequency, in Hz |

A list of numbers can also be a range `START..STOP/N`: N values, both ends
included. The names of the sources and receivers come from the manifest (the
labels of its pairs, like `LS1-MP1`).

| Option | Meaning |
|---|---|
| `-o, --output FOLDER` | The study folder. The default is the file name followed by `_study`. |
| `--mode survey/default/advanced` | Use the settings of this mode of the web app, as `run` |
| `--param NAME` | A parameter of the printed table (repeat it). The default is T30, EDT, C80, D50, G_db and STI. |
| `--plot FILE.png` | Plot the first parameter against the varied value (needs matplotlib) |
| `--wav` | Also write the WAV files of every variant |
| `--no-batch` | Run each position on its own. By default, the positions run as one simulation. |
| `--dry-run` | List the variants and stop |
| `-q, --quiet` | No progress and no table |

A **study file** keeps the same settings in JSON. Each entry of `vary` is the
text of a `--vary`, or an object:

```json
{"manifest": "room.json", "mode": "survey", "name": "ceiling",
 "vary": [{"layer": "ceiling", "thickness": [12.5, 25, 50, 100]},
          {"layer": "ceiling", "sigma": "5000..40000/3"}],
 "parameters": ["T30", "C50"], "output": "ceiling_study"}
```

The materials of a `material` list can also be objects, like
`{"name": "panel", "absorption": [0.4, 0.5, 0.6, 0.6, 0.6, 0.6, 0.6]}`. Read the
folder back in Python with `auralis.StudyResults.load(folder)`.

## estimate

```bash
auralis estimate BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode default
auralis estimate BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode default --gpu yes
```

It prints, as JSON, a rough run time in seconds, the transition frequency and
the memory of the wave solver. `--gpu yes` or `--gpu no` estimates for a GPU or
for the CPU. The default is this machine. The time of the wave solver on a CPU
is the least sure part of the estimate. A summary line of the memory goes to
the error stream, so the JSON stays clean.

On a GPU, `memory.gpu_plan` gives the GPU choice: the count, the reason, and
for each count (1, 2, 4) its memory on each GPU, whether it fits and its wave
time. `--gpus auto` (the default) estimates for the automatic choice, and
`--gpus 0,1` for those GPUs.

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
| `--ifc-space GLOBALID` | IFC only: use the closed shell of this IfcSpace as the room. Give several GlobalIds, separated by commas, to join their spaces into one room. |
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

## generate

```bash
auralis generate box 7 5 3 -o room.obj
auralis generate inclined 7 5 3 --tilt 10 -o leaning.obj
auralis generate inclined 7 5 3 --tilt 5 5 0 0 -o leaning.obj
auralis generate l 10 8 3 --cut 4 3 -o l_room.obj --layers each_wall
auralis generate t 12 9 3.5 --cut 4 5 -o t_room.obj
auralis generate u 12 9 3 --cut 4 5 -o u_room.obj
auralis generate polygon --points "0,0 8,0 10,5 5,8 0,6" --height 3 -o plan.obj
```

It writes a closed room as an OBJ file, in metres with Z up, with one `usemtl`
per layer. Then it prints the volume, the surface and the layers. The floor
corner is at the origin. The normals point into the room.

| Shape | Arguments |
|---|---|
| `box` | `LX LY LZ`: length, width and height in metres |
| `inclined` | `LX LY LZ` (floor size and height) and `--tilt DEG`: one angle for the four walls, or four angles (wall_x0, wall_x1, wall_y0, wall_y1). A positive angle leans the wall out. |
| `l` | `LX LY LZ` and `--cut CUT_X CUT_Y`: the corner at (LX, LY) is cut out |
| `t` | `LX LY LZ` and `--cut CUT_X CUT_Y`: the two corners at y = 0 are cut out. The bar is at y = LY. |
| `u` | `LX LY LZ` and `--cut CUT_X CUT_Y`: a notch, CUT_X wide and CUT_Y deep, is cut out of the middle of the side at y = LY |
| `polygon` | `--points "x,y x,y ..."`, the plan in metres, and `--height LZ` |

| Option | Meaning |
|---|---|
| `-o, --output FILE` | The OBJ file to write |
| `--layers surfaces/single/each_wall` | `surfaces`: floor, ceiling and walls (the default). `single`: one layer, `room`. `each_wall`: floor, ceiling and one layer per wall. |
| `--origin X Y Z` | Move the floor corner to this point |

Bad dimensions, like a cut larger than the room or a plan that crosses itself,
stop the command with a message.

## app

```bash
auralis app
```

It starts the local web app and opens it in your browser. The options after
`app` go to the app launcher: `--port N`, `--no-browser` and `--rebuild`.
`bash webapp/start.sh` still works too.
See {doc}`../getting-started/web-app`.

## mcp

```bash
auralis mcp --root ~/auralis-work
```

It serves Auralis to an AI assistant over the Model Context Protocol. The tools
read and write only inside the folder given by `--root`. See {doc}`mcp`.
