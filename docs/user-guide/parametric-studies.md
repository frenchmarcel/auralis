# Parametric studies

A parametric study runs one simulation many times. Each time, one parameter
takes another value. You then see how a room parameter, like T30 or C50,
changes with it. Two parameters make a grid: every value of the first with
every value of the second.

Typical questions:

- Where should a loudspeaker stand in a small room?
- How thick should the absorber on the ceiling be?
- Which of three wall finishes gives the best clarity?
- How does the result change with the transition frequency?

## What can vary

| Parameter | Values |
|---|---|
| Material of a layer | A list of materials |
| Thickness of a porous layer | Thicknesses in mm |
| Flow resistivity of a porous layer | Values in Pa s/m² |
| Scattering of a layer | Values from 0 to 1 |
| Position of a source or a receiver | One coordinate (x, y or z), or a list of positions along a line |
| Transition frequency | Values in Hz (Advanced mode with the wave solver) |

The thickness and the flow resistivity need a layer with a porous material.
Create one in the material library (New material, Porous), give it to the
layer, then vary it. The thickness and the flow resistivity of the same layer
can make a grid together.

A source or receiver that moves along a trajectory cannot vary its position.

## In the web app

In the editor, open the menu of the simulation (the three dots next to its
name) and choose **Parametric study…**.

1. Choose what to vary, then the layer, the source or the receiver.
2. Give the values. Type numbers separated by commas, like `25, 50, 100`, or
   a range, like `25..200/5`. A range gives N values from the first to the
   last, both included. For materials, tick them in the list.
3. Click **+ Second parameter (grid)** to vary a second parameter.
4. Click **Create and run**.

Each value makes a copy of the simulation, called a variant. The variants
appear in the project like any other simulation. They run in the queue, one
after the other. Auralis checks every variant before it creates any. If one
variant cannot run, for example because a receiver leaves the room, nothing
is created and the dialog says why.

The study page opens. It shows the chosen parameter against the varied value,
with one line per octave band. For a grid, the x axis is one parameter and
each line is a value of the other, at one band. **Swap axes** exchanges them.
Choose one receiver, or the mean of all receivers. The mean is arithmetic for
times, ratios and STI, and energetic for levels (G, SPL, L_J), as in the
comparison cards of the results page.

**Compare in Results** opens the results page with one comparison card per
variant. There you get the report, the decay curves and the frequency
responses of all variants. When the simulation has receiver grids, every
variant has its own maps. Open **Grid maps**, choose a variant, and compare it
with another one in the difference map.

**Run missing** queues the variants that have no up-to-date results, for
example after you edit one. The menu next to it deletes the study, with or
without its simulations.

## In Python

```python
import auralis
from auralis import Vary

room = auralis.Room.shoebox((8.0, 5.0, 3.0), materials={
    "floor": "carpet_thin", "walls": "plaster",
    "ceiling": auralis.Material.porous(sigma=15000, thickness_mm=25)})
sim = auralis.Simulation(room, [auralis.Source((1.5, 2.5, 1.2), directivity="voice")],
                         [auralis.Receiver((5.0, 3.4, 1.2))], mode="survey")

study = sim.sweep(Vary.thickness("ceiling", [12.5, 25, 50, 100, 200]))
print(study.table(["T30"], receivers="mean"))
study.plot("T30")
study.save("ceiling_study")
```

`Vary` has one constructor per parameter:

| Constructor | Varies |
|---|---|
| `Vary.material(layer, [materials])` | The material of a layer: `Material` objects or library names |
| `Vary.thickness(layer, [mm])` | The thickness of the layer's porous material |
| `Vary.flow_resistivity(layer, [sigma])` | Its flow resistivity, in Pa s/m² |
| `Vary.scattering(layer, [values])` | The scattering of a layer, one value or 7 per value |
| `Vary.source_position(name, x=[...])` | One coordinate of a source (or `y=`, `z=`) |
| `Vary.source_position(name, positions=[...])` | Full positions of a source |
| `Vary.receiver_position(name, ...)` | The same for a receiver |
| `Vary.transition([Hz])` | The transition frequency (advanced mode with the wave solver) |

`auralis.study.line(start, end, n)` and `auralis.study.grid(origin, u, v, nu,
nv)` make lists of positions. Two `Vary` make a grid:
`sim.sweep(Vary.thickness(...), Vary.flow_resistivity(...))`.
`auralis.Study(sim, [vary, ...])` gives the same study, with
`study.variants`, `study.variant_simulation(index)` and `study.estimate()`
before you run it.

The result is a `StudyResults`:

| Method | Gives |
|---|---|
| `values("T30", receiver="mean")` | An array: one row per variant, one column per octave (or one value for STI) |
| `parameters(k)` | The parameters of variant k (a receiver, or the mean) |
| `table(params, receivers="all")` | One row per variant, source, receiver and parameter, with the mean of the receivers |
| `plot("C50")` | The parameter against the varied value (needs matplotlib) |
| `results[k]` | The full `Results` of variant k, with its impulse responses |
| `save(folder)`, `StudyResults.load(folder)` | `study.json`, `study.csv` and one results folder per variant |

### What is reused between variants

Variants share the geometry, so Auralis computes some things only once:

- The edges and surface sizes of the geometrical solver are cached, for every
  kind of study.
- In a run with the wave solver, the voxel grid, the conformal corrections and
  the free-field calibration are reused when the cell size does not change.
  That is every study except one of the transition frequency.
- When only positions change, all variants run as **one** simulation with
  every position. The geometrical solver then runs each pair once, as before,
  but the wave solver runs once per source for all receivers, or once per
  receiver by reciprocity, instead of once per variant. Pass
  `batch_positions=False` to run each variant on its own. In survey mode, the
  results are identical either way.

`study.reuse` and the last line printed by the run report the number of runs
and the cache hits, for example
`study: 7 variants in 1 run (positions batched); reused: edges and surface
sizes 40 of 42`.

## On the command line

```bash
auralis study room.json --vary layer=ceiling:thickness=12.5,25,50,100,200 --mode survey
auralis study room.json --vary source=S1:x=0.3..1.5/7 --vary receiver=R1:y=1,2,3
auralis study room.json --vary layer=walls:material=plaster,brick,wood_panel --dry-run
```

See {doc}`../scripting/cli` for every option, and the study file, which keeps
the same settings in a JSON file.

## Example: a loudspeaker in a small room

A listening room of 5.0 × 4.0 × 2.7 m has a carpet, an absorbing ceiling and a
heavy curtain on the back wall. The loudspeaker (`speaker_2way`) faces the
seats. It moves from 0.3 m to 1.5 m from the front wall, in seven steps.
Three seats are on the centre line. The study runs in survey mode.

```{figure} ../figures/parametric/placement.png
:alt: C50 at the middle seat and G at 1 kHz at three seats, against the distance of the loudspeaker from the front wall
:width: 100%

Left: C50 at the middle seat, per octave band. Right: G at 1 kHz at the three
seats.
```

The seven positions ran as one simulation in 19 s on 24 CPU cores. G rises by
0.8 to 1.7 dB because the loudspeaker comes closer to the seats. C50 changes by
up to 4 dB between neighbouring positions in some bands: the early
reflections of the front wall and the side walls arrive at other times.

Survey mode does not show the effect that usually decides this placement: the
interference of the loudspeaker with its own reflection from the front wall,
which makes a dip in the bass. It is a wave effect. Run the same study in the
Default mode, so that the wave solver covers the bass, preferably on a GPU.

## Example: absorber thickness in a meeting room

A meeting room of 8.0 × 5.0 × 3.0 m has plaster walls and a thin carpet. The
ceiling is a porous absorber (Miki model). The study varies its thickness from
12.5 to 200 mm and its flow resistivity (5000, 15 000 and 40 000 Pa s/m²): a
grid of 15 variants. The talker has the `voice` directivity. Three seats are
around the table. The study runs in survey mode.

```{figure} ../figures/parametric/absorber.png
:alt: T30 against the ceiling absorber thickness, per band, and at 250 Hz for three flow resistivities
:width: 100%

Left: T30, mean of the three seats, per octave band, at 15 000 Pa s/m². Right:
T30 at 250 Hz for the three flow resistivities.
```

A thin absorber only works at high frequencies. At 12.5 mm, T30 is 1.4 s at
125 and 250 Hz, and 0.4 to 0.6 s above 2 kHz. The bass needs thickness: at
100 mm T30 is 0.4 to 0.6 s in every band. From 100 mm on, the flow resistivity
matters little. Above 1 kHz, T30 stays near 0.5 s once the ceiling absorbs most of the
sound: the rest of the decay is the sound that travels between the hard walls
and the carpet. The small steps of a few hundredths of a second in that range
are the spread of the estimate, not an effect of the thickness.

The 15 variants took 131 s on 24 CPU cores. The edges and surface sizes were
computed once, then reused 88 times.

## Regenerate the figures

```bash
python tools/parametric_examples.py --out parametric_out
```

It runs both studies in survey mode, saves them in `parametric_out/`, and
draws the figures into `docs/figures/parametric/`. With `--no-plot` it only
computes, and `--plot-only` draws from a saved folder (it needs matplotlib).
