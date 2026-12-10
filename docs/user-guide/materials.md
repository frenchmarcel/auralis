# Materials

A material tells the solvers how a surface absorbs and scatters sound.

## What a material holds

| Value | Meaning |
|---|---|
| Absorption α | The share of energy absorbed, per octave band from 125 Hz to 8 kHz. From 0 to 0.95. |
| α at 63 Hz | Optional. Used only by the wave solver. |
| Scattering s | The share of reflected energy sent in random directions. One value, or one value per octave band. |
| Physical model | Optional. A porous layer, a resonant panel, a stack of layers, a perforated panel or a measured complex impedance. |

Absorption values above 0.95 are clipped to 0.95, the physical limit for
random incidence. The app shows it when this happens.

```{figure} ../images/materials-tab.jpg
:alt: The Materials tab of the BRAS seminar room with five layers
:width: 100%

The Materials tab of the seminar room. Each layer has a material and a
scattering value. Below the list is a statistical estimate of the
reverberation time (Sabine and Eyring).
```

To change a material, select one or more layers and click **Assign**. The
material library opens.

## A material for one surface

A layer often holds several surfaces: the four walls of a room, or each placed
copy of an object. One of them can have its own material, for example the
back wall with an absorber.

1. Click the arrow before a layer name. The list shows its surfaces, largest
   first. Hover a surface to see it in the 3D view. Double-click it to frame
   it.
2. Click the material cell of a surface. It says **layer's** while the surface
   takes the material of its layer.
3. Pick a material in the library and click **Assign**. The library title
   names the surface.

The layer row then shows a badge such as **1 own**. The × at the end of the
surface row gives the surface the layer's material again. The other surfaces
of the layer keep the layer's material. The 3D view still colours the surface
like its layer.

A surface of the room keeps its material for the life of the geometry. A
surface of an object follows the object when you move it, and loses its own
material when you delete the object.

A simulation without surface materials gives exactly the same results as
before.

## Libraries

| Library | Content | Licence |
|---|---|---|
| Auralis presets | Common materials (concrete, plaster, glass, carpet, wood and more), and the seven Nord2000 ground classes (see {doc}`../engine/outdoor-ground`) | MIT |
| pyroomacoustics | Tables from the literature (Vorländer) | MIT |
| Odeon (local) | The Odeon library, with 63 Hz values | Local use with an Odeon licence only |
| BRAS room materials | The surfaces of the BRAS rooms CR1 to CR4, in third octaves, as initial and fitted estimates | CC BY-SA 4.0, credit to BRAS (TU Berlin) |
| My materials | Your own materials | Yours |

Some libraries only show when their data is on disk. The BRAS room materials
come with a source checkout of Auralis (folder `BRAS/materials`). The fitted
estimates were matched by BRAS to the measured reverberation time of their own
room with the Eyring equation. They hold for that room model, not as general
material data. Each BRAS material keeps its third-octave table, and the wave
solver follows it, as in the benchmark.

```{figure} ../images/material-library.jpg
:alt: The material library with the measured plaster of the BRAS seminar room
:width: 100%

The material library, with the measured plaster of the BRAS seminar room. The
panel shows the absorption per octave band, the scattering, the source of the
data and its licence.
```

## Your own materials

You can create a material in several ways:

- **From absorption values.** Type seven α values, and an optional 63 Hz value.
  You can also drag the points of the curve, paste a table, or import a file
  (see below).
- **Porous absorber.** Give the flow resistivity, the thickness and the air
  gap behind it. Auralis uses the Miki model. You can also give a glass wool or
  rock wool density instead of the flow resistivity.
- **Physical model.** Use the models of the engine directly (see below): a
  porous layer with the JCA model, a resonant panel, or a stack of layers.
- **Perforated, slotted or micro-perforated panel.** Give the hole size or the
  slot width, the panel thickness, the open area and the cavity depth.
- **Outdoor ground.** Pick a Nord2000 ground class, a published preset or a
  flow resistivity. You can add a porosity rate for the two-parameter model, a
  roughness class and small bosses on the surface. Each preset shows its
  source. See {doc}`../engine/outdoor-ground`.
- **Measured complex data.** Import a table of normal-incidence impedance or
  reflection factor over frequency.

Your materials have a stable id. Renaming one does not change the simulations
that use it. You can duplicate any material, including library ones, and edit
the copy.

Two of your materials cannot have the same name. Case and extra spaces do not
count. You cannot delete a material that a simulation still uses, on a layer
or on a surface. The message names the simulations. Assign another material
there first.

### Absorption from a file or a drawing

In **From α**, click **Import file** and choose a CSV or text file. The app
reads these layouts:

- One line per band: frequency and α. A third column is read as scattering.
- A row of frequencies, then a row of α values, then an optional row of
  scattering values. This is the layout of the BRAS material files.
- One line of 7 values (125 Hz to 8 kHz), or 8 values with 63 Hz first.

Commas or points work as decimal marks. Header lines are skipped. Values
written in percent are divided by 100, with a note.

The file can give octaves or third octaves. With third octaves, each octave
value is the mean of its three third octaves, as the BRAS benchmark does. The
table must cover the thirds from 100 Hz to 10 kHz. The material keeps the
third-octave table, and the wave solver follows it. **Paste as text** reads
the same layouts.

The chart on the right is an editor. Drag a point up or down to change α in
that band. You can also click a point and use the arrow keys (Shift moves by
0.05). With a third-octave table, you drag the third-octave points and the
dashed line shows the octave values that follow from them.

### Physical models

The **Physical model** tab exposes the models that the engine computes. The
curve of α against frequency updates as you type.

| Model | What you give |
|---|---|
| Porous layer | JCA, Miki or Delany-Bazley. The flow resistivity, the thickness and the air gap. JCA also needs the porosity, the tortuosity and the viscous and thermal lengths. |
| Resonant panel | A limp panel (plasterboard, glazing, wood) over an air cavity. The surface mass, the cavity depth, the quality factor, an optional mounting stiffness and an optional porous fill. The app shows the resonance frequency. |
| Layered stack | Any layers from the room side to a rigid wall: air gaps, porous layers, limp panels and resistive screens. |

Take the parameters from datasheets or measurements of the material. Do not
tune them to make a room match a measurement.

The material stores the model in the format of the engine and sends it
unchanged to the simulation. The wave solver uses its phase and its α. The
geometrical solver uses its random-incidence α per octave band.

## How the two solvers use a material

The two solvers do not need the same data.

**The geometrical solver** uses α and s per octave band. With a physical model
or a measured table, it also uses the complex reflection factor on its image
sources. This gives the right phase for early reflections.

**The wave solver** works in the time domain. It needs a wall filter that
behaves like the material at every frequency, with the right phase.

- If the material has a physical model, Auralis uses it directly.
- If the material has only α values, Auralis looks for a physical model with
  the same α. It tries a porous layer, a resistive screen and a panel. The
  model must stay inside physical limits. If no model fits, Auralis keeps a plain
  fit of α. Hard surfaces (α at most 0.2) keep the plain fit.

In both cases the filter is fitted on the grid itself and checked for
passivity. A passive wall can absorb energy but never create it. Auralis
repairs a filter that is not passive and prints a message when it does.

An α value alone says nothing about the phase. When phase matters (a resonant
panel, a thin absorber), a physical model gives a better wave band.

## Scattering

Scattering sends part of the reflected energy in random directions. It matters
for the late part of the response.

Auralis computes the scattering due to the **size** of each surface by
default. A small surface scatters more at low frequencies than a large one. So
the scattering value of a material should only describe its roughness. Use
about 0.05 for a smooth wall and higher values for rough or structured
surfaces.

## How a material looks in 3D

The realistic 3D view guesses the look of a surface from the name of its
material. If the guess is wrong, select the layers and click **Look…** in the
Materials tab to choose the look by hand. The look is display only. See
{doc}`3d-views`.

## Air

Air absorbs high frequencies over long distances. Auralis computes it from
the temperature and the humidity (ISO 9613-1). The speed of sound also comes
from the temperature, the humidity and the pressure (Cramer formula). Set them
in the simulation settings.
