# Sources and receivers

## Sources

A source has a position, a direction and a sound power.

| Setting | Meaning |
|---|---|
| Position | x, y, z in metres |
| Azimuth, elevation | The direction the source faces. Azimuth turns from +X towards +Y. Elevation goes from -90 (down) to +90 (up). |
| Directivity | How the level changes with the angle from the front axis |
| Gain | A level change in dB |
| EQ | Optional gains per octave band, within ±24 dB |

By default a source gives 94 dB at 1 m in every direction. Gains and the
directivity change this level. Some imported directivities carry their own
level at 1 m.

```{figure} ../images/sources-bras.jpg
:alt: The Sources tab of the BRAS chamber music hall, with two dodecahedron positions
:width: 100%

The BRAS chamber music hall (CR3). The dodecahedron of the measurements is a
built-in directivity. It stands at the two measured positions, LS1 and LS2,
and faces up, as in the measurements.
```

### Directivities

| Kind | Where it comes from |
|---|---|
| Presets | Built into Auralis (omni, loudspeakers, voice and more) |
| Measured (BRAS) | The three sources of the BRAS measurements: the Genelec 8020, the ITA dodecahedron and the QSC K8. They ship with Auralis. |
| Imported | Your files: JSON tables, CSV tables or AES69 SOFA files |
| Odeon (local) | The instrument, singer and talker patterns of a local Odeon installation |
| Computed | A JSON table computed from a loudspeaker's cabinet and drivers, imported like any JSON table (see [Directivity from a loudspeaker's geometry](../engine/directivity-from-geometry.md)) |

Auralis treats a directivity as symmetric around the front axis. It uses the
level per octave band as a function of the angle from that axis.

The measured BRAS sources come from BRAS, a Benchmark for Room Acoustical
Simulation (TU Berlin). They are under the CC BY-SA 4.0 licence. Keep the
credit when you share them. The library shows it. The ITA dodecahedron table
also holds the spectrum the dodecahedron radiates. Its 0 dB is the mean over
the sphere at 1 kHz, not the level on the axis.

### The directivity library

Open it with **Directivity library…** at the end of a source's directivity
list, or with **Directivities** on the home page.

- **Search.** Type in the search box. It looks in the name, the maker, the
  kind and the file name. Every word must match.
- **Filters.** Choose a kind: loudspeaker, voice, instrument, dodecahedron,
  generic pattern or other. Choose an octave band to keep only the tables that
  are valid there. Some computed tables are valid up to 1 kHz only.
- **Polar and 3D balloon.** **Polar** draws the level against the angle, one
  curve per octave band. **3D balloon** draws the pattern in 3D. Drag to turn
  it. The slider sets the frequency. Between two octave bands, the level is
  interpolated. The red arrow is the front axis. The radius and the colour give
  the level below the maximum, over a range of 20, 30 or 40 dB.
- **Import.** Choose a file, a name, and optionally a kind and a maker. Without
  a kind, the app guesses it from the name.

### Level at a listener

You can set a source, a group or a selection so that it gives a target level
at a receiver, for example 65 dB(A) at a seat, instead of a level at 1 m.

1. Run the simulation once. The gain comes from its results.
2. Choose **Level at a listener…** in the menu of a source or of a group, or
   **Level…** in the bar of a selection.
3. Choose the receiver, the target and the weighting: dB(A), dB(C) or dB(Z).
4. Press **Compute**, check the new gains, and press **Apply the gains**.

Several sources keep their balance: they all get the same gain change. Their
levels add in energy. Levels scale exactly with the gain, so the next run
gives the target. Applying the gains makes the results stale, as any gain
change does. Run the simulation again to see the new levels.

In the wave band, a directive source is a monopole plus a dipole. This gives
the right pattern to first order with the right power in each octave band.
A source that is almost omnidirectional at low frequencies stays a single
monopole.

### Source EQ

The EQ is a filter on the source signal. It changes the SPL in each band. It
does not change G, which is normalised by the source's own power. T30, C50 and
the other parameters are computed on the filtered response.

### A vibrating layer

A source can be a **whole layer that vibrates**, instead of a point. Use it
for a panel, a flush-mounted loudspeaker or a source glued to a wall. The
whole layer moves with one normal velocity. Its total volume velocity is the
one of the standard point source.

This source exists only in the wave band. Use it with the Advanced mode and
the wave solver only, in a closed room. The point you place then only marks
the air of the room.

## Receivers

A receiver has a position and a direction. The direction is where the
listener looks. It matters for binaural results and for J_LF.

### Heads

The settings choose the head used for binaural output:

- **Model**: a simple spherical head without ears.
- **FABIAN**: a measured head and torso from TU Berlin (CC BY 4.0). It is the
  head used for the BRAS binaural measurements.

## Receiver grids

A receiver grid gives maps of parameters over an area.

- A **surface grid** puts points on a layer, for example the audience, at a
  height above it.
- A **plane grid** is a free rectangle, for example a desk plane.

The spacing goes from 0.1 m to 20 m, with at most 2500 points per grid. Grids
use the geometrical solver. When the wave solver runs, G and SPL in the low
bands come from the wave band at every point.

## Trajectories

Sources and receivers can move. Draw a path in the 3D view or type its points
with their times. A path has an orientation mode. The object can face where it
goes, keep a fixed direction, or look at a target.

Trajectories are used by animated renders. See {doc}`listening`.

## Groups and batch tools

You can group sources or receivers, give a group a colour, and select it at
once. Batch tools help with large setups:

- **Multiply**: copy points with a step in x, y or z.
- **Offset from a surface**: click on surfaces to place points at a distance
  from them. See below.
- **Corner**: place a point at a distance from several surfaces at once. See
  below.
- **Move**: move one point or several points together. See below.
- **Import**: read positions from a table. See below.
- **Ensembles**: place an orchestra or a band, one source per player, each with
  the directivity of its instrument.

Ctrl-click or Shift-click rows to select several points. The 3D view shows
them all. Drag the gizmo of one of them to move them all together.

**Order.** Drag the ⠿ handle of a row to move it up or down in the list. With
several rows selected, drag one of them to move them all. A row stays inside
its group. Alt+↑ and Alt+↓ move the selected row by one. The order does not
change the results.

## Placement

### Offset from a surface

Press **From surface…**, set the offset, and press **Pick surfaces**. Each
click on a room surface adds a point. The direction can be:

- **Normal**: along the normal of the surface. In a closed room, the point
  goes inside.
- **Up** or **Down**: straight up or down from the clicked point. Use it for a
  height above a floor.
- **Custom**: a free direction, given by an azimuth and an elevation.

### Corner: offset from several surfaces

Press **Corner…** and click up to three room surfaces. Then set the distance
from each one in the panel. For example, click two walls and the floor, and
type 0.5 m, 0.5 m and 1.2 m. The point is then 0.5 m from each wall and
1.2 m above the floor. A faint marker shows it in the 3D view.

- **Add a source** (or receiver) creates the point.
- **Move "name" here** moves the selected point to these offsets.

With one or two surfaces, many points fit. The app takes the one nearest to
the clicks, or nearest to the selected point. For example, two walls keep the
height of the selected point. Two surfaces must not be parallel. Three
surfaces must make a corner.

### Move by a step or along a direction

**Move…** in the bar of a selection, **Move by…** in the menu of a row, and
**Move members by…** in the menu of a group open the same panel:

- **By X/Y/Z**: a step in metres.
- **Along a direction**: a distance along an azimuth and an elevation.
- **Towards a point**: a distance towards another source or receiver. A
  negative distance moves away from it. Several points move along the line
  from their centre, so they keep their layout.

A moving point keeps the shape and the times of its trajectory.

## Right-click menus

Right-click in the editor for the common actions:

- **A row of the Sources or Receivers list**: the actions of the row menu,
  such as move, duplicate, group and delete.
- **A source or a receiver in the 3D view**: edit, duplicate, frame and
  delete.
- **A layer, in the 3D view or in the Materials list**: assign a material,
  select, hide, isolate, show all layers, frame, and choose its surface
  colour. When the layer is part of a selection, the action covers the whole
  selection.

The surface colour only changes the display. The browser keeps it for this
model. Choose **Default** to go back to the usual colour. The plain looks
show the colour fully. The realistic look only tints its texture with it. The
α colouring replaces it while it is on.

A right-drag in the 3D view still pans the view. The menu opens only when the
pointer did not move.

## Import: read positions from a table

The **Import…** button of the Sources or Receivers tab opens a dialog. Paste a
table into its text box, press **Load file…**, or drop a file on the text box.
The app reads `.txt`, `.csv` and `.tsv` files. It does not read spreadsheets.
Save the sheet as CSV first.

```{figure} ../images/points-import.png
:alt: The dialog that imports receivers from a table, with four seats in two groups
:width: 100%

Four receivers pasted into the import dialog of the Meeting room. The header
line names the columns, and the group column puts the seats in two groups.
```

Each line is one point. Without a header, a line is `x, y, z` and may end with
a name, as in `2.0, 3.5, 1.5, Stage left`. The name may also come first, as in
`Stage left, 2.0, 3.5, 1.5`.

The first line may be a header, for example:

```text
x,y,z,name,group
2.0,3.0,1.2,Row A seat 1,Row A
4.0,3.0,1.2,Row A seat 2,Row A
2.0,5.0,1.4,Row B seat 1,Row B
```

When the header names the `x`, `y` and `z` columns, the app reads the columns
by name, in any order. Other columns are ignored. A header that does not name
them is skipped. These header names are understood:

| Column | Names |
|---|---|
| x, y, z | `x`, `y`, `z`, `pos_x`, `position x`. Units in brackets are ignored, as in `x (m)`. |
| Name | `name`, `label`, `id`, `title`, `point`, `description` |
| Group | `group`, `group name`, `category` |

A point without a name gets the usual name, such as "Receiver 4".

**Groups.** With a group column, the points go into groups of those names. A
group that already exists with the same name is reused. **Put them in a new
group** puts the points without a group into one new group.

**Separators.** Tabs, semicolons, commas or spaces. The first line decides
which one. CSV quotes are understood, so a name may hold a comma. With tabs or
semicolons, a decimal comma also works, as in `2,5;3,0;1,2`. A `#` starts a
comment.

**Units.** Positions are in metres. Choose cm or mm in the dialog to convert
them.

**Replace.** Tick **Replace the existing sources** (or receivers) to remove the
current points first. Otherwise the new points are added. The dialog shows how
many points it recognised, and the lines it could not read. A simulation holds
at most 100 sources and 100 receivers.
