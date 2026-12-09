# Wave-based solver (FDTD)

The wave solver computes the sound pressure in the air at many points in
space and many times. It uses the finite-difference time-domain method
(FDTD).

## The grid

The air is cut into small cubes (cells). Each cell holds one pressure value.

- The cell size is dx = c / (13.5 fc), where c is the speed of sound and fc
  the transition frequency. At fc = 500 Hz, dx is about 5 cm.
- The time step follows from dx and the stability limit of the scheme.
- The interior uses a fourth-order stencil. It has less numerical dispersion
  than the classic second-order scheme. By default, the cells within two cells
  of a wall use a second-order stencil. An option keeps the fourth order up to
  the walls (see below).

### From triangles to cells

1. **Voxelisation.** Each cell is air or solid. A solid cell next to the air
   takes the material of the nearest triangle.
2. **Air of the source.** Auralis fills the air from the source position.
   Cells that the source cannot reach (inside walls, closed cavities) are left
   out.
3. **Openings smaller than a cell.** In a closed room, a gap thinner than the
   grid (a door left ajar) would close in the voxels. Auralis finds such
   pockets and joins them to the air through links. Each link carries the
   conductance of the real gap, computed on a fine local grid.

### The conductance of a small opening

The conductance is the flow of a potential between the two rooms through the
gap. Auralis solves it on a fine grid of the walls near the gap, at two cell
sizes h and 2 h, and extrapolates to h = 0.

- The solve is a conjugate gradient with a multigrid preconditioner. It takes
  about 15 iterations, from either room.
- Both rooms give exactly the same conductance. The problem is solved for the
  potential minus one half, so swapping the rooms only flips its sign.
- The 2 h solve shows where the flow goes. The h solve keeps only those
  cells. Most of the fine air lies along the walls far from the gap and
  carries no flow. A check falls back to the whole fine box if a gap opens
  at h outside the kept cells.
- A fine cell within h/2 of a triangle is solid. This never leaks, but a gap
  a few cells wide loses part of its width, and the loss depends on how the
  gap sits on the fine grid. On a gap aligned with the grid, the extrapolated
  conductance can then be off by 15 % or more. On an oblique gap, the
  staircase averages out and the error is a few percent.
- `AURALIS_FDTD_SUBCELL_WIDEN=1` gives the lost width back to the cells along
  the walls. The conductance then converges smoothly with h. It is off by
  default. With it, two rooms joined by a slot resonate 3 to 7 % below the
  analytic frequency, because the coarse grid adds its own spreading around
  the ends of the links.

### Conformal boundaries

A plain voxel grid turns every wall into a staircase. Its walls sit up to one
cell away from the real ones, and its areas are wrong for slanted surfaces.

The **conformal correction** fixes this. Cells cut by a wall get their true
air volume and their true face areas. Auralis has two forms:

- The **default form** gives the cut cells their true volume. It is the
  default for closed rooms.
- The **anisotropic form** also gives the cut cells their true conductance
  along the wall. Room modes are then exact in an aligned box. It is the
  default for open scenes with sharp edges, where it gives better results.

### Fourth order up to the walls (option)

By default, the two layers of cells next to a wall run at second order. These
layers carry waves a little slower than the interior. A wave that runs along a
wall over a long path is pulled toward it, so a grazing reflection comes out
too strong at the top of the band. The second-order and fourth-order cells
also do not see each other in the same way. Swapping the source and the
receiver then changes the result a little.

`BakeConfig.fdtd_wall_order4` keeps the fourth-order stencil up to the walls.
Each wall face acts as a mirror. Where the stencil would read a solid cell, it
reads the air cell at the mirror position instead.

- A rigid face is then an exact image plane. Over a rigid floor, the grid
  gives the free field plus the image source, to rounding.
- The modes of a rigid box follow the dispersion of the interior scheme
  exactly. With the default, the wall layers pull them down by 0.3 % at
  15 points per wavelength and by 1 % at 8.
- The scheme is stable with the same time step. Its operator is symmetric, so
  the source and the receiver can be swapped, also with the conformal
  correction.
- An absorbing wall keeps its filter on the first cell, as before. Its
  accuracy is the same as with the default.
- Only the absorbing layer of open scenes, the cells that touch it and the
  cells of openings smaller than a cell stay at second order.

The closure is on by default with the anisotropic correction and with the
staircase: open scenes and the RS1, RS5, RS6 and RS7 benches use it. It stays
off with the default correction of closed rooms. There, its exact walls and the
slow layer of that correction together lengthen the decay of a plain box with
little absorption: T20 at 1.36 times the staircase, where the converged scheme
gives 1.02 and the second-order layers 1.08. `fdtd_wall_order4` forces it on or
off. The native and GPU solvers run it (libauralis 2.8 and the CUDA library 2.9
or later). An older library falls back to the
slow Python solver, with a warning. The walls are fitted on the reflection the
closure gives, as with the default.

## Walls

Each material becomes a **wall filter**. The filter gives the reflection of
the material at every frequency, with its phase.

- The filter is fitted on the discrete grid itself, not on the continuous
  theory. This matters because the grid changes how a wall reflects.
- It is checked for passivity. A wall must not create energy. If the fit is
  not passive, Auralis corrects it and says so.
- Resonant panels have their own exact model (mass, spring and damping).

## Sources in the grid

The source is a soft source. It adds a short pulse to the pressure of the
cells around its position.

- A point source spreads over the eight cells around its exact position.
- The injection is divided by the volume of each cell. A cell cut by a wall
  has a larger volume. Without this, a source close to a wall would be too
  loud.
- A **directive** source is a monopole plus a dipole. Auralis runs the grid
  twice and combines the two runs per frequency. This gives the pattern
  a + (1 − a) cos θ with the right power in each octave band.
- A **vibrating layer** injects on every air cell next to that layer, in
  proportion to the area each cell shares with it.

## Receivers in the grid

A receiver reads the pressure at its exact position, by interpolation between
the eight cells around it. For binaural output there are three choices:

- **Two ears** (default). Two probes, spaced so that their coherence in a
  diffuse field matches the chosen head.
- **Head, first order.** Seven probes around the head give first-order
  Ambisonics. The HRTF set then decodes them.
- **Head, second order.** Nineteen probes give second-order Ambisonics.

## Many sources, few listeners

The wave band runs once per source, twice for a directive one. An orchestra of
47 players then needs 82 runs. By reciprocity, the response from a source to a
receiver is also the response from the receiver to the source. So Auralis can
instead put a source at each probe of each listener and record at every player.
For the Bruckner example (47 players, two listeners with two ears and a centre
probe each) this takes 6 runs instead of 82.

- A directive player is read at three points: its position, and one cell in
  front of it and behind it along its axis. The difference of the last two is
  the response of the grid dipole. It is combined with the pressure exactly as
  the two runs of the direct path are.
- The spectrum of a directivity table and the source gain are applied as in the
  direct path.
- All runs share one grid. Its box holds every player and every probe.
- The head modes work the same way. A listener with a first-order head takes
  7 runs and a second-order head 19, so they pay off only with many players.
- The `wave_reciprocal` setting picks the path. `None` (the default) takes the
  one with fewer runs, and the direct one on a tie. `True` forces the reciprocal
  path and `False` the direct one. A few loudspeakers and many microphones, as in
  the BRAS rooms, keep the direct path.
- A vibrating layer always uses the direct path. A player outside the air of
  the listeners goes back to the direct path, with a warning. So do all players
  when a listener's run cannot be made.
- A directive player whose front or back point is not in the air is omni in the
  wave band, as in the direct path, with a warning.

The second-order scheme is exactly reciprocal. The fourth-order interior meets
second-order cells next to the walls, and that interface is not symmetric. So
the two paths differ a little. See the accuracy notes below.

## Calibration

A run on an empty grid gives the response of the grid to the pulse in free
field. A Wiener filter turns this into a clean impulse with a 1/d level and a
d/c delay. Every run uses this calibration. So the wave band and the
geometrical band have the same level convention.

## Open scenes

In an open scene, the grid ends with absorbing layers (CPML). Their absorption
is good but not perfect. To remove the small echo from the edges, Auralis runs
the same source a second time in an empty box. The difference is the field
scattered by the scene. The ideal direct sound is then added back in closed
form.

## Closed rooms

A closed room with a pulse source slowly fills with pressure below its first
mode. A real loudspeaker does not do this. Auralis applies a fourth-order
high-pass filter at 16 Hz to the output of closed rooms.

## Accuracy notes

- The wave band is accurate up to about 1.5 times fc. Above, the grid
  disperses the waves. The crossover keeps only the part below fc.
- A finer grid is more accurate but much slower. Halving dx multiplies the
  number of cells by 8 and the number of time steps by 2.
- The reciprocal path for ensembles is not exact with the fourth-order scheme.
  In a room of 7 × 5 × 3.6 m with a 200 Hz transition, it differs from the
  direct path by 0.4 dB on average per third octave with the default
  correction, and by 0.9 dB at most. With the anisotropic correction the
  difference is 0.15 dB, and 0.1 dB with a staircase grid. Moving the grid by
  half a cell changes the direct path itself by 1.1, 0.4 and 0.9 dB. So the
  reciprocal answer stays within the uncertainty of the grid. With the default
  correction it is about 0.3 dB louder on average. The script
  `tools/wave_reciprocity_check.py` measures this. In a real hall the walls
  matter less. With 47 players in the BRAS auditorium CR4 (default correction,
  142 Hz transition), the two paths differ by 0.05 dB on average per third
  octave and by 0.4 dB at most.

## Equations and references

The equations of the wave solver, as the code implements them, are in part 1
of {doc}`equations`. The methods it builds on are listed in {ref}`bib-fdtd`.
