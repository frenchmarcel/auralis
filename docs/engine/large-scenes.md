# GPUs and large scenes

## One GPU

On one GPU, the wave solver keeps the whole grid in GPU memory. The
geometrical solver traces its rays on the GPU too. On an RTX 2000 Ada laptop
GPU (70 W):

- the ray tracer is about 25 times faster than the multithreaded CPU code,
- the wave solver runs at about 2 billion cell updates per second.

By default, the wave grid may use the memory that is free on the GPU when the
run starts. See [GPU memory](#gpu-memory) below.

## GPU memory

Before each wave run, Auralis counts the cells of the grid and estimates the
memory the run needs. It compares this with the memory that is free right
now, on the GPU and on the host. If the run does not fit, it is refused with
a clear message. The message gives the transition frequency that would fit.
When the transition is automatic, Auralis lowers it to that value and says
so in the log.

The estimate uses these sizes. They come from the arrays of the CUDA
solver, checked against peaks measured on a B200 GPU.

| Item | GPU bytes |
|---|---|
| CUDA context, per GPU | 0.8 GB |
| Air cell, order 4 | 73.5, plus 8 in a grid with walls |
| Air cell, order 2 | 48.5, plus 8 in a grid with walls |
| Wall face | 64, plus 50 with the anisotropic correction |
| Absorbing layer (CPML) entry | 36 |
| Empty box of an open scene (dense pass) | 12 per cell, 44 per CPML entry |

The host holds about 200 bytes per air cell while it builds the grid (142
without the conformal correction), plus 24 per cell of the box and 150 per
CPML entry. An open scene runs the scene, then an empty box. The peak is the
larger of the two. A walking listener keeps both grids on the GPU, so their
sizes add up. The context size was measured on a B200. It is smaller on a
laptop GPU, so there the estimate is on the safe side by a few hundred MB.
On several GPUs, each one holds its share of the grid plus its own context.

Over 17 measured runs (rooms, streets and the Paris example, from 7 to 210
million air cells), the GPU estimate is between 0.3 % below and 6 % above the
measured peak. The host estimate is between 1 % below and 6 % above. Three
larger runs agree too: the Paris example at 250 Hz (850 million air cells,
7 % above), and a street of 235 million air cells on one GPU (2 % above) and
on four GPUs (2 % below). The check keeps a margin of 10 % of the free memory,
plus 0.25 GB on each GPU. This covers the model error, and the memory that
other processes take during the run, such as the ray tracers that share the
GPU. Some measured peaks on one B200:

| Scene | Air cells | GPU peak | Host peak |
|---|---|---|---|
| Room of 7200 m³, 600 Hz | 94 million | 8.4 GB | 21.5 GB |
| Paris example, 100 Hz | 73 million | 7.6 GB | 21.1 GB |
| Paris example, 150 Hz | 210 million | 19.8 GB | 55.2 GB |

To measure a scene yourself, run `tools/wave_memory_probe.py`.

A fixed limit replaces the check: `BakeConfig.fdtd_max_cells` in a script, or
`AURALIS_FDTD_MAX_CELLS` for the app. A run above that number of cells is
refused, whatever the memory. When `nvidia-smi` cannot report the free
memory, the limit falls back to 12 million cells, with a warning.

## Several GPUs

Set `AURALIS_FDTD_GPUS` to the list of GPUs to use, for example:

```bash
export AURALIS_FDTD_GPUS=0,1,2,3
```

The grid is then cut into slabs along x. Each GPU computes its slab and
exchanges two planes of cells with its neighbours at every time step. The
result is identical, bit for bit, to a run on one GPU.

Measured speed-ups: four H100 GPUs run 3.7 times faster than one. Four B200
GPUs run 3.6 times faster than one.

## Very large grids

Above about 2 billion air cells, one grid no longer fits the 32-bit indices
of the solver. Auralis then builds the grid **slab by slab**. Each slab is
built on the CPU, sent to its GPU and freed. No full grid ever sits in the
host memory.

Example: a 200 m street at 1 kHz on four B200 GPUs.

| Quantity | Grid along the street | Grid at 7 degrees, compact slabs |
|---|---|---|
| Cells | 10.5 billion | 17.1 billion |
| Air cells | 5.4 billion | 12.0 billion |
| Slabs | 4 | 8 (two per GPU) |
| Total time | 1 h 13 | 1 h 12 |
| GPU memory | 433 GiB over four GPUs | 294 GiB over four GPUs |

With the older layout, the street at 7 degrees would need about 1 TB of GPU
memory.

### Memory of a slab on its GPU

Each slab keeps a compact layout on its GPU by default. The neighbours of a
cell are read from an index map of the slab box (4 bytes per box cell),
not from tables of twelve neighbours (48 bytes per air cell). With the
fourth-order wall closure, the cells next to a wall read their mirror cells
from the same map. Only the cells
next to walls, layers or openings keep their own coefficients. The other
cells share one row and store a 4-byte row number. The kernels read the same
numbers in the same order, so the result is identical, bit for bit.

Measured on the test street, turned 7 degrees from the grid axes:

| Device bytes per air cell | 250 Hz, tables | 250 Hz, compact | 500 Hz, tables | 500 Hz, compact |
|---|---|---|---|---|
| Neighbours | 48.0 | 5.6 | 48.0 | 5.7 |
| Cell coefficients | 17.0 | 8.5 | 17.0 | 6.5 |
| Pressure (three time levels) | 12.1 | 12.1 | 12.0 | 12.0 |
| Wall drive | 4.0 | 1.1 | 4.0 | 0.6 |
| Wall faces, layers, links | 8.7 | 8.7 | 4.8 | 4.8 |
| Total | 89.7 | 35.9 | 85.8 | 29.6 |

The measured GPU peak follows: 131 GiB against 46 GiB for the street at
500 Hz (1.6 billion air cells). The run is also a little faster (20.4 ms per
step against 22.0 ms at 500 Hz). `AURALIS_FDTD_SLAB_LAYOUT=tables` keeps the older layout.

The grid is prepared on the CPU before the solver starts. This covers the
voxels, the conformal correction and the solver tables. Most of it runs on
all CPU threads. `AURALIS_GRID_THREADS` sets the number of threads. To time
the preparation alone on the test street, run:

```bash
AURALIS_FDTD_GRID_TIMING=1 python3 tools/street_bench.py --aniso --prep-only
```

The grid is prepared on the CPU before the solver starts. This covers the
voxels, the conformal correction and the solver tables. Most of it runs on
all CPU threads. `AURALIS_GRID_THREADS` sets the number of threads. To time
the preparation alone on the test street, run:

```bash
AURALIS_FDTD_GRID_TIMING=1 python3 tools/street_bench.py --aniso --prep-only
```

## Open scenes on large grids

An open scene needs a second run in an empty box (see
{doc}`wave-solver`). For large boxes, this run uses a dense kernel with only
12 bytes per cell. It is split over the same GPUs as the scene.

## Deterministic results

Two GPU runs of the same scene give the same numbers, bit for bit. The wall
filters are summed in a fixed order for each cell. The ray tracer sums its
echogram in fixed point (see {doc}`geometrical-solver`).

## Settings for big machines

| Variable | Use |
|---|---|
| `AURALIS_FDTD_GPUS` | GPUs to use, for example `0,1,2,3` |
| `AURALIS_FDTD_MAX_CELLS` | A fixed cell limit for the app, instead of the free memory |
| `AURALIS_SUBGRID_MAX` | Memory for the conformal correction, in millions of sub-cells |
| `AURALIS_FDTD_ALIGN` | Turn the grid to follow a scene that is not aligned with the axes |

See {doc}`../reference/environment` for all variables.

## Running on a cluster

On a Slurm cluster, run each job inside your allocation. Keep the native
libraries built on the compute nodes, since the login node may have another
CPU architecture. A typical command looks like this:

```bash
srun --jobid=<job> --overlap -n 1 -c 48 bash my_run.sh
```

To check that a new GPU library is correct on several GPUs, run:

```bash
python3 tools/split_check.py 0,1 0,1,2,3
python3 tools/io_check.py
```
