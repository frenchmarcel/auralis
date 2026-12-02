# RS1: reflection from an infinite plane

One floor in three states: bare (**Rigid**), covered with 20 mm of Rockfon
(**Absorbing**), or with a 1-D diffuser of 33 slats (**Diffuse**).

## Metric

For each source-microphone pair, we take the difference of the transfer
functions (TF) between two states (Rigid−Absorbing, Rigid−Diffuse). This
cancels the response and the directivity of the source. The score is the
Pearson correlation with the BRAS measurement over 160-2000 Hz. The simulation
has two tiers, each with its own grid: low (160-700 Hz) and high
(700-2000 Hz).

## Result (published configuration, run of 2026-12-02)

Anisotropic conformal correction, as in the other open scenes, on a converged
grid: low tier fc 1600, high tier fc 4000 (still judged from 160 Hz to 2 kHz),
factor-3 subgrid in both tiers. 4th-order wall closure (engine default).

Mean: **0.632** for the absorber (Treble publishes 0.63), **0.263** for the
diffuser. The diffuser is not reproduced (see below).

| Difference | Pair | Low 160-700 Hz | High 700-2000 Hz | 160-2000 Hz | previous (2026-11-06) |
|---|---|---|---|---|---|
| Rigid−Absorbing | LS1-MP1 | 0.797 | 0.658 | 0.693 | 0.689 |
| Rigid−Absorbing | LS2-MP1 | 0.703 | 0.598 | 0.616 | 0.651 |
| Rigid−Absorbing | LS3-MP1 | 0.820 | 0.534 | 0.589 | 0.634 |
| Rigid−Diffuse | LS2-MP4 | 0.157 | 0.535 | 0.404 | 0.668 |
| Rigid−Diffuse | LS1-MP1 | 0.566 | 0.408 | 0.463 | 0.580 |
| Rigid−Diffuse | LS2-MP1 | −0.144 | 0.302 | 0.175 | 0.549 |
| Rigid−Diffuse | LS3-MP1 | 0.013 | 0.008 | 0.009 | 0.247 |

| Configuration | absorbing | diffuse |
|---|---|---|
| **anisotropic, fc 1600 / 4000, wall closure** (published since 2026-12-02) | **0.632** | **0.263** |
| anisotropic, fc 1600 / 4000, no wall closure | 0.629 | 0.264 |
| default correction, fc 800 / 2000 (published 2026-11-06 to 2026-12-01) | 0.658 | 0.511 |
| same, with the wall closure | 0.679 | 0.513 |

The previous figures were higher, but they came from a grid that was not
converged (next section). The Rockfon wall uses the complex fit of
`fdtd.fit_physical_wall`. Older figures (0.696 and 0.538, published until
2026-11-05) are wrong. They came from a cache made before a fix of the subgrid
fallback.

## Why the grid changed

The configuration published until 2026-12-01 put the low tier at fc 800. Its
2 kHz tier fell back to a factor-2 subgrid. Finer grids gave other results:

- **Setting A**: low tier fc 1600, high tier fc 2000, factor-3 subgrid
  (`AURALIS_SUBGRID_MAX=4000`).
- **Setting B (converged, now published)**: low tier fc 1600, high tier fc
  4000, still judged from 160 Hz to 2 kHz.

| Correction | A: absorbing / diffuse | B: absorbing / diffuse | Diffuse low tier, fc 800 → 1600 |
|---|---|---|---|
| default (published until 2026-12-01: 0.658 / 0.511) | 0.550 / 0.257 | 0.539 / 0.222 | 0.73 → 0.18 |
| anisotropic | 0.701 / 0.328 | 0.629 / 0.264 | 0.60 → 0.16 |
| staircase (conformal off) | 0.797 / 0.294 | 0.682 / 0.228 | 0.11 → 0.05 (0.055 at fc 2400) |

(These rows are without the wall closure. With it, B anisotropic gives 0.632 /
0.263.)

- The 0.66-0.82 low tier of the diffuser with the default correction came
  from the coarse grid. Once converged, every correction gives 0.1-0.2 there.
- The default's 2 kHz tier depends on its subgrid factor. The absorber gives
  0.48-0.53 at factor 3 and 0.61-0.69 at factor 2.
- At fc 4000 the three corrections come closer (about 0.55-0.7 for the
  absorber). The lead of the staircase at fc 2000 was too optimistic.
- Once converged, the anisotropic correction beats the default on both
  conditions. None reproduces the diffuser. Its error comes from the slat
  model (hollow MDF profiles) or the measurement, not from the correction.

## Run

1. Data: the scene 01 folder of the BRAS database (DepositOnce), the one with
   `RIRs/`, in `data_bras/`. The material fit also needs the
   `_csv/initial_estimates/` of the surfaces (Rockfon).
2. One command replays the published configuration (both differences, 4
   pairs, 3 conditions, two tiers):
```bash
python3 <repo>/BRAS/RS1/run.py --out out_rs1            # 22 runs, up to 215 M cells
python3 <repo>/BRAS/RS1/run.py --out out_rs1 --quick    # one pair, checks the chain
```
   It sets `AURALIS_FDTD_CONFORMAL_ANISO=1` and `AURALIS_SUBGRID_MAX=100000`,
   and calls `rs1_reflection.py` with `--two-tier --lf-fc 1600 --fc 4000
   --fmax 2000 --max-cells 2000000000 --margin 1.3`. A large GPU is needed
   (about 15 min on one B200). Each run is a subprocess with an npz cache, so
   the same command resumes after a crash. Output: `out_rs1/report.txt` and
   `report.csv` (Pearson and RMS per difference, pair and tier, as for CR2),
   plus the `TF_*` and `DIFF_*` figures (shared `bras_style`).
3. Add `--report-only` to rebuild the report and figures without computing.
   Pairs missing from the cache are skipped with a warning.

## Files

- `run.py`: the single entry point (published configuration).
- `rs1_reflection.py`: the harness. It calls the shared `BRAS/bras_simple.py`.
- `reference_run/`: the published run (npz cache, report, log). Replay it
  with `run.py --out reference_run --report-only`.
- `figures/`: the figures below.

## Figures

Published run, pair LS1-MP1, 160 Hz-2 kHz (two tiers stitched at 700 Hz):

![Rigid TF](figures/TF_Rigid_LS1-MP1.png)
![Absorbing TF](figures/TF_Absorbing_LS1-MP1.png)
![Diffuse TF](figures/TF_Diffuse_LS1-MP1.png)
![Difference](figures/DIFF_Rigid-Absorbing_LS1-MP1.png)
![Difference](figures/DIFF_Rigid-Diffuse_LS1-MP1.png)
