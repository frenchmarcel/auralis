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

## Result (published configuration)

Anisotropic conformal correction, as in the other open scenes, on a converged
grid: low tier fc 1600, high tier fc 4000 (still judged from 160 Hz to 2 kHz),
factor-3 subgrid in both tiers. 4th-order wall closure (engine default).

Mean: **0.825** for the absorber (Treble publishes 0.63), **0.826** for the
diffuser (Treble publishes 0.81, probably for LS2-MP1, the pair of its figures).

| Difference | Pair | Low 160-700 Hz | High 700-2000 Hz | 160-2000 Hz | RMS dB | before the position fixes |
|---|---|---|---|---|---|---|
| Rigid−Absorbing | LS1-MP1 | 0.708 | 0.863 | **0.820** | 3.92 | 0.693 |
| Rigid−Absorbing | LS2-MP1 | 0.821 | 0.832 | **0.830** | 3.10 | 0.616 |
| Rigid−Absorbing | LS3-MP1 | 0.918 | 0.806 | **0.825** | 2.55 | 0.589 |
| Rigid−Diffuse | LS2-MP4 | 0.939 | 0.749 | **0.840** | 4.05 | 0.404 |
| Rigid−Diffuse | LS1-MP1 | 0.874 | 0.813 | **0.836** | 4.61 | 0.463 |
| Rigid−Diffuse | LS2-MP1 | 0.928 | 0.795 | **0.856** | 3.84 | 0.175 |
| Rigid−Diffuse | LS3-MP1 | 0.876 | 0.685 | **0.772** | 4.25 | 0.009 |

### The two position fixes

The earlier diffuser score (0.263) came from wrong input data, not from the slat
physics. Both fixes come from the BRAS scene description and the loudspeaker
maker's drawing. Nothing is fitted to the measured responses.

1. **Heights in the Diffuse state.** The BRAS diagrams (`RS1_RIR_Diffuse.png`)
   and the OBJ raise every loudspeaker and microphone by 240 mm in the Diffuse
   state, so that the reflection point is the top of the high slats. In the
   Absorbing state they are raised by 20 mm, the thickness of the absorber. The
   SOFA files permute the receiver heights between the three states (Rigid
   carries the Diffuse heights, Absorbing the Rigid ones, Diffuse the Absorbing
   ones), so they cannot be trusted here. The earlier runs kept the Rigid heights
   in every state. The transducers were then 0.24 m too close to the slats. The measured
   responses confirm the lift: in the Diffuse state the first reflection arrives
   at 2.365 / 3.512 / 3.712 ms for LS1-MP1 / LS2-MP1 / LS2-MP4, against 2.340 /
   3.459 / 3.615 ms predicted with the lift and 1.685 / 2.646 / 2.791 ms without
   it. `bras_simple.fix_scene1_positions` applies the lift (`--no-lift` replays
   the earlier geometry). With the lift alone, the diffuser scores 0.649.
2. **The source point.** The BRAS source point is the acoustic axis between
   the two drivers of the Genelec 8020. Below its 3 kHz crossover only the
   woofer radiates, 44 mm lower along the loudspeaker axis. The scenes RS5-RS7
   already use this point. In RS1 the loudspeakers are tilted down by 30, 45
   and 60°, so the offset shortens the path difference between the direct sound
   and the reflection by 2.0 to 2.2 cm. `run.py` passes `--src-dz -0.044`
   (`RS1_SRC_DZ=0` restores the BRAS point). Predicted from the drawing alone,
   the offset scales the comb of the Rigid response by 1.013 to 1.028, which is
   the shift seen between the simulated and measured combs. After the fix the
   remaining shift is 0.994 to 1.006, within the positioning accuracy of BRAS.

Checked and left out:

- **Hollow MDF slats.** Their mass-air-mass resonance is at 42-61 Hz, below the
  band, and 12 mm MDF transmits little at 500 Hz (about 26 dB of loss).
- **The 1 mm slits between the slats.** A narrow-slit model gives at most
  α = 0.25 near 660 Hz, about 1.2 dB in a narrow band. Modelling them needs
  sub-cell slits. It is the next physical candidate.
- **Treble's "Wooden chair" absorption on the slats** (a comparison only):
  0.823 against 0.826.
- **The finite size of the absorber** (`--absorber-patch`, the official 4.2 m
  square of Rockfon): 0.828 against 0.825.
- **Convergence** (lift only): a high tier at fc 5000 or 6000 gives 0.657 or
  0.665, a low tier at fc 2400 gives 0.665, the whole diffuser in the high tier
  gives 0.664. The published configuration is converged within about 0.02.

| Configuration | absorbing | diffuse |
|---|---|---|
| **anisotropic, fc 1600 / 4000, wall closure, position fixes** (published) | **0.825** | **0.826** |
| same, lift only | 0.632 | 0.649 |
| same, woofer offset only | 0.825 | 0.342 |
| same, without the position fixes | 0.632 | 0.263 |
| default correction, fc 800 / 2000, without the fixes (grid not converged) | 0.658 | 0.511 |

## Why the grid changed

The earlier published configuration put the low tier at fc 800. Its 2 kHz
tier fell back to a factor-2 subgrid. Finer grids gave other results:

- **Setting A**: low tier fc 1600, high tier fc 2000, factor-3 subgrid
  (`AURALIS_SUBGRID_MAX=4000`).
- **Setting B (converged, published)**: low tier fc 1600, high tier fc
  4000, still judged from 160 Hz to 2 kHz.

| Correction | A: absorbing / diffuse | B: absorbing / diffuse | Diffuse low tier, fc 800 → 1600 |
|---|---|---|---|
| default (earlier published configuration: 0.658 / 0.511) | 0.550 / 0.257 | 0.539 / 0.222 | 0.73 → 0.18 |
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
  conditions. This study was made before the position fixes above, which
  explain the diffuser.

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
   --fmax 2000 --max-cells 2000000000 --margin 1.3 --src-dz -0.044`. A large GPU is needed
   (about 15 min on one large GPU). Each run is a subprocess with an npz cache, so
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

Published run, pair LS1-MP1 (and LS2-MP1 for the differences), 160 Hz-2 kHz
(two tiers stitched at 700 Hz):

![Rigid TF](figures/TF_Rigid_LS1-MP1.png)
![Absorbing TF](figures/TF_Absorbing_LS1-MP1.png)
![Diffuse TF](figures/TF_Diffuse_LS1-MP1.png)
![Difference](figures/DIFF_Rigid-Absorbing_LS1-MP1.png)
![Difference](figures/DIFF_Rigid-Diffuse_LS1-MP1.png)
![Difference](figures/DIFF_Rigid-Absorbing_LS2-MP1.png)
![Difference](figures/DIFF_Rigid-Diffuse_LS2-MP1.png)
