# RS5: edge diffraction (scene 05)

A thin 25 mm MDF screen on a rigid floor, in a hemi-anechoic chamber. Its
diffracting edge is at z = 2.066 m. 16 source-microphone pairs, from deep
shadow (microphone 6 mm above the floor) to the lit zone (above the edge).

## Metric

BRAS measured one condition, so we judge the **insertion loss**:
`TF(screen) − TF(free field)`. The free field is computed with the measured
Genelec 8020c directivity. Score: Pearson over 160-1500 Hz, raw and in third
octaves. The stricter absolute TF is also given.

## Result

Published configuration: 4th-order wall closure (engine default) and the
wave-band source at the Genelec woofer. Raw (narrowband)
insertion loss and absolute TF over 160-1500 Hz, mean of the 16 pairs:

| Method | **Insertion loss** | IL, 1/3 oct | Absolute TF |
|---|---|---|---|
| Wave FDTD | 0.574 | 0.660 | 0.434 |
| Geometrical UTD | 0.775 | 0.909 | 0.571 |
| **Hybrid (FDTD below 700 Hz, UTD above)** | **0.760** | **0.913** | 0.642 |

Previous configurations, same metric:

| Method | earlier published configuration | current engine, source at the BRAS point, no wall closure | same, with the wall closure |
|---|---|---|---|
| Wave FDTD | 0.56 / TF 0.39 | 0.543 / TF 0.371 | 0.556 / TF 0.389 |
| Geometrical UTD | 0.68 / TF 0.31 | 0.775 / TF 0.571 | 0.775 / TF 0.571 |
| Hybrid | 0.71 / TF 0.52 | 0.745 / TF 0.616 | 0.745 / TF 0.617 |

- **Source at the woofer.** Below its 3 kHz crossover the Genelec 8020
  radiates from its woofer only. The maker's dimensioned drawing (8020D) puts
  the woofer centre 44 mm below the BRAS reference point, along the
  loudspeaker's own vertical. LS4 is tilted 34.6° up, so its woofer sits
  36.2 mm lower and 25.0 mm in front of the reference point
  (`GENELEC_WOOFER_DZ` in `rs5_diffraction_edge.py`). `RS5_SRC_DZ=0` restores
  the BRAS point. Only the FDTD moves: the UTD and the free field of the
  insertion loss stay at the BRAS point. The position comes from the drawing,
  not from the measurements.
- The 4th-order wall closure is neutral here.
- The engine changed after the earlier numbers were published. The UTD control
  alone went from 0.68 to 0.775 (same source position, same harness). With the
  current engine, the UTD alone (0.775) is slightly ahead of the hybrid (0.760) in
  narrowband, and the hybrid is ahead in third octaves (0.913 against 0.909).
- The FDTD captures the coupling of direct sound, floor and edge (the comb).
  It runs at fc 1000 Hz, so it is under-resolved above.
- The UTD gives the pure diffraction envelope. It is best in deep shadow but
  misses the comb.
- The 700 Hz crossover comes from physics, not from the target.
- The insertion loss keeps its computed free field at the BRAS point. Moving it
  to the woofer as well (`bras_insertion_loss.py --ff-src-dz -0.044`) gives
  0.771 narrowband and 0.918 in third octaves for the hybrid.

Main remaining error: the very deep shadow (LS4-MP4, 0.44). There,
subtracting the free field loses its meaning.

## Run

Data: the official BRAS dump in `data_bras/`, scene
"RS5 diffraction (infinite wedge)". One command replays everything
(finite-screen FDTD, UTD, hybrid, narrowband and third-octave insertion loss):
```bash
python3 <repo>/BRAS/RS5/run.py            # all 16 pairs
python3 <repo>/BRAS/RS5/run.py --quick    # 2 pairs, checks the chain
```
GPU recommended. Each run is a subprocess with an npz cache, so re-running
resumes after a crash. Each step writes `report.txt`, `report.csv` and its
figures.

## Files

- `run.py` calls `rs5_diffraction_edge.py` (FDTD, also holds `load_sofa5`,
  used by every scene), `rs5_diffraction_utd.py` (UTD), and the shared
  `BRAS/bras_insertion_loss.py --geom rs5` and `BRAS/bras_hybrid.py --geom rs5`.
- `make_genelec_directivity.py`: a one-off tool that made
  `genelec8020_directivity.json`.
- `figures/`: the figures below, more TF figures and the saved reports of the published run.

## Figures

Insertion loss (hybrid with directivity), 160-1500 Hz, published run.
LS3-MP1 shows why the metric matters: 0.63 in absolute TF, **0.92** in
insertion loss. LS2-MP4 is a very good pair. LS4-MP4 is the hard case (deep
shadow).

![IL LS3-MP1 0.92](figures/IL_LS3-MP1.png)
![IL LS2-MP4 0.93](figures/IL_LS2-MP4.png)
![IL LS4-MP4 0.44](figures/IL_LS4-MP4.png)
