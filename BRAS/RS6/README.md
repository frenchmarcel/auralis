# RS6: diffraction around a finite body (scene 06)

An MDF bar (0.72 × 4.141 × 0.72 m, official BRAS OBJ) on a rigid floor, in a
hemi-anechoic chamber. 9 pairs (3 sources × 3 microphones). Source: Genelec
8020c at (0°,0°).

## Metric

BRAS measured one condition, so we judge the **insertion loss** against a
computed free field (measured Genelec directivity). Score: Pearson over
160-1400 Hz, in **third octaves** for both simulation and measurement. The
stricter narrowband and absolute TF are also given.

## Result

| Method | **IL, 1/3 oct** | TF, 1/3 oct | IL, narrowband | TF, narrowband |
|---|---|---|---|---|
| **FDTD fc=2000, anisotropic conformal, 4th-order wall closure, source at the woofer** (published configuration) | **0.888** | 0.880 | 0.762 | 0.671 |
| FDTD fc=2000, anisotropic conformal (previous published configuration) | 0.836 | 0.812 | 0.712 | 0.607 |
| FDTD fc=2000, conformal off (earlier published configuration) | 0.84 | 0.82 | 0.71 | 0.61 |
| UTD + directivity (current engine) | 0.714 | 0.554 | 0.574 | 0.354 |
| UTD + directivity (as published with the earlier engine) | 0.68 | 0.62 | 0.58 | 0.49 |
| Hybrid FDTD + UTD (700 Hz, not recomputed) | 0.65 | 0.55 | 0.57 | 0.48 |

Per pair, insertion loss in third octaves:

| Pair | previous configuration | published configuration |
|---|---|---|
| LS1-MP1 | 0.973 | 0.946 |
| LS1-MP2 | 0.907 | 0.931 |
| LS1-MP3 | 0.923 | 0.930 |
| LS2-MP1 | 0.861 | 0.959 |
| LS2-MP2 | 0.646 | **0.771** |
| LS2-MP3 | 0.438 | **0.658** |
| LS3-MP1 | 0.915 | 0.934 |
| LS3-MP2 | 0.889 | 0.889 |
| LS3-MP3 | 0.974 | 0.974 |
| mean | 0.836 | **0.888** |

- The FDTD beats the UTD once the geometry is resolved (fc=2000, about 39 M
  cells). It follows the path diffracted, then reflected by the floor. The UTD
  misses it (flat curve on the LS3 pairs).
- **Source at the woofer.** Below its 3 kHz crossover the Genelec 8020 radiates
  from its woofer only. The maker's dimensioned drawing (8020D) puts the woofer
  centre 44 mm below the BRAS reference point, which lies on the acoustic axis
  between the two drivers. The wave-band source sits there
  (`GENELEC_WOOFER_DZ` in `BRAS/RS5/rs5_diffraction_edge.py`). `RS6_SRC_DZ=0`
  restores the BRAS point. The position comes from the drawing, not from the
  measurements. Every RS6 loudspeaker stands upright, so the offset is along
  world z. This is the change that counts: the woofer alone gives 0.887, the
  wall closure alone 0.838.
- **4th-order wall closure** (engine default): neutral here (0.836 → 0.838 on
  its own).
- The insertion loss keeps its computed free field at the BRAS point. Moving it
  to the woofer as well (`bras_insertion_loss.py --ff-src-dz -0.044`) gives
  0.882 in third octaves and 0.757 narrowband. The difference is small, and
  only LS2-MP3 moves by more than 0.02 (0.658 → 0.602).
- The anisotropic conformal correction (`AURALIS_FDTD_CONFORMAL_ANISO=1`) was
  neutral here (IL 1/3 oct 0.836 against 0.840 with conformal off). It is
  better on RS7, so all open scenes use it. The default correction makes RS6
  worse (see the wave solver page of the documentation).
- Resonant walls (`RS6_PANEL=1`, optional) are neutral. The 696 mm cavity puts
  f0 at 24 Hz, below the useful band.
- Nothing is fitted on the target. Geometry and materials come from the BRAS
  dump. The speed of sound uses Cramer's formula (documented temperature and
  humidity).
- The UTD control changed with the engine after its first row was published.
  The table gives both.

Treble shows 2 pairs (LS3-MP2, LS3-MP3). In TF 1/3 oct we get **0.815**
against 0.58 ± 0.07 and **0.824** against 0.77 ± 0.05 (0.828 and 0.835 with
conformal off and the source at the BRAS point). Treble gives no numbers, so
its ranges are read off its figures.

## Open: the two LS2 pairs

With the source at the BRAS point, 7 pairs out of 9 averaged 0.92 and the two
LS2 pairs pulled the total down (LS2-MP2 0.65, LS2-MP3 0.44). The source
height explains most of it: with the woofer position, they reach 0.77 and
0.66, and the 7 others 0.94. A rigid cabinet, tried twice (once with an
assumed placement, once placed from the drawing), makes every pair worse. LS2-MP3 stays
the weakest pair.

## Run

Data: the official BRAS dump in `data_bras/`, scene
"RS6 diffraction (finite body)". One command replays the published
configuration (FDTD, UTD control, narrowband and third-octave insertion loss):
```bash
python3 <repo>/BRAS/RS6/run.py            # 9 pairs (~20 s/pair on a large GPU)
python3 <repo>/BRAS/RS6/run.py --quick    # 2 pairs, checks the chain
```
GPU recommended. Re-running resumes from the npz cache. Output: `report.txt`,
`report.csv` and the `TF_*` / `IL_*` figures.

## Files

`run.py` calls two harnesses: `rs6_diffraction_object.py` (FDTD) and
`rs6_diffraction_utd.py` (body geometry and UTD control). Figure captions are
in `figures/README.md`.

## Figures

Narrowband insertion loss (the strictest reading), published run: the best
pair, a Treble showcase pair, and the weakest pair.

![IL LS3-MP3 0.96](figures/IL_LS3-MP3.png)
![IL LS3-MP2 0.80](figures/IL_LS3-MP2.png)
![IL LS2-MP3 0.53](figures/IL_LS2-MP3.png)
