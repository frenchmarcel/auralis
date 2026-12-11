# RS7: seat-dip effect, multiple diffraction (scene 07)

An array of 15 MDF beams (0.12 × 4.14 × 0.24 m, official BRAS OBJ). The
**pitch is 0.34 m**. The "0.22" on the BRAS diagram is the free gap between
beams. Rigid floor, hemi-anechoic chamber. 8 pairs (2 Genelec × 4
microphones, 2 of them inside the array). 80 ms window, as in Treble.

## Metric

BRAS measured one condition, so we judge the **insertion loss** against a
computed free field (measured Genelec directivity). Score: Pearson over
160-1400 Hz, in **third octaves** for both simulation and measurement. The
stricter narrowband and absolute TF are also given.

## Result

| Method | **IL, 1/3 oct** | TF, 1/3 oct | IL, narrowband | TF, narrowband |
|---|---|---|---|---|
| **FDTD fc=2000, resonant, anisotropic conformal, 4th-order wall closure, source at the woofer** (published configuration) | **0.901** | 0.885 | 0.792 | 0.770 |
| FDTD fc=2000, resonant, anisotropic conformal (previous published configuration) | 0.890 | 0.875 | 0.788 | 0.766 |
| FDTD fc=2000, resonant, conformal off (earlier published configuration) | 0.88 | 0.86 | 0.73 | 0.69 |
| UTD + directivity (current engine) | 0.492 | 0.352 | 0.427 | 0.309 |
| UTD + directivity (as published with the earlier engine) | 0.38 | 0.39 | 0.32 | 0.32 |
| Hybrid FDTD + UTD (700 Hz, not recomputed) | n/a | n/a | n/a | 0.30 |

Per pair, insertion loss in third octaves:

| Pair | previous configuration | published configuration |
|---|---|---|
| LS1-MP1 | 0.813 | 0.851 |
| LS1-MP2 | 0.816 | 0.862 |
| LS1-MP3 | 0.927 | 0.940 |
| LS1-MP4 | 0.906 | 0.912 |
| LS2-MP1 | 0.898 | 0.898 |
| LS2-MP2 | 0.861 | 0.872 |
| LS2-MP3 | 0.910 | 0.896 |
| LS2-MP4 | 0.986 | 0.979 |
| mean | 0.890 | **0.901** |

No pair is below **0.85**. The FDTD wins everywhere, as expected for
high-order diffraction. The hybrid is a measured negative result: its UTD high
band makes it worse. The UTD control changed with the engine after its first
row was published. The table gives both.

Four choices make the configuration:

- **fc=2000 is required.** The channel between beams then spans 11.6 cells.
  The 500-1400 Hz comb locks in only then. About 30 M cells.
- **Anisotropic conformal correction** (`AURALIS_FDTD_CONFORMAL_ANISO=1`: cut
  layer plus tangential apertures). It beats conformal off on all four
  readings over the 8 pairs (TF narrowband 0.766 against 0.691). The default
  correction makes RS7 worse (see the wave solver page of the documentation).
- **Source at the woofer.** Below its 3 kHz crossover the Genelec 8020
  radiates from its woofer only. The maker's dimensioned drawing (8020D) puts
  the woofer centre 44 mm below the BRAS reference point, along the
  loudspeaker's own vertical. LS2 is tilted 10° down, so its woofer sits
  43.3 mm lower and 7.6 mm behind the reference point (`GENELEC_WOOFER_DZ` in
  `BRAS/RS5/rs5_diffraction_edge.py`). `RS7_SRC_DZ=0` restores the BRAS point.
  The position comes from the drawing, not from the measurements. The LS1
  pairs gain most (LS1-MP1 0.813 → 0.851). The 4th-order wall closure (engine
  default) is neutral here on its own (TF narrowband 0.766 → 0.767).
- The insertion loss keeps its computed free field at the BRAS point. Moving it
  to the woofer as well (`bras_insertion_loss.py --ff-src-dz -0.044`) gives
  0.899 in third octaves and 0.790 narrowband: no pair moves by more than 0.016.
- **Resonant walls by default** (`RS7_NOPANEL=1` for an A/B test). The model
  is a limp panel over a 96 mm cavity, with the measured m″. Nothing is
  fitted. All 8 pairs improve.

The geometry decides this scene, not a setting. A wrong 0.22 m pitch gave
**0.01** (comb present but misaligned). The official OBJ fixed it, with no fit
on the measurement. The speed of sound is the physical one (Cramer's formula,
documented temperature and humidity), never the one that scores best.

Open: the residual over 500-1400 Hz may come from the point source. The real
source is a Genelec cabinet.

## Run

Data: the official BRAS dump in `data_bras/`, scene
"RS7 multiple diffraction (seat dip effect)". One command replays the
published configuration (FDTD, UTD control, narrowband and third-octave
insertion loss):
```bash
python3 <repo>/BRAS/RS7/run.py            # 8 pairs (~15 s/pair on a large GPU)
python3 <repo>/BRAS/RS7/run.py --quick    # 2 pairs, checks the chain
```
GPU recommended. Re-running resumes from the npz cache. Output: `report.txt`,
`report.csv` and the `TF_*` / `IL_*` figures.

## Files

`run.py` calls two harnesses: `rs7_seat_dip.py` (FDTD) and
`rs7_seat_dip_utd.py` (array geometry and UTD control). Run them by hand only
to explore a setting. Figure captions are in `figures/README.md`.

## Figures

Narrowband insertion loss (the strictest reading), published run: the best
pair, a typical one and the worst. Then the absolute TF, where the seat-dip
comb shows up.

![IL LS2-MP4 0.93](figures/IL_LS2-MP4.png)
![IL LS2-MP3 0.80](figures/IL_LS2-MP3.png)
![IL LS1-MP1 0.73](figures/IL_LS1-MP1.png)
![TF LS2-MP4](figures/TF_LS2-MP4.png)
