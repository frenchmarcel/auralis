# BRAS (Benchmark for Room Acoustical Simulation)

This folder is the validation bench against BRAS, the measurement database
of TU Berlin. There is one folder per scene. The RS folders and CR2 follow
the Treble validation pages. Each folder has a `README.md` with the exact
commands, the experiment script, and the figures in `figures/`.

- Shared harnesses are at the root of this folder: `bras_simple.py`
  (fundamental scenes), `bras_bench.py` (rooms) and `manifests/`.
- `bras_waterhouse.py`: G per octave of a room, the hybrid against the
  geometrical solver alone, without and with the Waterhouse correction
  (`--published` takes the hybrid from `reference_run/`, `--aniso` adds the
  hybrid with the anisotropic conformal correction).
- The checks are in the repository's `tests/`.
- The repository's `tools/` holds engine utilities only.

## Results

- Rooms (CR): mean error in JND over T30, C50, Ts and level, all pairs and
  octaves 125 Hz-8 kHz, on the omni response. The share is the part of
  values within 1 JND. One JND is 5 % for T30, 1 dB for C50 and level,
  10 ms for Ts.
- Other scenes: Pearson correlation with the measurement. IL is the
  insertion loss, TF the transfer function.

| Scene | Folder | Result | Other readings |
|---|---|---|---|
| Reflection from an infinite plane | `RS1/` | 3 conditions, anisotropic conformal, converged grid, transducer heights of each condition and woofer source point. Absorber 0.825 (Treble: 0.63), diffuser 0.826 (Treble: 0.81) | without the position fixes: absorber 0.632, diffuser 0.263 |
| Small room (seminar room) | `CR2/` | 10 pairs. 1.14 JND, 62 % | ears, older default: 1.15 JND, 61 % |
| Medium room (chamber music hall) | `CR3/` | 1.50 JND, 41 % | ears, older default: 1.85 JND, 38 %. Blind materials: 2.86 JND, 29 % (omni), 3.08 JND, 30 % (ears) |
| Large room (auditorium) | `CR4/` | 1.84 JND, 34 % | ears, older default: 2.06 JND, 26 %. Blind materials: 2.35 JND, 25 % (omni), 2.52 JND, 20 % (ears) |
| Coupled rooms | `CR1/` | door at 30.4°: 2.81 JND, 27 %. Door at 4.1°: 3.75 JND, 22 % | blind materials: 4.13 JND, 22 % and 4.75 JND, 21 % |
| Diffraction (infinite edge) | `RS5/` | hybrid FDTD + UTD, source at the woofer: IL 0.76 (0.91 in 1/3 oct) | absolute TF 0.64. Earlier configuration: IL 0.71, TF 0.52 |
| Diffraction (finite object) | `RS6/` | FDTD fc=2000, anisotropic conformal, source at the woofer: IL 0.89 in 1/3 oct | narrowband TF 0.67. Earlier configuration: IL 0.84, TF 0.61 |
| Seat-dip effect | `RS7/` | FDTD fc=2000, resonant walls, anisotropic conformal, source at the woofer: IL 0.90 in 1/3 oct | narrowband TF 0.77. Earlier configuration: IL 0.89 |

CR1, CR3 and CR4 also run with `CR2/cr2_run.py <manifest>`. The known
errors are summed up in `../docs/validation/index.md`.

## Checks

- `tests/test_open_domain.py`: the open-domain solver against an image
  solution (no data, ~2 min).
- `tests/test_bras_data_checks.py`: five checks against external data
  (Rockfon fit, Genelec phase, scene 01 SOFA erratum, dodecahedron Lvl
  note, 8k note). Each one is skipped if its environment variable is not
  set. The variables are listed at the top of the file.

## Licence

The files derived from BRAS (geometry, manifests, reports, figures) are
under CC BY-SA 4.0. The scripts are under MIT. See `LICENSE.md`.
