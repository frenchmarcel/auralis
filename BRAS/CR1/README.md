# CR1: coupled rooms (laboratory and reverberation chamber)

A reverberation chamber (121 m³, painted concrete, alpha 0.01-0.02) opens through a door onto a
laboratory (102 m³). RWTH Aachen measured it with the door open by 4.1° (`DoorAngle1`) and by
30.4° (`DoorAngle3`). Dodecahedron source at LS1 (chamber) and LS2 (laboratory), microphones
MP3 and MP4 in the laboratory. RIRs of 4.5 s, air 18.2 °C and 47.6 %.

Same metric and JND as CR2 (`../CR2/README.md`), on the omni response. Data: BRAS v3 (TU Berlin,
CC BY-SA 4.0, `../LICENSE.md`), unpacked into `data_bras/1 Scene descriptions/`.

## Results

`reference_run/`: engine defaults, automatic crossover 352 Hz. BRAS fitted the absorption of
each room separately, with Eyring.

| Door | Materials | Mean | ≤ 1 JND | T30 | C50 | Ts | Level |
|---|---|---|---|---|---|---|---|
| 30.4° | fitted | **2.81** | **27 %** | 4.02 | 2.23 | 3.74 | 1.26 |
| 4.1° | fitted | **3.75** | **22 %** | 6.29 | 2.21 | 4.85 | 1.65 |
| 30.4° | initial (blind) | 4.13 | 22 % | 7.47 | 2.66 | 4.02 | 2.38 |
| 4.1° | initial (blind) | 4.75 | 21 % | 5.76 | 3.67 | 7.12 | 2.45 |

With the previous engine defaults (see CR2): 3.01 / 26 % and 3.99 / 18 % with the fitted
materials, 3.91 / 26 % and 4.46 / 23 % with the initial ones. Over three random seeds, the
fitted runs gained 0.06 JND on average (2.96 → 2.90 and 3.94 → 3.88), mostly from the air
absorption applied to the wave band. The full ISO 9613-1 air absorption of the late part
(see CR2) then gives 2.81 and 3.75 (seed 4321: 2.83 and 3.78): the reverberation chamber's
8 kHz decay was too long. With the initial materials it gives 4.13 and 4.75 instead of 4.05
and 4.68.

## What remains, and why

- **The coupling is right when the grid resolves it.** At 30.4°, LS2 hears the chamber's
  energy come back (a double-slope decay), with T30 3.08 s against 3.19 s measured at 1 kHz.
- **The chamber's bass decays too slowly.** The wave band uses Eyring-fitted alphas in a field
  that is not diffuse (T30 at 125 Hz: 13.3 JND at 30.4°). This is the CR2 low-end mechanism,
  stronger here.
- **At 4.1°, the door leaves a slot of about 4 cm**, thinner than a grid cell. It is a sub-cell
  opening (`auralis/engine/subcell.py`). Its conductance is uncertain by 10-15 %, which weighs
  about 0.05 JND. Nothing is tuned on it.
- **The laboratory's decay is too slow, because of narrow gaps in the BRAS model.** The
  response is right up to 80 ms after the direct sound and 2 to 8 dB too strong after 150 ms.
  BRAS models the equipment as simple boxes, which stand 1 to 7 cm from the walls. 12 % of the
  laboratory's surface (23.9 of 194.7 m²) faces another surface less than 10 cm away. Rays
  rarely reach these faces, so they absorb little. BRAS fitted its absorption with Eyring's
  formula, which counts the whole area. Cut out of the model with its door shut, the
  laboratory gives a ray T30 of 1.07 s at 1 kHz against 0.78 s for Eyring with the same
  absorption (0.80 to 0.83 s measured). The engine itself matches Eyring and radiosity within
  3 % in boxes of the same size. CR2 has 2.3 % of its area in such gaps, CR3 0.4 % and CR4
  0.1 % (`../bras_gap_area.py`). This is why CR1 is much worse than the other rooms on EDT and
  Ts.
- **A sensitivity test, not used for the published numbers.** Moving the absorption of the
  hidden faces of the tables to their visible faces, with the same total absorption area as
  BRAS, gives 2.63 JND instead of 3.01 at 30.4° (EDT error of the microphone mean 30.5 →
  22.1 %, Ts 35.1 → 24.3 %), and 3.63 instead of 3.97 at 4.1°. It is not adopted: the rule has
  a threshold and was found while looking at this room, which is too close to a fit.
- **The reverberation chamber loses more energy than the model**, about 0.5 to 1.6 m² of
  absorption at both door angles, more with the door nearly shut. The door itself is right
  (opening 1.48 × 2.14 m in a 0.57 m wall, leaf of 1.33 m at the documented angle, hinge on
  the side of the photos, no transmission in the material data). The source directivity, the
  scattering, the receiver size and the image-source order were checked too: none of them
  explains the gap.

## Geometry

`relabel_cr1_obj.py` gives concrete to a DoorAngle1 wall with no material (17.30 m²). It
removes the source markers and the loudspeaker bodies. The areas then match the official table
(`mat_CR1.txt`): absorber 12.70, concrete 150.41, painted concrete 179.58, tables and equipment
36.15 m².

The ray bounce limit now follows the IR length (`pipeline.effective_max_bounces`). The old fixed
limit of 200 reflections cut the chamber's tail (T30 2.8 s against 4.3 s measured).

## Reproduce

`<Geometry>` is the `Geometry/` folder of the CR1 scene in `data_bras/1 Scene descriptions/`.
The first command needs a Python environment with the OpenSKP reader (MIT).

```
python -I BRAS/skp_to_obj.py "<Geometry>/CR1_RIR_DoorAngle1_Dodecahedron.skp" full1.obj
python3 BRAS/CR1/relabel_cr1_obj.py full1.obj BRAS/CR1/CR1_RIR_DoorAngle1.obj
python3 BRAS/bras_room_manifest.py CR1 --variant DoorAngle1 --obj CR1_RIR_DoorAngle1.obj \
    -o BRAS/CR1/cr1_door1_dodecahedron_fitted31_dir.json
python3 BRAS/CR2/cr2_run.py BRAS/CR1/cr1_door1_dodecahedron_fitted31_dir.json -o out
python3 BRAS/bras_jnd.py out/report.csv
```

Door at 30.4°: use `DoorAngle3`. Blind materials: add `--estimates initial` to the manifest
command.

## Files

- `CR1_RIR_DoorAngle1.obj`, `CR1_RIR_DoorAngle3.obj`: models. `relabel_cr1_obj.py`: their fix.
- `cr1_door1_*.json` (4.1°), `cr1_door3_*.json` (30.4°): manifests, fitted and initial.
- `reference_run/`: the published runs. Earlier runs: `reference_run_2026-11-10_marker/` (a
  source marker left around LS1), `reference_run_2026-11-10_r25/` (4.1°, before a cache fix).
