# Engine settings (BakeConfig)

`BakeConfig` holds every setting of a run. The web app fills it from the
simulation settings. In a script you set it yourself. See
{doc}`../scripting/python-api`.

## Output

| Field | Default | Meaning |
|---|---|---|
| `fs` | 48000 | Sample rate in Hz |
| `max_time` | None | Response length in seconds. None means automatic: 1.5 times an Eyring estimate, plus the flight time across the room, and at least 1 s. |
| `output_layout` | `"binaural"` | `"binaural"` for headphones, `"stereo"` for two loudspeakers |
| `hrtf_path` | `""` | A measured head as a `.npz` file. Empty means the model head. |
| `stereo_base_deg` | 30.0 | Half-angle of the loudspeaker pair in stereo mode |
| `ambisonic_order` | 0 | 0 means no Ambisonics. 1 to 5 add an ACN/SN3D response. |
| `normalize` | True | Scale the binaural response to a peak of about 0 dB. The gain is logged. |

## Geometrical solver

| Field | Default | Meaning |
|---|---|---|
| `n_rays` | 200000 | Rays per source |
| `max_bounces` | 200 | Reflections per ray. It grows with the response length. |
| `ism_order` | 2 | Order of the image sources |
| `complex_reflection` | True | Use the complex reflection factor on image sources |
| `spherical_reflection` | None | Spherical-wave reflections on image sources, and ground paths around diffracting edges, for the ground effect and screens. None: on in an open scene (test rays escape), off in a closed room. |
| `diffraction` | True | First-order edge diffraction (UTD) |
| `max_edges` | 64 | Most edges used for diffraction |
| `diffraction_order2` | False | Paths over two parallel edges (thick screens, two screens in a row). None: with `spherical_reflection`, on in an open scene, off in a closed room. |
| `max_planes` | 48 | Most planes used for image sources |
| `rbs_scattering` | True | Scattering from the size of each surface |
| `waterhouse` | False | Geometrical solver alone: the Waterhouse correction of the diffuse energy in the low octaves. It lowers the level of the room by 1 / (1 + S c / (8 V f)) and raises it near walls, edges and corners, where the waves interfere. Ignored when the wave solver runs and in open scenes. See {doc}`../engine/geometrical-solver`. |
| `weather` | None | Refraction by the weather in an open scene: a sound speed profile, or a dict with `gradient` (1/s) or `temperature_gradient` (K/m) and a wind (`wind_speed`, `wind_height`, `wind_toward_deg`, `roughness`), and `pe_hz`. Curved rays for the direct sound and the flat-ground reflections, the parabolic equation for their low band at long range. Ignored in a closed room. See {doc}`../engine/outdoor-weather`. |
| `turbulence` | None | Atmospheric turbulence in an open scene: a dict with `mu2` or `sigma_t` (K), `mu2_wind` or `sigma_wind` (m/s), `scale` (m), `spectrum` (`gaussian` or `von_karman`), `half_separation`, `shadow_floor`, `cn2`, `cv2`, `ground_image_energy`. The paths lose part of their coherence with the direct sound, and with `shadow_floor` the energy scattered into the shadow of a screen or of upward refraction joins the echogram. Ignored in a closed room. See {doc}`../engine/outdoor-turbulence`. |
| `bin_dt` | 0.001 | Time step of the echogram in seconds |
| `energy_cap` | 1e-6 | A ray stops below this share of its starting energy |
| `rcv_radius` | 0.3 | Radius of the receiver sphere for rays, in metres |
| `seed` | 1234 | Random seed of the rays |

## Late reverberation

The late part of a response is noise shaped by the echogram. The echogram is
a mean over many rays. These settings decide how much of the randomness
of a real diffuse field the noise keeps, and which directions it has. See {doc}`../engine/geometrical-solver`.

| Field | Default | Meaning |
|---|---|---|
| `tail_seed` | `"position"` | Seed of the late noise. `"fixed"`: every source and receiver gets the same noise, so the keys of an animated render cross-fade without beating. `"position"`: the seed also depends on the source and receiver positions, so two positions get independent late parts. With `"fixed"`, two sources at one receiver have the same late noise. Added together, as when the responses of several sources are mixed, their late parts then add coherently: two equal sources give 3 dB too much late energy. |
| `tail_match` | `"expected"` | How closely the noise follows the echogram. `"window"`: its energy follows the echogram over short windows, which removes most of the natural fluctuation of a diffuse field. `"expected"`: it follows the echogram on average only, so each response keeps the energy fluctuations of a real diffuse field, and with them the spread of EDT and T30 between positions. |
| `late_anisotropy` | False | Give the late part the spread of its arrival directions, not only their mean. The binaural late part then gets the interaural coherence of that spread, and the Ambisonics channels of degrees 1 and 2 its covariance. The energy and the W channel do not change. Needs the native libraries with `aur_trace3`. Not used by animated renders and receiver maps. |

## Wave solver

| Field | Default | Meaning |
|---|---|---|
| `fdtd` | False | Run the wave solver |
| `fdtd_fcross` | 0.0 | Transition frequency in Hz. 0 means automatic. |
| `fdtd_fcross_max` | 1000.0 | Highest automatic transition frequency |
| `fdtd_budget_gcell` | 40.0 | Cell budget of the automatic choice, in billions of cell updates |
| `fdtd_max_cells` | 0 | Largest grid allowed, in cells. `0` takes the limit from the free memory of the GPU or the host. A positive number is a fixed limit. |
| `fdtd_order` | 4 | Order of the interior stencil (2 or 4) |
| `fdtd_absorber` | `"cpml"` | Absorbing boundary of open scenes (`"cpml"` or `"sponge"`) |
| `fdtd_conformal` | True | Conformal wall correction |
| `fdtd_conformal_aniso` | False | The anisotropic form of the correction |
| `fdtd_source_directivity` | True | Directive sources in the wave band (monopole and dipole) |
| `fdtd_align` | False | Turn the grid to follow the scene |
| `fdtd_box` | None | Corners of the wave domain. The geometry runs on through the absorbing layer: a large ground acts as an infinite one. |
| `fdtd_ppw` | 9.0 | Grid points per wavelength at 1.5 times the transition. Long grazing ground paths need more. |
| `fdtd_wall_order4` | None | Fourth-order stencil up to the walls, which act as mirrors. None: on with the anisotropic correction and the staircase, off with the default correction of closed rooms. True or False force it. |
| `infer_materials` | True | Give α-only materials a physical model for the wave band |
| `wave_ear_half` | 0.0 | Half spacing of the two ear probes. 0 means from the head. |
| `wave_head` | `"ears"` | `"ears"`, `"hrtf"` (first order) or `"hrtf2"` (second order) |
| `wave_only` | False | Output the wave band alone |
| `wave_reciprocal` | None | Wave band of an ensemble by reciprocity: one run per listener probe instead of one or two per source. None picks the path with fewer runs. True or False forces the reciprocal or the direct path. |

## Air

| Field | Default | Meaning |
|---|---|---|
| `temperature_c` | 20.0 | Air temperature in °C |
| `humidity_percent` | 50.0 | Relative humidity in % |
| `pressure_kpa` | 101.325 | Air pressure in kPa |
| `air_cramer` | True | Speed of sound with humidity (Cramer). False uses the dry formula. |
| `wave_air` | True | Air absorption in the wave band. The wave solver propagates in air without losses. With this option, each arrival of the wave band at time t is attenuated as ISO 9613-1 gives for the distance c·t. In a reverberation chamber this is 4 to 12 % of the absorption between 250 Hz and 1 kHz. |
| `air_in_band` | False | Air absorption inside each octave of the late noise, per twelfth of an octave. Without it, each band of the tail decays with the air absorption of its centre frequency. In a very reverberant room this is not enough: within the 8 kHz octave the air absorption changes about three times, and the slower 4 kHz band spills into the 8 kHz octave at their common edge. Off by default, because it changes the decay at 4 to 8 kHz of the published runs. |
| `air_above_8k` | False | Air absorption above 8 kHz. The top band of the tail and the events otherwise keep the 8 kHz air absorption up to Nyquist, which makes the response too bright and its decay too long above 8 kHz. With this option, every frequency of the tail above 8 kHz decays at its own ISO 9613-1 rate, and each event loses the missing absorption over its own path. With `air_in_band` too, the tail is corrected in every band. Off by default, because it changes the 8 kHz octave of the published runs. |

## Hardware

| Field | Default | Meaning |
|---|---|---|
| `engine` | `"auto"` | `"auto"`, `"gpu"`, `"native"` (CPU) or `"python"` |
| `n_threads` | 0 | CPU threads. 0 means all. |
