# The material library

`auralis.materials` is the built-in material library. It is the library of the
web app, with the same values. Each entry has seven absorption values, one per
octave band from 125 Hz to 8 kHz, and one scattering value.

## Find a material

```python
from auralis import materials

for m in materials.search("carpet"):
    print(m.id, m.absorption)

m = materials.get("auralis:concrete")
print(m.name, m.library, m.absorption, m.scattering)
```

- `get(name_or_id)` returns one material. It accepts an id
  (`"pyroomacoustics:hard_surface"`), a preset key (`"concrete"`) or a name
  (`"Carpet heavy"`, case and spaces ignored). An unknown name raises a
  `KeyError` that lists close names.
- `search(text, category=None, library=None)` returns every material whose id,
  name, category, description or source contains all the words of `text`.
- `all()` returns every material, `categories()` the categories and
  `libraries()` the libraries with their licences.

On the command line, `auralis materials carpet` does the same search.

## Use a material

A library name works wherever a material is expected:

```python
import auralis

room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials={
    "floor": "carpet_heavy", "ceiling": "acoustic_tile",
    "walls": "pyroomacoustics:hard_surface"})
concrete = auralis.Material.from_library("concrete")
room.set_material("walls", concrete)
```

## What each entry holds

`get` and `search` return `LibraryMaterial` entries:

| Field | Content |
|---|---|
| `id`, `name` | Identifier and display name |
| `library`, `category` | Where it comes from, and its group |
| `absorption` | Seven random-incidence absorption values, 125 Hz to 8 kHz |
| `absorption_63` | The value at 63 Hz when the source gives one. The wave solver uses it. |
| `scattering` | One scattering value for all bands |
| `transmission` | Seven transmission values, zero unless the source gives them |
| `physical` | The physical model behind the values, when there is one (outdoor grounds) |
| `source`, `license`, `redistributable` | Where the data comes from and how you may share it |
| `clipped` | True when an absorption value was above 0.95 and was capped |

No surface absorbs all the sound, so the library caps every absorption value at
0.95.

## The libraries

| Library | Content | Licence |
|---|---|---|
| `auralis` | The engine presets (concrete, plaster, carpet, audience ...) and the outdoor grounds | MIT |
| `pyroomacoustics` | The tables of Vorländer, *Auralization* (2008), as shipped by pyroomacoustics | MIT (EPFL-LCAV) |
| `odeon_local` | The Odeon material library, when you have it locally | Odeon licence, local use only |

The outdoor grounds are the Nord2000 impedance classes A to G. They keep their
physical model, so the image sources of an open scene get the ground effect.
See {doc}`../engine/outdoor-ground`.

Some pyroomacoustics tables stop at 4 kHz. Their 8 kHz value repeats the 4 kHz
one, and their description says so.

## The local Odeon library

If you have an Odeon licence, Auralis can read its material library,
`Material.Li8`, where it lies on your disk. It is never copied into Auralis
and never shared.

```bash
export AURALIS_ODEON_MATERIALS=/path/to/Material.Li8
```

In a clone, Auralis also looks for `data_odeon/raw/Material.Li8`. The Odeon
entries then appear in `search` and `get` with ids like `odeon_local:123`. They
have a value at 63 Hz, which the wave solver uses. Their `redistributable`
field is `False`.

To keep them out of a search, for example in a script that you share, pass
`include_local=False`:

```python
shareable = materials.search("plaster", include_local=False)
```

After the file appears or changes, call `materials.reload()`.

Do not put Odeon values in files or results that you publish. See
{doc}`../reference/data-licences`.

## Build your own material

A material that is not in the library takes its values directly:

```python
panel = auralis.Material(
    absorption=[0.30, 0.20, 0.15, 0.10, 0.08, 0.08, 0.08],
    scattering=0.15, name="wood panel on battens")
```

A porous absorber can be built from physical data. The wave solver then uses
its complex impedance:

```python
wool = auralis.Material.porous(sigma=10000, thickness_mm=50, air_gap_mm=100)
```

A perforated panel is built the same way as in the material editor of the web
app:

```python
params = {"kind": "perforated", "size_mm": 5.0, "t_mm": 12.0, "open_pct": 8.0,
          "plenum_mm": 100.0, "wool_mm": 50.0, "wool_sigma": 10000.0}
perforated = auralis.Material(materials.perforated_alpha(**params), scattering=0.2,
                              name="perforated panel",
                              physical=dict(type="perforated", **params))
print(perforated)
```

`kind` is `"perforated"` (round holes of diameter `size_mm`), `"slotted"`
(slots of width `size_mm`) or `"mpp"` (micro-perforated). `t_mm` is the sheet
thickness, `open_pct` the open area in %, and `plenum_mm` the depth behind it,
with an optional wool layer. These panel models have not been validated on
measurements.
