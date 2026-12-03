# Loading models

`auralis.io` reads room models from files. It is the same reader as the import
of the web app. Every format gives a `Model`: triangles in metres with Z up,
each on a named layer. You then assign one material per layer.

## Load a model

```python
from auralis.io import load_model

model = load_model("BRAS/CR2/CR2_RIR.obj")
print(model)                  # Model(798 vertices, 508 triangles, 5 layers, from CR2_RIR.obj)
print(model.layer_names)
print(model.area_by_layer())  # {layer: area in m2}
```

`load_model(path, unit="m", up_axis="z")` chooses the reader from the file
extension:

- `unit` is the unit of the coordinates in the file: `"m"`, `"cm"` or `"mm"`.
- `up_axis` is `"z"` or `"y"`. A Y-up model is turned to Z-up.

Auralis never guesses these two values. A wrong unit gives a room 100 times too
big or too small, and a wrong axis puts the floor on a wall. Check the bounding
box after loading:

```python
low, high = model.bounds
print(low, high)              # corners of the bounding box, in metres
```

## Formats

| Extension | Reads | Layers come from | Needs |
|---|---|---|---|
| `.obj` | Triangles and polygons | `usemtl` names | Nothing |
| `.par` | Odeon room models: points, surfaces, constants and expressions | Odeon surface names | Nothing |
| `.dxf` | 3DFACE, MESH, polyface and polygon meshes, also inside blocks | CAD layers | `ezdxf` |
| `.3dm` | Rhino meshes, and the render meshes of Breps and extrusions | Rhino layers | `rhino3dm` |
| `.ifc` | Building elements, or the closed shell of one IfcSpace | IFC class and material | `ifcopenshell` |
| `.skp` | SketchUp 2013 to 2020: faces of groups and components | SketchUp materials | `openskp` |

`auralis.io.supported_formats()` says which readers are installed on your
machine:

```python
from auralis.io import supported_formats

for ext, f in supported_formats().items():
    print(ext, f["installed"], f["description"])
```

A format whose package is missing raises an `ImportError` that names the
package to install.

Some formats have their own rules:

- **IFC and SketchUp** files are in metres with Z up by definition. `unit` and
  `up_axis` are ignored, with a warning.
- **IFC** models can be very detailed. By default, spaces, openings,
  annotations, grids, sites and proxies are left out. `ifc_exclude=[...]` sets
  another list of classes. `ifc_space="<GlobalId>"` reads the closed shell of
  one IfcSpace instead: each face then takes the layer of the nearest element.
- **SketchUp** files are read by OpenSKP. It can live in its own Python
  environment: set `AURALIS_SKP_PYTHON` to the Python of that environment.
- **Odeon** models built with parametric commands (loops, cylinders, revolved
  surfaces) are refused with a message.

`model.notes` holds the remarks of the reader, for example the entities it did
not import.

## Check a model

```python
report = model.check()
print(report["check"]["watertight"])    # closed or not
print(report["volume_m3"], report["surface_m2"])
for finding in report["check"]["findings"]:
    if finding["severity"] != "info":
        print(finding["severity"], finding["message"])
```

The check is the one of the web app. It finds open edges, overlapping faces,
small gaps and very short edges. `model.check(transition_hz=500)` judges short
edges and gaps against a quarter of the wavelength at that transition
frequency. `model.is_closed()` and `model.volume()` are short forms.

A closed model encloses its air. The wave solver needs a closed model, or a
model declared as an open scene, like a street. See
{doc}`../user-guide/models` for what each finding means.

## Convert to OBJ

```python
model.to_obj("cr2_copy.obj")
```

The OBJ file is in metres with Z up, with one `usemtl` per layer. Loading it
back gives the same vertices.

## Use a model in a simulation

`auralis.Room.from_file` loads a model and makes a `Room`. It takes the same
options:

```python
import auralis

room = auralis.Room.from_file("BRAS/CR2/CR2_RIR.obj", materials={
    "mat_CR2_floor": "pyroomacoustics:linoleum_on_concrete",
    "mat_CR2_ceiling": "plaster",
    "mat_CR2_windows": "glass_window",
    "mat_CR2_plaster": "plaster",
    "mat_CR2_concrete": "concrete",
})
print(room.volume)
```

For a file in millimetres with Y up:
`auralis.Room.from_file("hall.dxf", unit="mm", up_axis="y")`.

You can also build a `Room` from a `Model` you changed yourself:

```python
room = auralis.Room(model.vertices, model.faces, model.face_layer, model.layer_names)
```

## On the command line

```bash
auralis check BRAS/CR2/CR2_RIR.obj
auralis convert hall.dxf hall.obj --unit mm --up y
```

`auralis check` exits with status 0 when the model is closed and 1 when it is
not. See {doc}`cli`.

## Model credits

The BRAS rooms in `BRAS/` are derived from the BRAS database of TU Berlin. They
are under the CC BY-SA 4.0 licence. See {doc}`../reference/data-licences`.
