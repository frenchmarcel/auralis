# The 3D views

The editor, the Results page, the Reflections view and the Auralizer show the
model in 3D. They share the same look controls. Each page remembers its own
choice.

## Looks

- **Realistic.** Each surface gets a texture from its material, soft light,
  shadows and ambient occlusion. This is the default.
- **Shaded.** One flat colour per layer.
- **Wireframe.** The edges of the triangles only.
- **Ghosted.** Faint, see-through surfaces. Markers and paths stay visible
  everywhere.

The textures and the environment light are free CC0 assets from Poly Haven.
They are for display only. The solvers never see them. If they are not
downloaded, the app shows plain colours and says so once. Download them with
`python -m webapp.server.fetch_textures` (the start script does it for you).

**Light** opens the options of the realistic look: shadows, ambient
occlusion, bloom, and the environment light (interior, sky, or automatic).

## Cut-away and Iso

**Cut-away** hides everything above a height, ceiling included. The cut walls
are drawn solid. A slider on the left sets the height. Closed rooms start with
the cut-away on, open scenes without it.

**Iso** shows the whole model from above at three quarters. In the Auralizer,
the map starts as a plan view from above. **Top** and **3D** switch between
the plan view and a view you can orbit. **Iso** switches to 3D.

## Choose the look of a layer

By default, the look of a surface is guessed from the name of its material.
For example, a material called "Plasterboard" looks like plaster. The guess
can be wrong. "Porous concrete blocks" is taken for an absorbing fabric.

To choose the look by hand:

1. Select the layers in the **Materials** tab (or in the 3D view).
2. Click **Look…** in the tab toolbar.
3. Click a look. **Automatic** goes back to the guess.

A layer with a look chosen by hand shows its name next to the layer. The look
is stored with the geometry, so every simulation of that geometry and every
page shows it. It is display only: the material stays the one you assigned.

## Visual model

When the geometry has a visual model (a `.glb` file, see {doc}`models`), the
Results page and the Auralizer show it too. **Model** shows or hides it. Under
it, the surfaces of the acoustic model are hidden in the realistic and shaded
looks.

## Particles

**Particles** in the editor toolbar sends particles from a source. They
reflect off the surfaces and lose energy at each hit, by the absorption of the
material at the chosen octave. Colour them by reflection order or by the
energy lost so far. **Path tracing** draws the path of each particle.

## Reflections

**Reflections** in the editor toolbar sends rays evenly in every direction
from a source, and draws where they land. The colours are those of the
Reflections view of the Results page: white for the direct sound, then amber,
aqua and pink for reflections of order 1, 2 and 3. **Hide rays** keeps only the
hit points. **Selected layers** keeps only the hits on the layers you selected.

**Coverage** keeps only where the direct sound lands, and colours each point by
the level of the direct sound there. The level includes the directivity of the
source at the chosen octave, its aim, and the spreading with distance. It goes
from 0 dB at the loudest point down to −24 dB. Select the audience layers and
**Selected layers** to see how a loudspeaker covers them. The number of rays
sets the density of the points.

## Through walls

With an opaque look (realistic or shaded), the model hides what lies behind its
surfaces. **Through walls** keeps it visible: rays and paths behind a surface
are drawn dashed and faint, and hit points seen from behind their surface are
faint. With the ghosted look, nothing is hidden, so the option changes nothing.
The Reflections view of the Results page and the reflection tool of the editor
both have it.
