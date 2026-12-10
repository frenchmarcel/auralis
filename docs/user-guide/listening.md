# Listening

Auralis turns impulse responses into sound. You can listen in the browser or
render WAV files.

## The Auralizer

Pick a result, a sound and a listening mode:

- **Binaural, fixed head.** The sound is convolved with the binaural impulse
  response. This is the exact result for one head direction.
- **Head tracking.** The sound is convolved with the Ambisonics response, at the
  order set in the simulation settings (2 by default). When you turn your head,
  the field turns and a binaural decoder renders it. No acoustic computation runs
  again.

You can switch between results (A, B and C) to compare them with the same
sound. Keys 1, 2 and 3 switch too. Drag a row of the A/B/C panel by its handle
to change the order: the letters and the keys follow the rows. The order is
saved with the set-up.

### Give sounds to the sources

The **Sounds** list of the mixer holds every sound. Drag a sound:

- onto a source strip, to give it to that source;
- onto a source marker of the map, to give it to that source;
- onto **All sources**, which shows while you drag, to give it to every source.

The **All** button of a sound gives it to every source in one click. Each strip
also keeps its own drop-down list. **Filter** narrows the list by name.

### The map

The map shows the room like the editor does: realistic textures, cut-away,
and the visual model if the geometry has one. It starts as a plan view from
above. **3D** lets you orbit around the model, and **Iso** shows it at three
quarters. See {doc}`3d-views`. Click a receiver to listen from it.

### Head tracking and the order

The server mixes every source into one Ambisonics file at the receiver, at the order
of the simulation. You can download the mix. The browser then turns the field and
decodes it to binaural, with one convolver per channel. Order 5 has 36 channels.
Browsers hold at most 32 channels in one buffer, so the player splits the file into
two groups and starts them on the same sample.

A higher order costs more:

- The mix takes about five times longer at order 5 than at order 2.
- The browser runs four times as many convolvers. With the measured head (FABIAN),
  order 5 can be too heavy for the audio thread of a laptop.

After loading a mix, the panel shows the audio load measured in your browser. Above
70 % of real time, playback may stutter. Then pick a lower order in **Play at order**.
The player keeps the first channels of the mix, which are exactly the response at
that order, so no new mix is needed.

A higher order is closer to the exact binaural response of the fixed head, but it is
never the same.

```{figure} ../images/auralizer.jpg
:alt: The Auralizer with a top view of the seminar room and the playback controls
:width: 100%

The Auralizer for the seminar room. Click a receiver in the top view to listen
from it. Each source gets a sound and a gain. The A, B and C slots compare
simulations with the same sound.
```

### Sounds

You can use your own recordings. The app also has test signals. With a local
Odeon installation, it can use the Odeon anechoic recordings.

A good input is a dry recording, made in an anechoic room or very close to
the source. A recording that already has a room in it adds that room to the
result.

## Render to WAV

The server can render the auralisation to a WAV file. Each source can play its
own track. The credits of the recordings and of the measured head go into a
text file next to the WAV file.

### Ensembles

An ensemble places one source per player, each with its instrument's
directivity and its own track. This lets you hear an orchestra or a band from
any seat.

## Animated renders

An animated render follows the trajectories of the sources and of the
listener. It needs a receiver and at least one source with a sound.

What the render does:

- The **direct sound** goes through a variable delay line. This gives the
  Doppler effect and the right arrival time.
- The **early reflections** are computed again at every hop of 2048 samples
  (43 ms at 48 kHz).
- The **late reverberation** is computed at key frames, every 0.75 s by
  default, and cross-faded.
- With the wave solver, the **wave band** is computed at key frames too and
  cross-faded.

See {doc}`../engine/moving-sources` for the details.

```{figure} ../images/animated-render.jpg
:alt: The Auralizer of the Paris street with the animated render panel
:width: 100%

The Paris street in the Auralizer. The sources and the listener follow their
trajectories. The panel on the right starts the animated render. When it is
done, you can play it, download the WAV file and read the credits.
```

### Change the gains without rendering again

A render keeps the track of each source. The mix is a plain sum of these tracks, so
new gains do not need a new render. Change the gains, the mutes or the master gain in
the mixer, then click **Remix with the mixer's gains** under the render. The remix takes
a few seconds. It gets its own player and download link, and the next remix replaces it.

A new sound for a source, or a source that was not in the render, still needs a new
render. The button says so. Renders made with older versions of the app kept no tracks.

### Background noise

A render can add a diffuse background:

- **Octave levels**, for example an NC curve or your own levels,
- or a **recording**, for example the traffic of a city.

The background reaches the two ears with the coherence of a diffuse field, so
it sounds around you and not inside your head. Its level is set in dB(A) at
the ears. The other tracks are then set to the level of speech at the chosen
vocal effort before their gains apply.

### Turn taking

For a conversation, the render can let voices take turns. It finds the pauses
in each track and plays one speaker at a time.

## Headphones

All binaural output is made for headphones. Use closed or open headphones
without any spatial effect from the player or the system.
