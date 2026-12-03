# Your first simulation in 5 minutes

This page gets you from a fresh install to a first result in three ways: a
Python script, the command line and the web app. All commands run from the
root of the repository.

## Install

```bash
git clone https://github.com/frenchmarcel/auralis.git
cd auralis
pip install -e ".[app]"
auralis info
```

`auralis info` prints the version, the native libraries and the GPUs it found.
See {doc}`installation` for the details and the options.

Auralis works without a GPU. The geometrical solver is fast on a CPU. The wave
solver is much slower on a CPU, so start with the Survey mode.

## In Python

Save this script as `first_room.py` and run it with `python3 first_room.py`.

```python
import auralis

room = auralis.Room.shoebox((7.0, 5.0, 3.0), materials={
    "floor": "parquet", "ceiling": "acoustic_tile", "walls": "plaster"})
talker = auralis.Source((1.5, 2.5, 1.6), directivity="voice")
listener = auralis.Receiver((5.0, 2.0, 1.2), azimuth_deg=180)

sim = auralis.Simulation(room, [talker], [listener], mode="survey")
results = sim.run()
print(results[0].table(["T30", "C50", "D50", "STI"]))
results.save("first_room")
```

What happens:

1. `Room.shoebox` builds a 7 m by 5 m by 3 m room. Its surfaces are on three
   layers, `floor`, `ceiling` and `walls`. Each layer gets a material from the
   built-in library.
2. `Source` and `Receiver` place a talker and a listener. Positions are in
   metres, Z is up. The listener looks along the -X axis (`azimuth_deg=180`).
3. `Simulation` uses the modes of the web app. `survey` runs the geometrical
   solver only. It takes a few seconds on a CPU.
4. `table` gives the parameters per octave band. STI is one value for the
   whole band.
5. `save` writes `results.json`, `parameters.csv` and the impulse responses as
   WAV files in the folder `first_room/`.

The source and the receiver have the default names `S1` and `R1`. The binaural
response is `first_room/S1__R1.wav`. To hear the room, convolve a dry signal
with it:

```python
from auralis.engine import make_test_signal

pair = results["S1", "R1"]
dry = make_test_signal(pair.fs, "speechish", duration=4.0)
pair.auralize(dry, path="speech_in_room.wav")
```

`speech_in_room.wav` is binaural: listen with headphones. To use your own
recording, pass the path of a dry mono WAV file instead of `dry`.

To add the wave solver at low frequencies, use `mode="default"`. It is the
right choice for small rooms and for the low end, but on a CPU it takes minutes
instead of seconds. `sim.estimate()` gives a rough run time first. The
tutorials show it step by step.

## On the command line

The `auralis` command covers the common tasks. Measure the impulse response you
just made:

```bash
auralis params first_room/S1__R1_omni.wav
```

Search the material library:

```bash
auralis materials carpet
```

Run every pair of a manifest. This one describes the BRAS seminar room, with
its measured materials and 10 source and microphone pairs:

```bash
auralis estimate BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode survey
auralis run BRAS/CR2/cr2_dodecahedron_fitted31_dir_omni.json --mode survey -o cr2_survey
```

See {doc}`../scripting/cli` for every command.

## In the web app

```bash
auralis app
```

Your browser opens <http://127.0.0.1:8765>. A short guided tour starts on the
first visit. Open the **Meeting room** example first: it runs in a few
seconds, even without a GPU. The next page, {doc}`web-app`, walks through a first project.

## Next steps

- The {doc}`../tutorials/01_first_room` notebook goes further with the same room:
  plots, listening, saving and loading.
- {doc}`../scripting/python-api` explains the Python API.
- {doc}`../scripting/models` shows how to load your own model.
- `python3 examples/standalone_demo.py` runs a small club and writes test
  signals heard in it. `python3 examples/demo_motion.py` renders a moving source
  with the Doppler effect.
