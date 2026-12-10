# AI assistants (MCP)

Auralis can work as a tool of an AI assistant, such as Claude Desktop or Claude
Code. It uses the Model Context Protocol (MCP). The assistant can then build a
room, choose materials, run a simulation, read the parameters and write a sound
file for you to listen to.

The server runs on your machine. It talks to the assistant over its standard
input and output (stdio). It reads and writes only inside one working folder.

## Install

The server needs the official MCP Python SDK, which needs Python 3.10 or later.
It comes with the `mcp` extra:

```bash
pip install -e ".[mcp]"
```

Check the setup without starting the server:

```bash
auralis mcp --root ~/auralis-work --check
```

It prints the working folder, whether the SDK is installed, and the tools. If
the SDK is missing, `auralis mcp` stops with an error that says how to install
it.

## Start the server

```bash
auralis mcp --root ~/auralis-work
```

`python -m auralis.mcp --root ~/auralis-work` does the same. You do not
usually start it yourself: the assistant starts it from its configuration.

| Option | Meaning |
|---|---|
| `--root FOLDER` | The working folder. Required. Models, rooms, runs and sounds live here. |
| `--local-materials` | Also offer the local Odeon material library. Off by default. See below. |
| `--check` | Print the setup and exit |

## Connect an assistant

Give the full path of the `auralis` command. An assistant started from a
desktop menu does not see the `PATH` of your shell. Find the path with
`which auralis` (or `where auralis` on Windows).

**Claude Code:**

```bash
claude mcp add auralis -- /path/to/venv/bin/auralis mcp --root /path/to/auralis-work
```

Add `--scope project` to save it in the `.mcp.json` file of the current project.

**Claude Desktop:** open the configuration file. It is
`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS and
`%APPDATA%\Claude\claude_desktop_config.json` on Windows. Add the server, then
restart the app:

```json
{
  "mcpServers": {
    "auralis": {
      "command": "/path/to/venv/bin/auralis",
      "args": ["mcp", "--root", "/path/to/auralis-work"]
    }
  }
}
```

**Another MCP client:** start the command `auralis mcp --root FOLDER` with the
stdio transport. Most clients take the same `command` and `args` as above. To
force the CPU, add `"env": {"AURALIS_GPU": "0"}`.

## Tools

| Tool | What it does |
|---|---|
| `server_info` | Version, working folder, GPU, modes, directivities, heads. Call it first. |
| `list_files` | Files of the working folder |
| `read_docs` | The list of documentation pages, or one page |
| `load_model` | Read a model file: layers, areas, closure, volume |
| `check_model` | The full geometry check of a model, as on import in the web app |
| `search_materials`, `get_material` | Search the material library, or read one material |
| `build_room` | A room from a shoebox or a model file, with a material per layer, sources and receivers |
| `update_room` | Change the materials, sources, receivers or air of a room |
| `list_rooms`, `describe_room` | The saved rooms. A room's layers, volume, warnings and Sabine and Eyring estimates. |
| `generate_room` | A parametric room from the room generator, when it is installed |
| `estimate_run` | Rough run time and memory before a run |
| `run_simulation` | Start a run of a room or a manifest, in `survey` or `default` mode. It returns a run id at once, or waits with `wait=true`. |
| `run_status`, `list_runs`, `cancel_run` | Follow, list and stop runs |
| `get_results` | Parameters per pair: T20, T30, EDT, C50, C80, D50, Ts, G, SPL per octave, STI and overall levels |
| `measure_ir` | The parameters of any impulse response WAV of the working folder |
| `auralize` | Convolve a dry sound with a response and write a WAV file |

A room is saved as `rooms/NAME.json`. A run writes `runs/RUN_ID/`: its job,
its status, its log and a `results/` folder. That folder is the one of
`auralis run` and `Results.save`, so `auralis.Results.load` reads it.

A material in `build_room` is one of:

- a library id or name, for example `"auralis:plaster"` or `"carpet_heavy"`,
- seven absorption values, 125 Hz to 8 kHz:
  `{"absorption": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], "scattering": 0.2}`,
- a porous layer from its physical data:
  `{"porous": {"sigma": 10000, "thickness_mm": 50, "air_gap_mm": 100}}`.

The dry sound of `auralize` is a mono WAV of the working folder, or a synthetic
signal: `speechish`, `clicks`, `sweep` or `noise_bursts`.

**Resources.** Clients that show resources also get:

| Resource | Content |
|---|---|
| `auralis://materials` | The material library as JSON, with the licence of each library |
| `auralis://docs` | The list of documentation pages |
| `auralis://docs/SECTION/PAGE` | One page, for example `auralis://docs/scripting/python-api` |

The documentation pages are there when Auralis runs from a clone.

## Runs

A run starts in its own process. The server stays responsive, and an error in
the engine cannot stop it. One run goes at a time: a second
`run_simulation` is refused while the first is going.

With `wait=true`, the tool waits for the end of the run, up to `timeout_s`
seconds (600 by default). Clients that track progress get a progress
notification with the current stage. Otherwise, the assistant calls
`run_status` until the state is `done`, then `get_results`.

`survey` mode runs on a CPU in seconds to minutes. `default` mode adds the wave
solver. It is much faster on a GPU. Ask the assistant to call `estimate_run`
first for a large room.

`run_simulation` also runs an engine manifest of the working folder (see
{doc}`manifests`), with `manifest` instead of `room`. Mode `manifest` keeps the
engine settings of the file, as the BRAS benchmark does. Mode `survey` or
`default` uses the settings of that mode with the air of the manifest.

## Safety

- Every path is relative to the working folder. An absolute path is accepted
  only inside it. A path that leaves it, also through a symbolic link, is
  refused.
- Engine settings that name a file must point inside the working folder too.
  A measured head is given by name (`"fabian"`, when installed) or as a file
  inside the working folder.
- The server prints nothing on its standard output except the protocol. The
  messages of the engine go to the standard error, which most clients keep in
  a log.

**Licensed materials.** What a tool returns goes to the assistant, and so to
its provider. The local Odeon library is licensed for local research use. It
is therefore off by default. `--local-materials` turns it on: check first that
your licence allows it.

## An example session

You type: "Make a 7 by 5 by 3 m meeting room with a carpet, an acoustic
ceiling and plaster walls. Put a talker at one end and a listener at the
other. What is the reverberation time and the STI? I want to hear it."

The assistant calls:

1. `search_materials` with `"carpet"`, `"acoustic tile"` and `"plaster"`, and
   picks the ids.
2. `build_room`:

   ```json
   {"name": "meeting", "shoebox": [7, 5, 3],
    "materials": {"floor": "auralis:carpet_heavy", "ceiling": "auralis:acoustic_tile",
                  "walls": "auralis:plaster"},
    "sources": [{"name": "talker", "position": [1.5, 2.5, 1.6], "directivity": "voice"}],
    "receivers": [{"name": "listener", "position": [5.5, 2.0, 1.2], "azimuth_deg": 180}]}
   ```

   The answer gives the volume, the layer areas and the Sabine and Eyring
   estimates.
3. `run_simulation` with `{"room": "meeting", "mode": "survey", "wait": true}`.
   The answer holds the run id and the state `done`.
4. `get_results` with the run id and `["T30", "EDT", "C50", "STI"]`.
5. `auralize` with the run id and `"signal": "speechish"`. It writes
   `runs/RUN_ID/auralized/talker__listener_binaural_speechish.wav`.

Then you open that file in the working folder and listen with headphones.

## Troubleshooting

| Problem | What to do |
|---|---|
| The client says the server failed to start | Run the same command in a terminal with `--check`. Use the full path of `auralis`. |
| "the MCP Python SDK is not installed" | `pip install -e ".[mcp]"` in the environment of the `auralis` command |
| A path is refused | Put the file in the working folder, and give its path relative to it |
| A run is `interrupted` | The server stopped during the run. Start the run again. |
| A run is slow | `estimate_run` first. Use `survey` mode on a CPU. |
