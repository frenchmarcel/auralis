# Installation

Auralis installs with `pip` from a copy of the repository. The install builds the
native libraries for you when a compiler is present.

Auralis has three parts:

1. The **engine**, the Python package `auralis`. It needs NumPy and SciPy.
2. The **native libraries**, in C++ and CUDA. They make the engine much faster.
   They are optional, but you will want them.
3. The **web app**, a local server and a browser interface. It lives in the
   `webapp/` folder of the repository.

## Requirements

| Part | Needs |
|---|---|
| Engine | Python 3.9 or later |
| CPU library | A C++17 compiler (g++, clang or MSVC) |
| GPU library | An NVIDIA GPU and the CUDA Toolkit (nvcc 11.8 or later) |
| Web app | Node.js with npm, and an internet connection for the first start |

## Install

```bash
git clone https://github.com/frenchmarcel/auralis.git
cd auralis
pip install -e ".[app]"
```

This command:

- installs the `auralis` package and the `auralis` command,
- builds the CPU library,
- builds the GPU library when it finds `nvcc`,
- installs the packages of the web app.

Use a virtual environment if you prefer to keep Auralis apart from your other
Python packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[app]"
```

`-e` makes an editable install. The package stays in the folder you cloned, so
`git pull` updates it. The web app needs this layout, because its files are not
part of the package. Use `pip install .` if you only want the engine.

Add `-v` to see the build log of the native libraries:

```bash
pip install -v -e ".[app]"
```

## Check the installation

```bash
auralis info
```

It prints the version, the native libraries it found, the GPUs and the optional
parts. A machine with a GPU shows both libraries and `GPU : available`.
Without a GPU, Auralis runs on the CPU. Without the CPU library, it still
works in pure Python, but slowly.

If a library could not be built, `auralis info` says why. pip hides that
message unless you pass `-v`.

## Start the web app

```bash
auralis app
```

The first start downloads free 3D models and textures, and builds the interface
with npm. Then your browser opens <http://127.0.0.1:8765>. Useful options:

| Option | Effect |
|---|---|
| `--port N` | Use another port |
| `--no-browser` | Do not open the browser |
| `--rebuild` | Build the interface again |

The script `bash webapp/start.sh` still works. It creates its own environment
in `webapp/.venv`.

## Optional parts

Install them as pip extras, for example `pip install -e ".[app,notebooks]"`.

| Extra | Installs | Used for |
|---|---|---|
| `app` | FastAPI, Uvicorn and the file readers below | The web app |
| `dxf` | ezdxf | Reading DXF models |
| `rhino` | rhino3dm | Reading Rhino 3DM models |
| `ifc` | ifcopenshell | Reading IFC models |
| `skp` | openskp | Reading SketchUp models (Python 3.10 or later) |
| `formats` | All four readers | |
| `plot` | matplotlib | `plot()` on results |
| `mcp` | The MCP Python SDK | `auralis mcp`, for AI assistants (Python 3.10 or later) |
| `notebooks` | Jupyter, matplotlib, pandas | The tutorials |
| `dev` | pytest | The tests |
| `docs` | Sphinx and its extensions | Building this documentation |

## The GPU library

The install looks for `nvcc` on your `PATH`, in `CUDA_HOME` and in
`CUDA_PATH`. These variables change what it builds:

| Variable | Effect |
|---|---|
| `AURALIS_BUILD_CUDA` | `1`: the GPU library is required, the install fails without it. `0`: do not build it. Not set: build it when `nvcc` is found. |
| `AUR_CUDA_ARCH` | The GPU architecture, for example `sm_89` |
| `AURALIS_BUILD_EMU` | `1`: also build the CPU copy of the GPU code. The tests use it. |
| `CXX` | The C++ compiler for the CPU library |

nvcc asks the GPU it sees for its architecture. If no GPU is visible at build
time, set it yourself:

```bash
AUR_CUDA_ARCH=sm_89 pip install -e ".[app]"    # RTX 40 series, RTX 2000 Ada
AUR_CUDA_ARCH=sm_86 pip install -e ".[app]"    # RTX 30 series
```

If your system nvcc is too old for your GPU, install a recent one in a separate
conda environment and put it first in your `PATH`:

```bash
conda create -n auralis-cuda -c nvidia/label/cuda-12.4.1 cuda-nvcc cuda-cudart-dev
conda activate auralis-cuda
pip install -e ".[app]"
```

## Build the libraries by hand

Developers can still build the libraries with the scripts in `native/`:

```bash
bash native/build.sh
bash native/build_cuda.sh
bash native/build_cuda.sh --emulate
```

- `build.sh` builds the CPU library (`libauralis`).
- `build_cuda.sh` builds the GPU library (`libauralis_cuda`).
- `build_cuda.sh --emulate` builds a CPU copy of the GPU code for the tests.

On Windows, use `native\build.bat` and `native\build_cuda.bat`.

The libraries go to `auralis/lib/<platform>/`, for example
`auralis/lib/linux-x86_64/`. Build all three together. If one library is older
than the others, the engine sees a version mismatch. It then prints a warning
and falls back to slower code.

## Run the tests

```bash
pip install -e ".[dev,app]"
AURALIS_GPU=0 pytest tests -m "not slow"
```

This is the selection that runs on every push. `pytest tests` runs everything,
including the slow tests (about 20 minutes on 4 cores). Some tests need data
that is not in the repository, for example measurements or licensed libraries.
They are skipped when the data is missing.

## Optional data

Some features use data that you download separately. See
{doc}`../reference/data-licences` for what each folder holds and its licence.

| Folder | Content | Used for |
|---|---|---|
| `data_bras/` | BRAS measurements | Comparing with measurements |
| `data_hrtf/` | The FABIAN measured head | Binaural output with a real head |
| `data_odeon/` | Odeon material library and recordings | Local use only, with an Odeon licence |
