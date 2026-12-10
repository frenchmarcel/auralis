"""GPU and host memory of a wave run, and whether this machine can hold it."""
import os
import subprocess

import numpy as np

# Bytes per element on the GPU. The array sizes of aur_cuda.cu, checked against peaks measured
# on a B200 (tools/wave_memory_probe.py: rooms, streets, the Paris example, 7 to 210 M air cells).
GPU_AIR4 = 73.5      # 6 + 6 int32 neighbours, order mask, 3 coefficients, 3 pressures
GPU_AIR2 = 48.5      # 6 int32 neighbours, 3 coefficients, 3 pressures
GPU_AIR_DRIVE = 8.0  # drive coefficient and buffer, in a grid with walls
GPU_FACE = 64.0      # wall filter of a face (cell, 3 filter pairs, area, state, sorted index)
GPU_LINK_FACE = 50.0  # anisotropic correction: about 4 tangential links (12 bytes) per face
GPU_PML = 36.0       # CPML entry of the indexed grid: 4 int32 indices, 3 profiles, 2 states
GPU_DENSE = 12.0     # 3 pressures a cell of the dense empty box (dense.py)
GPU_DENSE_PML = 44.0  # CPML entry of the dense box (int64 indices)
GPU_CONTEXT = 0.8e9  # CUDA context and allocator of one device (0.78 GB measured)
# Host peak (resident memory) of the grid construction.
HOST_AIR = 200.0     # per air cell: grid tables, conformal correction, float32 copies
HOST_CONFORMAL = 58.0  # the conformal correction's share of HOST_AIR
HOST_CELL = 24.0     # per cell of the box: voxel arrays
HOST_PML = 150.0     # per CPML entry: its tables
HOST_EMPTY = 130.0   # per box cell, when the empty pass of an open domain is indexed
HOST_KEPT_AIR = 65.0  # per air cell, a closed room whose grid a series keeps
HOST_BASE = 0.5e9    # interpreter, libraries, scene
# Largest relative error of the model over the measured runs; the margin covers it.
FIT_ERROR = 0.10
GPU_RESERVE = 0.25e9  # left free on each device for the driver and other kernels
LEGACY_MAX_CELLS = 12_000_000


_WARNED = set()


def warn_once(msg):
    """Print a warning the first time only (a series of runs would repeat it)."""
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(msg)


class WaveMemoryError(ValueError):
    """A wave run refused for its memory; fc_fit is the largest crossover that fits (0: none)."""

    def __init__(self, msg, need=None, fc_fit=0.0):
        super().__init__(msg)
        self.need, self.fc_fit = need, float(fc_fit)


def voxel_counts(air, is_open=False, pml_n=0):
    """Cells, air cells, air/solid faces and CPML entries of a voxel grid (bool air array).
    The faces are counted plane by plane: no copy of the whole grid."""
    air = np.asarray(air, dtype=bool)
    n_faces = 0
    for ax in range(3):
        a = np.moveaxis(air, ax, 0)
        for i in range(a.shape[0] - 1):
            n_faces += int(np.count_nonzero(a[i] != a[i + 1]))
    n_pml = 0
    if is_open and pml_n > 0:
        for ax in range(3):
            a = np.moveaxis(air, ax, 0)
            n_pml += int(np.count_nonzero(a[:pml_n])) + int(np.count_nonzero(a[-pml_n:]))
    return {"n_cells": int(air.size), "n_air": int(np.count_nonzero(air)),
            "n_faces": int(n_faces), "n_pml": int(n_pml), "shape": tuple(air.shape),
            "is_open": bool(is_open)}


def mesh_counts(tri_verts, f_cross, c, ppw=9.0, is_open=False, volume_m3=None,
                margin_cells=2, pml_n=14, domain_box=None):
    """voxel_counts estimated from the mesh alone (no voxelization): box from the extent,
    air from the room volume (closed) or the whole box (open, an upper bound), faces from the
    surface area with the staircase factor of axis-aligned and oblique walls (1.5)."""
    from .fdtd import wave_dx
    dx = wave_dx(f_cross, c, ppw)
    v = np.asarray(tri_verts, dtype=np.float64).reshape(-1, 3)
    lo, hi = v.min(axis=0), v.max(axis=0)
    if domain_box is not None:
        lo, hi = (np.asarray(x, dtype=np.float64) for x in domain_box)
    m = (pml_n + 2) if is_open else margin_cells
    shape = tuple(int(np.ceil((h - l) / dx)) + 1 + 2 * m for l, h in zip(lo, hi))
    n_cells = int(np.prod(shape))
    t = np.asarray(tri_verts, dtype=np.float64).reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    if is_open or not volume_m3:
        n_air = n_cells
    else:
        n_air = min(int(float(volume_m3) / dx ** 3), n_cells)
    n_faces = int(1.5 * area / dx ** 2)
    if is_open:
        n_pml = n_cells - int(np.prod([max(s - 2 * pml_n, 0) for s in shape]))
        n_pml = 3 * n_pml // 2          # corner and edge cells sit in two or three layers
    else:
        n_pml = 0
    return {"n_cells": n_cells, "n_air": n_air, "n_faces": n_faces, "n_pml": n_pml,
            "shape": shape, "is_open": bool(is_open), "dx": dx}


def wave_bytes(counts, order=4, aniso=False, dense_empty=True, kept=False, n_dev=1,
               n_steps=0, n_rec=1, on_gpu=True, conformal=True):
    """Peak memory of one wave run: {"gpu": bytes on the busiest device, "host": bytes,
    "passes": {name: bytes per device}}. An open domain runs the scene, then an empty box
    (dense: 12 bytes a cell; indexed when the grids are kept, and then both stay resident).
    On the CPU the solver's arrays are host memory, on top of the grid construction."""
    na, nf, npml = counts["n_air"], counts["n_faces"], counts.get("n_pml", 0)
    o4 = int(order) == 4
    air_b = (GPU_AIR4 if o4 else GPU_AIR2) + (GPU_AIR_DRIVE if nf else 0.0)
    face_b = GPU_FACE + (GPU_LINK_FACE if aniso else 0.0)
    scene = air_b * na + face_b * nf + GPU_PML * npml + 4.0 * n_steps * max(n_rec, 1)
    n_dev = max(int(n_dev), 1)
    passes = {"scene": GPU_CONTEXT + scene / n_dev}
    host_air = HOST_AIR - (0.0 if conformal else HOST_CONFORMAL)
    host = HOST_BASE + host_air * na + HOST_CELL * counts["n_cells"] + HOST_PML * npml
    if counts.get("is_open"):
        n_box = counts["n_cells"]
        if dense_empty and not kept:
            passes["empty"] = GPU_CONTEXT + (GPU_DENSE * n_box + GPU_DENSE_PML * npml) / n_dev
        else:
            empty = (GPU_AIR4 if o4 else GPU_AIR2) * n_box + GPU_PML * npml
            passes["empty"] = GPU_CONTEXT + empty / n_dev
            host += HOST_EMPTY * n_box
            if kept:
                passes["kept"] = GPU_CONTEXT + (scene + empty) / n_dev
    elif kept:
        host += HOST_KEPT_AIR * na
    gpu = max(passes.values())
    if not on_gpu:
        host += (gpu - GPU_CONTEXT) * n_dev
        gpu = 0.0
    return {"gpu": float(gpu), "host": float(host), "passes": passes, "n_dev": n_dev,
            "on_gpu": bool(on_gpu)}


def _visible_gpus():
    """nvidia-smi ids of the CUDA ordinals (CUDA_VISIBLE_DEVICES), None: all in order."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is None:
        return None
    return [x.strip() for x in v.split(",") if x.strip() != ""]


def visible_gpus():
    """The GPUs a new process can use, in CUDA ordinal order (CUDA_VISIBLE_DEVICES honoured):
    [{"ordinal", "index" (nvidia-smi), "uuid", "name", "free", "total" (bytes)}], read through
    nvidia-smi (no CUDA context opened). [] when nvidia-smi cannot answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,"
                              "memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    rows = []
    for line in out.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5:
            try:
                rows.append({"index": p[0], "uuid": p[1], "name": p[2],
                             "free": float(p[3]) * 2 ** 20, "total": float(p[4]) * 2 ** 20})
            except ValueError:
                continue
    vis = _visible_gpus()
    if vis is not None:
        rows = [r for v in vis for r in rows if v in (r["index"], r["uuid"])]
    for k, r in enumerate(rows):
        r["ordinal"] = k
    return rows


def gpu_memory(devices=None):
    """[(free, total) bytes] of the GPUs a run uses (CUDA ordinals, None: ordinal 0), read
    through nvidia-smi (no CUDA context opened). None when nvidia-smi cannot answer."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    rows = []
    for line in out.stdout.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4:
            try:
                rows.append((p[0], p[1], float(p[2]) * 2 ** 20, float(p[3]) * 2 ** 20))
            except ValueError:
                continue
    if not rows:
        return None
    vis = _visible_gpus()
    if vis is not None:
        sel = [r for v in vis for r in rows if v in (r[0], r[1])]
    else:
        sel = rows
    ords = sorted(set(devices)) if devices else [0]
    got = [sel[k] for k in ords if 0 <= k < len(sel)]
    if len(got) != len(ords):
        return None
    return [(r[2], r[3]) for r in got]


def host_available():
    """Host memory a new allocation can take (MemAvailable, bytes), None if unknown."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return float(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None


def budget(on_gpu, devices=None):
    """{"gpu": usable bytes per device or None, "host": usable bytes or None, "source": str}.
    The fit error is taken off the free memory, plus a fixed reserve on each device."""
    host = host_available()
    out = {"gpu": None, "gpu_total": None, "n_dev": len(set(devices)) if devices else 1,
           "host": None if host is None else host / (1.0 + FIT_ERROR)}
    if on_gpu:
        mem = gpu_memory(devices)
        if mem:
            free = min(f for f, _ in mem)
            out["gpu"] = max(free - GPU_RESERVE, 0.0) / (1.0 + FIT_ERROR)
            out["gpu_total"] = min(t for _, t in mem)
    return out


def fits(need, bud, on_gpu):
    """'' when the run fits the budget, else the reason."""
    gb = 1e9
    if on_gpu and bud.get("gpu") is not None and need["gpu"] > bud["gpu"]:
        return ("needs %.1f GB on each of %d GPU(s), %.1f GB usable (free memory less a %.0f %% "
                "margin)" % (need["gpu"] / gb, need["n_dev"], bud["gpu"] / gb, 100 * FIT_ERROR))
    if bud.get("host") is not None and need["host"] > bud["host"]:
        return ("needs %.1f GB of host memory, %.1f GB usable" % (need["host"] / gb,
                                                                  bud["host"] / gb))
    return ""


def largest_fitting_fc(fc, need, bud, on_gpu):
    """Crossover that brings the run within its budget, from the cube law of the cell count
    (faces go as the square: the cube is the safe side); 0 if no budget is known."""
    ratios = []
    if on_gpu and bud.get("gpu"):
        ratios.append((bud["gpu"] - GPU_CONTEXT) / max(need["gpu"] - GPU_CONTEXT, 1.0))
    if bud.get("host"):
        ratios.append((bud["host"] - HOST_BASE) / max(need["host"] - HOST_BASE, 1.0))
    if not ratios or min(ratios) <= 0.0:
        return 0.0
    return float(fc) * min(min(ratios), 1.0) ** (1.0 / 3.0) * 0.98
