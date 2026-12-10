"""How many GPUs a wave run takes: the fewest that hold it, then more while they pay."""
from __future__ import annotations

SPLIT_COUNTS = (1, 2, 4)
# A larger count is taken only when it saves at least this share of the wave time, and these
# seconds: a split costs halo exchanges at every step, and a short run gains nothing to see.
MIN_GAIN = 0.10
MIN_GAIN_S = 5.0

# Solver time of one step on n GPUs: STEP_LATENCY_S[n] + air cells / (n * CELL_RATE), fitted
# on B200 cards linked by NVLink (CR3 at 1 to 5 times its automatic transition, 1.2 to 159 M
# air cells, tools/gpu_split_bench.py). The latency holds the kernel launches and, split, the
# exchange of the slab edges: 2 GPUs save 10 % above about 5 M air cells, 4 save 10 % more
# above about 7 M.
CELL_RATE = 7.8e10
STEP_LATENCY_S = {1: 40e-6, 2: 63e-6, 4: 75e-6}


def step_seconds(n, n_air):
    """Solver time of one time step on n GPUs (s), for a grid of n_air air cells."""
    lat = STEP_LATENCY_S.get(int(n), STEP_LATENCY_S[max(STEP_LATENCY_S)])
    return lat + float(n_air) / (int(n) * CELL_RATE)


def split_speedup(n, n_air):
    """How many times faster the solver runs on n GPUs than on one, for n_air air cells."""
    return step_seconds(1, n_air) / step_seconds(n, n_air)


def choose_gpu_count(fits, wave_s, min_gain=MIN_GAIN, min_gain_s=MIN_GAIN_S):
    """The GPU count of a wave run: (n, reason), n None when no count holds it.

    `fits` {n: bool}: the run holds in the memory of n GPUs. `wave_s` {n: s}: its wave time
    on n GPUs. First by memory: the fewest GPUs that hold the run. Then by time: the next
    count that holds it is taken while it saves at least `min_gain` of the time and
    `min_gain_s` seconds."""
    counts = sorted(fits)
    ok = [n for n in counts if fits[n]]
    if not ok:
        return None, "does not fit on %s GPU%s" % (counts[-1], "" if counts[-1] == 1 else "s") \
            if counts else "no GPU"
    n = ok[0]
    reason = ("fits on 1 GPU" if n == 1 else
              "needs %d GPUs: does not fit on fewer" % n)
    for m in ok[1:]:
        gain = wave_s[n] - wave_s[m]
        if gain < min_gain * wave_s[n] or gain < min_gain_s:
            break
        reason += "; %d GPUs are %.1f times faster" % (m, wave_s[ok[0]] / max(wave_s[m], 1e-9))
        n = m
    return n, reason


def parse_request(gpus):
    """'auto' (or None), or a GPU count from 1 to 4: what the user asked for."""
    if gpus in (None, "", "auto"):
        return "auto"
    try:
        n = int(gpus)
    except (TypeError, ValueError):
        raise ValueError("gpus must be 'auto' or a number of GPUs (1, 2 or 4)")
    if n not in SPLIT_COUNTS:
        raise ValueError("gpus must be 'auto', 1, 2 or 4")
    return n


def gpu_env(devices):
    """Environment of a process that runs on `devices` (the 'devices' of a GPU plan, CUDA
    ordinal order): CUDA_VISIBLE_DEVICES names them by UUID, so that they become ordinals
    0..n-1, and AURALIS_FDTD_GPUS splits the wave run over them when there are several (None:
    remove it). Must be applied before the process opens a CUDA context. {} when no device
    is named."""
    if not devices:
        return {}
    return {"CUDA_VISIBLE_DEVICES": ",".join(d["uuid"] for d in devices),
            "AURALIS_FDTD_GPUS": ",".join(str(k) for k in range(len(devices)))
            if len(devices) > 1 else None}


def apply_env(env, environ):
    """Apply gpu_env's result to `environ` (a None value removes the key)."""
    for k, v in env.items():
        if v is None:
            environ.pop(k, None)
        else:
            environ[k] = v


def best_gpus(gpus, n):
    """The n GPUs with the most free memory (ties: the first ones), in ordinal order."""
    pick = sorted(gpus, key=lambda g: (-g["free"], g["ordinal"]))[:n]
    return sorted(pick, key=lambda g: g["ordinal"])
