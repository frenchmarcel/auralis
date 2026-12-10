# -*- coding: utf-8 -*-
"""Hit and miss counters of the engine's in-process caches, read by parametric studies."""
from __future__ import annotations

from collections import Counter

# the caches counted: "scene" (edges, edge pairs and surface sizes, pipeline.scene_cached),
# "voxels" (wave-solver voxel grid), "conformal" (its conformal corrections), "calibration"
# (free-field calibration of the wave solver) and "wall_fit" (fitted wall admittances)
COUNTS: Counter = Counter()


def count(cache: str, hit: bool) -> None:
    """One lookup of `cache`: a hit (reused) or a miss (built)."""
    COUNTS[(cache, "hit" if hit else "miss")] += 1


def snapshot() -> dict:
    """The counters now: {(cache, "hit" | "miss"): n}."""
    return dict(COUNTS)


def since(before: dict) -> dict:
    """Lookups since `before` (a snapshot): {cache: {"hit": n, "miss": n}}, caches used only."""
    out = {}
    for (cache, kind), n in COUNTS.items():
        d = n - before.get((cache, kind), 0)
        if d:
            out.setdefault(cache, {"hit": 0, "miss": 0})[kind] = d
    return out
