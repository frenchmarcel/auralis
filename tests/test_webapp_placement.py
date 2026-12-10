# -*- coding: utf-8 -*-
"""Placement of sources and receivers (webapp/web/src/lib/placement.ts): offsets from several
surfaces at once, moves along a free direction, list reordering. Checked through Node against
the same geometry written with numpy."""

import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "webapp", "web", "src", "lib", "placement.ts")


def _node_ok():
    node = shutil.which("node")
    if not node:
        return False
    major = int(subprocess.run([node, "--version"], capture_output=True, text=True)
                .stdout.strip().lstrip("v").split(".")[0])
    return major >= 23                        # runs TypeScript files by stripping the types


def _call(calls):
    """[(function name, [args])] -> results, through Node."""
    script = """
import * as P from %s;
const calls = JSON.parse(await new Promise((ok) => { let s = ''; process.stdin.on('data', (d) => s += d); process.stdin.on('end', () => ok(s)); }));
console.log(JSON.stringify(calls.map(([f, a]) => P[f](...a))));
""" % json.dumps(pathlib.Path(TS).as_uri())
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, "check.mjs")
        with open(f, "w") as fh:
            fh.write(script)
        res = subprocess.run(["node", f], input=json.dumps(calls), capture_output=True,
                             text=True, timeout=60)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _plane(point, normal, d):
    return {"point": list(map(float, point)), "normal": list(map(float, normal)), "distance": d}


def _reference(planes, ref):
    """The smallest move from ref that puts the point at distance d_i along each unit normal."""
    n = np.array([np.asarray(p["normal"]) / np.linalg.norm(p["normal"]) for p in planes])
    c = np.array([n[i] @ np.asarray(p["point"]) + p["distance"] for i, p in enumerate(planes)])
    return np.asarray(ref) + np.linalg.pinv(n) @ (c - n @ np.asarray(ref))


needs_node = pytest.mark.skipif(not _node_ok(), reason="needs Node 23+ (TypeScript type stripping)")


@needs_node
def test_corner_two_walls_and_floor():
    """0.5 m from two walls and 1.2 m above the floor of a 6 x 4 x 3 m room: (0.5, 0.5, 1.2)."""
    floor = _plane([3, 2, 0], [0, 0, 1], 1.2)
    west = _plane([0, 1, 1.5], [1, 0, 0], 0.5)
    south = _plane([2, 0, 2.0], [0, 1, 0], 0.5)
    corner, two, one = _call([
        ["offsetFromPlanes", [[west, south, floor], [3, 2, 1.5]]],
        ["offsetFromPlanes", [[west, south], [3, 2, 1.7]]],
        ["offsetFromPlanes", [[floor], [3, 2, 0.1]]],
    ])
    assert np.allclose(corner["position"], [0.5, 0.5, 1.2], atol=1e-12)
    assert np.allclose(two["position"], [0.5, 0.5, 1.7], atol=1e-12)      # keeps its height
    assert np.allclose(one["position"], [3, 2, 1.2], atol=1e-12)


@needs_node
def test_oblique_surfaces_match_the_least_move_solution():
    rng = np.random.default_rng(7)
    cases, refs = [], []
    for k in (1, 2, 3):
        while sum(len(c[1][0]) == k for c in cases) < 5:
            planes = [_plane(rng.normal(size=3), rng.normal(size=3), float(rng.uniform(0.1, 2)))
                      for _ in range(k)]
            n = np.array([np.asarray(p["normal"]) / np.linalg.norm(p["normal"]) for p in planes])
            if np.linalg.det(n @ n.T) < 0.1:               # well apart, as the helper requires
                continue
            ref = rng.normal(size=3).tolist()
            cases.append(["offsetFromPlanes", [planes, ref]])
            refs.append(_reference(planes, ref))
    for got, want, (_f, (planes, _r)) in zip(_call(cases), refs, cases):
        x = np.asarray(got["position"])
        assert np.allclose(x, want, atol=1e-9)
        for p in planes:                                   # every offset holds
            n = np.asarray(p["normal"]) / np.linalg.norm(p["normal"])
            assert n @ (x - np.asarray(p["point"])) == pytest.approx(p["distance"], abs=1e-9)


@needs_node
def test_parallel_or_coplanar_normals_are_refused():
    a = _plane([0, 0, 0], [1, 0, 0], 0.5)
    b = _plane([5, 0, 0], [-1, 0.05, 0], 0.5)              # facing wall, 3 degrees off
    c = _plane([0, 0, 0], [0, 1, 0], 0.5)
    d = _plane([0, 0, 0], [1, 1, 0], 0.5)                  # in the plane of a and c
    par, flat, none, four = _call([
        ["offsetFromPlanes", [[a, b], [1, 1, 1]]],
        ["offsetFromPlanes", [[a, c, d], [1, 1, 1]]],
        ["offsetFromPlanes", [[], [1, 1, 1]]],
        ["offsetFromPlanes", [[a, c, a, c], [1, 1, 1]]],
    ])
    assert "parallel" in par["error"] and "corner" in flat["error"]
    assert "error" in none and "three" in four["error"]


@needs_node
def test_free_direction_and_reorder():
    up, diag, zero, r1, r2, r3, same = _call([
        ["moveAlong", [[1, 2, 3], [0, 0, 1], 0.5]],
        ["moveAlong", [[0, 0, 0], [1, 1, 0], 2 ** 0.5]],
        ["moveAlong", [[0, 0, 0], [0, 0, 0], 1]],
        ["reorderById", [[{"id": i} for i in "ABCDE"], ["D"], "B", False]],
        ["reorderById", [[{"id": i} for i in "ABCDE"], ["A", "C"], "E", True]],
        ["reorderById", [[{"id": i} for i in "ABCDE"], ["E", "B"], "A", False]],
        ["reorderById", [[{"id": i} for i in "ABC"], ["B"], "B", True]],
    ])
    assert up == [1, 2, 3.5] and np.allclose(diag, [1, 1, 0]) and zero is None
    assert [x["id"] for x in r1] == list("ADBCE")
    assert [x["id"] for x in r2] == list("BDEAC")
    assert [x["id"] for x in r3] == list("BEACD")          # the block keeps the list order
    assert [x["id"] for x in same] == list("ABC")
    az = _call([["unitFromAzEl", [90, 0]], ["unitFromAzEl", [0, 90]]])
    assert np.allclose(az[0], [0, 1, 0]) and np.allclose(az[1], [0, 0, 1])
