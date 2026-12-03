# -*- coding: utf-8 -*-
"""Import of source and receiver positions from a table (webapp/web/src/lib/pointsTable.ts)."""

import json
import os
import pathlib
import shutil
import subprocess
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "webapp", "web", "src", "lib", "pointsTable.ts")


def _node_ok():
    node = shutil.which("node")
    if not node:
        return False
    major = int(subprocess.run([node, "--version"], capture_output=True, text=True)
                .stdout.strip().lstrip("v").split(".")[0])
    return major >= 23                        # runs TypeScript files by stripping the types


def _parse(cases):
    """[(text, scale)] -> parsePointsTable results, through Node."""
    script = """
import { parsePointsTable } from %s;
const cases = JSON.parse(await new Promise((ok) => { let s = ''; process.stdin.on('data', (d) => s += d); process.stdin.on('end', () => ok(s)); }));
console.log(JSON.stringify(cases.map(([t, k]) => parsePointsTable(t, k))));
""" % json.dumps(pathlib.Path(TS).as_uri())
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, "check.mjs")
        with open(f, "w") as fh:
            fh.write(script)
        res = subprocess.run(["node", f], input=json.dumps(cases), capture_output=True,
                             text=True, timeout=60)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


@pytest.mark.skipif(not _node_ok(), reason="needs Node 23+ (TypeScript type stripping)")
def test_tables_with_and_without_header():
    (plain, header, reordered, unknown_header, semi, tsv, spaces, cm, bad) = _parse([
        ["2, 3, 1.5, Row A seat 1\nStage left, 1, 2, 3\n# a comment\n\n4,5,6", 1],
        ["# exported\nx,y,z,name,group\n1,2,3,A1,Row A\n4,5,6,,Row B\n7,8,9,C1,", 1],
        ["Name;Group;Z (m);X (m);Y (m)\nP1;G;1.2;3;4", 1],
        ["a,b,c\n1,2,3", 1],
        ["x;y;z;name\n2,5;3,0;1,2;\"Seat, front\"", 1],
        ["x\ty\tz\n1\t2\t3", 1],
        ["1 2 3 Row A\n4 5 6", 1],
        ["x,y,z\n100,250,120", 0.01],
        ["x,y,z\n1,2\n1,2,three\n1,2,3", 1],
    ])
    assert plain["columns"] is None and plain["errors"] == []
    assert [(p.get("name"), p["position"]) for p in plain["points"]] == [
        ("Row A seat 1", [2, 3, 1.5]), ("Stage left", [1, 2, 3]), (None, [4, 5, 6])]
    assert header["columns"] == ["x", "y", "z", "name", "group"] and header["errors"] == []
    assert [(p.get("name"), p.get("group"), p["position"]) for p in header["points"]] == [
        ("A1", "Row A", [1, 2, 3]), (None, "Row B", [4, 5, 6]), ("C1", None, [7, 8, 9])]
    assert reordered["points"] == [{"name": "P1", "group": "G", "position": [3, 4, 1.2]}]
    # a header that does not name x, y, z is skipped, the lines read in the plain way
    assert unknown_header["columns"] is None
    assert [p["position"] for p in unknown_header["points"]] == [[1, 2, 3]]
    assert semi["points"] == [{"name": "Seat, front", "position": [2.5, 3.0, 1.2]}]
    assert [p["position"] for p in tsv["points"]] == [[1, 2, 3]]
    assert [(p.get("name"), p["position"]) for p in spaces["points"]] == [
        ("Row A", [1, 2, 3]), (None, [4, 5, 6])]
    assert [round(v, 9) for v in cm["points"][0]["position"]] == [1.0, 2.5, 1.2]
    assert [p["position"] for p in bad["points"]] == [[1, 2, 3]]
    assert [e.split(":")[0] for e in bad["errors"]] == ["Line 2", "Line 3"]
