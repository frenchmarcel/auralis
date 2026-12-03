# -*- coding: utf-8 -*-
"""The auralis command: every subcommand on small inputs, and python -m auralis."""
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.cli import main  # noqa: E402
from auralis.engine.wavio import read_wav, write_wav  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


def _manifest(d):
    room = auralis.Room.shoebox((3.2, 2.6, 2.3))
    man = {"name": "tiny", "fs": 48000, "duration": 0.3,
           "engine": {"n_rays": 2000, "ism_order": 1, "diffraction": False},
           "geometry": {"triangles": room.triangles.tolist(),
                        "tri_mat": room.face_layer.tolist()},
           "materials": {"floor": {"absorption": [0.2] * 7}, "ceiling": {"absorption": [0.3] * 7},
                         "walls": {"absorption": [0.05] * 7}},
           "pairs": [{"label": "S1-R1", "source": [1.0, 1.0, 1.2], "receiver": [2.2, 1.6, 1.2]}]}
    path = os.path.join(d, "tiny.json")
    with open(path, "w") as fh:
        json.dump(man, fh)
    return path


def _json_out(text):
    """The JSON document a command printed after the engine's log lines."""
    starts = [0] + [i + 1 for i, ch in enumerate(text[:-1]) if ch == "\n"]
    for k in starts:
        if text[k:k + 1] in ("{", "["):
            try:
                return json.loads(text[k:])
            except ValueError:
                continue
    raise ValueError("no JSON document in the output")


def _decay_wav(path, fs=48000, t60=0.6):
    t = np.arange(int(1.2 * fs)) / fs
    ir = np.random.default_rng(1).standard_normal(len(t)) * 10 ** (-3.0 * t / t60)
    write_wav(path, 0.5 * ir / np.abs(ir).max(), fs)
    return path


def test_info_and_version(capsys):
    assert main(["--version"]) == 0
    assert auralis.__version__ in capsys.readouterr().out
    assert main(["info"]) == 0
    assert "native CPU library" in capsys.readouterr().out
    assert main(["info", "--json"]) == 0
    assert _json_out(capsys.readouterr().out)["version"] == auralis.__version__
    assert main([]) == 1


def test_run_and_estimate(capsys):
    d = tempfile.mkdtemp()
    path = _manifest(d)
    out = os.path.join(d, "out")
    assert main(["run", path, "-o", out, "-q"]) == 0
    with open(os.path.join(out, "results.json")) as fh:
        doc = json.load(fh)
    assert doc["pairs"][0]["source"] == "S1" and doc["pairs"][0]["parameters"]["T30"]
    assert os.path.exists(os.path.join(out, "S1__R1.wav"))
    assert os.path.exists(os.path.join(out, "parameters.csv"))
    capsys.readouterr()
    assert main(["estimate", path, "--gpu", "no"]) == 0
    assert _json_out(capsys.readouterr().out)["n_pairs"] == 1
    assert main(["estimate", path, "--mode", "default", "--gpu", "no"]) == 0
    assert _json_out(capsys.readouterr().out)["transition_hz"] > 0
    assert main(["run", os.path.join(d, "missing.json")]) == 2


def test_params_and_auralize(capsys):
    d = tempfile.mkdtemp()
    ir = _decay_wav(os.path.join(d, "ir.wav"))
    assert main(["params", ir]) == 0
    assert "T30" in capsys.readouterr().out
    assert main(["params", ir, "--json"]) == 0
    p = _json_out(capsys.readouterr().out)
    assert abs(p["T30"][3] - 0.6) < 0.06
    csv_path = os.path.join(d, "p.csv")
    assert main(["params", ir, "--csv", csv_path]) == 0 and os.path.exists(csv_path)
    dry = os.path.join(d, "dry.wav")
    write_wav(dry, np.sin(np.arange(4800) * 0.05) * 0.3, 48000)
    out = os.path.join(d, "wet.wav")
    assert main(["auralize", ir, dry, "-o", out]) == 0
    wet, fs = read_wav(out)
    assert fs == 48000 and abs(np.abs(wet).max() - 0.9) < 1e-6


def test_materials(capsys):
    assert main(["materials", "plaster"]) == 0
    assert "plaster" in capsys.readouterr().out.lower()
    assert main(["materials", "--json"]) == 0
    assert len(_json_out(capsys.readouterr().out)) > 5


def test_app_convert_and_check_delegate(monkeypatch, capsys):
    calls = []
    fake = types.ModuleType("auralis.applaunch")
    fake.main = lambda argv: calls.append(list(argv)) or 0
    monkeypatch.setitem(sys.modules, "auralis.applaunch", fake)
    monkeypatch.setattr(auralis, "applaunch", fake, raising=False)
    assert main(["app", "--port", "8767", "--no-browser"]) == 0
    assert calls == [["--port", "8767", "--no-browser"]]

    seen = []
    io = types.ModuleType("auralis.io")
    io.cli = types.SimpleNamespace(convert=lambda argv: seen.append(("convert", argv)) or 0,
                                   check=lambda argv: seen.append(("check", argv)) or 1)
    monkeypatch.setitem(sys.modules, "auralis.io", io)
    monkeypatch.setitem(sys.modules, "auralis.io.cli", io.cli)
    monkeypatch.setattr(auralis, "io", io, raising=False)
    assert main(["convert", "box.dxf", "box.obj", "--unit", "mm"]) == 0
    assert main(["check", "box.dxf"]) == 1               # not closed: the reader's exit code
    assert seen == [("convert", ["box.dxf", "box.obj", "--unit", "mm"]),
                    ("check", ["box.dxf"])]


def test_missing_parts_fail_clearly(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "auralis.applaunch", None)
    assert main(["app"]) == 2
    assert "not installed" in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, "auralis.io", None)
    monkeypatch.setitem(sys.modules, "auralis.io.cli", None)
    assert main(["check", "x.dxf"]) == 2
    assert "auralis.io" in capsys.readouterr().err


def test_python_dash_m():
    out = subprocess.run([sys.executable, "-m", "auralis", "--version"], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "auralis %s" % auralis.__version__
