# -*- coding: utf-8 -*-
"""The auralis study command: --vary parsing, study files, a small run."""
import json
import os
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis  # noqa: E402
from auralis.cli import main  # noqa: E402
from auralis.study import Vary  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


def _manifest(d):
    room = auralis.Room.shoebox((3.2, 2.6, 2.3))
    man = {"name": "tiny", "fs": 48000, "duration": 0.3,
           "engine": {"n_rays": 1500, "ism_order": 1, "diffraction": False},
           "geometry": {"triangles": room.triangles.tolist(),
                        "tri_mat": room.face_layer.tolist()},
           "materials": {"floor": {"absorption": [0.2] * 7}, "ceiling": {"absorption": [0.3] * 7},
                         "walls": {"absorption": [0.05] * 7}},
           "pairs": [{"label": "S1-R1", "source": [1.0, 1.0, 1.2], "receiver": [2.2, 1.6, 1.2]}]}
    path = os.path.join(d, "tiny.json")
    with open(path, "w") as fh:
        json.dump(man, fh)
    return path


def test_dry_run_lists_the_grid(capsys):
    with tempfile.TemporaryDirectory() as d:
        path = _manifest(d)
        assert main(["study", path, "--vary", "layer=walls:scattering=0.1,0.5",
                     "--vary", "receiver=R1:x=1.8..2.6/3", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "6 variants" in out and "R1 x (m) = 2.6" in out and "walls scattering = 0.5" in out


def test_bad_vary_is_a_clear_error(capsys):
    with tempfile.TemporaryDirectory() as d:
        path = _manifest(d)
        assert main(["study", path, "--vary", "layer=walls:depth=1,2"]) == 2
        assert "depth" in capsys.readouterr().err
        assert main(["study", path]) == 2
        assert "--vary" in capsys.readouterr().err
        assert main(["study", path, "--vary", "layer=roof:scattering=0.1"]) == 2
        assert "roof" in capsys.readouterr().err


def test_study_file_forms():
    v = Vary.from_dict({"layer": "walls", "material": ["plaster", {"absorption": [0.4] * 7,
                                                                   "name": "panel"}]})
    assert v.kind == "material" and v.values[1].name == "panel"
    v = Vary.from_dict({"receiver": "R1", "x": "1..2/3"})
    assert v.axis == "x" and v.values == [1.0, 1.5, 2.0]
    v = Vary.from_dict({"source": "S1", "positions": [[1, 1, 1.5], [2, 1, 1.5]]})
    assert v.values == [(1.0, 1.0, 1.5), (2.0, 1.0, 1.5)]
    assert Vary.from_dict({"transition": [200, 400]}).values == [200.0, 400.0]
    assert Vary.from_dict("layer=walls:thickness=25,50").kind == "thickness"
    with pytest.raises(ValueError):
        Vary.from_dict({"layer": "walls", "source": "S1", "x": [1]})
    with pytest.raises(ValueError):
        Vary.from_dict({"layer": "walls", "colour": [1]})


def test_study_file_runs_and_saves(capsys):
    with tempfile.TemporaryDirectory() as d:
        _manifest(d)
        study = {"manifest": "tiny.json", "name": "walls",
                 "vary": [{"layer": "walls", "material": [{"absorption": [0.05] * 7,
                                                           "name": "hard"},
                                                          {"absorption": [0.4] * 7,
                                                           "name": "soft"}]}],
                 "parameters": ["T30", "C80"]}
        path = os.path.join(d, "study.json")
        with open(path, "w") as fh:
            json.dump(study, fh)
        out = os.path.join(d, "out")
        assert main(["study", path, "-o", out]) == 0
        text = capsys.readouterr().out
        assert "T30" in text and "soft" in text and "study: %s" % out in text
        with open(os.path.join(out, "study.json")) as fh:
            doc = json.load(fh)
        assert [v["labels"]["walls material"] for v in doc["variants"]] == ["hard", "soft"]
        t30 = [v["mean"]["T30"][3] for v in doc["variants"]]
        assert t30[1] < t30[0]
        assert os.path.exists(os.path.join(out, "variant_02", "results.json"))
