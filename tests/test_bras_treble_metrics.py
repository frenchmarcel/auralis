"""Treble's room error format computed from a bench report.csv (BRAS/bras_treble_metrics.py)."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "BRAS"))
import bras_treble_metrics as tm  # noqa: E402

COLS = ["paire", "bande"] + ["%s_%s" % (p, k) for p in ("T20", "T30", "EDT", "C50", "C80", "D50", "Ts")
                             for k in ("sim", "ref")]


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, 1.0) for c in COLS})


def test_microphone_mean_before_the_error(tmp_path):
    rep = tmp_path / "report.csv"
    # two mics whose errors cancel: the mean over the mics is exact, each pair is 20 % off
    _write(rep, [
        {"paire": "LS1-MP1", "bande": "1k", "T30_sim": 1.2, "T30_ref": 1.0, "C80_sim": 1.0, "C80_ref": 3.0},
        {"paire": "LS1-MP2", "bande": "1k", "T30_sim": 0.8, "T30_ref": 1.0, "C80_sim": 2.0, "C80_ref": 2.0},
    ])
    rows = tm.read_report(str(rep))
    s = tm.summary(tm.errors(rows, ("1k",)))
    assert s["T30"] == pytest.approx(0.0)
    assert s["C80"] == pytest.approx(-1.0)          # signed: (1.5 - 2.5)
    s = tm.summary(tm.errors(rows, ("1k",), per_pair=True))
    assert s["T30"] == pytest.approx(20.0)
    assert s["C80"] == pytest.approx(-1.0)


def test_absolute_percent_averaged_over_octaves_and_sources(tmp_path):
    rep = tmp_path / "report.csv"
    _write(rep, [
        {"paire": "LS1-MP1", "bande": "500", "EDT_sim": 1.1, "EDT_ref": 1.0},
        {"paire": "LS1-MP1", "bande": "1k", "EDT_sim": 0.7, "EDT_ref": 1.0},
        {"paire": "LS2-MP1", "bande": "500", "EDT_sim": 2.0, "EDT_ref": 2.0},
        {"paire": "LS2-MP1", "bande": "1k", "EDT_sim": 2.2, "EDT_ref": 2.0},
        {"paire": "LS2-MP1", "bande": "8k", "EDT_sim": 9.0, "EDT_ref": 1.0},   # outside the octaves
    ])
    err = tm.errors(tm.read_report(str(rep)), ("500", "1k"))
    assert err["EDT"]["LS1"] == pytest.approx([10.0, -30.0])
    assert tm.summary(err)["EDT"] == pytest.approx((10 + 30 + 0 + 10) / 4)
    assert tm.main([str(rep), "--bands", "500,1k", "--signed"]) == 0
