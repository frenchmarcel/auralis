# -*- coding: utf-8 -*-
"""auralis.materials: get / search / all over the built-in library, the shipped data, and the app on top."""

import hashlib
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import auralis.materials as am  # noqa: E402
from auralis.materials import library as lib  # noqa: E402

# the only files allowed in auralis/data: redistributable data and its licence
SHIPPED = {"pyroomacoustics_materials.json", "pyroomacoustics_LICENSE.txt"}
# digest of the preset and pyroomacoustics entries the app served before auralis.materials
# existed (pure data, platform independent): the move must not change a single value
GOLDEN_DATA = "c6f126c38f708b6b2f0410e2"


@pytest.fixture(autouse=True)
def _fresh_cache():
    am.reload()
    yield
    am.reload()


def test_package_data_is_redistributable_only():
    files = set(os.listdir(lib.DATA_DIR)) - {"__pycache__"}
    assert files == SHIPPED, "unexpected files in auralis/data: %s" % sorted(files - SHIPPED)
    with open(os.path.join(lib.DATA_DIR, "pyroomacoustics_LICENSE.txt")) as fh:
        assert "Permission is hereby granted" in fh.read()


def test_entries_are_complete_and_bounded():
    mats = am.all(include_local=False)
    assert len(mats) > 100
    assert len({m.id for m in mats}) == len(mats)
    for m in mats:
        assert len(m.absorption) == len(am.BANDS_HZ) == 7
        assert all(0.0 <= a <= am.ALPHA_MAX for a in m.absorption)
        assert m.absorption_63 is None or 0.0 <= m.absorption_63 <= am.ALPHA_MAX
        assert 0.0 <= m.scattering <= 1.0 and len(m.transmission) == 7
        assert m.source and m.license and m.redistributable
    assert {x["id"] for x in am.libraries(include_local=False)} == {"auralis", "pyroomacoustics"}


def test_get_by_id_key_and_name():
    c = am.get("auralis:concrete")
    assert c.name == "Concrete" and c.category == "Hard surfaces" and c.library == "auralis"
    assert am.get("concrete") is c and am.get("  CONCRETE ") is c
    assert am.get("wood_panel") is am.get("Wood panel")
    assert am.get("drywall").transmission[0] > 0               # presets keep their transmission
    g = am.get("auralis:ground_A")
    assert g.physical["model"] == "delany_bazley" and g.category == "Outdoor ground"
    with pytest.raises(KeyError, match="close names"):
        am.get("concret")
    d = c.to_dict()
    assert d["absorption"] == list(c.absorption) and json.dumps(d)


def test_get_refuses_an_ambiguous_name(monkeypatch):
    mats = am.all(include_local=False)
    twin = am.LibraryMaterial(**dict(mats[0].to_dict(), id="pyroomacoustics:twin",
                                     absorption=mats[0].absorption,
                                     transmission=mats[0].transmission))
    monkeypatch.setitem(am._CACHE, True, tuple(mats) + (twin,))
    with pytest.raises(ValueError, match="use an id"):
        am.get(mats[0].name)


def test_search():
    hits = am.search("carpet")
    assert hits and all("carpet" in (m.name + m.description + m.id).lower() for m in hits)
    both = am.search("heavy carpet")
    assert both and set(m.id for m in both) <= set(m.id for m in hits)
    ground = am.search(category="outdoor ground")
    assert len(ground) == 7 and all(m.id.startswith("auralis:ground_") for m in ground)
    assert all(m.library == "pyroomacoustics" for m in am.search("", library="pyroomacoustics"))
    assert len(am.search()) == len(am.all())
    with pytest.raises(ValueError, match="known"):
        am.search("x", category="No such category")
    with pytest.raises(ValueError, match="known"):
        am.search("x", library="nope")


def test_shipped_data_unchanged():
    data = lib.preset_materials() + lib.pyroomacoustics_materials()
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:24]
    assert digest == GOLDEN_DATA


def test_local_odeon_library_is_read_from_its_folder_only(tmp_path, monkeypatch):
    li8 = tmp_path / "Material.Li8"
    li8.write_text("1 {Product name=Test wall}{Category=Walls}\n"
                   "0.30 0.20 0.10 0.10 0.10 0.10 0.10 0.10\n"
                   "2 {Product name=Transparent}\n1 1 1 1 1 1 1 1\nend\n", encoding="utf-8")
    monkeypatch.setenv(lib.ODEON_ENV, str(li8))
    m = am.get("odeon_local:1")
    assert not m.redistributable and "research" in m.license
    assert m.absorption_63 == 0.3 and m.absorption_full == (0.3, 0.2) + (0.1,) * 6
    assert all(x.library != "odeon_local" for x in am.all(include_local=False))
    assert len(am.search(library="odeon_local")) == 1          # 'Transparent' means no surface
    monkeypatch.setenv(lib.ODEON_ENV, str(tmp_path / "missing.Li8"))
    am.reload()
    assert all(x.library != "odeon_local" for x in am.all())


def test_builders():
    a = am.porous_alpha("miki", 10000, 50, 0)
    assert len(a) == 7 and a[-1] > a[0]
    p = am.perforated_alpha(kind="perforated", size_mm=5, t_mm=12, open_pct=8, plenum_mm=200,
                            wool_mm=50)
    assert len(p) == 7 and all(0.0 <= x <= 1.0 for x in p)


def test_app_library_uses_the_package(tmp_path):
    from webapp.server.library import Library
    app = Library(str(tmp_path / "materials_custom.json"))
    assert app.builtin == lib.builtin_materials()
    listing = app.all()
    assert listing["bands_hz"] == list(am.BANDS_HZ)
    assert [m["id"] for m in listing["materials"]] == [m.id for m in am.all()]
    for d in listing["materials"]:
        m = am.get(d["id"])
        assert list(m.absorption) == d["absorption"] and m.scattering == d["scattering"]
        assert m.absorption_63 == d["absorption_63"] and m.clipped == d["clipped"]
    from webapp.server import library as app_lib
    assert app_lib.porous_alpha is am.porous_alpha and app_lib.PRA_FILE == lib.PRA_FILE
