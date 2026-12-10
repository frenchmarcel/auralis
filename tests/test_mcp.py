# -*- coding: utf-8 -*-
"""The MCP server: its tools called directly, the sandbox, and a stdio round trip with the SDK."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis.mcp import ToolError, Workspace  # noqa: E402
from auralis.mcp import workspace as wsmod  # noqa: E402

FAST = {"n_rays": 2000, "ism_order": 1, "diffraction": False}
MATS = {"walls": "plaster", "floor": "carpet_heavy", "ceiling": "acoustic_tile"}
SRC = [{"name": "talker", "position": [0.8, 1.3, 1.5], "directivity": "voice"}]
RCV = [{"name": "listener", "position": [2.3, 1.1, 1.2], "azimuth_deg": 180}]


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


@pytest.fixture
def ws(tmp_path):
    return Workspace(str(tmp_path))


def _box_obj(path):
    from auralis.io import write_obj
    from auralis.room import Room
    r = Room.shoebox((3.2, 2.6, 2.3))
    write_obj(str(path), r.vertices, r.faces, r.face_layer, r.layer_names)


def _sdk_or_skip():
    try:
        from auralis.mcp.server import sdk
        sdk()
    except ImportError as exc:
        pytest.skip(str(exc))


def test_paths_stay_inside_the_root(ws, tmp_path):
    outside = tmp_path.parent / ("outside_%s.wav" % tmp_path.name)
    outside.write_bytes(b"x")
    for bad in (str(outside), "../" + outside.name, "/etc/passwd", "a/../../x.obj"):
        with pytest.raises(ToolError, match="outside the working directory"):
            ws.path(bad)
    os.symlink(str(outside), str(tmp_path / "link.wav"))
    with pytest.raises(ToolError, match="outside"):
        ws.measure_ir("link.wav")
    with pytest.raises(ToolError, match="outside"):
        ws.load_model("/etc/hosts")
    with pytest.raises(ToolError, match="outside"):
        ws.build_room("x", model="../x.obj")
    assert ws.path("sub/../a.obj") == os.path.join(ws.root, "a.obj")
    assert ws.path(os.path.join(ws.root, "b.wav")) == os.path.join(ws.root, "b.wav")
    with pytest.raises(ToolError, match="room name"):
        ws.build_room("../evil", shoebox=[3, 3, 3])
    with pytest.raises(ToolError, match="not a run id"):
        ws.run_status("../../etc")
    with pytest.raises(ToolError, match="outside"):
        ws.estimate_run(room="x", engine={"hrtf_path": "/tmp/h.npz"})
    with pytest.raises(ToolError, match="outside"):
        ws._check_engine({"hrtf_path": "../h.npz"})
    outside.unlink()


def test_materials_search_and_no_local_library_by_default(ws):
    r = ws.search_materials("plaster")
    assert r["count"] >= 1 and r["bands_hz"] == [125, 250, 500, 1000, 2000, 4000, 8000]
    assert all(len(m["absorption"]) == 7 for m in r["materials"])
    lib = ws.material_library()
    assert lib["materials"] and all(m["library"].startswith(("auralis", "pyroomacoustics"))
                                    for m in lib["materials"])
    assert all(x["redistributable"] for x in lib["libraries"])
    assert ws.get_material("concrete")["id"] == "auralis:concrete"
    with pytest.raises(ToolError, match="no material"):
        ws.get_material("unobtainium")
    with pytest.raises(ToolError, match="unknown category"):
        ws.search_materials(category="nope")


def test_build_describe_and_update_a_room(ws):
    d = ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC,
                      receivers=RCV)
    assert d["ready"] and d["closed"] and abs(d["volume_m3"] - 3.2 * 2.6 * 2.3) < 1e-9
    assert [x["name"] for x in d["layers"]] == ["floor", "ceiling", "walls"]
    assert d["layers"][0]["material"] == "auralis:carpet_heavy"
    assert len(d["reverberation_estimate_s"]["sabine"]) == 7
    assert os.path.isfile(os.path.join(ws.root, "rooms", "box.json"))
    assert ws.list_rooms()["rooms"] == ["box"]
    # the Material the run gets is the one the API resolves from the same name
    import auralis
    job = ws._job("box", None, "survey", None, None)
    sim = wsmod.build_simulation(job)
    ref = auralis.Material.from_library("carpet_heavy")
    got = sim.room.materials["floor"]
    assert got.absorption == ref.absorption and got.scattering == ref.scattering
    u = ws.update_room("box", materials={"floor": {"absorption": [0.3] * 7, "scattering": 0.4,
                                                   "name": "rug"}},
                       temperature_c=24.0)
    assert u["layers"][0]["material"] == "rug" and u["air"]["temperature_c"] == 24.0
    u = ws.update_room("box", materials={"ceiling": {"porous": {
        "sigma": 10000, "thickness_mm": 50, "air_gap_mm": 100}}})
    assert u["layers"][1]["absorption"][2] > 0.5
    with pytest.raises(ToolError, match="no layer"):
        ws.update_room("box", materials={"roof": "plaster"})
    with pytest.raises(ToolError, match="unknown keys"):
        ws.update_room("box", sources=[{"position": [1, 1, 1], "colour": "red"}])
    with pytest.raises(ToolError, match="directivity|unknown"):
        ws.update_room("box", sources=[{"position": [1, 1, 1], "directivity": "trumpet9"}])
    open_room = ws.build_room("half", shoebox=[3, 3, 3], materials="concrete")
    assert not open_room["ready"] and "no source yet" in open_room["warnings"]


def test_models_load_and_check(ws, tmp_path):
    _box_obj(tmp_path / "box.obj")
    m = ws.load_model("box.obj")
    assert m["closed"] and abs(m["volume_m3"] - 3.2 * 2.6 * 2.3) < 1e-3
    assert [x["name"] for x in m["layers"]] == ["floor", "ceiling", "walls"]
    c = ws.check_model("box.obj")
    assert c["closed"] and not c["blocking"]
    d = ws.build_room("frommodel", model="box.obj", materials=MATS, sources=SRC, receivers=RCV)
    assert d["ready"] and d["geometry"]["model"] == "box.obj"
    assert ws.list_files(pattern="*.obj")["files"][0]["path"] == "box.obj"


def test_manifest_runs_and_its_files_stay_inside(ws, tmp_path):
    _box_obj(tmp_path / "box.obj")
    lay = {"absorption": [0.2] * 7, "scattering": 0.2}
    man = {"name": "tiny", "fs": 48000, "duration": 0.3, "engine": dict(FAST, seed=5),
           "geometry": {"obj": "box.obj"},
           "materials": {"floor": lay, "ceiling": lay, "walls": lay},
           "pairs": [{"label": "LS1-MP1", "source": [1.0, 1.0, 1.2],
                      "receiver": [2.2, 1.6, 1.2]}]}
    (tmp_path / "tiny.json").write_text(json.dumps(man))
    e = ws.estimate_run(manifest="tiny.json", mode="manifest")
    assert e["n_pairs"] == 1 and e["ir_length_s"] == 0.3
    assert ws.estimate_run(manifest="tiny.json", mode="survey")["n_pairs"] == 1
    with pytest.raises(ToolError, match="mode"):
        ws.estimate_run(manifest="tiny.json", mode="advanced")
    man["geometry"]["obj"] = "../box.obj"
    (tmp_path / "escape.json").write_text(json.dumps(man))
    with pytest.raises(ToolError, match="outside"):
        ws.estimate_run(manifest="escape.json", mode="manifest")


def test_estimate_both_modes(ws):
    ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC, receivers=RCV)
    e = ws.estimate_run(room="box", mode="survey", engine=FAST)
    assert e["n_pairs"] == 1 and e["wave_s"] == 0 and e["transition_hz"] is None
    e = ws.estimate_run(room="box", mode="default", engine={"fdtd_fcross": 150.0})
    assert e["transition_hz"] == 150.0 and e["memory"] is not None
    with pytest.raises(ToolError, match="mode"):
        ws.estimate_run(room="box", mode="advanced")
    with pytest.raises(ToolError, match="either room"):
        ws.estimate_run()


def test_survey_run_results_auralize_and_measure(ws):
    import auralis
    ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC, receivers=RCV)
    st = ws.run_simulation(room="box", mode="survey", engine=FAST, wait=True, timeout_s=300)
    assert st["state"] == "done", st
    assert ws.list_runs()["runs"][0]["state"] == "done"
    r = ws.get_results(st["id"])
    pair = r["pairs"][0]
    assert (pair["source"], pair["receiver"]) == ("talker", "listener")
    assert len(pair["parameters"]["T30"]) == 7 and 0.0 < pair["parameters"]["STI"] <= 1.0
    assert r["bands"][0] == "125" and r["units"]["T30"] == "s"
    small = ws.get_results(st["id"], parameters=["T30", "STI"])
    assert set(small["pairs"][0]["parameters"]) == {"T30", "STI"}
    with pytest.raises(ToolError, match="unknown parameters"):
        ws.get_results(st["id"], parameters=["RT99"])
    # the run is the API's run of the same room, bit for bit
    job = ws._job("box", None, "survey", FAST, None)
    ref = wsmod.build_simulation(job).run(progress=False)[0]
    saved = auralis.Results.load(os.path.join(ws.root, r["pairs"][0]["files"]["omni"]
                                              .rsplit("/", 1)[0]))[0]
    assert np.array_equal(saved.omni, ref.omni.astype(np.float32).astype(np.float64))
    assert saved.parameters == json.loads(json.dumps(ref.parameters))
    a = ws.auralize(job_id=st["id"], source="talker", receiver="listener", duration_s=1.0)
    assert a["channels"] == 2 and os.path.isfile(os.path.join(ws.root, a["output"]))
    b = ws.auralize(ir_path=pair["files"]["omni"], dry_path=a["output"], output="wet/out.wav")
    assert b["output"] == "wet/out.wav" and b["channels"] == 1
    with pytest.raises(ToolError, match="outside"):
        ws.auralize(ir_path=pair["files"]["omni"], output="/tmp/escape.wav")
    m = ws.measure_ir(pair["files"]["omni"])
    assert len(m["parameters"]["T30"]) == 7


def test_default_mode_runs_the_wave_solver(ws):
    ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC, receivers=RCV)
    st = ws.run_simulation(room="box", mode="default", wait=True, timeout_s=300,
                           engine=dict(FAST, fdtd_fcross=150.0, max_time=0.3))
    assert st["state"] == "done", st
    r = ws.get_results(st["id"], parameters=["T30"])
    assert r["mode"] == "default" and r["transition_hz"] == pytest.approx(150.0)
    assert not r["wave_failed"]


def test_one_run_at_a_time_and_cancel(ws):
    ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC, receivers=RCV)
    st = ws.run_simulation(room="box", mode="survey", engine=FAST)
    assert st["state"] in ("starting", "running", "done")
    if st["state"] != "done":
        with pytest.raises(ToolError, match="one run at a time"):
            ws.run_simulation(room="box", mode="survey", engine=FAST)
    c = ws.cancel_run(st["id"])
    assert c["state"] in ("cancelled", "done")
    with pytest.raises(ToolError, match="needs at least one source"):
        ws.build_room("empty", shoebox=[3, 3, 3], materials="concrete")
        ws.run_simulation(room="empty")


def test_a_failed_run_says_why(ws):
    ws.build_room("box", shoebox=[3.2, 2.6, 2.3], materials=MATS, sources=SRC, receivers=RCV)
    with pytest.raises(ToolError, match="BakeConfig"):
        ws.run_simulation(room="box", engine={"no_such_field": 1})


def test_docs_and_generator(ws):
    pages = ws.read_docs()["pages"]
    assert "scripting/python-api" in pages
    assert "Simulation" in ws.read_docs("scripting/python-api")["text"]
    with pytest.raises(ToolError):
        ws.read_docs("../../README")
    info = ws.server_info()
    assert info["gpu"] is False and "voice" in info["directivities"]
    try:
        import auralis.io.roomgen  # noqa: F401
    except ImportError:
        assert info["room_generator"]["available"] is False
        with pytest.raises(ToolError, match="not installed"):
            ws.generate_room("gen", "shoebox")
        return
    assert info["room_generator"]["available"] is True


def test_cli_check_without_serving(tmp_path):
    from auralis.cli import main
    out = subprocess.run([sys.executable, "-m", "auralis", "mcp", "--root", str(tmp_path),
                          "--check"], cwd=ROOT, capture_output=True, text=True)
    assert "run_simulation" in out.stdout and str(tmp_path) in out.stdout
    assert out.returncode in (0, 1)
    assert main(["mcp", "--root", str(tmp_path / "missing"), "--check"]) == 2


def test_stdio_round_trip_with_the_sdk(tmp_path):
    _sdk_or_skip()
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ, AURALIS_GPU="0",
               PYTHONPATH=os.pathsep.join([ROOT] + [p for p in os.environ.get(
                   "PYTHONPATH", "").split(os.pathsep) if p]))
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "auralis.mcp", "--root", str(tmp_path)],
                                   env=env, cwd=ROOT)

    def failed(res):              # SDK 2.x names it is_error, 1.x isError
        return getattr(res, "is_error", getattr(res, "isError", False))

    def data(res):
        assert not failed(res), res.content
        sc = getattr(res, "structured_content", getattr(res, "structuredContent", None))
        if sc:
            return sc["result"] if isinstance(sc, dict) and list(sc) == ["result"] else sc
        return json.loads(res.content[0].text)

    progress = []

    async def on_progress(p, total, message):
        progress.append((p, message))

    async def session():
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert {"build_room", "run_simulation", "get_results", "auralize"} <= names
                found = data(await s.call_tool("search_materials", {"query": "plaster"}))
                assert found["count"] >= 1
                d = data(await s.call_tool("build_room", {
                    "name": "box", "shoebox": [3.2, 2.6, 2.3], "materials": MATS,
                    "sources": SRC, "receivers": RCV}))
                assert d["ready"]
                bad = await s.call_tool("load_model", {"path": "/etc/hosts"})
                assert failed(bad) and "outside" in bad.content[0].text
                st = data(await s.call_tool("run_simulation", {
                    "room": "box", "mode": "survey", "engine": FAST, "wait": True,
                    "timeout_s": 300}, progress_callback=on_progress))
                assert st["state"] == "done", st
                res = data(await s.call_tool("get_results", {"job_id": st["id"],
                                                             "parameters": ["T30", "STI"]}))
                assert len(res["pairs"][0]["parameters"]["T30"]) == 7
                # measuring a stereo file prints a note in the server process: it must go
                # to stderr, not into the protocol stream
                m = data(await s.call_tool("measure_ir", {
                    "path": res["pairs"][0]["files"]["binaural"]}))
                assert len(m["parameters"]["T30"]) == 7
                mats = await s.read_resource("auralis://materials")
                assert "auralis:concrete" in mats.contents[0].text
                page = await s.read_resource("auralis://docs/scripting/python-api")
                assert "Simulation" in page.contents[0].text

    anyio.run(session)
