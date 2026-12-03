# -*- coding: utf-8 -*-
"""Packaging: the pip build plan, the library folder, the CLI and the app launcher."""

import importlib.util
import json
import os
import socket
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from auralis import applaunch  # noqa: E402
from auralis.engine import native  # noqa: E402


def _load_setup():
    pytest.importorskip("setuptools.command.build", reason="setuptools >= 62.4 needed")
    spec = importlib.util.spec_from_file_location("auralis_setup", os.path.join(ROOT, "setup.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # setup() itself only runs as __main__
    return mod


def test_setup_platform_tag_matches_engine():
    assert _load_setup().platform_tag() == native.platform_tag()


@pytest.mark.parametrize("cuda, emu, nvcc, expect", [
    ("", "", None, (True, False, False)),
    ("", "", "/x/nvcc", (True, True, True)),
    ("0", "", "/x/nvcc", (True, False, False)),
    ("1", "", None, (True, True, True)),
    ("", "1", None, (True, False, True)),
    ("1", "0", "/x/nvcc", (True, True, False)),
])
def test_build_plan(monkeypatch, cuda, emu, nvcc, expect):
    S = _load_setup()
    monkeypatch.setattr(S, "IS_WIN", False)
    monkeypatch.setenv("AURALIS_BUILD_CUDA", cuda)
    monkeypatch.setenv("AURALIS_BUILD_EMU", emu)
    plan = S.plan_build(nvcc)
    got = tuple(plan[n][0] for n in ("libauralis", "libauralis_cuda", "libauralis_cuda_emu"))
    assert got == expect
    # a library left out always says why
    for wanted, _, reason in plan.values():
        assert wanted or reason
    # forcing a library makes its failure fail the install
    assert plan["libauralis_cuda"][1] == (cuda == "1")


def test_build_plan_rejects_bad_value(monkeypatch):
    S = _load_setup()
    monkeypatch.setenv("AURALIS_BUILD_CUDA", "maybe")
    with pytest.raises(SystemExit):
        S.plan_build(None)


def test_build_report_read(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "lib_dir", lambda: str(tmp_path))
    assert native.build_report() is None
    rep = {"libraries": {"libauralis": {"status": "built", "detail": "OK"}}}
    (tmp_path / "build_report.json").write_text(json.dumps(rep))
    assert native.build_report() == rep


def test_app_command_reaches_the_launcher(capsys):
    with pytest.raises(SystemExit) as exc:
        applaunch.main(["--help"])
    assert exc.value.code == 0
    assert "--no-browser" in capsys.readouterr().out
    cli = pytest.importorskip("auralis.cli", reason="no command line module")
    with pytest.raises(SystemExit) as exc:
        cli.main(["app", "--help"])
    assert exc.value.code == 0


def test_find_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("AURALIS_SOURCE", raising=False)
    assert applaunch.find_checkout() == ROOT
    monkeypatch.setenv("AURALIS_SOURCE", str(tmp_path))
    with pytest.raises(applaunch.LaunchError, match="webapp/server"):
        applaunch.find_checkout()


def test_find_checkout_from_cwd(monkeypatch, tmp_path):
    """An installed (non-editable) package finds the checkout from the current folder."""
    monkeypatch.delenv("AURALIS_SOURCE", raising=False)
    monkeypatch.setattr(applaunch, "__file__", str(tmp_path / "site" / "auralis" / "x.py"))
    sub = tmp_path / "repo" / "webapp" / "server"
    sub.mkdir(parents=True)
    (sub / "__main__.py").write_text("")
    deep = tmp_path / "repo" / "docs"
    deep.mkdir()
    assert applaunch.find_checkout(str(deep)) == str(tmp_path / "repo")
    with pytest.raises(applaunch.LaunchError, match="source checkout"):
        applaunch.find_checkout(str(tmp_path))


def test_missing_server_packages(monkeypatch):
    monkeypatch.setattr(applaunch, "missing_modules",
                        lambda names: [n for n in names if n != "fastapi"])
    with pytest.raises(applaunch.LaunchError, match=r"(?s)uvicorn.*python-multipart.*\.\[app\]"):
        applaunch.check_dependencies()


def test_build_ui_without_npm(monkeypatch, tmp_path):
    monkeypatch.setattr(applaunch.shutil, "which", lambda name: None)
    with pytest.raises(applaunch.LaunchError, match="Node.js"):
        applaunch.build_ui(str(tmp_path))
    dist = tmp_path / "webapp" / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("")
    applaunch.build_ui(str(tmp_path))              # already built: npm is not needed
    with pytest.raises(applaunch.LaunchError, match="Node.js"):
        applaunch.build_ui(str(tmp_path), rebuild=True)


def _free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def test_start_server(monkeypatch, tmp_path):
    """The real server starts on a test port with a throwaway project store, then stops."""
    for mod in ("fastapi", "uvicorn"):
        pytest.importorskip(mod, reason="the app packages are not installed")
    if not applaunch.missing_modules(["python_multipart"]) == [] and \
            applaunch.missing_modules(["multipart"]):
        pytest.skip("python-multipart is not installed")
    port = next((p for p in (8766, 8767, 8768) if _free(p)), None)
    if port is None:
        pytest.skip("test ports 8766-8768 are busy")
    store = tmp_path / "projects"
    store.mkdir()
    # a newer version than any bundled one: the store installs no example and starts no job
    (store / "examples.json").write_text(json.dumps({"version": 999}))
    monkeypatch.setenv("AURALIS_PROJECTS", str(store))
    monkeypatch.setenv("AURALIS_GPU", "0")
    proc = applaunch.start_server(ROOT, port, no_resume=True)
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:%d/api/health" % port, timeout=5) as r:
            assert r.status == 200
    finally:
        proc.terminate()
        proc.wait(20)
