# Start the Auralis web app from a source checkout, with the current Python environment.
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from typing import List, Optional, Sequence

DEFAULT_PORT = 8765
# pip package -> the modules that provide it (python-multipart renamed its module)
REQUIRED = {"fastapi": ("fastapi",), "uvicorn[standard]": ("uvicorn",),
            "python-multipart": ("python_multipart", "multipart")}
# module -> what the app cannot import without it
READERS = {"openpyxl": "xlsx tables", "ezdxf": "DXF models", "rhino3dm": "3DM models",
           "ifcopenshell": "IFC models", "h5py": "SOFA heads and directivities"}
INSTALL_HINT = 'pip install -e ".[app]"   (from the root of the Auralis checkout)'


class LaunchError(RuntimeError):
    """A step of the launch failed. The message says what to do."""


def _is_checkout(root: str) -> bool:
    return os.path.isfile(os.path.join(root, "webapp", "server", "__main__.py"))


def find_checkout(cwd: Optional[str] = None) -> str:
    """Root of the source checkout that holds webapp/.

    Order: AURALIS_SOURCE, the folder above this package (editable install or plain
    checkout), then the current folder and its parents."""
    env = os.environ.get("AURALIS_SOURCE")
    if env:
        if _is_checkout(env):
            return os.path.abspath(env)
        raise LaunchError("AURALIS_SOURCE=%s has no webapp/server folder." % env)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _is_checkout(here):
        return here
    d = os.path.abspath(cwd or os.getcwd())
    while True:
        if _is_checkout(d):
            return d
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    raise LaunchError(
        "The web app needs a source checkout of Auralis (its webapp/ folder is not part of "
        "the installed package). Clone the repository and install it in editable mode:\n"
        "    git clone https://github.com/frenchmarcel/auralis.git && cd auralis\n"
        "    " + INSTALL_HINT + "\n"
        "or run this command from inside a checkout, or set AURALIS_SOURCE to its root.")


def missing_modules(names: Sequence[str]) -> List[str]:
    """The modules of names that this Python cannot import."""
    return [m for m in names if importlib.util.find_spec(m) is None]


def check_dependencies() -> None:
    """Fail on a missing server package; warn on a missing file reader."""
    miss = [pkg for pkg, mods in REQUIRED.items() if len(missing_modules(mods)) == len(mods)]
    if miss:
        raise LaunchError("The web app needs %s, missing from this Python (%s).\nInstall "
                          "them with:\n    %s" % (", ".join(miss), sys.executable,
                                                  INSTALL_HINT))
    for m in missing_modules(list(READERS)):
        print("auralis app: WARNING: %s is not installed: %s cannot be imported "
              "(pip install %s, where a wheel exists for this machine)." % (m, READERS[m], m),
              flush=True)


def check_engine_location(root: str) -> None:
    """Warn when the server will import another copy of the engine than the installed one."""
    import auralis
    installed = os.path.realpath(os.path.dirname(os.path.abspath(auralis.__file__)))
    checkout = os.path.realpath(os.path.join(root, "auralis"))
    if installed != checkout:
        print("auralis app: WARNING: the server runs the engine of the checkout %s, not the "
              "installed one (%s). Its native libraries are those of the checkout: install "
              "with %s to build them there." % (checkout, installed, INSTALL_HINT), flush=True)


def fetch_assets(root: str) -> None:
    """Download the CC0 models and textures once, like start.sh (a failure only warns)."""
    steps = [("assets/visual", "fetch_assets",
              "the CC0 furniture models from Poly Haven (~75 MB, once)",
              "some visual models could not be downloaded; those objects are shown as their "
              "acoustic proxy."),
             ("assets/textures", "fetch_textures",
              "the CC0 surface textures and environment maps from Poly Haven (~41 MB, once)",
              "some textures could not be downloaded; the realistic view shows plain colours "
              "for them.")]
    for folder, module, what, failed in steps:
        if os.path.isfile(os.path.join(root, "webapp", folder, "index.json")):
            continue
        print("auralis app: downloading %s..." % what, flush=True)
        rc = subprocess.call([sys.executable, "-m", "webapp.server." + module], cwd=root)
        if rc != 0:
            print("auralis app: WARNING: " + failed, flush=True)


def build_ui(root: str, rebuild: bool = False) -> None:
    """Build webapp/web into webapp/web/dist with npm when it is missing (or when asked)."""
    web = os.path.join(root, "webapp", "web")
    if os.path.isfile(os.path.join(web, "dist", "index.html")) and not rebuild:
        return
    npm = shutil.which("npm")
    if npm is None:
        raise LaunchError(
            "The interface is not built yet (webapp/web/dist), and npm was not found. Install "
            "Node.js 18 or later with npm (https://nodejs.org, or nvm on Linux and macOS), "
            "open a new terminal, and run 'auralis app' again. It builds the interface once.")
    print("auralis app: building the interface (webapp/web)...", flush=True)
    if not os.path.isdir(os.path.join(web, "node_modules")):
        if subprocess.call([npm, "install"], cwd=web) != 0:
            raise LaunchError("'npm install' failed in %s (see above)." % web)
    if subprocess.call([npm, "run", "build"], cwd=web) != 0:
        raise LaunchError("'npm run build' failed in %s (see above)." % web)


def wait_healthy(proc: subprocess.Popen, port: int, timeout: float = 60.0) -> bool:
    """True once /api/health answers; False if the server exits or the time runs out."""
    url = "http://127.0.0.1:%d/api/health" % port
    t_end = time.time() + timeout
    while time.time() < t_end:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def start_server(root: str, port: int, host: str = "127.0.0.1",
                 no_resume: bool = False) -> subprocess.Popen:
    """Start python -m webapp.server from the checkout and wait until it answers."""
    cmd = [sys.executable, "-m", "webapp.server", "--port", str(port), "--host", host]
    if no_resume:
        cmd.append("--no-resume")
    proc = subprocess.Popen(cmd, cwd=root)
    try:
        ok = wait_healthy(proc, port)
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(15)
        raise
    if not ok:
        rc = proc.poll()
        if rc is None:
            proc.terminate()
            proc.wait(10)
        raise LaunchError("The server did not start on port %d%s. Is the port already in "
                          "use? Try 'auralis app --port %d'."
                          % (port, "" if rc is None else " (exit code %d)" % rc, port + 1))
    return proc


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="auralis app",
        description="Start the Auralis web app: check its packages, download the CC0 assets "
                    "and build the interface the first time, start the local server and "
                    "open the browser. Needs a source checkout.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help="port of the local server (default %d)" % DEFAULT_PORT)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (default: this machine only)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild the interface with npm even if it is already built")
    ap.add_argument("--no-resume", action="store_true",
                    help="mark the jobs a previous server left running as failed instead of "
                         "queueing them again")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of 'auralis app'; returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        root = find_checkout()
        check_dependencies()
        check_engine_location(root)
        fetch_assets(root)
        build_ui(root, rebuild=args.rebuild)
        proc = start_server(root, args.port, host=args.host, no_resume=args.no_resume)
    except LaunchError as exc:
        print("auralis app: ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130
    url = "http://127.0.0.1:%d" % args.port
    print("Auralis is running at %s  (Ctrl+C to stop)" % url, flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception as exc:          # a headless machine has no browser to open
            print("auralis app: could not open a browser (%s); open %s yourself."
                  % (exc, url), flush=True)
    # a launcher stopped with SIGTERM must stop its server too, as with Ctrl+C
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
