# Build hook of pip install: compiles the native libraries with the scripts in native/.
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from setuptools import Command, setup
from setuptools.command.build import build as _build
from setuptools.dist import Distribution

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:                       # setuptools < 70.1
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

HERE = os.path.dirname(os.path.abspath(__file__))
NATIVE = os.path.join(HERE, "native")
IS_WIN = sys.platform.startswith("win")


def platform_tag():
    """The folder name auralis/engine/native.py searches (kept identical to its platform_tag)."""
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    if sys.platform.startswith("linux"):
        osname = "linux"
    elif sys.platform == "darwin":
        osname = "macos"
        if machine == "aarch64":
            machine = "arm64"
    elif IS_WIN:
        osname = "windows"
    else:
        osname = sys.platform
    return "%s-%s" % (osname, machine)


def find_nvcc():
    """nvcc on PATH, else in CUDA_HOME or CUDA_PATH."""
    p = shutil.which("nvcc")
    if p:
        return p
    for var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(var)
        if root:
            c = os.path.join(root, "bin", "nvcc.exe" if IS_WIN else "nvcc")
            if os.path.isfile(c):
                return c
    return None


def _flag(name):
    """'1', '0' or '' (automatic) for an AURALIS_BUILD_* variable."""
    v = os.environ.get(name, "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return "1"
    if v in ("0", "false", "no", "off"):
        return "0"
    if v:
        raise SystemExit("%s=%r: use 1, 0, or leave it unset" % (name, v))
    return ""


def plan_build(nvcc):
    """Which libraries to build: {name: (wanted, required, reason)}.

    The CPU library is always attempted. The GPU library is built when nvcc is found
    (AURALIS_BUILD_CUDA=1 makes it required, =0 skips it). Its CPU emulation, which only the
    tests use, follows the GPU library unless AURALIS_BUILD_EMU says otherwise."""
    cuda = _flag("AURALIS_BUILD_CUDA")
    emu = _flag("AURALIS_BUILD_EMU")
    plan = {"libauralis": (True, False, "")}
    if cuda == "0":
        plan["libauralis_cuda"] = (False, False, "AURALIS_BUILD_CUDA=0")
    elif cuda == "1":
        plan["libauralis_cuda"] = (True, True, "")
    elif nvcc:
        plan["libauralis_cuda"] = (True, False, "")
    else:
        plan["libauralis_cuda"] = (False, False, "nvcc not found (set CUDA_HOME, or "
                                                  "AURALIS_BUILD_CUDA=1 to require it)")
    if emu == "0":
        plan["libauralis_cuda_emu"] = (False, False, "AURALIS_BUILD_EMU=0")
    elif emu == "1":
        plan["libauralis_cuda_emu"] = (True, True, "")
    elif IS_WIN:
        plan["libauralis_cuda_emu"] = (False, False, "no emulation build on Windows")
    else:
        wanted = plan["libauralis_cuda"][0]
        plan["libauralis_cuda_emu"] = (wanted, False, "" if wanted else
                                       "follows the GPU library (AURALIS_BUILD_EMU=1 "
                                       "builds it anyway)")
    return plan


def _command(name):
    if IS_WIN:
        return {"libauralis": ["cmd", "/c", "build.bat"],
                "libauralis_cuda": ["cmd", "/c", "build_cuda.bat"]}[name]
    script = {"libauralis": ["build.sh"], "libauralis_cuda": ["build_cuda.sh"],
              "libauralis_cuda_emu": ["build_cuda.sh", "--emulate"]}[name]
    return ["bash", os.path.join(NATIVE, script[0])] + script[1:]


def _banner(lines):
    bar = "*" * 78
    sys.stderr.write("\n%s\n%s\n%s\n\n" % (bar, "\n".join("* " + ln for ln in lines), bar))
    sys.stderr.flush()


class build_native(Command):
    """Compile libauralis (and the CUDA library when possible) into auralis/lib/<platform>/."""

    description = "build the Auralis native libraries with the scripts in native/"
    user_options = []

    def initialize_options(self):
        self.build_lib = None
        self.editable_mode = False
        self.inplace = False
        self._outputs = []

    def finalize_options(self):
        self.set_undefined_options("build", ("build_lib", "build_lib"))

    def _target_dir(self):
        # an editable install imports auralis from the source tree: the libraries go there,
        # where the tests and the developer scripts expect them too
        root = HERE if (self.editable_mode or self.inplace) else self.build_lib
        return os.path.join(root, "auralis", "lib", platform_tag())

    def run(self):
        nvcc = find_nvcc()
        plan = plan_build(nvcc)
        target = self._target_dir()
        if not (self.editable_mode or self.inplace):
            # build/ survives between in-tree builds: never ship a library of an earlier build
            shutil.rmtree(target, ignore_errors=True)
        os.makedirs(target, exist_ok=True)
        env = dict(os.environ)
        if nvcc and not shutil.which("nvcc"):
            env["PATH"] = os.path.dirname(nvcc) + os.pathsep + env.get("PATH", "")
        report = {"platform": platform_tag(), "python": sys.version.split()[0],
                  "nvcc": nvcc, "aur_cuda_arch": os.environ.get("AUR_CUDA_ARCH"),
                  "libraries": {}}
        problems = []
        tmp = tempfile.mkdtemp(prefix="auralis-native-")
        out = os.path.join(tmp, "out")
        os.makedirs(out)
        scratch = os.path.join(tmp, "scratch")
        os.makedirs(scratch)
        # a TMPDIR that exists: the scripts (mktemp) and nvcc write there, and a stale TMPDIR
        # in the environment would fail the build for no reason of its own
        env["TMPDIR"] = env["TMP"] = env["TEMP"] = scratch
        try:
            for name, (wanted, required, reason) in plan.items():
                if not wanted:
                    report["libraries"][name] = {"status": "skipped", "detail": reason}
                    self._warn_stale(target, name, problems)
                    print("auralis: %s skipped: %s" % (name, reason))
                    continue
                status, detail = self._build_one(name, out, env)
                report["libraries"][name] = {"status": status, "detail": detail}
                if status != "built":
                    if required:
                        _banner(["Auralis: %s failed to build and was required "
                                 "(AURALIS_BUILD_* = 1)." % name] + detail.splitlines()[-20:])
                        raise SystemExit("auralis: required native library %s failed" % name)
                    problems.append("%s failed to build; last lines:" % name)
                    problems += ["    " + ln for ln in detail.splitlines()[-12:]]
                    self._warn_stale(target, name, problems)
                elif "WARNING" in detail:
                    problems.append("%s: %s" % (name, detail))
            # move the fresh libraries in only now: a failed build never leaves a half-written
            # file in place of a working one
            for fn in sorted(os.listdir(out)):
                if fn.endswith((".so", ".dylib", ".dll")):
                    dst = os.path.join(target, fn)
                    shutil.copy2(os.path.join(out, fn), dst + ".new")
                    os.replace(dst + ".new", dst)
                    self._outputs.append(dst)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rep = os.path.join(target, "build_report.json")
        with open(rep, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        self._outputs.append(rep)
        cpu_ok = report["libraries"]["libauralis"]["status"] == "built"
        if not cpu_ok:
            problems.insert(0, "No CPU library: Auralis is installed in PURE PYTHON and is much "
                               "slower. Install a C++17 compiler (g++ or clang++; Visual Studio "
                               "on Windows) and reinstall.")
        if problems:
            _banner(["Auralis native build: WARNING"] + problems +
                    ["Report: %s" % rep, "Run 'auralis info' to see what the engine loads."])
        print("auralis: native libraries -> %s" % target)

    def _build_one(self, name, out, env):
        """Run one build script with its output redirected to out; (status, log)."""
        cmd = _command(name)
        env = dict(env, AURALIS_LIB_DIR=out)
        print("auralis: building %s: %s" % (name, " ".join(cmd)))
        try:
            p = subprocess.run(cmd, cwd=NATIVE, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        except OSError as exc:
            return "failed", "cannot run %s: %s" % (cmd[0], exc)
        sys.stdout.write(p.stdout)
        if p.returncode != 0:
            return "failed", p.stdout.strip() or "exit code %d" % p.returncode
        # keep what tells the build apart (toolkit, GPU architecture), not the temporary paths
        keep = [ln.strip() for ln in p.stdout.splitlines()
                if ln.startswith(("nvcc found", "built for", "WARNING"))]
        return "built", "; ".join(keep)

    @staticmethod
    def _warn_stale(target, name, problems):
        for ext in (".so", ".dylib", ".dll"):
            for fn in (name + ext, name[3:] + ext):
                old = os.path.join(target, fn)
                if os.path.isfile(old):
                    problems.append("An older %s stays in %s; if its version differs from the "
                                    "fresh libraries, the engine warns and falls back." % (fn, target))

    def get_outputs(self):
        # editable installs keep the libraries in the source tree, outside the wheel
        return [] if (self.editable_mode or self.inplace) else list(self._outputs)

    def get_output_mapping(self):
        return {}

    def get_source_files(self):
        return []


class build(_build):
    sub_commands = _build.sub_commands + [("build_native", None)]


class BinaryDistribution(Distribution):
    """Marks the wheel platform-specific: it carries compiled libraries."""

    def has_ext_modules(self):
        return True


cmdclass = {"build": build, "build_native": build_native}
if _bdist_wheel is not None:
    class bdist_wheel(_bdist_wheel):
        """py3-none-<platform>: the libraries are loaded with ctypes, not bound to a CPython ABI."""

        def get_tag(self):
            _, _, plat = super().get_tag()
            return "py3", "none", plat

    cmdclass["bdist_wheel"] = bdist_wheel

if __name__ == "__main__":
    setup(cmdclass=cmdclass, distclass=BinaryDistribution)
