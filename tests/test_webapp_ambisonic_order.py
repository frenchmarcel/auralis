# -*- coding: utf-8 -*-
"""Ambisonic order 1-5 in the web app: the setting, the files written by a run against the
engine's own synthesis, the mix and the zip at 36 channels, the estimate, and the browser's
harmonics and rotation (TypeScript, run by Node) against the engine's."""

import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from auralis.engine import ambidecode  # noqa: E402
from auralis.engine.ir_synthesis import sh_sn3d  # noqa: E402
from auralis.engine.wavio import read_wav, write_wav  # noqa: E402
from webapp.server import sim as simlib  # noqa: E402
from webapp.server.store import default_settings  # noqa: E402

TS_ROTATION = os.path.join(ROOT, "webapp", "web", "src", "audio", "ambiRotation.ts")


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setenv("AURALIS_GPU", "0")


def test_order_setting_is_checked_and_the_engine_never_synthesises_below_order_2():
    assert default_settings()["ambisonic_order"] == 2
    for order in (1, 2, 3, 4, 5):
        eng, _ = simlib.engine_settings(dict(default_settings(), ambisonic_order=order))
        assert eng["ambisonic_order"] == max(2, order)
    for bad in (0, 6, "3", True, 2.5, None):
        with pytest.raises(ValueError, match="ambisonic_order"):
            simlib.engine_settings(dict(default_settings(), ambisonic_order=bad))


def _run(order, root):
    from test_webapp_resume import _store_with_sim
    from webapp.server import runner
    store, m = _store_with_sim(root)
    m["sources"], m["receivers"] = m["sources"][:1], m["receivers"][:1]
    m["settings"]["ambisonic_order"] = order
    store.save_simulation(m)
    runner.run(store.root, m["id"])
    out = store.results_dir(m["id"])
    with open(os.path.join(out, "meta.json")) as fh:
        meta = json.load(fh)
    return store, m, out, meta


def _engine_pair(store, m):
    """The pair as the engine bakes it from the run's own scene and configuration."""
    from auralis.engine.pipeline import bake_pair
    from auralis.engine.project import build_config, build_scene
    from webapp.server import runner
    from webapp.server.library import Library
    geometry = store.get_geometry(m["geometry_id"])
    mesh = store.load_mesh(m["geometry_id"])
    library = Library(os.path.join(store.root, "materials_custom.json"))
    man = simlib.build_manifest(m, mesh, library, simlib.is_open_scene(m["settings"], geometry))
    scene, cfg = build_scene(man, ""), build_config(man)
    runner.choose_engine(cfg)
    s, r = runner.source_def(m["sources"][0], store.root), runner.receiver_def(m["receivers"][0])
    radius = runner.receiver_radii([r], mesh, cfg.rcv_radius)[r.name]
    return bake_pair(scene, s, r, cfg, {}, rcv_radius=radius, own_wave_pass=False)


@pytest.mark.slow   # tens of seconds: left out of the CI run
def test_run_writes_the_engines_responses_and_the_parameters_do_not_depend_on_the_order():
    """Order 5: 36 channels, the engine's synthesis to float32 rounding (bit for bit once cast).
    Orders 1 and 3: the first 4 and 16 of those channels, bit for bit, with the same room
    parameters (W does not depend on the order)."""
    root = tempfile.mkdtemp()
    try:
        runs = {o: _run(o, os.path.join(root, str(o))) for o in (5, 3, 1)}
        store5, m5, out5, meta5 = runs[5]
        a5 = np.load(os.path.join(out5, "irs", "S1__R1_ambi.npy"))
        assert a5.dtype == np.float32 and a5.shape[1] == 36 and meta5["ambisonic_order"] == 5
        ref = _engine_pair(store5, m5)
        assert np.array_equal(a5, np.asarray(ref.ambi, dtype=np.float32))
        for o in (3, 1):
            _store, _m, out, meta = runs[o]
            a = np.load(os.path.join(out, "irs", "S1__R1_ambi.npy"))
            assert meta["ambisonic_order"] == o and a.shape[1] == (o + 1) ** 2
            assert np.array_equal(a, a5[:, :(o + 1) ** 2])
            assert meta["pairs"][0]["metrics"] == meta5["pairs"][0]["metrics"]
            assert np.array_equal(np.load(os.path.join(out, "irs", "S1__R1.npy")),
                                  np.load(os.path.join(out5, "irs", "S1__R1.npy")))

        # the zip: a 36-channel AmbiX file per pair, the README says which order
        from webapp.server import exports
        data = exports.ir_zip(m5, meta5, out5)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            readme = z.read("README.txt").decode()
            assert "36 channels, 5th-order ambisonics" in readme
            p = os.path.join(root, "ambix.wav")
            with open(p, "wb") as fh:
                fh.write(z.read("S1__R1_ambix.wav"))
        y, fs = read_wav(p)
        assert fs == meta5["fs"] and y.shape == a5.shape
        # scaled as the export does (a Python float keeps float32 under numpy 1 and 2 alike)
        assert np.array_equal(y.astype(np.float32), (a5 * float(meta5["ir_scale"]))
                              .astype(np.float32))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_ambisonic_mix_has_every_channel_of_the_ir():
    """A 5th-order mix: 36 channels, each the track convolved with its IR channel."""
    from webapp.server import sounds
    fs, n = 48000, 3000
    rng = np.random.default_rng(4)
    d = tempfile.mkdtemp()
    try:
        x = rng.standard_normal(n) * 0.1
        p = os.path.join(d, "t.wav")
        write_wav(p, x.astype(np.float32), fs)
        x = read_wav(p)[0].reshape(-1)
        h = np.zeros((40, 36))
        for c in range(36):
            h[c, c] = 1.0 / (1 + c)                       # channel c: a delay of c samples
        wav, txt, info = sounds.render([(p, 0.0, "A", None)], [h], fs, os.path.join(d, "o"),
                                       tag="ambix")
        y, _fs = read_wav(wav)
        assert y.shape[1] == 36
        ref = np.zeros((n + 40, 36))
        for c in range(36):
            ref[c:c + n, c] = x / (1 + c)
        k = float((y * ref).sum() / (ref * ref).sum())
        assert np.abs(y - k * ref).max() < 1e-6
        assert "5th-order ambisonic (ACN/SN3D, 36 channels)" in open(txt).read()
        with pytest.raises(ValueError, match="ambisonic order"):
            sounds.ambi_order_of(10)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_estimate_counts_the_channels():
    from test_webapp_resume import _store_with_sim
    from webapp.server.library import Library
    root = tempfile.mkdtemp()
    try:
        store, m = _store_with_sim(root)
        geometry = store.get_geometry(m["geometry_id"])
        mesh = store.load_mesh(m["geometry_id"])
        library = Library(os.path.join(store.root, "materials_custom.json"))
        est = {}
        for o in (1, 2, 5):
            m["settings"]["ambisonic_order"] = o
            est[o] = simlib.estimate_runtime(m, geometry, mesh, library, gpu=False)
        assert est[1]["pairs_s"] == est[2]["pairs_s"] < est[5]["pairs_s"]
        # survey: binaural 2 + ambisonic channels, float32, 4 pairs
        for o in (1, 2, 5):
            want = 4 * 4 * (2 + (o + 1) ** 2) * 48000 * est[o]["ir_length_s"] / 1e6
            assert abs(est[o]["results_mb"] - want) < 0.02 * want + 0.1, (o, est[o])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _node_ok():
    node = shutil.which("node")
    if not node:
        return False
    major = int(subprocess.run([node, "--version"], capture_output=True, text=True)
                .stdout.strip().lstrip("v").split(".")[0])
    return major >= 23                        # runs TypeScript files by stripping the types


@pytest.mark.skipif(not _node_ok(), reason="needs Node 23+ (TypeScript type stripping)")
def test_browser_harmonics_and_head_rotation_match_the_engine():
    """The player's harmonics (orders 1-5), head rotation (yaw then pitch) and yaw closed form
    against ambidecode.rotation_matrix; the channel groups the browser can hold."""
    rng = np.random.default_rng(2)
    v = rng.standard_normal((40, 3))
    dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    angles = [(0.0, 0.0), (37.0, 0.0), (-120.0, 25.0), (200.0, -60.0), (90.0, 89.0)]
    script = """
import * as R from %s;
const dirs = JSON.parse(process.argv[2]);
const angles = JSON.parse(process.argv[3]);
const out = {sh: {}, head: {}, yaw: {}, groups: {}};
for (let o = 1; o <= 5; o++) {
  out.sh[o] = dirs.map((d) => R.shSn3d(d[0], d[1], d[2], o));
  out.head[o] = angles.map(([y, p]) => Array.from(R.headRotationMatrix(y, p, o)));
  out.yaw[o] = angles.map(([y]) => Array.from(R.yawRotationClosedForm(y, o)));
  out.groups[o] = R.channelGroups(R.channelsOf(o));
}
console.log(JSON.stringify(out));
""" % json.dumps(pathlib.Path(TS_ROTATION).as_uri())
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, "check.mjs")
        with open(f, "w") as fh:
            fh.write(script)
        res = subprocess.run(["node", f, json.dumps(dirs.tolist()), json.dumps(angles)],
                             capture_output=True, text=True, timeout=120)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert res.returncode == 0, res.stderr
    ts = json.loads(res.stdout)
    for o in range(1, 6):
        n = (o + 1) ** 2
        assert np.abs(np.array(ts["sh"][str(o)]) - sh_sn3d(dirs, o)).max() < 1e-12
        for k, (yaw, pitch) in enumerate(angles):
            # the field turns by the inverse of the head: yaw back, then pitch
            want = ambidecode.rotation_matrix(o, 0.0, pitch) @ ambidecode.rotation_matrix(o, -yaw)
            got = np.array(ts["head"][str(o)][k]).reshape(n, n)
            assert np.abs(got - want).max() < 1e-10, (o, yaw, pitch)
            got = np.array(ts["yaw"][str(o)][k]).reshape(n, n)
            assert np.abs(got - ambidecode.rotation_matrix(o, yaw)).max() < 1e-10, (o, yaw)
    assert ts["groups"]["4"] == [[0, 25]] and ts["groups"]["5"] == [[0, 25], [25, 11]]


TS_WORKLET = os.path.join(ROOT, "webapp", "web", "src", "audio", "ambiWorklet.ts")


@pytest.mark.skipif(not _node_ok(), reason="needs Node 23+ (TypeScript type stripping)")
def test_rotation_worklet_applies_the_engines_matrix_and_glides_like_set_target_at_time():
    """The AudioWorklet of the player, run by Node on blocks of 128 samples at order 5 (two
    channel groups): settled, out = M in with M the engine's head rotation; after a new target,
    each gain follows target + (start - target) exp(-n / (tau fs))."""
    order, yaw, pitch, tau, fs = 5, 30.0, 10.0, 0.02, 48000
    M = ambidecode.rotation_matrix(order, 0.0, pitch) @ ambidecode.rotation_matrix(order, -yaw)
    n_ch = (order + 1) ** 2
    deg = np.floor(np.sqrt(np.arange(n_ch))).astype(int)
    entries = [[i, j] for i in range(n_ch) for j in range(n_ch) if deg[i] == deg[j]]
    x = np.random.default_rng(3).standard_normal((n_ch, 128))
    script = """
import { ROTATION_WORKLET_SOURCE } from %s;
let Proc = null;
globalThis.AudioWorkletProcessor = class { constructor() { this.port = { onmessage: null }; } };
globalThis.registerProcessor = (_name, cls) => { Proc = cls; };
globalThis.sampleRate = %d;
new Function(ROTATION_WORKLET_SOURCE)();
const [groups, entries, values, x] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const p = new Proc({ processorOptions: { groups, entries, values, tau: %r } });
const run = (input) => {
  const ins = groups.map(([f, c]) => Array.from({ length: c }, (_, k) => Float32Array.from(input[f + k])));
  const outs = groups.map(([, c]) => Array.from({ length: c }, () => new Float32Array(128)));
  p.process(ins, outs);
  return outs.flatMap((o) => o.map((ch) => Array.from(ch)));
};
const settled = run(x);
// a new target, gliding: one channel of degree 1 fed with ones, three blocks
p.port.onmessage({ data: { values: values.map((v) => 2 * v), immediate: false } });
const ones = x.map((_, c) => new Array(128).fill(c === 1 ? 1 : 0));
const glide = [run(ones), run(ones), run(ones)];
console.log(JSON.stringify({ settled, glide }));
""" % (json.dumps(pathlib.Path(TS_WORKLET).as_uri()), fs, tau)
    script = "import { createRequire } from 'module'; const require = createRequire(import.meta.url);\n" + script
    values = [float(M[i, j]) for i, j in entries]
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, "worklet.mjs")
        with open(f, "w") as fh:
            fh.write(script)
        res = subprocess.run(["node", f], input=json.dumps([[[0, 25], [25, 11]], entries, values,
                                                             x.tolist()]),
                             capture_output=True, text=True, timeout=120)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    want = (M @ x.astype(np.float32).astype(np.float64)).astype(np.float32)
    assert np.abs(np.array(out["settled"]) - want).max() < 1e-5
    # channel i of degree 1 now reads g_i1(n) = 2 M_i1 + (M_i1 - 2 M_i1) a^(n + 1)
    a = np.exp(-1.0 / (tau * fs))
    n = np.arange(3 * 128)
    got = np.concatenate([np.array(b)[1:4] for b in out["glide"]], axis=1)
    want = np.array([2 * M[i, 1] - M[i, 1] * a ** (n + 1) for i in (1, 2, 3)])
    assert np.abs(got - want).max() < 1e-6
