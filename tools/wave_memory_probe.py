"""Peak GPU and host memory of each pass of a wave run, with the grid counts that drive it."""
import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from auralis.engine import fdtd as F  # noqa: E402
from auralis.engine import memory as M  # noqa: E402
from auralis.engine.geometry import SceneData  # noqa: E402


class Sampler(threading.Thread):
    """GPU memory of this process (nvidia-smi, all GPUs) and its resident host memory."""

    def __init__(self, dt=0.1):
        super().__init__(daemon=True)
        self.dt, self.stop, self.samples = dt, False, []
        self.gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0") or "0"

    def run(self):
        pid = str(os.getpid())
        while not self.stop:
            gpu = 0
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                for line in out.splitlines():
                    p, _, m = line.partition(",")
                    if p.strip() == pid:
                        gpu += int(m)
            except Exception:
                gpu = -1
            used = -1
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits", "-i", self.gpus],
                                     capture_output=True, text=True, timeout=10).stdout
                used = sum(int(v) for v in out.split()) * 2 ** 20
            except Exception:
                pass
            rss = 0
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
            self.samples.append((time.time(), gpu * 2 ** 20 if gpu >= 0 else used, rss, used))
            time.sleep(self.dt)

    def peak(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        return (max((x[1] for x in s), default=0), max((x[2] for x in s), default=0))


def room_scene(L, W, H, rot_deg, alpha=(0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35)):
    v = np.array([[x, y, z] for z in (0, H) for y in (0, W) for x in (0, L)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 2, 6, 4), (1, 5, 7, 3), (0, 4, 5, 1), (2, 3, 7, 6)]
    tv = np.array([t for a, b, c, d in quads for t in ([v[a], v[b], v[c]], [v[a], v[c], v[d]])])
    ctr = np.array([L / 2, W / 2, H / 2])
    th = np.radians(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    tv = ((tv.reshape(-1, 3) - ctr) @ R.T + ctr).reshape(-1, 3, 3)
    sc = SceneData(np.ascontiguousarray(tv, np.float32), np.zeros(len(tv), np.int32),
                   np.asarray([alpha], np.float32), np.full((1, 7), 0.1, np.float32),
                   np.zeros((1, 7), np.float32), mat_names=["wall"])
    src = ctr + R @ np.array([-0.25 * L, 0.1 * W, 0.0])
    rcv = ctr + R @ np.array([0.2 * L, -0.15 * W, 0.05 * H])
    return sc, src, [rcv], {}


def manifest_scene(path):
    from auralis.engine.project import build_scene, build_config
    d = json.load(open(path))
    man = d.get("manifest", d)
    sc, cfg = build_scene(man, os.path.dirname(os.path.abspath(path))), build_config(man)
    pairs = man.get("pairs") or []
    if pairs and isinstance(pairs[0], dict):
        src = np.asarray(pairs[0]["source"], float)
        rcv = np.asarray(pairs[0]["receiver"], float)
    else:
        src, rcv = np.array([60.0, 1.3, 0.5]), np.array([70.0, -6.8, 1.6])
    opts = dict(conformal=bool(cfg.fdtd_conformal),
                conformal_aniso=bool(cfg.fdtd_conformal_aniso),
                align_grid=bool(cfg.fdtd_align), domain_box=cfg.fdtd_box,
                ppw=float(cfg.fdtd_ppw), order=int(cfg.fdtd_order))
    return sc, src, [rcv], opts


def grid_counts(g):
    """Counts and host bytes of a wave grid (FdtdGrid)."""
    nbytes = sum(v.nbytes for v in vars(g).values() if isinstance(v, np.ndarray))
    return {"n_air": int(getattr(g, "n_air", 0)), "n_faces": int(getattr(g, "n_faces", 0)),
            "n_rfaces": int(getattr(g, "n_rfaces", 0)), "n_links": int(getattr(g, "n_links", 0)),
            "n_pml": int(sum(len(ax["cells"]) for ax in (getattr(g, "pml_axes", None) or ()))),
            "order": int(getattr(g, "order", 0)), "host_grid_bytes": int(nbytes),
            "shape": list(getattr(getattr(g, "vox", None), "shape", ()) or ())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", default="room", help="room, street or a manifest JSON path")
    ap.add_argument("--dims", default="20,15,8", help="room L,W,H (m), or street length,width")
    ap.add_argument("--rot", type=float, default=0.0, help="scene rotation about z (deg)")
    ap.add_argument("--fc", type=float, default=250.0)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--aniso", action="store_true")
    ap.add_argument("--no-conformal", action="store_true")
    ap.add_argument("--dipole", action="store_true", help="directional source (2 runs)")
    ap.add_argument("--kept", type=int, default=0, help="runs inside keep_grids (0: one plain run)")
    ap.add_argument("--duration", type=float, default=0.5)
    ap.add_argument("--fs", type=int, default=8000)
    ap.add_argument("--count-only", action="store_true", help="voxel counts only, no run")
    ap.add_argument("--bake-counts", action="store_true",
                    help="manifest: bake its first pair with the wave band stopped after the "
                         "voxelization, to read the crossover and the counts the bench uses")
    ap.add_argument("--out", default="", help="append one JSON line here")
    a = ap.parse_args()
    dims = [float(x) for x in a.dims.split(",")]
    opts = {}
    if a.scene == "room":
        sc, src, rcvs, opts = room_scene(*dims[:3], a.rot)
    elif a.scene == "street":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from street_bench import street_scene
        sc, R = street_scene(dims[0], dims[1] if len(dims) > 1 else 15.0, rot_deg=a.rot)
        src = R @ np.array([0.3 * dims[0], -1.0, 0.5])
        rcvs = [R @ np.array([0.6 * dims[0], 6.5, 1.6])]
    else:
        sc, src, rcvs, opts = manifest_scene(a.scene)
    opts.setdefault("order", a.order)
    opts.setdefault("conformal", not a.no_conformal)
    opts.setdefault("conformal_aniso", a.aniso)
    rec = {"scene": a.scene, "dims": dims, "rot": a.rot, "fc": a.fc,
           "opts": {k: (v if not isinstance(v, (tuple, list, np.ndarray)) else str(v))
                    for k, v in opts.items()}, "dipole": a.dipole, "kept": a.kept}
    voxes = []
    vox_fn = F.voxelize

    def vox_logged(*x, **k):
        v = vox_fn(*x, **k)
        voxes[:] = [(v, int(k.get("margin_cells", 2)) > 2)]
        return v
    F.voxelize = vox_logged

    def counts():
        v, op = voxes[-1]
        return M.voxel_counts(v.air, op, 14 if op else 0)
    kw = dict(fs=a.fs, duration=a.duration, f_cross=a.fc, speed_of_sound=343.0,
              max_cells=2 ** 40, **opts)
    if a.bake_counts:
        from auralis.engine.project import build_scene, build_config
        from auralis.engine import bake, SourceDef, ReceiverDef
        d = json.load(open(a.scene))
        man = d.get("manifest", d)
        cfg = build_config(man)
        cfg.fdtd_max_cells = 1
        fcs = []
        wdx = F.wave_dx

        def wdx_logged(f, c, ppw=9.0):
            fcs.append(float(f))
            return wdx(f, c, ppw)
        F.wave_dx = wdx_logged
        sc = build_scene(man, os.path.dirname(os.path.abspath(a.scene)))
        bake(sc, SourceDef("s", tuple(src)), ReceiverDef("r", tuple(rcvs[0])), cfg)
        rec.update(fc=fcs[-1] if fcs else 0.0, vox=counts() if voxes else None,
                   cfg_max_cells=int(build_config(man).fdtd_max_cells),
                   cfg_order=int(cfg.fdtd_order))
        print(json.dumps(rec))
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return
    if a.count_only:
        try:
            F.run_low_band(sc, src, rcvs, **dict(kw, max_cells=1))
        except ValueError:
            pass
        rec["vox"] = counts()
        rec["mesh"] = M.mesh_counts(sc.tri_verts, a.fc, 343.0, float(opts.get("ppw", 9.0)),
                                    voxes[-1][1],
                                    volume_m3=(float(np.prod(dims[:3]))
                                               if a.scene == "room" else None))
        print(json.dumps(rec))
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return
    calls = []
    pick = F._pick_fdtd_backend

    def pick_logged(engine, grid=None):
        fn, name = pick(engine, grid)

        def run(*x, **k):
            t0 = time.time()
            try:
                return fn(*x, **k)
            finally:
                calls.append(dict(kind="indexed", backend=name, t0=t0, t1=time.time(),
                                  **(grid_counts(grid) if grid is not None else {})))
        return run, name
    F._pick_fdtd_backend = pick_logged
    from auralis.engine import dense
    run_empty = dense.run_empty

    def run_empty_logged(*x, **k):
        t0 = time.time()
        try:
            return run_empty(*x, **k)
        finally:
            box = k.get("box") or (x[0] if x else None)
            calls.append(dict(kind="dense", t0=t0, t1=time.time(),
                              shape=list(getattr(box, "shape", ()) or ())))
    dense.run_empty = run_empty_logged
    s = Sampler()
    s.start()
    time.sleep(0.5)
    t_start = time.time()
    if a.dipole:
        kw.update(src_axis=np.array([1.0, 0.0, 0.0]), src_first_order=np.full(7, 0.5))
    if a.kept:
        with F.keep_grids():
            for k in range(a.kept):
                ir, info = F.run_low_band(sc, src, rcvs, **kw)
            t_kept = time.time()
            time.sleep(1.0)
            rec["kept_peak_gpu"] = s.peak(t_kept, time.time())[0]
    else:
        ir, info = F.run_low_band(sc, src, rcvs, **kw)
    t_end = time.time()
    time.sleep(0.5)
    s.stop = True
    s.join(5)
    for c in calls:
        c["peak_gpu"], c["peak_rss"] = s.peak(c["t0"], c["t1"])
    rec["vox"] = counts()
    rec.update(n_cells=int(info.n_cells), n_air=int(info.n_air), is_open=bool(info.is_open),
               engine=info.engine, dx=float(info.dx), n_steps=int(info.n_steps),
               total_s=t_end - t_start, calls=calls,
               peak_gpu=s.peak(t_start, t_end)[0],
               peak_rss=s.peak(t_start, t_end)[1],
               maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               gpu_used_before=s.samples[0][3] if s.samples else -1,
               gpu_ctx_min=min((x[1] for x in s.samples if x[1] > 0), default=0))
    print(json.dumps(rec))
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
