# -*- coding: utf-8 -*-
"""One simulation run of the MCP server, in its own process: python -m auralis.mcp.job RUN_DIR."""
import json
import os
import sys
import time
import traceback

from .workspace import _read_json, _write_json, build_simulation


class _Status:
    """status.json of a run, rewritten at most twice a second (and at every new stage)."""

    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, "status.json")
        self.data = _read_json(self.path, {})
        self._last = 0.0

    def update(self, force=True, **kw):
        stage_changed = kw.get("stage", self.data.get("stage")) != self.data.get("stage")
        self.data.update(kw)
        now = time.time()
        if force or stage_changed or now - self._last > 0.5:
            self._last = now
            _write_json(self.path, self.data)


def main(argv=None):
    """Run the job of RUN_DIR/job.json and save its results in RUN_DIR/results."""
    argv = sys.argv[1:] if argv is None else argv
    run_dir = os.path.abspath(argv[0])
    with open(os.path.join(run_dir, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    status = _Status(run_dir)
    status.update(state="running", pid=os.getpid(), started=time.time(), stage="preparing")
    try:
        sim = build_simulation(job)
        res = sim.run(progress=lambda frac, stage: status.update(
            force=False, progress=round(float(frac), 4), stage=stage))
        status.update(stage="saving the responses")
        res.save(os.path.join(run_dir, "results"), wav=True)
    except BaseException as exc:          # noqa: B902  (KeyboardInterrupt and SystemExit too)
        traceback.print_exc()
        status.update(state="failed", finished=time.time(),
                      error="%s: %s" % (type(exc).__name__, exc))
        return 1
    status.update(state="done", progress=1.0, stage="done", finished=time.time(),
                  n_pairs=len(res), duration_s=res.meta.get("duration_s"))
    print("[Auralis] run done: %d pairs in %s s" % (len(res), res.meta.get("duration_s")),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
