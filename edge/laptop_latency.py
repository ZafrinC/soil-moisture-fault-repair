"""E11 comparison: single-core laptop latency of lgbm_edge on the same vectors as the ESP32.

Usage: python -m edge.laptop_latency
1. m2cgen C code compiled with the local gcc (-O2) into a native harness (edge/laptop_main.c),
   pinned to one core; prints mean/p95 latency and the largest difference from Python.
2. LightGBM's own single-row predict (num_threads=1) for reference.
Writes results/e11/<ts>/laptop_latency.json via experiments.common.Run.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments.common import ROOT, Run, require_frozen

E = ROOT / "edge/esp32"


def read_arr(txt, name):
    m = re.search(rf"{name}\[\d+\] = \{{(.*?)\}};", txt, re.S)
    return np.array([float(v.strip().rstrip("f")) for v in m.group(1).split(",") if v.strip()])


def main():
    F = require_frozen()
    with Run("e11", "python -m edge.laptop_latency") as run:
        out = {}
        gcc = shutil.which("gcc")
        if gcc:
            d = Path(tempfile.mkdtemp())
            exe = d / "edge_bench.exe"
            subprocess.run([gcc, "-O2", "-I", str(E / "include"), "-o", str(exe), str(ROOT / "edge/laptop_main.c"),
                            str(E / "src/lgbm_edge.c"), "-lm"], check=True)
            out.update(json.loads(subprocess.run([str(exe)], capture_output=True, text=True).stdout))
            out["c_compiler"] = subprocess.run([gcc, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        txt = (E / "include/test_vectors.h").read_text()
        nf = int(re.search(r"#define N_FEAT (\d+)", txt).group(1))
        X = read_arr(txt, "VEC_X").reshape(-1, nf)
        from experiments.e_recon_dev import load_dev
        from models import reconstructors as R
        dev = load_dev()
        m = R.LGBMDelta(**F["reconstructors"]["lgbm_edge"], name="lgbm_edge")
        m.params["n_jobs"] = 1
        m.fit(dev)
        b = m.m.booster_
        lat = []
        for x in X:
            t = time.perf_counter_ns()
            b.predict(x[None, :], num_threads=1)
            lat.append((time.perf_counter_ns() - t) / 1000)
        out.update({"lightgbm_py_latency_us_mean": float(np.mean(lat)),
                    "lightgbm_py_latency_us_p95": float(np.percentile(lat, 95))})
        (run.dir / "laptop_latency.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        run.note = f"C mean {out.get('c_latency_us_mean')} us, pass {out.get('c_pass_1e-5')}; LightGBM py {out['lightgbm_py_latency_us_mean']:.1f} us"


if __name__ == "__main__":
    main()
