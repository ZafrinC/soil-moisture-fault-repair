"""Shared helpers: timestamped run folders, `latest` copies, RUNLOG entries.

Never overwrite results: each run writes results/<exp>/<YYYYMMDD-HHMM>/.
results/<exp>/latest/ is a plain copy of the newest run (Windows symlinks need
admin rights) with RUN.txt naming the source folder.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def new_run_dir(exp: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d-%H%M")
    d = RESULTS / exp / ts
    k = 1
    while d.exists():          # two runs in the same minute
        k += 1
        d = RESULTS / exp / f"{ts}-{k}"
    d.mkdir(parents=True)
    return d


def publish_latest(exp: str, run_dir: Path) -> Path:
    latest = RESULTS / exp / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)
    (latest / "RUN.txt").write_text(f"copy of {run_dir.relative_to(ROOT).as_posix()}\n")
    return latest


def frozen_hash() -> str:
    f = ROOT / "config/frozen.yaml"
    return hashlib.sha256(f.read_bytes()).hexdigest()[:12] if f.exists() else "n/a (pre-freeze)"


def runlog(command: str, runtime_s: float, status: str, note: str = "") -> None:
    log = RESULTS / "RUNLOG.md"
    if not log.exists():
        log.write_text("# RUNLOG\n\n| date-time | command | frozen hash | runtime | status | note |\n"
                       "|---|---|---|---|---|---|\n")
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"| {datetime.now():%Y-%m-%d %H:%M} | `{command}` | {frozen_hash()} | "
                f"{runtime_s:.0f} s | {status} | {note} |\n")


def low_priority(threads: int = 2) -> None:
    """Lower this process to BELOW_NORMAL priority (Windows) and cap math threads, so a
    concurrent long job (e.g. BRITS training) keeps the CPU. Call before heavy imports."""
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "SMFR_NJOBS"):
        os.environ[v] = str(threads)
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)


class Run:
    """with Run('e1', 'python -m experiments.e1_stations') as r: ... r.dir ..."""

    def __init__(self, exp: str, command: str | None = None):
        self.exp = exp
        self.command = command or "python " + " ".join(sys.argv)
        self.note = ""

    def __enter__(self) -> "Run":
        self.t0 = time.time()
        self.dir = new_run_dir(self.exp)
        return self

    def __exit__(self, et, ev, tb) -> bool:
        status = "ok" if et is None else f"FAILED: {et.__name__}: {ev}"
        if et is None:
            publish_latest(self.exp, self.dir)
        runlog(self.command, time.time() - self.t0, status, self.note)
        return False


def require_frozen() -> dict:
    """Every held-out script calls this first: refuses to run unless config/frozen.yaml matches
    config/frozen.sha256."""
    import yaml
    f, h = ROOT / "config/frozen.yaml", ROOT / "config/frozen.sha256"
    if not (f.exists() and h.exists()):
        raise SystemExit("frozen.yaml / frozen.sha256 missing: held-out scoring is not allowed")
    want = h.read_text().split()[0]
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"frozen.yaml hash mismatch ({got[:12]} != {want[:12]}): refusing to run")
    return yaml.safe_load(f.read_text())
