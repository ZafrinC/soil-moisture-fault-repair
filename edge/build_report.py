"""E11 build report: flash/RAM from the PlatformIO build and per-component sizes from the ELF objects.

Usage: python -m edge.build_report   (after `pio run` in edge/esp32; reads results/e11_build.log)
Writes results/e11_build/<ts>/{build_summary.csv,component_sizes.csv}.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
from pathlib import Path

import pandas as pd

from experiments.common import ROOT, Run, require_frozen

B = ROOT / "edge/esp32/.pio/build/esp32dev"


def main():
    require_frozen()
    log = (ROOT / "results/e11_build.log").read_text(errors="ignore")
    ram = re.search(r"RAM:.*?used (\d+) bytes from (\d+) bytes", log)
    fl = re.search(r"Flash:.*?used (\d+) bytes from (\d+) bytes", log)
    size = glob.glob(os.path.expanduser("~/.platformio/packages/toolchain-xtensa*/bin/*-size.exe"))[0]
    rows = []
    for o in sorted((B / "src").glob("*.o")):
        out = subprocess.run([size, "-A", str(o)], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.match(r"^(\.\S+)\s+(\d+)", line)
            if m and int(m.group(2)) > 0:
                rows.append({"object": o.stem, "section": m.group(1), "bytes": int(m.group(2))})
    S = pd.DataFrame(rows)

    def tot(obj, pat):
        d = S[(S.object == obj) & S.section.str.contains(pat)]
        return int(d.bytes.sum())
    comp = pd.DataFrame([
        {"component": "lgbm_edge model (m2cgen C, 100 trees x 7 leaves)", "flash_bytes": tot("lgbm_edge.c", r"text|literal"),
         "ram_bytes": 0},
        {"component": "detector code (CUSUM + ACI + gate)", "flash_bytes": tot("detector.c", r"text|literal"), "ram_bytes": 0},
        {"component": "detector tables (ACI quantile table + residual scale)", "flash_bytes": tot("detector.c", r"rodata"),
         "ram_bytes": 0},
        {"component": "test harness: 1000 stored feature vectors + reference outputs", "flash_bytes":
         tot("main.cpp", r"rodata\._ZL"), "ram_bytes": tot("main.cpp", r"bss")},
    ])
    summ = pd.DataFrame([{"ram_used_bytes": int(ram.group(1)), "ram_total_bytes": int(ram.group(2)),
                          "ram_used_pct": round(100 * int(ram.group(1)) / int(ram.group(2)), 1),
                          "flash_used_bytes": int(fl.group(1)), "flash_total_bytes": int(fl.group(2)),
                          "flash_used_pct": round(100 * int(fl.group(1)) / int(fl.group(2)), 1),
                          "board": "esp32dev (arduino framework, -O2)"}])
    with Run("e11_build") as run:
        summ.to_csv(run.dir / "build_summary.csv", index=False)
        comp.to_csv(run.dir / "component_sizes.csv", index=False)
        S.to_csv(run.dir / "object_sections.csv", index=False)
        print(summ.to_string())
        print(comp.to_string())
        run.note = f"RAM {summ.ram_used_bytes[0]} B, flash {summ.flash_used_bytes[0]} B"


if __name__ == "__main__":
    main()
