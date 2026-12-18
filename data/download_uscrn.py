"""Download NOAA USCRN hourly02 files for CONUS stations.

Usage: python -m data.download_uscrn [--years 2019 ... 2025] [--workers 8]

Writes data/raw/<year>/<file>.txt and data/raw/stations.tsv. Files that already
exist with non-zero size are skipped, so the script can be re-run safely.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "sm-fault-repair research downloader"}


def list_year(base: str, year: int) -> list[str]:
    r = requests.get(f"{base}{year}/", headers=UA, timeout=60)
    r.raise_for_status()
    return sorted(set(re.findall(r'href="(CRNH0203-\d{4}-[^"]+\.txt)"', r.text)))


def fetch(url: str, dest: Path, retries: int = 4) -> tuple[str, int]:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.name, 0
    for k in range(retries):
        try:
            r = requests.get(url, headers=UA, timeout=120)
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return dest.name, len(r.content)
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2 ** k)
    raise AssertionError


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config/base.yaml").read_text())["data"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=cfg["years"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    raw = ROOT / cfg["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    st = requests.get(cfg["stations_url"], headers=UA, timeout=60)
    st.raise_for_status()
    (raw / "stations.tsv").write_bytes(st.content)

    excl = tuple(f"-{s}_" for s in cfg["exclude_states"])
    jobs = []
    for y in a.years:
        (raw / str(y)).mkdir(exist_ok=True)
        for f in list_year(cfg["source_url"], y):
            if any(e in f for e in excl):
                continue
            jobs.append((f"{cfg['source_url']}{y}/{f}", raw / str(y) / f))
    print(f"{len(jobs)} files to check", flush=True)

    t0, total, fails = time.time(), 0, []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, u, d): u for u, d in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                total += fu.result()[1]
            except Exception as e:  # noqa: BLE001
                fails.append(str(e))
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} {total/1e6:.0f} MB {time.time()-t0:.0f}s", flush=True)
    print(f"done: {total/1e6:.0f} MB new, {len(fails)} failures, {time.time()-t0:.0f}s")
    for f in fails:
        print("FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
