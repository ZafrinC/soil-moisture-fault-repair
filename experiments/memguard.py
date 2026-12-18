"""Memory guard for long held-out runs (one station at a time).

PeakSampler: a daemon thread samples this process's resident memory every second; peak()
returns the largest value since the last reset(), so a station's peak can be logged.
wait_for_ram(): before a station starts, pause while system free (available) RAM is below
`min_gb`, re-checking every `poll_s` seconds; after `max_wait_s` it raises MemoryPause, which the
caller turns into a clean exit (finished stations are already cached).
"""
from __future__ import annotations

import threading
import time

import psutil

GB = 2 ** 30


class MemoryPause(RuntimeError):
    pass


class PeakSampler:
    def __init__(self, interval_s: float = 1.0):
        self.p = psutil.Process()
        self.interval = interval_s
        self._peak = 0
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop.is_set():
            self._peak = max(self._peak, self.p.memory_info().rss)
            time.sleep(self.interval)

    def reset(self):
        self._peak = self.p.memory_info().rss

    def peak_gb(self) -> float:
        return max(self._peak, self.p.memory_info().rss) / GB

    def stop(self):
        self._stop.set()


def free_gb() -> float:
    return psutil.virtual_memory().available / GB


def wait_for_ram(min_gb: float = 2.0, poll_s: float = 30.0, max_wait_s: float = 3600.0, log=print) -> float:
    t0 = time.time()
    f = free_gb()
    if f < min_gb:
        log(f"free RAM {f:.2f} GB < {min_gb} GB: pausing")
    while f < min_gb:
        if time.time() - t0 > max_wait_s:
            raise MemoryPause(f"free RAM stayed below {min_gb} GB for {max_wait_s:.0f} s")
        time.sleep(poll_s)
        f = free_gb()
    return time.time() - t0
