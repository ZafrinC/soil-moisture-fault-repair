"""Leakage guard.

The test fault family must never reach tuning code. This test scans every
tuning module for any reference to `test_family` (import, importlib string,
or attribute) and fails if one is found.

Tuning modules are:
  * every .py file in features/, models/, detectors/, intervals/, policy/, data/
  * faults/train_family.py, faults/severity.py
  * experiments whose file name marks them as development/tuning work
    (contains "_dev", "tune" or "frozen")
  * any .py file anywhere that carries the marker line `# ROLE: tuning`
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TUNING_DIRS = ["features", "models", "detectors", "intervals", "policy", "data"]
TUNING_FILES = ["faults/train_family.py", "faults/severity.py"]
EXP_PATTERN = re.compile(r"(_dev|tune|frozen)", re.I)
TOKEN = re.compile(r"test_family")
SKIP = {".venv", ".git", "__pycache__", "tests"}
MARKER = re.compile(r"^# ROLE: tuning\s*$", re.M)


def _code_lines(p: Path) -> list[tuple[int, str]]:
    out = []
    for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        code = line.split("#", 1)[0]
        out.append((i, code))
    return out


def tuning_modules() -> list[Path]:
    mods: set[Path] = set()
    for d in TUNING_DIRS:
        mods.update((ROOT / d).rglob("*.py"))
    for f in TUNING_FILES:
        if (ROOT / f).exists():
            mods.add(ROOT / f)
    for p in (ROOT / "experiments").glob("*.py"):
        if EXP_PATTERN.search(p.stem):
            mods.add(p)
    for p in ROOT.rglob("*.py"):
        if SKIP & set(p.parts):
            continue
        if MARKER.search(p.read_text(encoding="utf-8", errors="ignore")):
            mods.add(p)
    return sorted(m for m in mods if not (SKIP & set(m.parts)))


def test_tuning_modules_never_reference_test_family():
    hits = []
    for p in tuning_modules():
        for i, code in _code_lines(p):
            if TOKEN.search(code):
                hits.append(f"{p.relative_to(ROOT)}:{i}: {code.strip()}")
    assert not hits, "test fault family referenced in tuning code:\n" + "\n".join(hits)


def test_guard_catches_a_planted_import(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("from faults import test_family\n")
    assert any(TOKEN.search(c) for _, c in _code_lines(bad))
    ok = tmp_path / "ok.py"
    ok.write_text("# test_family is mentioned only in a comment\nx = 1\n")
    assert not any(TOKEN.search(c) for _, c in _code_lines(ok))


def test_test_family_is_not_a_tuning_module():
    tf = ROOT / "faults/test_family.py"
    assert tf.exists()
    assert not MARKER.search(tf.read_text(encoding="utf-8"))
    assert tf not in tuning_modules()


def test_dev_scripts_are_covered():
    names = {p.name for p in tuning_modules()}
    for f in ("e_detect_dev.py", "e_detect_dev_v2.py", "e_recon_dev.py", "e_policy_dev.py", "write_frozen.py"):
        if (ROOT / "experiments" / f).exists():
            assert f in names, f
