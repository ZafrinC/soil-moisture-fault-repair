"""Every held-out script must check the frozen hash and refuse to run without it."""
import hashlib
import re
from pathlib import Path

import pytest

import experiments.common as C

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = sorted(p for p in (ROOT / "experiments").glob("e*.py") if re.match(r"e(3|4|5|7|8|9|10)_", p.stem))


def test_all_heldout_scripts_exist():
    names = {p.stem.split("_")[0] for p in HELDOUT}
    assert names == {"e3", "e4", "e5", "e7", "e8", "e9", "e10"}


@pytest.mark.parametrize("p", HELDOUT, ids=lambda p: p.stem)
def test_script_calls_setup_first(p):
    src = p.read_text(encoding="utf-8")
    assert "from experiments.heldout import" in src and "setup" in src
    body = src.split("def main():", 1)[1]
    first = [l.strip() for l in body.splitlines() if l.strip()][0]
    assert first.startswith(("F = setup()", "setup()")), first


def test_setup_requires_frozen_outside_smoke():
    src = (ROOT / "experiments/heldout.py").read_text(encoding="utf-8")
    assert "F = require_frozen()" in src


def test_require_frozen_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "config").mkdir()
    with pytest.raises(SystemExit):
        C.require_frozen()                                   # missing
    f = tmp_path / "config/frozen.yaml"
    f.write_text("a: 1\n")
    (tmp_path / "config/frozen.sha256").write_text("0" * 64 + "  frozen.yaml\n")
    with pytest.raises(SystemExit):
        C.require_frozen()                                   # mismatch
    (tmp_path / "config/frozen.sha256").write_text(hashlib.sha256(f.read_bytes()).hexdigest() + "  frozen.yaml\n")
    assert C.require_frozen() == {"a": 1}
