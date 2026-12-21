"""scripts/fit_failed.py: a fit arm without a result is recorded as failed, never as a pass."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import fit_failed  # noqa: E402


def test_missing_json_is_failed(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    assert fit_failed.mark(f, 137)
    d = json.loads(f.read_text())
    assert d["ok"] is False and d["failed"] is True and "OOM" in d["failure"]


def test_not_ok_result_keeps_its_data(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"ok": False, "error": "x", "load_s": 3}))
    assert fit_failed.mark(f, 1)
    d = json.loads(f.read_text())
    assert d["failed"] is True and d["load_s"] == 3 and d["error"] == "x"


def test_ok_result_is_left_alone(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"ok": True, "decode_tok_s": 3.0}))
    assert not fit_failed.mark(f, 0)
    assert "failed" not in json.loads(f.read_text())


def test_ok_json_but_nonzero_rc_is_failed(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"ok": True}))
    assert fit_failed.mark(f, 124)
    assert "timed out" in json.loads(f.read_text())["failure"]
