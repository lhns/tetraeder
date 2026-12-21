"""Mark a `--moe-cache-fit` arm that did not give a result as failed (docs/sessions.md, "Bar").

  fit_failed.py RESULT_JSON RC    RC is the exit code of scripts/llamacpp_cache.sh (or of its timeout / OOM kill)

A server that exited at load, was OOM-killed (rc 137), hit the stage timeout (124) or wrote no JSON leaves no pair: the
file gets "ok": false, "failed": true and "failure" (reason, rc), written whole when it is missing. A result with
"ok": true and rc 0 is left alone. A failed arm is never a pass for the beyond-RAM claim.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def mark(path: Path, rc: int) -> bool:
    """True when the arm failed (and the file says so)."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = None
    if isinstance(d, dict) and d.get("ok") is True and rc == 0:
        return False
    reason = {137: "killed (OOM or SIGKILL)", 124: "timed out"}.get(rc, "no result" if d is None else "run not ok")
    if not isinstance(d, dict):
        d = {"engine": "llamacpp-cache-fit"}
    d.update({"ok": False, "failed": True, "failure": f"{reason}, rc {rc}"})
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return True


if __name__ == "__main__":
    failed = mark(Path(sys.argv[1]), int(sys.argv[2]))
    print(f"fit arm {'FAILED' if failed else 'ok'}: {sys.argv[1]}")
