"""SESSION=remeasure in scripts/session.sh: the stage list of the beyond-RAM pairing (docs/sessions.md)."""

from __future__ import annotations

import re
from pathlib import Path

from test_stage_names import KNOWN, unknown

ROOT = Path(__file__).resolve().parent.parent
SESSION = (ROOT / "scripts" / "session.sh").read_text(encoding="utf-8")


def remeasure_stages() -> list[str]:
    branch = SESSION.split("    remeasure)\n", 1)[1].split("      ;;\n", 1)[0]
    parts = re.findall(r'stages="(?:\$stages )?([^"$]*)"', branch)
    return " ".join(parts).split()


def test_order_puts_the_anchor_tail_last() -> None:
    s = remeasure_stages()
    assert s[:7] == ["disk-curve", "moe-tune", "main-prefetch", "llamacpp-cache-fit", "llamacpp-cache", "main-repeat", "llamacpp-cache-fit-repeat"]
    assert s[-3:] == ["llamacpp-cache-anchor", "llamacpp-cache-anchor-repeat", "main-prefetch-gpugroup"]
    assert len(s) == len(set(s)) == 11


def test_names_are_known() -> None:
    assert not unknown(remeasure_stages(), KNOWN)


def test_smoke_gates_the_download() -> None:
    branch = SESSION.split("    remeasure)\n", 1)[1].split("      ;;\n", 1)[0]
    assert branch.index("moe_cache_fit_smoke.sh") < branch.index("fetch_exit_model.sh") < branch.index("elastic_kv_check") < branch.index("exit_run.sh")
    assert "SESSION_ABORT" in branch


def test_budget_within_the_4h_cap() -> None:
    assert re.search(r"remeasure\) budget=(\d+) ;;", SESSION) and int(re.search(r"remeasure\) budget=(\d+)", SESSION).group(1)) <= 240 - 30
