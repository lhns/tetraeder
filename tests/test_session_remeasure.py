"""SESSION=remeasure in scripts/session.sh: the stage list of the beyond-RAM pairing (docs/sessions.md)."""

from __future__ import annotations

import re
from pathlib import Path

from test_stage_names import KNOWN, unknown

ROOT = Path(__file__).resolve().parent.parent
SESSION = (ROOT / "scripts" / "session.sh").read_text(encoding="utf-8")


def remeasure_stages(six: bool) -> list[str]:
    branch = SESSION.split("    remeasure)\n", 1)[1].split("      ;;\n", 1)[0]
    block = branch.split('if [ "${REMEASURE_HOURS:-4}" = 6 ]; then', 1)[1]
    then, rest = block.split("        else\n", 1)
    part = then if six else rest.split("        fi\n", 1)[0]
    return " ".join(re.findall(r'stages="(?:\$stages )?([^"$]*)"', part)).split()


def test_6h_order_puts_the_anchor_last() -> None:
    s = remeasure_stages(True)
    assert s == ["disk-curve", "moe-tune", "main-prefetch", "llamacpp-cache-fit", "llamacpp-cache", "main-repeat",
                 "llamacpp-cache-fit-repeat", "llamacpp-cache-repeat", "main-prefetch-gpugroup", "llamacpp-cache-anchor"]


def test_4h_is_the_fit_pair_only() -> None:
    assert remeasure_stages(False) == ["disk-curve", "main-prefetch", "llamacpp-cache-fit", "main-repeat",
                                       "llamacpp-cache-fit-repeat", "main-prefetch-gpugroup"]


def test_names_are_known() -> None:
    assert not unknown(remeasure_stages(True) + remeasure_stages(False), KNOWN)


def test_smoke_gates_the_download() -> None:
    branch = SESSION.split("    remeasure)\n", 1)[1].split("      ;;\n", 1)[0]
    assert branch.index("moe_cache_fit_smoke.sh") < branch.index("fetch_exit_model.sh") < branch.index("elastic_kv_check") < branch.index("exit_run.sh")
    assert "SESSION_ABORT" in branch


def test_budgets_follow_the_header_rule() -> None:
    # cap x 0.8 less 25 min
    assert f"4) budget={240 * 8 // 10 - 25}" in SESSION
    assert f"6) budget={360 * 8 // 10 - 25}" in SESSION
