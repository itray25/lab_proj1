"""Cumulative RMB Budget Ledger & 300 RMB Hard Pause Guard for v3.1.2-mve."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from v31 import PROJECT_ROOT

LEDGER_PATH = PROJECT_ROOT / "edit_pilot" / "v3_clean" / "budget_ledger_mve.json"
HARD_BUDGET_LIMIT_RMB = 300.0

# Conservative DeepSeek API pricing (RMB per 1M tokens) so spend is NEVER underestimated:
# deepseek-chat / deepseek-reasoner standard cache-miss input = 2.0 RMB/1M, output = 3.0 RMB/1M
INPUT_RMB_PER_1M = 2.0
OUTPUT_RMB_PER_1M = 3.0


class BudgetLimitExceededError(RuntimeError):
    """Raised when cumulative MVE paid API spend reaches or exceeds 300 RMB."""


def estimate_cost_rmb(input_tokens: int, completion_tokens: int, retry_tokens: int = 0) -> float:
    return (
        (float(input_tokens) / 1_000_000.0) * INPUT_RMB_PER_1M
        + (float(completion_tokens + retry_tokens) / 1_000_000.0) * OUTPUT_RMB_PER_1M
    )


def load_ledger() -> dict[str, Any]:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {
        "protocol_version": "v3.1.2-mve-frozen",
        "hard_limit_rmb": HARD_BUDGET_LIMIT_RMB,
        "pricing_rmb_per_1m": {"input": INPUT_RMB_PER_1M, "output": OUTPUT_RMB_PER_1M},
        "cumulative_rmb": 0.0,
        "cumulative_input_tokens": 0,
        "cumulative_output_tokens": 0,
        "entries": [],
    }


def record_spend(stage: str, input_tokens: int, completion_tokens: int, retry_tokens: int = 0, note: str = "") -> dict[str, Any]:
    ledger = load_ledger()
    rmb = estimate_cost_rmb(input_tokens, completion_tokens, retry_tokens)
    ledger["cumulative_input_tokens"] += int(input_tokens)
    ledger["cumulative_output_tokens"] += int(completion_tokens + retry_tokens)
    ledger["cumulative_rmb"] = round(float(ledger["cumulative_rmb"]) + rmb, 4)
    ledger["entries"].append({
        "ts": time.time(),
        "stage": stage,
        "input_tokens": int(input_tokens),
        "completion_tokens": int(completion_tokens),
        "retry_tokens": int(retry_tokens),
        "est_rmb": round(rmb, 4),
        "cumulative_rmb": ledger["cumulative_rmb"],
        "note": note,
    })
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    return ledger


def check_budget_or_raise(stage: str) -> float:
    ledger = load_ledger()
    spent = float(ledger["cumulative_rmb"])
    if spent >= HARD_BUDGET_LIMIT_RMB:
        raise BudgetLimitExceededError(
            f"[BUDGET PAUSE] Cumulative MVE API spend reached {spent:.2f} RMB >= {HARD_BUDGET_LIMIT_RMB:.2f} RMB "
            f"before/during {stage}. Paused cleanly — awaiting user decision."
        )
    return spent
