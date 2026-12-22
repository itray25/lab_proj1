"""P4: Fail-Closed Metrics Contract & Strict Episode Record Schema.
FORBIDS silent fallbacks such as `r.get("any_cand_passed", r["det_passed"])`.
Every episode record MUST carry full per-candidate official grades, explicit controller vs DetSelector
outcomes, `any_cand_passed`, `acquired_but_missed`, and config version.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from vnext_h4_v2 import CONTRACT_VERSION


class MetricsContractViolationError(ValueError):
    """Fail-closed exception raised when required metric fields or candidate grades are missing."""


REQUIRED_RECORD_FIELDS = (
    "task_id",
    "method",
    "env",
    "subdomain",
    "c0_passed",
    "candidate_ids",
    "candidate_grades",
    "controller_chosen_cid",
    "det_selected_cid",
    "controller_chosen_passed",
    "det_passed",
    "any_cand_passed",
    "acquired_but_missed",
    "ops_seq",
    "total_tokens",
    "config_version",
)


def build_strict_episode_record(
    *,
    method: str,
    task_id: str,
    env: str,
    subdomain: str,
    c0_passed: int,
    candidate_grades: dict[str, dict[str, Any]],
    controller_chosen_cid: str,
    det_selected_cid: str,
    ops_seq: list[str],
    ops_detail: list[dict[str, Any]],
    valid_json_rate: float,
    init_tokens: int,
    add_tokens: int,
    controller_tokens: int = 0,
    config_version: str = CONTRACT_VERSION,
) -> dict[str, Any]:
    """Construct a contract-enforced episode record directly from per-candidate official grades."""
    if not candidate_grades:
        raise MetricsContractViolationError(f"[{method}:{task_id}] candidate_grades cannot be empty.")
    if controller_chosen_cid not in candidate_grades:
        raise MetricsContractViolationError(f"[{method}:{task_id}] controller_chosen_cid '{controller_chosen_cid}' not in candidate_grades.")
    if det_selected_cid not in candidate_grades:
        raise MetricsContractViolationError(f"[{method}:{task_id}] det_selected_cid '{det_selected_cid}' not in candidate_grades.")
    for cid, g in candidate_grades.items():
        if "passed" not in g or g["passed"] is None:
            raise MetricsContractViolationError(f"[{method}:{task_id}] Missing 'passed' score for candidate '{cid}'.")

    ctrl_pass = int(candidate_grades[controller_chosen_cid]["passed"])
    det_pass = int(candidate_grades[det_selected_cid]["passed"])
    any_pass = int(any(int(g["passed"]) == 1 for g in candidate_grades.values()))
    acq_missed_det = int(any_pass == 1 and det_pass == 0)
    acq_missed_ctrl = int(any_pass == 1 and ctrl_pass == 0)

    return {
        "method": method,
        "task_id": task_id,
        "env": env,
        "subdomain": subdomain,
        "c0_passed": int(c0_passed),
        "candidate_ids": list(candidate_grades.keys()),
        "candidate_grades": {
            cid: {"passed": int(g["passed"]), "partial": float(g.get("partial", 0.0)), "status": str(g.get("status", "ok"))}
            for cid, g in candidate_grades.items()
        },
        "n_candidates": len(candidate_grades),
        "controller_chosen_cid": controller_chosen_cid,
        "det_selected_cid": det_selected_cid,
        "controller_chosen_passed": ctrl_pass,
        "det_passed": det_pass,
        "any_cand_passed": any_pass,
        "acquired_but_missed": acq_missed_det,
        "acquired_but_missed_ctrl": acq_missed_ctrl,
        "det_partial": float(candidate_grades[det_selected_cid].get("partial", 0.0)),
        "hidden_status": str(candidate_grades[det_selected_cid].get("status", "ok")),
        "steps": len(ops_seq),
        "ops_seq": list(ops_seq),
        "ops_detail": list(ops_detail),
        "valid_json_rate": round(float(valid_json_rate), 4),
        "init_tokens": int(init_tokens),
        "add_tokens": int(add_tokens),
        "controller_tokens": int(controller_tokens),
        "total_tokens": int(init_tokens + add_tokens + controller_tokens),
        "config_version": config_version,
    }


def validate_episode_record(rec: dict[str, Any]) -> None:
    """Fail-closed validation of a single record before aggregation."""
    missing = [f for f in REQUIRED_RECORD_FIELDS if f not in rec or rec[f] is None]
    if missing:
        raise MetricsContractViolationError(
            f"Record [{rec.get('method')}:{rec.get('task_id')}] missing required fields: {missing}. Silent fallback is FORBIDDEN."
        )
    cgrades = rec["candidate_grades"]
    if not isinstance(cgrades, dict) or set(rec["candidate_ids"]) != set(cgrades.keys()):
        raise MetricsContractViolationError(f"Record [{rec.get('method')}:{rec.get('task_id')}] candidate_ids mismatch candidate_grades.")
    # Cross-check derived fields against candidate_grades
    expected_any = int(any(int(g["passed"]) == 1 for g in cgrades.values()))
    if int(rec["any_cand_passed"]) != expected_any:
        raise MetricsContractViolationError(
            f"Record [{rec.get('method')}:{rec.get('task_id')}] any_cand_passed={rec['any_cand_passed']} != recomputed {expected_any}."
        )
    expected_missed = int(expected_any == 1 and int(rec["det_passed"]) == 0)
    if int(rec["acquired_but_missed"]) != expected_missed:
        raise MetricsContractViolationError(
            f"Record [{rec.get('method')}:{rec.get('task_id')}] acquired_but_missed inconsistent."
        )


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_ci_mean(vals: list[int | float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    arr = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    ms = [float(rng.choice(arr, len(arr), replace=True).mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]


def summarize_strict_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fail-closed aggregation: validates EVERY record and reports explicit denominators for every metric."""
    if not rows:
        raise MetricsContractViolationError("Cannot summarize empty record list.")
    for r in rows:
        validate_episode_record(r)

    n = len(rows)
    c0_ok = [r for r in rows if int(r["c0_passed"]) == 1]
    c0_fail = [r for r in rows if int(r["c0_passed"]) == 0]

    det_k = sum(int(r["det_passed"]) for r in rows)
    ctrl_k = sum(int(r["controller_chosen_passed"]) for r in rows)
    any_k = sum(int(r["any_cand_passed"]) for r in rows)
    missed_det_k = sum(int(r["acquired_but_missed"]) for r in rows)
    resc_k = sum(1 for r in c0_fail if int(r["det_passed"]) == 1)
    reg_k = sum(1 for r in c0_ok if int(r["det_passed"]) == 0)

    by_sd = {}
    for sd in sorted(set(r["subdomain"] for r in rows)):
        sub = [r for r in rows if r["subdomain"] == sd]
        sk = sum(int(r["det_passed"]) for r in sub)
        by_sd[sd] = {"pass_rate": round(sk / len(sub), 4), "frac": f"{sk}/{len(sub)}"}

    return {
        "n": n,
        "det_pass_rate": round(det_k / n, 4),
        "det_frac": f"{det_k}/{n}",
        "det_ci95": bootstrap_ci_mean([int(r["det_passed"]) for r in rows]),
        "controller_chosen_pass_rate": round(ctrl_k / n, 4),
        "controller_chosen_frac": f"{ctrl_k}/{n}",
        "cand_acquisition_rate": round(any_k / n, 4),
        "cand_acquisition_frac": f"{any_k}/{n}",
        "selection_rate_given_any_det": round(det_k / any_k, 4) if any_k > 0 else None,
        "selection_frac_given_any_det": f"{det_k}/{any_k}",
        "acquired_but_missed_count": missed_det_k,
        "rescue_rate_det": round(resc_k / len(c0_fail), 4) if c0_fail else None,
        "rescue_frac": f"{resc_k}/{len(c0_fail)}",
        "regression_rate_det": round(reg_k / len(c0_ok), 4) if c0_ok else None,
        "regression_frac": f"{reg_k}/{len(c0_ok)}",
        "regression_wilson_ci95": wilson_ci(reg_k, len(c0_ok)),
        "valid_json_rate": round(float(np.mean([r["valid_json_rate"] for r in rows])), 4),
        "avg_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        "avg_init_tokens": round(float(np.mean([r["init_tokens"] for r in rows])), 1),
        "avg_add_tokens": round(float(np.mean([r["add_tokens"] for r in rows])), 1),
        "avg_controller_tokens": round(float(np.mean([r["controller_tokens"] for r in rows])), 1),
        "avg_total_tokens": round(float(np.mean([r["total_tokens"] for r in rows])), 1),
        "by_subdomain": by_sd,
    }
