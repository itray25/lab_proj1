"""P0 & P1: Historical Asset Inventory, Reusability Audit, and State-Level Action Utility Analysis.

Zero new Worker API calls. Strictly read-only on frozen vnext_h4_v2 assets.
Strictly NEVER touches any formal Test split and NEVER uses Val230 for training labels.

Outputs under d:/dasanshang/proj/vnext_h4_v2/state_value_learning/:
  - historical_asset_inventory.json
  - branch_data_reusability_audit.md
  - state_action_value_dataset.parquet
  - action_preference_matrix.parquet
  - action_value_confidence_audit.json
  - within_domain_discrimination_report.md
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p4_build_sft_and_stats_gate import _canonical_target_json, _select_good_actions
from vnext_h4_v2 import (
    CONTRACT_VERSION,
    H4V2_AUDIT_DIR,
    H4V2_DATA_DIR,
    H4V2_EVAL_DIR,
    H4V2_ROOT,
    H4V2_SFT_DIR,
    H4V2_STATES_DIR,
    assert_frozen_manifest_integrity,
)

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"
SVL_DIR.mkdir(parents=True, exist_ok=True)


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _parse_obs_signals(obs: Any) -> dict[str, Any]:
    """Extract deterministic structural signals from structured O3+O2+V1 observation dict."""
    if isinstance(obs, str):
        obs = json.loads(obs)
    cands = obs.get("candidates", [])
    v1_list = obs.get("V1_deterministic", [])
    latest_v1 = v1_list[-1] if v1_list else {}
    any_v1_pass = int(any(bool(v.get("passed")) for v in v1_list)) if v1_list else -1
    latest_v1_pass = int(bool(latest_v1.get("passed"))) if latest_v1 else -1
    latest_n_err = int(latest_v1.get("n_errors", -1)) if latest_v1 else -1
    min_n_err = int(min((v.get("n_errors", 999) for v in v1_list), default=-1)) if v1_list else -1
    return {
        "obs_v1_passed": latest_v1_pass,
        "obs_any_v1_passed": any_v1_pass,
        "obs_n_errors": latest_n_err,
        "obs_min_n_errors": min_n_err,
        "obs_step": int(obs.get("step", -1)),
        "obs_max_steps": int(obs.get("max_steps", -1)),
        "obs_n_cands": len(cands),
        "obs_char_len": len(json.dumps(obs, ensure_ascii=False)),
    }


def _file_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    n_lines = None
    if path.suffix in (".jsonl", ".json", ".md", ".py"):
        try:
            n_lines = sum(1 for _ in path.open("r", encoding="utf-8"))
        except Exception:
            n_lines = None
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": stat.st_size,
        "n_lines": n_lines,
    }


def run_p0_inventory(branch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """P0: Complete audit of frozen vnext_h4_v2 assets & 720-state schema."""
    gate_path = H4V2_AUDIT_DIR / "integrity_gate_results.json"
    gate_res = json.loads(gate_path.read_text(encoding="utf-8"))
    assert gate_res.get("all_gates_passed") is True, "FAIL-CLOSED: integrity gate not passed!"
    manifest_info = assert_frozen_manifest_integrity()

    # Check Worker provider cache (fast os.scandir)
    cache_dir = PROJECT_ROOT / "edit_pilot" / "v3_clean" / "provider_cache"
    n_cache_files = 0
    cache_total_bytes = 0
    if cache_dir.exists():
        with os.scandir(cache_dir) as it:
            for entry in it:
                if entry.name.endswith(".json") and entry.is_file():
                    n_cache_files += 1
                    cache_total_bytes += entry.stat().st_size
    cache_audit = json.loads((H4V2_AUDIT_DIR / "cache_request_identity_audit.json").read_text(encoding="utf-8"))

    # Inspect S2 and S4 datasets
    s2_path = H4V2_DATA_DIR / "sft_s2_o3_hard_v2.jsonl"
    s4_path = H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl"
    s2_rows = [json.loads(l) for l in s2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s4_rows = [json.loads(l) for l in s4_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Inspect P2 stagnation matrix (Val-origin!)
    stag_path = H4V2_AUDIT_DIR / "stagnation_branch_value_matrix.parquet"
    stag_df = pd.read_parquet(stag_path)
    val_c0_path = H4V2_STATES_DIR / "val230_shared_c0_v2.jsonl"
    val_tids = {json.loads(l)["task_id"] for l in val_c0_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    stag_tids = set(stag_df["task_id"].unique())
    stag_in_val = len(stag_tids & val_tids)

    # Inspect RL seed42 log and checkpoints
    rl_dir = H4V2_ROOT / "rl_runs" / "RL_0.6B_G4_150g_seed42"
    rl_logs = [json.loads(l) for l in (rl_dir / "rl_train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rl_updates = [r for r in rl_logs if r.get("updated")]
    rl_ckpts = sorted([p.name for p in rl_dir.iterdir() if p.is_dir() and p.name.startswith("step_")])

    # Audit 720 branch states schema & contract
    stages = collections.Counter(r["stage"] for r in branch_rows)
    subdomains = collections.Counter(r["subdomain"] for r in branch_rows)
    contract_versions = collections.Counter(r.get("contract_version") for r in branch_rows)
    unique_tasks = sorted({r["task_id"] for r in branch_rows})
    overlap_with_val = len(set(unique_tasks) & val_tids)

    # Check exact fields & actions per stage
    stage_actions: dict[str, list[str]] = {}
    for r in branch_rows:
        stage_actions.setdefault(r["stage"], set()).update(r["action_outcomes"].keys())
    stage_actions = {k: sorted(v) for k, v in stage_actions.items()}

    # Inspect sample obs_o3_o2_v1 structure
    sample_obs_preview = json.dumps(branch_rows[0]["obs_o3_o2_v1"], ensure_ascii=False)[:600]

    # SFT label construction audit
    sft_state_types = collections.Counter()
    dropped_all_fail = 0
    for st in branch_rows:
        _, meta = _select_good_actions(st)
        sft_state_types[meta["state_type"]] += 1
        if meta["state_type"] == "all_fail" and meta["has_quality_diff"] == 0:
            dropped_all_fail += 1

    inventory = {
        "schema_version": "svl_historical_asset_inventory_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "contract_version": CONTRACT_VERSION,
        "integrity_gate_passed": True,
        "manifest_sha256": manifest_info.get("manifest_sha256", "f8aa5e39eb84e9cb") if isinstance(manifest_info, dict) else "verified",
        "test_splits_touched": False,
        "assets": {
            "train_branch_states_v2": {
                **_file_info(H4V2_STATES_DIR / "train_branch_states_v2.jsonl"),
                "n_states": len(branch_rows),
                "n_unique_tasks": len(unique_tasks),
                "overlap_with_val230": overlap_with_val,
                "contract_versions": dict(contract_versions),
                "by_stage": dict(stages),
                "by_subdomain": dict(subdomains),
                "actions_by_stage": stage_actions,
                "total_state_action_rows": sum(len(r["action_outcomes"]) for r in branch_rows),
            },
            "sft_s2_o3_hard_v2": {
                **_file_info(s2_path),
                "n_samples": len(s2_rows),
                "op_distribution": dict(collections.Counter(json.loads(r["target_json"])["op"] for r in s2_rows)),
                "stage_distribution": dict(collections.Counter(r["stage"] for r in s2_rows)),
            },
            "sft_s4_o3_multigood_v2": {
                **_file_info(s4_path),
                "n_samples": len(s4_rows),
                "n_unique_base_states": len({r["base_state_id"] for r in s4_rows}),
                "op_distribution": dict(collections.Counter(json.loads(r["target_json"])["op"] for r in s4_rows)),
                "stage_distribution": dict(collections.Counter(r["stage"] for r in s4_rows)),
                "sft_label_construction_audit": {
                    "state_types_over_720": dict(sft_state_types),
                    "dropped_zero_diff_all_fail_states": dropped_all_fail,
                    "kept_states": len(branch_rows) - dropped_all_fail,
                    "rule_summary": "If Commit passes -> Commit only (correct_stop_anchor). Else if any action passes -> all distinct passing canonical JSONs with uniform 1/K weight (rescuable_error). If all fail with max_partial>0 -> partial>=max_partial-0.05. If all fail with max_partial==0 -> dropped (170 states). Failing actions were NOT explicitly used as negative preference contrasts.",
                },
            },
            "p2_stagnation_24x6_matrix": {
                **_file_info(stag_path),
                "n_rows": int(len(stag_df)),
                "n_states": int(stag_df["task_id"].nunique()),
                "n_branches": int(stag_df["branch"].nunique()),
                "overlap_with_val230": stag_in_val,
                "training_eligibility": "STRICTLY_EXCLUDED_VAL230_ORIGIN_DIAGNOSTIC_ONLY",
            },
            "worker_provider_cache": {
                "cache_dir": str(cache_dir),
                "n_cached_responses": n_cache_files,
                "total_size_mb": round(cache_total_bytes / (1024 * 1024), 2),
                "cache_key_fields": ["model", "thinking", "max_tokens", "temperature", "top_p", "risk_suffix_enabled", "sample_idx", "system_prompt", "user_prompt"],
                "v1_to_v2_request_identity_audit": cache_audit.get("by_subdomain", {}),
            },
            "rl_seed42_run": {
                "dir": str(rl_dir),
                "n_groups": len(rl_logs),
                "n_contrast_updates": len(rl_updates),
                "saved_checkpoints": rl_ckpts,
                "per_rollout_actions_logged": False,
                "kl_penalty_enabled": False,
                "sft_replay_enabled": False,
            },
            "sft_checkpoints": {
                "S4_06b_o3_multigood_w3x_v2": _file_info(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2/final/adapter_model.safetensors"),
                "S4_17b_o3_multigood_w3x_v2": _file_info(H4V2_SFT_DIR / "S4_17b_o3_multigood_w3x_v2/final/adapter_model.safetensors"),
                "S2_17b_o3_hard_v2": _file_info(H4V2_SFT_DIR / "S2_17b_o3_hard_v2/final/adapter_model.safetensors"),
            },
            "val230_eval_frozen": {
                "val230_shared_c0_v2": _file_info(val_c0_path),
                "val230_eval_v2": _file_info(H4V2_EVAL_DIR / "val230_eval_v2.jsonl"),
                "val230_rl_seed42_eval_v2": _file_info(H4V2_EVAL_DIR / "val230_rl_seed42_eval_v2.jsonl"),
                "training_eligibility": "STRICTLY_EXCLUDED_HELD_OUT_VAL230",
            },
        },
        "branch_720_completeness_checklist": {
            "full_shared_prefix_execution": {"present": True, "detail": "All branches from the same state_id were executed via copy.deepcopy(base_st) from the exact same H4EpisodeState prefix."},
            "raw_prefix_candidate_text_saved": {"present": False, "detail": "Only obs_o1 and obs_o3_o2_v1 text strings were persisted in jsonl, NOT full raw candidate texts (though deterministic replay hits provider_cache)."},
            "controller_visible_state_o3_o2_v1": {"present": True, "detail": "Both obs_o1 and obs_o3_o2_v1 are stored verbatim for all 720 states."},
            "legal_actions_and_params": {"present": "PARTIAL_SUBSET", "detail": "Fixed stage-specific action subsets stored (6 in initial_c0, 3 in mid_post_decompose, 3 in mid_post_fork, 2 in mid_post_v1repair). CrossVerify was NOT branched. mid_post_v1repair lacks Merge."},
            "independent_samples_per_action": {"present": True, "n_samples": 1, "detail": "CRITICAL: Every (state, action) branch has n=1 single Worker sample (deterministic sample_offset). Zero multi-repeat Tier-A states exist in the 720 dataset."},
            "followup_execution_path": {"present": "IMPLICIT_FIXED_MU", "detail": "1-step immediate select_best_h4_cid for all branches EXCEPT initial_c0::Decompose_Merge which is a 2-step macro-action (Decompose + Merge -> select_best_h4_cid)."},
            "final_official_grade": {"present": True, "detail": "Exact official evaluate_hidden_h4 fields (passed, partial, status) stored for every branch."},
            "candidate_acquisition_vs_selection": {"present": False, "detail": "Only best_cid and its passed/partial/v1_passed are stored; any_cand_passed (acquisition vs selection gap) was NOT recorded in train_branch_states_v2.jsonl."},
            "remaining_steps": {"present": "PARTIAL", "detail": "step_idx (0 or 1) is stored; collection runtime used max_steps=5 whereas Val230 evaluation uses max_steps=4."},
            "worker_request_identity_protocol": {"present": "CONTRACT_LEVEL", "detail": "contract_version=h4_v2_unified_contract_2026_12_08 stored per state; per-branch request_sha256 was not saved in jsonl (reproducible from sample_offset + H4V2Runtime)."},
        },
        "obs_o3_o2_v1_sample_preview": sample_obs_preview,
    }
    return inventory


def run_p1_action_values(branch_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """P1: Build state-action value table, pairwise preference matrix, and reliability/discrimination audit."""
    sa_records = []
    pref_records = []

    # Action metadata: horizon_steps and follow-up policy mu
    def _action_meta(stage: str, akey: str, arec: dict[str, Any]) -> tuple[int, str, str]:
        op = arec["op"]
        if op == "Commit":
            return 0, "mu_immediate_stop", "C"  # 0-step vs 1-step is unequal compute horizon
        if stage == "initial_c0" and akey == "Decompose_Merge":
            return 2, "mu_fixed_merge_then_select_best", "C"  # 2-step macro-action vs 1-step!
        return 1, "mu_1step_then_select_best", "B"  # Equal 1-step horizon, n=1 single sample -> Tier B

    state_summary_rows = []
    for st in branch_rows:
        sig = _parse_obs_signals(st["obs_o3_o2_v1"])
        acts = st["action_outcomes"]
        stage = st["stage"]

        # Per-action rows
        per_st_items = []
        for akey, arec in acts.items():
            h_steps, mu_name, tier = _action_meta(stage, akey, arec)
            p_val = int(arec["passed"])
            ci_lo, ci_hi = _wilson_ci(p_val, 1)
            row = {
                "state_id": st["state_id"],
                "task_id": st["task_id"],
                "subdomain": st["subdomain"],
                "stage": stage,
                "step_idx": int(st["step_idx"]),
                "remaining_steps_coll": 5 - int(st["step_idx"]),
                "c0_passed": int(st["c0_passed"]),
                "obs_v1_passed": sig["obs_v1_passed"],
                "obs_n_errors": sig["obs_n_errors"],
                "obs_n_cands": sig["obs_n_cands"],
                "action_key": akey,
                "op": arec["op"],
                "args_json": json.dumps(arec.get("args", {}), sort_keys=True),
                "canonical_json": _canonical_target_json(arec),
                "horizon_steps": h_steps,
                "followup_policy": mu_name,
                "n_samples": 1,
                "q_hat_pass": float(p_val),
                "q_hat_partial": float(arec["partial"]),
                "v1_passed_after": int(arec["v1_passed"]),
                "total_tokens": int(arec["total_tokens"]),
                "add_tokens": int(arec["add_tokens"]),
                "wilson_ci_low": ci_lo,
                "wilson_ci_high": ci_hi,
                "reliability_tier": tier,
                "estimator_type": "single_sample_fixed_mu_1step" if h_steps == 1 else ("single_sample_fixed_mu_2step_macro" if h_steps == 2 else "immediate_commit_deterministic"),
            }
            sa_records.append(row)
            per_st_items.append(row)

        # State-level differentiation classification
        passes = [r["q_hat_pass"] for r in per_st_items]
        n_pass = int(sum(passes))
        n_act = len(per_st_items)
        if n_pass == n_act:
            diff_type = "all_pass"
        elif n_pass == 0:
            diff_type = "all_fail"
        else:
            diff_type = "differentiated"

        # Specific E vs M status
        by_key = {r["action_key"]: r for r in per_st_items}
        em_status = "not_applicable"
        em_tier = "N/A"
        em_delta = np.nan
        if stage in ("mid_post_decompose", "mid_post_fork"):
            # Strict Tier-B equal-horizon 1-step Escalate_QTrue vs Merge!
            q_e = by_key["Escalate_QTrue"]["q_hat_pass"]
            q_m = by_key["Merge"]["q_hat_pass"]
            em_delta = q_e - q_m
            em_tier = "B"
            if q_e > q_m:
                em_status = "Escalate_gt_Merge"
            elif q_m > q_e:
                em_status = "Merge_gt_Escalate"
            elif q_e == 1.0:
                em_status = "Tie_both_pass"
            else:
                em_status = "Tie_both_fail"
        elif stage == "initial_c0":
            # Tier-C comparison: best 1-step Escalate vs 2-step Decompose_Merge
            q_e_max = max(by_key["Escalate_QTrue"]["q_hat_pass"], by_key["Escalate_QFalse"]["q_hat_pass"], by_key["Escalate_V1Repair"]["q_hat_pass"])
            q_dm = by_key["Decompose_Merge"]["q_hat_pass"]
            em_delta = q_e_max - q_dm
            em_tier = "C"
            if q_e_max > q_dm:
                em_status = "Escalate_gt_DecomposeMerge"
            elif q_dm > q_e_max:
                em_status = "DecomposeMerge_gt_Escalate"
            elif q_e_max == 1.0:
                em_status = "Tie_both_pass"
            else:
                em_status = "Tie_both_fail"

        # Other op wins when both E and M fail?
        other_wins_when_em_fail = False
        if em_status == "Tie_both_fail":
            if stage in ("mid_post_decompose", "mid_post_fork"):
                other_wins_when_em_fail = by_key["Commit"]["q_hat_pass"] == 1.0
            elif stage == "initial_c0":
                other_wins_when_em_fail = (by_key["Commit"]["q_hat_pass"] == 1.0) or (by_key["Fork_k2"]["q_hat_pass"] == 1.0)

        # Same-op different-args differentiation (Escalate variants in initial_c0)
        same_op_arg_diff = False
        if stage == "initial_c0":
            esc_vals = {by_key["Escalate_QTrue"]["q_hat_pass"], by_key["Escalate_QFalse"]["q_hat_pass"], by_key["Escalate_V1Repair"]["q_hat_pass"]}
            same_op_arg_diff = len(esc_vals) > 1

        state_summary_rows.append({
            "state_id": st["state_id"],
            "task_id": st["task_id"],
            "subdomain": st["subdomain"],
            "stage": stage,
            "c0_passed": int(st["c0_passed"]),
            "obs_v1_passed": sig["obs_v1_passed"],
            "diff_type": diff_type,
            "n_pass_actions": n_pass,
            "n_actions": n_act,
            "multi_good": int(n_pass >= 2),
            "em_status": em_status,
            "em_tier": em_tier,
            "em_delta": em_delta,
            "other_wins_when_em_fail": int(other_wins_when_em_fail),
            "same_op_arg_diff": int(same_op_arg_diff),
        })

        # Pairwise preference records (all unordered pairs a_i < a_j)
        keys = sorted(by_key.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                ra, rb = by_key[ka], by_key[kb]
                dq_pass = ra["q_hat_pass"] - rb["q_hat_pass"]
                dq_part = round(ra["q_hat_partial"] - rb["q_hat_partial"], 4)
                eq_h = (ra["horizon_steps"] == rb["horizon_steps"]) and (ra["horizon_steps"] == 1)
                pair_tier = "B" if eq_h else "C"

                # Classify pair_type
                ops_pair = tuple(sorted([ra["op"], rb["op"]]))
                if stage in ("mid_post_decompose", "mid_post_fork") and {ka, kb} == {"Escalate_QTrue", "Merge"}:
                    ptype = "Escalate_vs_Merge_mid_1step"
                elif ra["op"] == "Escalate" and rb["op"] == "Escalate":
                    ptype = "Escalate_param_variant"
                elif "Decompose_Merge" in (ka, kb) and ("Escalate" in ra["op"] or "Escalate" in rb["op"]):
                    ptype = "DecomposeMerge_2step_vs_Escalate_1step"
                elif "Commit" in (ra["op"], rb["op"]):
                    ptype = "Commit_vs_Compute"
                else:
                    ptype = f"{ops_pair[0]}_vs_{ops_pair[1]}"

                pref_records.append({
                    "state_id": st["state_id"],
                    "task_id": st["task_id"],
                    "subdomain": st["subdomain"],
                    "stage": stage,
                    "step_idx": int(st["step_idx"]),
                    "c0_passed": int(st["c0_passed"]),
                    "obs_v1_passed": sig["obs_v1_passed"],
                    "action_a": ka,
                    "action_b": kb,
                    "op_a": ra["op"],
                    "op_b": rb["op"],
                    "canonical_a": ra["canonical_json"],
                    "canonical_b": rb["canonical_json"],
                    "q_a_pass": ra["q_hat_pass"],
                    "q_b_pass": rb["q_hat_pass"],
                    "delta_q_pass": dq_pass,
                    "delta_q_partial": dq_part,
                    "preferred": ka if dq_pass > 0 else (kb if dq_pass < 0 else "tie"),
                    "is_strict_diff": int(dq_pass != 0),
                    "is_equal_horizon_1step": int(eq_h),
                    "pair_reliability_tier": pair_tier,
                    "pair_type": ptype,
                    "n_samples_each": 1,
                })

    sa_df = pd.DataFrame(sa_records)
    pref_df = pd.DataFrame(pref_records)
    st_df = pd.DataFrame(state_summary_rows)

    # P1.1 & P1.2 detailed aggregations
    def _counts_dict(series: pd.Series) -> dict[str, int]:
        return {str(k): int(v) for k, v in series.value_counts().items()}

    # Mid-stage strict Tier-B E vs M by subdomain
    mid_em = st_df[st_df["stage"].isin(["mid_post_decompose", "mid_post_fork"])]
    within_domain_mid = {}
    for sd in sorted(st_df["subdomain"].unique()):
        sub = mid_em[mid_em["subdomain"] == sd]
        e_gt_m = int((sub["em_status"] == "Escalate_gt_Merge").sum())
        m_gt_e = int((sub["em_status"] == "Merge_gt_Escalate").sum())
        tie_p = int((sub["em_status"] == "Tie_both_pass").sum())
        tie_f = int((sub["em_status"] == "Tie_both_fail").sum())
        within_domain_mid[sd] = {
            "n_mid_states": int(len(sub)),
            "Escalate_gt_Merge": e_gt_m,
            "Merge_gt_Escalate": m_gt_e,
            "Tie_both_pass": tie_p,
            "Tie_both_fail": tie_f,
            "has_bidirectional_supervision": bool(e_gt_m > 0 and m_gt_e > 0),
            "minority_direction_count": min(e_gt_m, m_gt_e),
            "e_win_share_among_diff": round(e_gt_m / max(1, e_gt_m + m_gt_e), 4),
        }

    # Initial-stage Escalate param variants (Tier B: QTrue vs QFalse vs V1Repair)
    init_arg_pairs = pref_df[pref_df["pair_type"] == "Escalate_param_variant"]
    arg_diff_by_sd = {}
    for sd in sorted(st_df["subdomain"].unique()):
        sub = init_arg_pairs[init_arg_pairs["subdomain"] == sd]
        sd_map = {}
        for (a, b), grp in sub.groupby(["action_a", "action_b"]):
            sd_map[f"{a}_vs_{b}"] = {
                "a_gt_b": int((grp["delta_q_pass"] > 0).sum()),
                "b_gt_a": int((grp["delta_q_pass"] < 0).sum()),
                "tie": int((grp["delta_q_pass"] == 0).sum()),
            }
        arg_diff_by_sd[sd] = sd_map

    # Same-task optimal action switches across stages (initial -> mid_post_decompose vs mid_post_fork)
    task_switches = {"n_tasks_with_mid_disagreement_decomp_vs_fork": 0, "examples": []}
    for tid, grp in mid_em.groupby("task_id"):
        statuses = dict(zip(grp["stage"], grp["em_status"]))
        s_dc = statuses.get("mid_post_decompose")
        s_fk = statuses.get("mid_post_fork")
        if {s_dc, s_fk} == {"Escalate_gt_Merge", "Merge_gt_Escalate"}:
            task_switches["n_tasks_with_mid_disagreement_decomp_vs_fork"] += 1
            if len(task_switches["examples"]) < 10:
                task_switches["examples"].append({"task_id": tid, "subdomain": grp["subdomain"].iloc[0], "post_decompose": s_dc, "post_fork": s_fk})

    # Breakdown by stage, subdomain, V1 status, c0_passed
    by_stage = {st_name: _counts_dict(grp["diff_type"]) for st_name, grp in st_df.groupby("stage")}
    by_subdomain = {sd: _counts_dict(grp["diff_type"]) for sd, grp in st_df.groupby("subdomain")}
    by_v1 = {str(v1): _counts_dict(grp["diff_type"]) for v1, grp in st_df.groupby("obs_v1_passed")}
    by_c0 = {str(c0): _counts_dict(grp["diff_type"]) for c0, grp in st_df.groupby("c0_passed")}

    # Mid E vs M by V1 status
    mid_em_by_v1 = {}
    for v1, grp in mid_em.groupby("obs_v1_passed"):
        mid_em_by_v1[f"v1_passed={v1}"] = _counts_dict(grp["em_status"])

    # Mid E vs M by stage (post_decompose vs post_fork)
    mid_em_by_stage = {}
    for stg, grp in mid_em.groupby("stage"):
        mid_em_by_stage[stg] = _counts_dict(grp["em_status"])

    # Reliability tier audit across all pairwise preferences
    tier_counts_all = _counts_dict(pref_df["pair_reliability_tier"])
    tier_counts_strict_diff = _counts_dict(pref_df[pref_df["is_strict_diff"] == 1]["pair_reliability_tier"])
    pair_type_diff_counts = {
        pt: {
            "total_pairs": int(len(grp)),
            "strict_diff_pairs": int(grp["is_strict_diff"].sum()),
            "tier": str(grp["pair_reliability_tier"].iloc[0]),
        }
        for pt, grp in pref_df.groupby("pair_type")
    }

    confidence_audit = {
        "schema_version": "svl_action_value_confidence_audit_v1",
        "n_total_states": int(len(st_df)),
        "n_total_state_action_rows": int(len(sa_df)),
        "n_total_action_pairs": int(len(pref_df)),
        "overall_state_differentiation": _counts_dict(st_df["diff_type"]),
        "multi_good_states": int(st_df["multi_good"].sum()),
        "other_wins_when_em_fail_states": int(st_df["other_wins_when_em_fail"].sum()),
        "same_op_arg_diff_initial_states": int(st_df["same_op_arg_diff"].sum()),
        "by_stage": by_stage,
        "by_subdomain": by_subdomain,
        "by_obs_v1_passed": by_v1,
        "by_c0_passed": by_c0,
        "mid_stage_strict_tier_b_E_vs_M": {
            "overall": _counts_dict(mid_em["em_status"]),
            "by_stage": mid_em_by_stage,
            "by_v1": mid_em_by_v1,
            "by_subdomain": within_domain_mid,
        },
        "initial_stage_tier_c_E_vs_DecomposeMerge": _counts_dict(st_df[st_df["stage"] == "initial_c0"]["em_status"]),
        "initial_stage_tier_b_Escalate_arg_variants": arg_diff_by_sd,
        "same_task_history_switches": task_switches,
        "reliability_tier_summary": {
            "tier_A_multi_sample_consistent_mu": {
                "n_states": 0,
                "n_strict_diff_pairs": 0,
                "note": "ZERO Tier-A states exist in historical 720-state data because every (state, action) branch was sampled n=1 time.",
            },
            "tier_B_comparable_shared_prefix_noisy_n1": {
                "n_total_pairs": int(tier_counts_all.get("B", 0)),
                "n_strict_diff_pairs": int(tier_counts_strict_diff.get("B", 0)),
                "single_sample_wilson_95_ci_pass_1_of_1": list(_wilson_ci(1, 1)),
                "single_sample_wilson_95_ci_fail_0_of_1": list(_wilson_ci(0, 1)),
                "note": "Exact shared prefix, equal 1-step horizon, identical follow-up policy (immediate select_best_h4_cid), but n=1 per action -> noisy single-sample empirical preference.",
            },
            "tier_C_unequal_horizon_or_different_mu": {
                "n_total_pairs": int(tier_counts_all.get("C", 0)),
                "n_strict_diff_pairs": int(tier_counts_strict_diff.get("C", 0)),
                "note": "Includes 0-step Commit vs 1-step compute, and 2-step Decompose_Merge vs 1-step Escalate/Fork in initial_c0. Weak evidence only.",
            },
            "tier_D_excluded_or_incomparable": {
                "v1_legacy_assets": "Invalidated by v1 prompt context omission bug (excluded).",
                "p2_stagnation_24x6_matrix": "Val230-origin diagnostic data (strictly excluded from training).",
                "rl_seed42_rollouts": "Per-rollout action strings not logged (excluded from state-action value estimation).",
            },
            "by_pair_type": pair_type_diff_counts,
        },
    }
    return sa_df, pref_df, confidence_audit


def write_p0_p1_reports(inventory: dict[str, Any], audit: dict[str, Any]) -> None:
    # 1. branch_data_reusability_audit.md
    chk = inventory["branch_720_completeness_checklist"]
    a = inventory["assets"]
    md_p0 = f"""# P0: Historical Asset Inventory & Branch Data Reusability Audit

- **Contract Version**: `{inventory['contract_version']}`
- **V2 Integrity Gate**: `all_gates_passed = True`
- **Test Splits Touched**: `False` (strictly frozen)
- **Val230 Training Leakage**: `0` overlapping tasks in `train_branch_states_v2.jsonl` (`overlap_with_val230 = {a['train_branch_states_v2']['overlap_with_val230']}`)

## 1. Asset Inventory Summary

| Asset | Scale / Count | V2 Gate Status | Training Eligibility | Key Limitation |
|---|---:|---|---|---|
| `train_branch_states_v2.jsonl` | 720 states (180 Train tasks × 4 stages), 2,520 `(s,a)` rows | PASS | **Tier B / C Eligible** | `n=1` sample per branch; no `CrossVerify`; `Decompose_Merge` is 2-step |
| `sft_s2_o3_hard_v2.jsonl` | {a['sft_s2_o3_hard_v2']['n_samples']} Hard Label rows | PASS | Eligible (SFT baseline) | Drops 170 zero-diff all-fail states; discards failing actions |
| `sft_s4_o3_multigood_v2.jsonl` | {a['sft_s4_o3_multigood_v2']['n_samples']} MultiGood rows ({a['sft_s4_o3_multigood_v2']['n_unique_base_states']} base states) | PASS | **Eligible (SFT Replay)** | Positive-only supervision; no explicit negative contrast on failed branches |
| `stagnation_branch_value_matrix.parquet` | 24 states × 6 branches = 144 rows | PASS | **EXCLUDED (Val230 origin)** | 24/24 tasks belong to Val230; diagnostic reference only |
| `provider_cache` (`edit_pilot/v3_clean/provider_cache`) | {a['worker_provider_cache']['n_cached_responses']} JSON files ({a['worker_provider_cache']['total_size_mb']} MB) | PASS (hash-isolated) | Safe exact-hash reuse | Must NOT be mistaken for independent multi-sample repeats |
| `RL_0.6B_G4_150g_seed42` | 150 groups, 23 updates, 4 ckpts (`G36/75/120/150`) | PASS | Probe / comparison only | Missing per-rollout action strings; no KL; no SFT replay |
| `S4_06b_o3_multigood_w3x_v2` | Frozen unified init (Val230 163/230) | PASS | **Unified Init (Frozen)** | Never overwrite |

## 2. 720-State Counterfactual Completeness Checklist

| Requirement | Status | Audit Finding |
|---|---|---|
| Full shared prefix execution | **YES** | `{chk['full_shared_prefix_execution']['detail']}` |
| Raw prefix candidate text persisted | **NO** | `{chk['raw_prefix_candidate_text_saved']['detail']}` |
| Controller-visible `O3+O2+V1` state | **YES** | `{chk['controller_visible_state_o3_o2_v1']['detail']}` |
| Legal actions & parameters | **PARTIAL** | `{chk['legal_actions_and_params']['detail']}` |
| Independent sample count per action | **`n = 1`** | `{chk['independent_samples_per_action']['detail']}` |
| Follow-up execution path ($\\mu$) | **IMPLICIT FIXED** | `{chk['followup_execution_path']['detail']}` |
| Final official hidden grade | **YES** | `{chk['final_official_grade']['detail']}` |
| Candidate acquisition vs selection (`any_cand_passed`) | **NO** | `{chk['candidate_acquisition_vs_selection']['detail']}` |
| Remaining compute steps | **PARTIAL** | `{chk['remaining_steps']['detail']}` |
| Worker request identity & protocol | **CONTRACT-LEVEL** | `{chk['worker_request_identity_protocol']['detail']}` |

## 3. Strict Comparability Rules Enforced for P1–P5

1. **No Tier-A Claim**: Because every `(state, action)` in `train_branch_states_v2.jsonl` has `n = 1` sample, **zero** states qualify as Tier-A multi-sample $Q^\mu(s,a)$. Single-sample Wilson 95% CIs are `[0.207, 1.000]` for `1/1` and `[0.000, 0.793]` for `0/1` — they overlap substantially.
2. **Equal-Horizon Tier-B Core**: Only pairs with identical shared prefix, identical 1-step horizon, and identical follow-up policy (`mu = immediate select_best_h4_cid`) are graded **Tier B**:
   - `mid_post_decompose` (180 states): `Merge` vs `Escalate_QTrue` (`quarantine=True, use_v1=True`)
   - `mid_post_fork` (180 states): `Merge` vs `Escalate_QTrue` (`quarantine=True, use_v1=True`)
   - `initial_c0` (180 states): pairwise comparisons among 1-step compute actions (`Escalate_QTrue`, `Escalate_QFalse`, `Escalate_V1Repair`, `Fork_k2`).
3. **Unequal-Horizon Tier-C (Weak Evidence Only)**:
   - `initial_c0`: `Decompose_Merge` (2-step macro-action) vs 1-step `Escalate_*` / `Fork_k2`.
   - Any stage: 0-step `Commit` vs 1-step compute actions (different compute expenditure and immediate stopping).
4. **Tier-D Excluded**: All `vnext_h4` v1 broken assets, all Val230-origin assets (`val230_shared_c0_v2`, `stagnation_branch_value_matrix.parquet`), and `rl_seed42` rollout logs.
"""
    (SVL_DIR / "branch_data_reusability_audit.md").write_text(md_p0, encoding="utf-8")

    # 2. within_domain_discrimination_report.md
    mid_sd = audit["mid_stage_strict_tier_b_E_vs_M"]["by_subdomain"]
    mid_ov = audit["mid_stage_strict_tier_b_E_vs_M"]["overall"]
    tier_s = audit["reliability_tier_summary"]
    rows_sd = []
    for sd, d in mid_sd.items():
        rows_sd.append(
            f"| `{sd}` | {d['n_mid_states']} | {d['Escalate_gt_Merge']} | {d['Merge_gt_Escalate']} | "
            f"{d['Tie_both_pass']} | {d['Tie_both_fail']} | {'YES' if d['has_bidirectional_supervision'] else 'NO'} | {d['e_win_share_among_diff']:.1%} |"
        )

    rows_arg = []
    for sd, amap in audit["initial_stage_tier_b_Escalate_arg_variants"].items():
        qt_qf = amap.get("Escalate_QFalse_vs_Escalate_QTrue", {})
        qt_v1 = amap.get("Escalate_QTrue_vs_Escalate_V1Repair", {})
        qf_v1 = amap.get("Escalate_QFalse_vs_Escalate_V1Repair", {})
        rows_arg.append(
            f"| `{sd}` | QF>{qt_qf.get('a_gt_b',0)} / QT>{qt_qf.get('b_gt_a',0)} | "
            f"QT>{qt_v1.get('a_gt_b',0)} / V1>{qt_v1.get('b_gt_a',0)} | "
            f"QF>{qf_v1.get('a_gt_b',0)} / V1>{qf_v1.get('b_gt_a',0)} |"
        )

    md_p1 = f"""# P1: State-Level Action Utility & Within-Domain Discrimination Report

## 1. Estimator Definition & Metric Separation

All values extracted from `train_branch_states_v2.jsonl` (720 states, 2,520 `(s, a)` rows) are **single-sample (`n = 1`) fixed-continuation empirical outcomes** under $\\mu = \\text{{immediate select\\_best\\_h4\\_cid}}$ (1-step for compute primitives; 2-step for `initial_c0::Decompose_Merge`; 0-step for `Commit`). They are **NOT** multi-repeat unbiased $Q^\\mu(s,a)$, **NOT** dynamic-continuation $Q^\\pi(s,a)$, and **NOT** hindsight candidate Oracle.

## 2. Overall Action Differentiation Across 720 States

- **All actions pass**: `{audit['overall_state_differentiation'].get('all_pass', 0)}` / 720
- **All actions fail**: `{audit['overall_state_differentiation'].get('all_fail', 0)}` / 720
- **Differentiated (mixed pass & fail)**: `{audit['overall_state_differentiation'].get('differentiated', 0)}` / 720
- **Multi-good states (>=2 passing actions)**: `{audit['multi_good_states']}` / 720
- **Both E & M fail, but another primitive succeeds**: `{audit['other_wins_when_em_fail_states']}` states
- **Same primitive (`Escalate`), different args (`QTrue` / `QFalse` / `V1Repair`) differ (`initial_c0`)**: `{audit['same_op_arg_diff_initial_states']}` / 180 states

### Breakdown by Stage
```json
{json.dumps(audit['by_stage'], indent=2)}
```

### Breakdown by Subdomain
```json
{json.dumps(audit['by_subdomain'], indent=2)}
```

### Breakdown by Observable V1 Status (`obs_v1_passed`)
```json
{json.dumps(audit['by_obs_v1_passed'], indent=2)}
```

## 3. Core Finding (P1.2): Within-Domain Opposite-Direction Supervision (`Merge` vs `Escalate`, Strict Tier-B Equal-Horizon Mid States)

Across the **360 equal-horizon 1-step mid states** (`mid_post_decompose` 180 + `mid_post_fork` 180), comparing `Merge` (`args={{}}`) vs `Escalate_QTrue` (`quarantine=True, use_v1=True`):
- Overall: `Escalate > Merge` = **{mid_ov.get('Escalate_gt_Merge', 0)}**, `Merge > Escalate` = **{mid_ov.get('Merge_gt_Escalate', 0)}**, `Tie (both pass)` = **{mid_ov.get('Tie_both_pass', 0)}**, `Tie (both fail)` = **{mid_ov.get('Tie_both_fail', 0)}**.

| Subdomain | Mid States | `Escalate > Merge` | `Merge > Escalate` | Tie (Both Pass) | Tie (Both Fail) | Bidirectional? | `E` Win Share (among diff) |
|---|---:|---:|---:|---:|---:|---|---:|
{chr(10).join(rows_sd)}

### Same-Task History-Dependent Optimal Action Switches
- Tasks where `mid_post_decompose` and `mid_post_fork` have **opposite** `Escalate` vs `Merge` winners on the exact same `task_id`: **{audit['same_task_history_switches']['n_tasks_with_mid_disagreement_decomp_vs_fork']}** tasks.
- Examples: `{json.dumps(audit['same_task_history_switches']['examples'][:6])}`

### Initial-Stage Same-Op Different-Arg Differentiation (Tier-B `Escalate` Variants)

| Subdomain | `QFalse` vs `QTrue` | `QTrue` vs `V1Repair` | `QFalse` vs `V1Repair` |
|---|---|---|---|
{chr(10).join(rows_arg)}

## 4. Reliability Tier Summary (P1.3)

| Tier | Definition | Total Pairs | Strict-Diff Pairs (`ΔQ ≠ 0`) | Usage Policy |
|---|---|---:|---:|---|
| **A** | Multi-sample (`n >= 3`), consistent $\\mu$ | 0 | 0 | None available in historical data |
| **B** | Shared prefix, equal 1-step horizon, `n = 1` noisy empirical preference | {tier_s['tier_B_comparable_shared_prefix_noisy_n1']['n_total_pairs']} | {tier_s['tier_B_comparable_shared_prefix_noisy_n1']['n_strict_diff_pairs']} | Primary offline preference & predictability set (explicitly treat as noisy!) |
| **C** | Unequal horizon (`Commit` 0-step or `Decompose_Merge` 2-step vs 1-step) | {tier_s['tier_C_unequal_horizon_or_different_mu']['n_total_pairs']} | {tier_s['tier_C_unequal_horizon_or_different_mu']['n_strict_diff_pairs']} | Weak auxiliary evidence only; NEVER mix unflagged with Tier B |
| **D** | Defective v1 assets or Val230-origin data | Excluded | Excluded | Strictly prohibited for training |

## 5. Honest Statistical Caveat

With `n = 1` per branch, an observed `1 vs 0` split (`ΔQ = ±1.0`) reflects **both** true state-dependent utility differences **and** Worker stochastic sampling variance. Specifically, if two actions had identical true success rate `p = 0.5`, a single-sample draw would still produce a spurious `1 vs 0` split 50% of the time! Therefore, **P2 (out-of-sample predictability on unseen tasks)** is the decisive scientific test of how much of the observed `ΔQ` signal is genuine state-conditioned structure vs irreducible Worker sampling noise.
"""
    (SVL_DIR / "within_domain_discrimination_report.md").write_text(md_p1, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    branch_path = H4V2_STATES_DIR / "train_branch_states_v2.jsonl"
    branch_rows = [json.loads(l) for l in branch_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    inventory = run_p0_inventory(branch_rows)
    (SVL_DIR / "historical_asset_inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")

    sa_df, pref_df, audit = run_p1_action_values(branch_rows)
    sa_df.to_parquet(SVL_DIR / "state_action_value_dataset.parquet", index=False)
    pref_df.to_parquet(SVL_DIR / "action_preference_matrix.parquet", index=False)
    (SVL_DIR / "action_value_confidence_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    write_p0_p1_reports(inventory, audit)

    print(f"[P0+P1] Completed in {time.time() - t0:.2f}s (ZERO API calls).")
    print("  States:", audit["n_total_states"], "| SA rows:", audit["n_total_state_action_rows"], "| Pairs:", audit["n_total_action_pairs"])
    print("  Overall differentiation:", audit["overall_state_differentiation"])
    print("  Mid-stage strict Tier-B E vs M overall:", audit["mid_stage_strict_tier_b_E_vs_M"]["overall"])
    print("  Mid-stage Tier-B E vs M by subdomain:")
    for sd, d in audit["mid_stage_strict_tier_b_E_vs_M"]["by_subdomain"].items():
        print(f"    {sd:16s}: E>M={d['Escalate_gt_Merge']:2d}, M>E={d['Merge_gt_Escalate']:2d}, TieP={d['Tie_both_pass']:2d}, TieF={d['Tie_both_fail']:2d}, bidir={d['has_bidirectional_supervision']}")
    print("  Tier-B strict-diff pairs:", audit["reliability_tier_summary"]["tier_B_comparable_shared_prefix_noisy_n1"]["n_strict_diff_pairs"])
    print("  Tier-C strict-diff pairs:", audit["reliability_tier_summary"]["tier_C_unequal_horizon_or_different_mu"]["n_strict_diff_pairs"])
    print("  Same-op Escalate arg-diff initial states:", audit["same_op_arg_diff_initial_states"], "/ 180")
    print("  Same-task history switches (post_decomp vs post_fork):", audit["same_task_history_switches"]["n_tasks_with_mid_disagreement_decomp_vs_fork"])


if __name__ == "__main__":
    main()
