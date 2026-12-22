"""S5 Step 1: Convert Historical v2 Assets (720 states, 2520 actions, 661 MultiGood)
into the Unified Generation / Value / Preference Schema + Calibrate Tonight's S5 Sampling Plan.

Strictly read-only on frozen vnext_h4_v2 assets. Zero API calls. Zero Val230/Test leakage.

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_unified_scale/:
  - data/unified_historical_generation.jsonl
  - data/unified_historical_value.jsonl
  - data/unified_historical_preference.jsonl
  - s5_sampling_plan_and_budget.json
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p4_build_sft_and_stats_gate import _canonical_target_json
from vnext_h4.task_loader import load_h4_split
from vnext_h4_v2 import CONTRACT_VERSION, H4V2_DATA_DIR, H4V2_STATES_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale"
S5_DATA = S5_DIR / "data"
S5_DATA.mkdir(parents=True, exist_ok=True)
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"


def _action_horizon_and_tier(stage: str, akey: str, op: str, n_samples: int) -> tuple[int, str, str]:
    if op == "Commit":
        return 0, "mu_immediate_stop", "C"
    if stage == "initial_c0" and akey == "Decompose_Merge":
        return 2, "mu_2step_decompose_merge", "C"
    tier = "A" if n_samples >= 2 else "B"
    return 1, "mu_1step_then_select_best", tier


def main() -> None:
    t0 = time.time()
    branch_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s4_rows = [json.loads(l) for l in (H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pref_df = pd.read_parquet(SVL_DIR / "action_preference_matrix.parquet")
    state_map = {r["state_id"]: r for r in branch_rows}

    # 1. Unified Generation records (from 661 MultiGood S4 rows)
    gen_recs = []
    for r in s4_rows:
        st = state_map[r["base_state_id"]]
        tj = json.loads(r["target_json"])
        op = tj["op"]
        h_steps = 0 if op == "Commit" else (2 if (r["stage"] == "initial_c0" and op == "Decompose") else 1)
        mu = "mu_immediate_stop" if h_steps == 0 else ("mu_2step_decompose_merge" if h_steps == 2 else "mu_1step_then_select_best")
        gen_recs.append({
            "schema_version": "s5_unified_v1",
            "record_type": "generation",
            "source_batch": "hist_180_v2",
            "contract_version": CONTRACT_VERSION,
            "state_id": r["base_state_id"],
            "sample_id": r["state_id"],
            "task_id": r["task_id"],
            "subdomain": r["subdomain"],
            "stage": r["stage"],
            "step_idx": int(st["step_idx"]),
            "remaining_steps": 5 - int(st["step_idx"]),
            "state_type": r["state_type"],
            "observation": r["observation"],
            "target_json": r["target_json"],
            "target_op": op,
            "followup_policy": mu,
            "compute_budget_steps": h_steps,
            "evidence_tier": "B" if h_steps == 1 else "C",
            "n_independent_samples": 1,
            "sample_weight": float(r["sample_weight"]),
            "any_cand_passed": None,
        })

    # 2. Unified Value records (from 2,520 action observations across 720 states)
    val_recs = []
    for st in branch_rows:
        for akey, arec in st["action_outcomes"].items():
            h_steps, mu, tier = _action_horizon_and_tier(st["stage"], akey, arec["op"], n_samples=1)
            val_recs.append({
                "schema_version": "s5_unified_v1",
                "record_type": "value",
                "source_batch": "hist_180_v2",
                "contract_version": CONTRACT_VERSION,
                "state_id": st["state_id"],
                "task_id": st["task_id"],
                "subdomain": st["subdomain"],
                "stage": st["stage"],
                "step_idx": int(st["step_idx"]),
                "remaining_steps": 5 - int(st["step_idx"]),
                "c0_passed": int(st["c0_passed"]),
                "observation": st["obs_o3_o2_v1"],
                "action_key": akey,
                "op": arec["op"],
                "canonical_json": _canonical_target_json(arec),
                "followup_policy": mu,
                "compute_budget_steps": h_steps,
                "evidence_tier": tier,
                "n_independent_samples": 1,
                "q_hat_pass": float(arec["passed"]),
                "q_hat_partial": float(arec["partial"]),
                "v1_passed_after": int(arec["v1_passed"]),
                "total_tokens": int(arec["total_tokens"]),
                "add_tokens": int(arec["add_tokens"]),
                "any_cand_passed": None,
            })

    # 3. Unified Preference records (strictly non-zero delta_q_pass pairs, tagged Tier B vs Tier C)
    pref_recs = []
    diff_df = pref_df[pref_df["is_strict_diff"] == 1]
    for _, row in diff_df.iterrows():
        st = state_map[row["state_id"]]
        if row["delta_q_pass"] > 0:
            ak_pos, op_pos, j_pos, q_pos = row["action_a"], row["op_a"], row["canonical_a"], float(row["q_a_pass"])
            ak_neg, op_neg, j_neg, q_neg = row["action_b"], row["op_b"], row["canonical_b"], float(row["q_b_pass"])
        else:
            ak_pos, op_pos, j_pos, q_pos = row["action_b"], row["op_b"], row["canonical_b"], float(row["q_b_pass"])
            ak_neg, op_neg, j_neg, q_neg = row["action_a"], row["op_a"], row["canonical_a"], float(row["q_a_pass"])
        pref_recs.append({
            "schema_version": "s5_unified_v1",
            "record_type": "preference",
            "source_batch": "hist_180_v2",
            "contract_version": CONTRACT_VERSION,
            "state_id": row["state_id"],
            "task_id": row["task_id"],
            "subdomain": row["subdomain"],
            "stage": row["stage"],
            "step_idx": int(row["step_idx"]),
            "remaining_steps": 5 - int(row["step_idx"]),
            "observation": st["obs_o3_o2_v1"],
            "pair_type": row["pair_type"],
            "action_pos": ak_pos,
            "op_pos": op_pos,
            "json_pos": j_pos,
            "q_pos": q_pos,
            "action_neg": ak_neg,
            "op_neg": op_neg,
            "json_neg": j_neg,
            "q_neg": q_neg,
            "delta_q_pass": round(q_pos - q_neg, 4),
            "is_equal_horizon_1step": int(row["is_equal_horizon_1step"]),
            "followup_policy": "mu_1step_then_select_best" if int(row["is_equal_horizon_1step"]) == 1 else "unequal_horizon_mixed",
            "compute_budget_steps": 1 if int(row["is_equal_horizon_1step"]) == 1 else -1,
            "evidence_tier": str(row["pair_reliability_tier"]),
            "n_independent_samples": 1,
        })

    (S5_DATA / "unified_historical_generation.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in gen_recs) + "\n", encoding="utf-8")
    (S5_DATA / "unified_historical_value.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_recs) + "\n", encoding="utf-8")
    (S5_DATA / "unified_historical_preference.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in pref_recs) + "\n", encoding="utf-8")

    # 4. Calibrate S5 Sampling Plan & Throughput/Cost Estimate (Item 9)
    # Empirical DeepSeek-Flash throughput with 16 threads in v2 P8 rebuild:
    # 180 tasks x ~11 calls = ~1,980 calls took ~18 min (~110 calls/min, ~0.00055 USD/call)
    train_tasks = load_h4_split("train")
    used_180 = {r["task_id"] for r in branch_rows}
    unused = [t for t in train_tasks if t.task_id not in used_180]
    by_sd = collections.defaultdict(list)
    for t in unused:
        by_sd[t.subdomain].append(t)

    # Select 240 fresh natural-distribution Train tasks (40 per subdomain, deterministic order)
    new_240_ids = {sd: [t.task_id for t in by_sd[sd][:40]] for sd in sorted(by_sd.keys())}

    # Call budget calculation:
    # Block A (Broad 240 new tasks initial_c0):
    #   - c0 (fast): 240 calls
    #   - For natural distribution: all 240 get c0; for all c0_fail + 25% of c0_pass natural anchor sample (~140 tasks total),
    #     run 4 key 1-step initial actions (Escalate_QTrue, Escalate_V1Repair, Fork_k2 [2 calls], Decompose [1 call]) = ~5 calls/task
    #     -> 240 + 140 * 5 = ~940 calls (~9 min)
    # Block B (60 new early mid-states from the 240 new tasks, balanced across subdomains: post_decompose, post_fork, post_merge):
    #   - 60 states x 2 competitive 1-step actions (Merge + Escalate_QTrue_V1) = ~120 calls (+ ~20 prefix Merge calls) = ~140 calls (~1.5 min)
    # Block C (120 high-value states multi-sample Tier-A verification: 60 historical differentiated/mid + 60 new mid/initial):
    #   - 120 states x 2 competitive 1-step actions (Merge vs Escalate_QTrue_V1, or Escalate_QTrue vs V1Repair) x 2 independent repeats = 480 calls (~5 min)
    # Total calibrated calls: ~1,560 calls (~15-20 min wall-clock at 16-thread concurrency, ~$0.85-$1.20 USD!)
    plan = {
        "schema_version": "s5_sampling_plan_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "historical_converted": {
            "generation_rows": len(gen_recs),
            "value_rows": len(val_recs),
            "preference_rows_total": len(pref_recs),
            "preference_tier_B": sum(1 for x in pref_recs if x["evidence_tier"] == "B"),
            "preference_tier_C": sum(1 for x in pref_recs if x["evidence_tier"] == "C"),
        },
        "s5_expansion_plan": {
            "block_A_broad_240_new_tasks": {
                "n_tasks": 240,
                "per_subdomain": 40,
                "natural_distribution_preserved": True,
                "protocol": "All 240 get c0; all c0_fail + 30% random c0_pass anchors get 4 competitive initial branches (Escalate_QTrue, Escalate_V1Repair, Fork_k2, Decompose).",
                "est_worker_calls": 960,
            },
            "block_B_60_new_early_mid_states": {
                "n_states": 60,
                "stages": ["mid_post_decompose", "mid_post_fork", "mid_post_merge"],
                "protocol": "Balanced across 6 subdomains (10/subdomain), branching Merge + Escalate(Q=True, V1=True) + Commit; explicitly closes mid_post_merge gap.",
                "est_worker_calls": 160,
            },
            "block_C_120_high_value_tierA_verification": {
                "n_states": 120,
                "composition": "60 historical high-value Train mid/init states (incl. P7 30-state core) + 60 newly discovered mid/init states",
                "protocol": "n=2 additional independent repeats (distinct sample_offset=301, 302) on top-2 competitive 1-step actions -> genuine Tier-A (n=3 total when combined with n=1 base!), logging any_cand_passed & request_sha256.",
                "est_worker_calls": 480,
            },
            "total_est_worker_calls": 1600,
            "measured_v2_throughput_calls_per_min": 90,
            "est_wall_clock_min": 18,
            "est_cost_usd_deepseek_flash": 1.0,
            "fits_tonight_schedule": True,
            "new_240_task_ids_by_subdomain": new_240_ids,
        },
    }
    (S5_DIR / "s5_sampling_plan_and_budget.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[S5:01] Converted historical assets in {time.time()-t0:.2f}s:")
    print(f"  Generation={len(gen_recs)} | Value={len(val_recs)} | Preference={len(pref_recs)} (TierB={plan['historical_converted']['preference_tier_B']}, TierC={plan['historical_converted']['preference_tier_C']})")
    print(f"  Calibrated S5 expansion: 240 new tasks + 60 new mid states + 120 Tier-A multi-sample verifications = ~1,600 Worker calls (~18 min wall-clock, ~$1.00).")


if __name__ == "__main__":
    main()
