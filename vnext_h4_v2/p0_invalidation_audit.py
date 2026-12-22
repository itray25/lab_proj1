"""P0: Frozen Historical Asset Dependency Graph & Contamination Invalidation Audit.
Generates: d:/dasanshang/proj/edit_pilot/vnext_h4_v2/audits/asset_dependency_invalidation.json
"""
from __future__ import annotations

import json
import sys
import time

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4_v2 import H4V2_AUDIT_DIR, assert_frozen_manifest_integrity


def build_invalidation_report() -> dict:
    manifest = assert_frozen_manifest_integrity()
    assets = [
        {
            "asset_id": "dataset_manifest_h4_v1.json",
            "path": "edit_pilot/vnext_h4/data/dataset_manifest_h4_v1.json",
            "disposition": "DIRECTLY_REUSABLE",
            "upstream_dependencies": ["EDIT splits", "DebugBench Python", "DROP validation", "WildEval/ZebraLogic"],
            "affected_by_bugs": [],
            "reason": "Pure task ID / group_key split manifest (sha256=f8aa5e39eb84e9cb, zero cross-split/pilot overlap). Prompt formatting happens downstream at load time.",
        },
        {
            "asset_id": "v1_verifiers_and_sanity_audit",
            "path": "vnext_h4/verifiers.py",
            "disposition": "DIRECTLY_REUSABLE",
            "upstream_dependencies": ["PublicTaskView", "public puzzle specs"],
            "affected_by_bugs": [],
            "reason": "ZebraLogic (FPR=0.0%, FNR=1.43%) and Blocksworld (FPR=0%, FNR=0%) verifiers are independent of the prompt builder bug; reused verbatim inside vnext_h4_v2.",
        },
        {
            "asset_id": "worker_api_cache_sqlite",
            "path": "edit_pilot/v3_clean/cache/provider_cache.sqlite",
            "disposition": "CONDITIONAL_REUSE_BY_REQUEST_HASH_ONLY",
            "upstream_dependencies": ["exact (model, system_prompt, user_prompt, thinking, max_tokens, temp, top_p, sample_idx)"],
            "affected_by_bugs": ["P0_prompt_bug_for_code_gen_math_qa", "P5_qa_deep_max_tokens_change"],
            "reason": "Cache keys hash the full request payload. Unchanged requests (code_repair, num_composition, logic_csp) safely hit cache; fixed code_gen/math/qa_multihop requests automatically miss cache and trigger fresh API calls.",
        },
        {
            "asset_id": "train_val_initial_candidates_c0",
            "path": "edit_pilot/vnext_h4/branch_states/val230_shared_c0.jsonl",
            "disposition": "MUST_RESAMPLE",
            "upstream_dependencies": ["prompt_builder", "worker_api"],
            "affected_by_bugs": ["P0_qa_missing_paragraphs", "P0_code_gen_missing_starter", "P0_math_missing_boxed_suffix"],
            "reason": "All qa_multihop, code_gen, and math c0 responses were generated with broken prompts. Must resample affected subdomains under v2 prompt contract.",
        },
        {
            "asset_id": "public_observations_and_v1_feedback_v1",
            "path": "edit_pilot/vnext_h4/branch_states/val230_shared_c0.jsonl",
            "disposition": "MUST_RECOMPUTE",
            "upstream_dependencies": ["train_val_initial_candidates_c0"],
            "affected_by_bugs": ["P0_qa_missing_paragraphs", "P0_code_gen_missing_starter"],
            "reason": "V1 observations on broken c0 responses reflect responses to malformed prompts; must be recomputed on v2 resampled candidates.",
        },
        {
            "asset_id": "train_branch_trajectories_v1",
            "path": "edit_pilot/vnext_h4/branch_states/train_branch_states.jsonl",
            "disposition": "MUST_RESAMPLE",
            "upstream_dependencies": ["prompt_builder", "worker_api", "public_observations"],
            "affected_by_bugs": ["P0_qa_missing_paragraphs", "P0_code_gen_missing_starter", "P0_math_missing_boxed_suffix"],
            "reason": "30 qa_multihop, 30 code_gen, and 30 math Train tasks had broken prompts (qa c0_passed=3/30, any_passed=6/30). Must resample all 3 affected subdomains (360 states) and merge with hash-verified unaffected subdomains.",
        },
        {
            "asset_id": "state_action_value_estimates_v1",
            "path": "edit_pilot/vnext_h4/audits/sft_data_stats_gate.json",
            "disposition": "MUST_RECOMPUTE",
            "upstream_dependencies": ["train_branch_trajectories_v1"],
            "affected_by_bugs": ["P0_propagated_from_branch_states"],
            "reason": "Cross-subdomain action utility distributions, optimal action sets, and sampling weights depend globally on all 6 subdomains.",
        },
        {
            "asset_id": "o3_o2_features_v1",
            "path": "edit_pilot/vnext_h4/data/sft_s2_o3_hard.jsonl",
            "disposition": "MUST_RECOMPUTE",
            "upstream_dependencies": ["train_branch_trajectories_v1"],
            "affected_by_bugs": ["P0_propagated_from_branch_states"],
            "reason": "O3 QA span-grounding (`ans_in_para`) and O2 snippets were computed on blind-guessed QA outputs; must be recomputed on v2 responses.",
        },
        {
            "asset_id": "lightweight_lr_routers_v1",
            "path": "edit_pilot/vnext_h4/sft_runs/lightweight_o3o2_routers.pkl",
            "disposition": "MUST_RETRAIN",
            "upstream_dependencies": ["o3_o2_features_v1", "sft_labels_v1"],
            "affected_by_bugs": ["P0_propagated_from_sft_labels"],
            "reason": "Global StandardScaler, TfidfVectorizer, and LogisticRegression weights were fit on contaminated 6-subdomain S2 data; even unaffected subdomains' decision boundaries were shifted by global standardization.",
        },
        {
            "asset_id": "sft_labels_and_datasets_v1",
            "path": "edit_pilot/vnext_h4/data/sft_s*.jsonl",
            "disposition": "MUST_RECOMPUTE",
            "upstream_dependencies": ["train_branch_trajectories_v1", "state_action_value_estimates_v1"],
            "affected_by_bugs": ["P0_propagated_from_branch_states"],
            "reason": "QA/CodeGen/Math labels were derived under broken prompts; must be rebuilt from v2 branch states.",
        },
        {
            "asset_id": "sft_checkpoints_v1",
            "path": "edit_pilot/vnext_h4/sft_runs/S*/final",
            "disposition": "MUST_RETRAIN",
            "upstream_dependencies": ["sft_labels_and_datasets_v1"],
            "affected_by_bugs": ["P0_propagated_from_sft_labels"],
            "reason": "S1-S4 (0.6B/1.7B/4B) learned policies under broken QA/CodeGen/Math input distributions; retained frozen for historical analysis ONLY.",
        },
        {
            "asset_id": "rl_task_stratification_and_enriched_pool_v1",
            "path": "edit_pilot/vnext_h4/rl_runs/rl_pool_sequences.json",
            "disposition": "MUST_RECOMPUTE",
            "upstream_dependencies": ["train_branch_trajectories_v1"],
            "affected_by_bugs": ["P0_propagated_from_branch_states"],
            "reason": "Repairing QA changes c0_pass and rescuable strata dramatically (QA Fast 3.3% -> 43.3%); old enriched pool is invalid and must NEVER be reused.",
        },
        {
            "asset_id": "rl_reward_r5_in_v1",
            "path": "vnext_h4/p7_train_rl_factorial.py",
            "disposition": "HISTORICAL_BROKEN_PROTOCOL_ONLY",
            "upstream_dependencies": ["reward_code"],
            "affected_by_bugs": ["P3_reward_contract_mismatch_h4_unconditional_cost_v1_mislabeled_as_R5"],
            "reason": "Implemented `passed - 0.01*(add_tokens/10000)` instead of legacy success-gated R5. Must be renamed `h4_unconditional_cost_v1` in all historical tables.",
        },
        {
            "asset_id": "rl_checkpoints_r1_r4_v1",
            "path": "edit_pilot/vnext_h4/rl_runs/R*/final",
            "disposition": "HISTORICAL_BROKEN_PROTOCOL_ONLY",
            "upstream_dependencies": ["sft_checkpoints_v1", "rl_task_stratification_v1", "rl_reward_r5_in_v1"],
            "affected_by_bugs": ["P0_prompt_bug", "P3_reward_mismatch"],
            "reason": "Trained from v1 SFT on v1 broken QA/CodeGen/Math prompts and mislabeled R5; frozen strictly as historical broken-protocol diagnostic reference.",
        },
        {
            "asset_id": "val230_baseline_and_llm_evals_v1",
            "path": "edit_pilot/vnext_h4/eval_runs/val_eval_results.jsonl",
            "disposition": "MUST_RESAMPLE",
            "upstream_dependencies": ["train_val_initial_candidates_c0", "metrics_contract"],
            "affected_by_bugs": ["P0_prompt_bug", "P1_missing_any_cand_passed_silent_fallback"],
            "reason": "12 early baselines lacked `any_cand_passed` (silent fallback bug) and 3 subdomains ran on broken prompts. Must re-evaluate all Val230 baselines under v2 contracts.",
        },
        {
            "asset_id": "overnight_morning_metrics_v1",
            "path": "edit_pilot/vnext_h4/audits/overnight_abc_metrics.json",
            "disposition": "HISTORICAL_BROKEN_PROTOCOL_ONLY",
            "upstream_dependencies": ["val230_baseline_and_llm_evals_v1"],
            "affected_by_bugs": ["P0_prompt_bug", "P1_silent_fallback", "P3_reward_mismatch"],
            "reason": "Frozen as historical pre-correction record; superseded by vnext_h4_v2 rebuild.",
        },
    ]

    report = {
        "schema_version": "asset_dependency_invalidation_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frozen_manifest_sha256": manifest["manifest_sha256"],
        "summary_counts": {
            d: sum(1 for a in assets if a["disposition"] == d)
            for d in sorted(set(a["disposition"] for a in assets))
        },
        "assets": assets,
    }
    out_p = H4V2_AUDIT_DIR / "asset_dependency_invalidation.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[P0] Wrote {out_p} ({len(assets)} assets audited)")
    print(json.dumps(report["summary_counts"], indent=2))
    return report


if __name__ == "__main__":
    build_invalidation_report()
