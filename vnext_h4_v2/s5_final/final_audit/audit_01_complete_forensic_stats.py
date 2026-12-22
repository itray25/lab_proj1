"""Final Audit Step 1: Legacy 90 vs 450 Exposure Audit, Exact 430 & 520 Formal Test Re-Aggregation,
Compute-Controlled Static/Dynamic Audit, Planning OOD Trajectory Forensics, and RL 3-State Audit.

100% ZERO new API calls, ZERO new training, ZERO model modification. Strictly read-only on frozen JSONL files.
Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/:
  - legacy_90_vs_450_exposure_audit.json
  - formal_test_audited_430_and_520_summary.json
  - planning_ood_s5b_trajectory_audit.json
  - rl_3_diff_states_forensic_audit.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4 import MANIFEST_PATH
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats

S5_FINAL = Path(r"d:\dasanshang\proj\vnext_h4_v2\s5_final")
TEST_DIR = S5_FINAL / "formal_test"
RL_DIR = S5_FINAL / "rl_followup"
AUDIT_DIR = S5_FINAL / "final_audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


def _est_worker_calls(ops_seq: list[str]) -> int:
    """Count exact additional Worker API calls from ops_seq (excluding shared c0 init call)."""
    calls = 0
    for op in ops_seq:
        if op == "Commit":
            continue
        elif op == "Fork":
            calls += 2
        else:
            calls += 1
    return calls


def _summarize_pool(rows: list[dict[str, Any]], ref_maps: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    s = summarize_strict_records(rows)
    by_tid = {r["task_id"]: r for r in rows}
    avg_calls = round(float(np.mean([_est_worker_calls(r["ops_seq"]) for r in rows])), 3)
    ops_dist = dict(collections.Counter(op for r in rows for op in r["ops_seq"]))
    paired = {}
    for rname, rmap in ref_maps.items():
        if len(rmap) == len(by_tid):
            paired[f"vs_{rname}"] = _paired_stats(by_tid, rmap)
    return {
        "summary": s,
        "avg_add_worker_calls": avg_calls,
        "ops_distribution": ops_dist,
        "paired": paired,
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    legacy90_manifest = json.loads(Path(manifest["legacy_frozen_test90_path"]).read_text(encoding="utf-8"))
    # Extract the exact 90 frozen task IDs from by_env
    if "by_env" in legacy90_manifest:
        legacy90_ids = {
            (x["id"] if isinstance(x, dict) and "id" in x else (x["task_id"] if isinstance(x, dict) else x))
            for lst in legacy90_manifest["by_env"].values()
            for x in lst
        }
    else:
        raise RuntimeError(f"Unknown keys in test_90_vnext_manifest.json: {list(legacy90_manifest.keys())}")
    assert len(legacy90_ids) == 90, f"Expected 90 frozen IDs, got {len(legacy90_ids)}"

    # Load all formal test raw JSONLs
    splits_raw: dict[str, list[dict[str, Any]]] = {}
    for sp in ("general_test", "orch_test", "planning_ood", "legacy_test90"):
        splits_raw[sp] = [json.loads(l) for l in (TEST_DIR / f"{sp}_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # --- ITEM 1 & 2: Legacy 90 vs 450 Exposure Audit ---
    legacy450_tids = {r["task_id"] for r in splits_raw["legacy_test90"]}
    extra360_tids = legacy450_tids - legacy90_ids

    h4_train_ids = {x["task_id"] for x in manifest["splits"]["train"]}
    h4_val_ids = {x["task_id"] for x in manifest["splits"]["val"]}
    h4_gen_ids = {x["task_id"] for x in manifest["splits"]["general_test"]}
    h4_orch_ids = {x["task_id"] for x in manifest["splits"]["orch_test"]}
    s5_split = json.loads((S5_FINAL / "s5_split_manifest.json").read_text(encoding="utf-8"))
    s5_train420_ids = set(s5_split["train_task_ids"]) | set(s5_split["internal_val_task_ids"])

    # Also check legacy v3 test_150_mve if present on disk
    mve150_ids: set[str] = set()
    for cand_p in [
        Path(r"d:\dasanshang\proj\edit_pilot\v3_clean\manifests\test_150_mve.json"),
        Path(r"d:\dasanshang\proj\edit_pilot\v3_clean\test_150_mve_manifest.json"),
    ]:
        if cand_p.exists():
            obj = json.loads(cand_p.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and "tasks" in obj:
                mve150_ids = {x["id"] if isinstance(x, dict) else x for x in obj["tasks"]}

    exposure_audit = {
        "schema_version": "final_legacy_90_vs_450_exposure_audit_v1",
        "legacy_manifest_path": manifest["legacy_frozen_test90_path"],
        "legacy_manifest_protocol_sha256": legacy90_manifest.get("protocol_sha256"),
        "legacy_manifest_source_pool": legacy90_manifest.get("source_pool"),
        "legacy90_count": len(legacy90_ids),
        "legacy450_loaded_count": len(legacy450_tids),
        "legacy90_present_in_450_count": len(legacy90_ids & legacy450_tids),
        "extra_unintended_tasks_count": len(extra360_tids),
        "loading_discrepancy_cause": "t1_run_all_formal_tests.py called v31.dataset.load_split(env, 'test') for code/math/qa (150x3=450 full v3.1 test split) instead of filtering to the 90 pre-frozen IDs in test_90_vnext_manifest.json.",
        "legacy90_overlap_check": {
            "with_h4_train_1300": len(legacy90_ids & h4_train_ids),
            "with_s5_train_420": len(legacy90_ids & s5_train420_ids),
            "with_h4_val_230": len(legacy90_ids & h4_val_ids),
            "with_h4_general_test_230": len(legacy90_ids & h4_gen_ids),
            "with_h4_orch_test_150": len(legacy90_ids & h4_orch_ids),
        },
        "extra360_exposure_check": {
            "with_h4_train_1300": len(extra360_tids & h4_train_ids),
            "with_s5_train_420": len(extra360_tids & s5_train420_ids),
            "with_h4_val_230": len(extra360_tids & h4_val_ids),
            "with_h4_general_test_230": len(extra360_tids & h4_gen_ids),
            "with_h4_orch_test_150": len(extra360_tids & h4_orch_ids),
            "historical_v3_mve150_note": "Per test_90_vnext_manifest.json source_pool, 150 of the 360 extra tasks were used in legacy v3.1 test_150_mve diagnostics/selection, and the remaining 210 were unsampled v3_clean test tasks (check h4 overlaps above!).",
        },
    }
    (AUDIT_DIR / "legacy_90_vs_450_exposure_audit.json").write_text(json.dumps(exposure_audit, indent=2), encoding="utf-8")

    # --- ITEM 1, 3, 4: Exact Re-Aggregation for legacy_clean_90, pooled_430, pooled_520, plus per-split ---
    legacy_clean_90_rows = [r for r in splits_raw["legacy_test90"] if r["task_id"] in legacy90_ids]
    # Note: verify exact 90 per method!
    splits_clean = {
        "general_test_230": splits_raw["general_test"],
        "orch_test_150": splits_raw["orch_test"],
        "planning_ood_50": splits_raw["planning_ood"],
        "legacy_clean_90": legacy_clean_90_rows,
        "pooled_first3_430": splits_raw["general_test"] + splits_raw["orch_test"] + splits_raw["planning_ood"],
        "pooled_formal_520": splits_raw["general_test"] + splits_raw["orch_test"] + splits_raw["planning_ood"] + legacy_clean_90_rows,
        "supplementary_legacy_450_not_independent": splits_raw["legacy_test90"],
    }

    methods_order = [
        "B_Fast",
        "B_Escalate_QTrue",
        "B_Fixed_Verify_Repair",
        "B_Dynamic_Verifier_Rule",
        "S4_06b_v2_Static",
        "S4_06b_v2_Dynamic",
        "S5_B_gen_pref_Static",
        "S5_B_gen_pref_Dynamic",
        "VG_S5_expanded_Dynamic",
    ]

    all_agg: dict[str, Any] = {}
    for sp_name, rows in splits_clean.items():
        by_m: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            # Ensure unique key in pooled splits (prefix task_id with split? Wait: check if any task_id overlaps across splits!)
            by_m[r["method"]].append(r)

        # Deduplicate check for pooled splits (prefix task_id with index if needed? Better: check uniqueness!)
        sample_m = by_m["B_Fast"]
        n_expected = len(sample_m)
        n_unique_tids = len({r["task_id"] for r in sample_m})
        # If any cross-split duplicate task_id exists (e.g., general_test vs legacy_clean_90), tag key as (idx) for paired alignment
        if n_unique_tids < n_expected:
            for m in by_m:
                for idx_r, r in enumerate(by_m[m]):
                    r = dict(r)
                    r["task_id"] = f"{idx_r}__{r['task_id']}"
                    by_m[m][idx_r] = r

        ref_maps = {
            "B_Fast": {r["task_id"]: r for r in by_m["B_Fast"]},
            "B_Escalate_QTrue": {r["task_id"]: r for r in by_m["B_Escalate_QTrue"]},
            "B_Fixed_Verify_Repair": {r["task_id"]: r for r in by_m["B_Fixed_Verify_Repair"]},
            "B_Dynamic_Verifier_Rule": {r["task_id"]: r for r in by_m["B_Dynamic_Verifier_Rule"]},
            "S4_06b_v2_Dynamic": {r["task_id"]: r for r in by_m["S4_06b_v2_Dynamic"]},
            "S5_B_gen_pref_Static": {r["task_id"]: r for r in by_m["S5_B_gen_pref_Static"]},
            "VG_S5_expanded_Dynamic": {r["task_id"]: r for r in by_m["VG_S5_expanded_Dynamic"]},
        }
        sp_res = {}
        for m in methods_order:
            sp_res[m] = _summarize_pool(by_m[m], ref_maps)
        all_agg[sp_name] = {"n_tasks": n_expected, "n_unique_task_ids": n_unique_tids, "methods": sp_res}

    (AUDIT_DIR / "formal_test_audited_430_and_520_summary.json").write_text(json.dumps(all_agg, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- ITEM 5: Planning OOD Trajectory Audit for S5_B_gen_pref_Dynamic (21/50) ---
    po_by_m = collections.defaultdict(dict)
    for r in splits_raw["planning_ood"]:
        po_by_m[r["method"]][r["task_id"]] = r

    s5b_po_wins = []
    s5b_po_win_ops = collections.Counter()
    s5b_po_loss_ops = collections.Counter()
    s5b_po_vs_s4_new_wins = []
    s5b_po_vs_esc_qtrue_wins = []
    for tid, r in po_by_m["S5_B_gen_pref_Dynamic"].items():
        seq_str = " -> ".join(r["ops_seq"])
        if r["det_passed"] == 1:
            s5b_po_win_ops[seq_str] += 1
            s5b_po_wins.append({
                "task_id": tid,
                "ops_seq": r["ops_seq"],
                "c0_passed": r["c0_passed"],
                "s4_passed": po_by_m["S4_06b_v2_Dynamic"][tid]["det_passed"],
                "s4_ops": po_by_m["S4_06b_v2_Dynamic"][tid]["ops_seq"],
                "s5b_static_passed": po_by_m["S5_B_gen_pref_Static"][tid]["det_passed"],
                "s5b_static_ops": po_by_m["S5_B_gen_pref_Static"][tid]["ops_seq"],
                "esc_qtrue_passed": po_by_m["B_Escalate_QTrue"][tid]["det_passed"],
                "rule_passed": po_by_m["B_Dynamic_Verifier_Rule"][tid]["det_passed"],
                "vg_passed": po_by_m["VG_S5_expanded_Dynamic"][tid]["det_passed"],
            })
            if po_by_m["S4_06b_v2_Dynamic"][tid]["det_passed"] == 0:
                s5b_po_vs_s4_new_wins.append(seq_str)
            if po_by_m["B_Escalate_QTrue"][tid]["det_passed"] == 0:
                s5b_po_vs_esc_qtrue_wins.append(seq_str)
        else:
            s5b_po_loss_ops[seq_str] += 1

    po_audit = {
        "schema_version": "final_planning_ood_trajectory_audit_v1",
        "s5b_pass_count": len(s5b_po_wins),
        "s5b_win_ops_seq_dist": dict(s5b_po_win_ops),
        "s5b_loss_ops_seq_dist": dict(s5b_po_loss_ops),
        "s5b_new_wins_over_S4_ops_seq": dict(collections.Counter(s5b_po_vs_s4_new_wins)),
        "s5b_wins_where_single_B_Escalate_QTrue_failed_ops_seq": dict(collections.Counter(s5b_po_vs_esc_qtrue_wins)),
        "s4_all_ops_seq_dist": dict(collections.Counter(" -> ".join(r["ops_seq"]) for r in po_by_m["S4_06b_v2_Dynamic"].values())),
        "vg_all_ops_seq_dist": dict(collections.Counter(" -> ".join(r["ops_seq"]) for r in po_by_m["VG_S5_expanded_Dynamic"].values())),
        "win_cases": s5b_po_wins,
    }
    (AUDIT_DIR / "planning_ood_s5b_trajectory_audit.json").write_text(json.dumps(po_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- ITEM 6: RL R1 3 Differentiated States Forensic Audit ---
    r1_rows = [json.loads(l) for l in (RL_DIR / "r1_counterfactual_rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    diff_3 = []
    nondiff_breakdown = collections.Counter()
    for r in r1_rows:
        qs = [v["q_hat"] for v in r["action_results"].values()]
        spread = max(qs) - min(qs)
        if spread >= 0.30:
            best_ak = max(r["action_results"].items(), key=lambda kv: kv[1]["q_hat"])
            worst_ak = min(r["action_results"].items(), key=lambda kv: kv[1]["q_hat"])
            diff_3.append({
                "state_id": r["state_id"],
                "task_id": r["task_id"],
                "subdomain": r["subdomain"],
                "sampling_mode": r["sampling_mode"],
                "stage": r["stage"],
                "step_idx": r["step_idx"],
                "remaining_steps": r["remaining_steps"],
                "spread": round(spread, 4),
                "preferred_action": f"{best_ak[0]} ({best_ak[1]['canonical_json']}, q={best_ak[1]['q_hat']}, passes={best_ak[1]['passes']})",
                "dispreferred_action": f"{worst_ak[0]} ({worst_ak[1]['canonical_json']}, q={worst_ak[1]['q_hat']}, passes={worst_ak[1]['passes']})",
                "all_action_results": r["action_results"],
            })
        else:
            if max(qs) >= 0.99:
                nondiff_breakdown["all_actions_pass"] += 1
            elif min(qs) <= 0.01 and max(qs) <= 0.01:
                nondiff_breakdown["all_actions_fail"] += 1
            else:
                nondiff_breakdown["tied_partial_diff_lt_0.30"] += 1

    rl3_audit = {
        "schema_version": "final_rl_3_diff_states_forensic_v1",
        "total_r1_states": len(r1_rows),
        "n_diff_states": len(diff_3),
        "nondiff_breakdown": dict(nondiff_breakdown),
        "diff_states_detail": diff_3,
        "global_drift_mechanism": "All 24 optimizer steps in R2 sampled batches of 4 from ONLY these 3 differentiated states (each state repeated ~32 times!). Check whether all 3 preferred Escalate over Commit/Merge — if so, 100% of RL gradient updates pushed Escalate up across all 24 steps, overwhelming KL=0.02 and causing 97.6% global constant bias b=+2.11.",
    }
    (AUDIT_DIR / "rl_3_diff_states_forensic_audit.json").write_text(json.dumps(rl3_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp audit summary to stdout
    print("=== ITEM 1 & 2: LEGACY 90 vs 450 EXPOSURE AUDIT ===")
    print("  legacy90 overlap with H4:", exposure_audit["legacy90_overlap_check"])
    print("  extra360 overlap with H4:", exposure_audit["extra360_exposure_check"])

    print("\n=== ITEM 1 & 3: EXACT POOLED 430 (First 3 Splits) & EXACT FORMAL 520 (430 + Legacy Clean 90) ===")
    for sp in ("legacy_clean_90", "pooled_first3_430", "pooled_formal_520"):
        print(f"\n[{sp} | n={all_agg[sp]['n_tasks']}]")
        for m in methods_order:
            d = all_agg[sp]["methods"][m]
            s = d["summary"]
            vs4 = d["paired"].get("vs_S4_06b_v2_Dynamic", {})
            vr = d["paired"].get("vs_B_Dynamic_Verifier_Rule", {})
            print(f"  {m:26s} | {s['det_frac']:8s} ({s['det_pass_rate']:.2%}) | Calls={d['avg_add_worker_calls']:.2f} AddTok={s['avg_add_tokens']:.0f} | vsS4={vs4.get('wins')}/{vs4.get('losses')} (p={vs4.get('mcnemar_exact_two_sided_p')}) | vsRule={vr.get('wins')}/{vr.get('losses')} (p={vr.get('mcnemar_exact_two_sided_p')})")

    print("\n=== ITEM 5: PLANNING OOD S5-B TRAJECTORIES ===")
    print("  S5-B Win ops_seq:", po_audit["s5b_win_ops_seq_dist"])
    print("  S5-B Loss ops_seq:", po_audit["s5b_loss_ops_seq_dist"])
    print("  S4 all ops_seq:", po_audit["s4_all_ops_seq_dist"])
    print("  VG_S5 all ops_seq:", po_audit["vg_all_ops_seq_dist"])

    print("\n=== ITEM 6: RL R1 3 DIFF STATES ===")
    print("  Non-diff breakdown:", rl3_audit["nondiff_breakdown"])
    for x in diff_3:
        print(f"  [{x['subdomain']} | {x['stage']}] {x['task_id']} | PREF={x['preferred_action']} vs NEG={x['dispreferred_action']}")


if __name__ == "__main__":
    main()
