"""Phase 4: Build Progressive SFT Datasets (S0, S1, S2, S3, S4) & Run Full Statistical Gate (Sections 5, 6, 7).
Separates:
  - S0: Legacy O1 + single-step baseline format (for apples-to-apples reference)
  - S1: New quality-first branch states (initial + mid-episode), HARD label, O1 observation, 1x loss
  - S2: Identical states & HARD labels to S1, upgraded to O3+O2+V1 observation, 1x loss
  - S3: S2 + Multi-Good-Action supervision (retains all tied/near-tied optimal actions per state, excludes all-fail-as-Commit bias), 1x loss
  - S4: S3 + 3x decision-token weighting on op-name, key-arg, and ref-id tokens (vs 1x in S3)

Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4/data/:
  - sft_s1_o1_hard.jsonl
  - sft_s2_o3_hard.jsonl
  - sft_s3_o3_multigood.jsonl
  - sft_s4_o3_multigood_weighted.jsonl  (same examples as S3, trained with 3x decision-token loss weight)
Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4/audits/:
  - sft_data_stats_gate.json (full 15-item gate + exact Qwen3 tokenizer 5-category token share for 1x vs 3x)
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4 import H4_AUDIT_DIR, H4_DATA_DIR, H4_STATES_DIR, MODEL_17B_DIR

BRANCH_PATH = H4_STATES_DIR / "train_branch_states.jsonl"

H4_CTRL_SYSTEM_PROMPT = (
    "You are a quality-first dynamic computation orchestrator. "
    "Given the structured observation (including O3 structural signals, V1 deterministic verifier feedback, "
    "V2 grounded evidence, and O2 candidate excerpt), output ONLY a compact JSON action: "
    '{"op": "<Commit|Escalate|Fork|CrossVerify|Decompose|Merge>", "args": {...}}.'
)


def _canonical_target_json(action_rec: dict[str, Any]) -> str:
    op = action_rec["op"]
    raw_args = action_rec.get("args", {})
    clean_args: dict[str, Any] = {}
    if op == "Commit":
        clean_args["cid"] = str(raw_args.get("cid", "c0"))
    elif op == "Escalate":
        clean_args["quarantine"] = bool(raw_args.get("quarantine", True))
        clean_args["use_v1"] = bool(raw_args.get("use_v1", False))
    elif op == "Fork":
        clean_args["k"] = int(raw_args.get("k", 2))
    elif op == "CrossVerify":
        clean_args["target_cid"] = str(raw_args.get("target_cid", "c0"))
    # Decompose and Merge keep compact empty args {}
    return json.dumps({"op": op, "args": clean_args}, ensure_ascii=False)


def _select_good_actions(state_rec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Determine quality-first best action(s) without marking all-fail states as Commit-optimal!"""
    acts = state_rec["action_outcomes"]
    vals = [(k, v["passed"], v["partial"], v["total_tokens"], v) for k, v in acts.items()]
    max_pass = max(x[1] for x in vals)
    max_part = max(x[2] for x in vals)

    # All-fail state: do NOT label Commit as quality-optimal! Prefer highest partial or non-Commit exploratory action if partial tied
    if max_pass == 0:
        non_commit = [x for x in vals if x[4]["op"] != "Commit"]
        if max_part > 0:
            best = [x for x in vals if x[2] >= max_part - 0.05]
        elif non_commit:
            # All failed with 0 partial: mark as unrescued_all_fail, pick lowest-cost non-Commit exploration (weight down)
            best = [min(non_commit, key=lambda x: x[3])]
        else:
            best = [vals[0]]
        return [x[4] for x in best], {"state_type": "all_fail", "n_passing_actions": 0, "has_quality_diff": int(max_part > 0)}

    # At least one action passes!
    passing = [x for x in vals if x[1] == 1]
    failing = [x for x in vals if x[1] == 0]
    # Primary hard label: among passing actions, prefer Commit if c0 already passes (correct stopping!), else lowest token passing action
    passing_sorted = sorted(passing, key=lambda x: (0 if x[4]["op"] == "Commit" else 1, x[3]))
    # Multi-good-action set: if Commit passes (c0 already correct), Commit is the clean anchor + up to 1 other distinct passing op only if different stage;
    # if Commit fails (rescuable error!), retain ALL passing distinct ops so controller learns full valid recovery set!
    commit_passes = any(x[4]["op"] == "Commit" for x in passing)
    if commit_passes:
        good_list = [passing_sorted[0][4]]
        state_type = "correct_stop_anchor"
    else:
        # Deduplicate by canonical JSON string
        seen_j = set()
        good_list = []
        for x in passing_sorted:
            js = _canonical_target_json(x[4])
            if js not in seen_j:
                seen_j.add(js)
                good_list.append(x[4])
        state_type = "rescuable_error"

    return good_list, {
        "state_type": state_type,
        "n_passing_actions": len(passing),
        "n_failing_actions": len(failing),
        "has_quality_diff": int(len(failing) > 0),
        "n_counterfactual_pairs": len(passing) * len(failing),
        "is_near_tie_multi_good": int(len(good_list) >= 2),
    }


def _classify_target_tokens(tok: Any, target_json: str) -> dict[str, int]:
    """Exact tokenizer-level classification of every target token into 5 categories (Section 7)."""
    ids = tok.encode(target_json, add_special_tokens=False)
    pieces = [tok.decode([i]) for i in ids]
    counts = {"format": 0, "op_name": 0, "key_arg": 0, "ref_id": 0, "free_text": 0}

    OP_WORDS = {"commit", "escalate", "fork", "crossverify", "cross", "verify", "decompose", "merge"}
    ARG_WORDS = {"quarantine", "true", "false", "use", "v1", "k", "2", "3", "cid", "target", "args", "op"}

    for pc in pieces:
        s = pc.strip().lower()
        clean = s.strip('"{}[]:, ')
        if not clean:
            counts["format"] += 1
        elif clean in ("c0", "c1", "c2", "c3", "e0", "a0") or (clean.startswith("c") and clean[1:].isdigit()):
            counts["ref_id"] += 1
        elif clean in OP_WORDS:
            counts["op_name"] += 1
        elif clean in ARG_WORDS or clean in ("_", "_v1", "1"):
            counts["key_arg"] += 1
        else:
            counts["free_text"] += 1
    return counts


def main() -> None:
    t0 = time.time()
    raw_states = [json.loads(l) for l in BRANCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[P4] Loaded {len(raw_states)} branch states from {BRANCH_PATH}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(MODEL_17B_DIR), trust_remote_code=True)

    s1_rows, s2_rows, s3_rows = [], [], []
    # Separate stats for initial vs mid-episode states (Section 5 requirement!)
    stage_stats = {
        "all": collections.Counter(),
        "initial": collections.Counter(),
        "mid_episode": collections.Counter(),
    }
    by_subdomain_tasks: dict[str, set[str]] = collections.defaultdict(set)
    by_subdomain_states: collections.Counter = collections.Counter()
    by_stage_counts: collections.Counter = collections.Counter()
    op_counts_hard: collections.Counter = collections.Counter()
    op_counts_multi: collections.Counter = collections.Counter()
    arg_counts: collections.Counter = collections.Counter()
    good_set_sizes: list[int] = []
    v1_cov = collections.Counter()

    for st in raw_states:
        is_init = (st["stage"] == "initial_c0")
        bucket = "initial" if is_init else "mid_episode"
        by_subdomain_tasks[st["subdomain"]].add(st["task_id"])
        by_subdomain_states[st["subdomain"]] += 1
        by_stage_counts[st["stage"]] += 1

        if st.get("obs_o3_o2_v1", {}).get("V1_deterministic"):
            v1_cov[st["subdomain"]] += 1

        good_list, meta = _select_good_actions(st)
        good_set_sizes.append(len(good_list))

        for bk in ("all", bucket):
            stage_stats[bk]["total_states"] += 1
            stage_stats[bk][f"type_{meta['state_type']}"] += 1
            stage_stats[bk]["has_quality_diff_states"] += meta["has_quality_diff"]
            stage_stats[bk]["counterfactual_pos_neg_pairs"] += meta.get("n_counterfactual_pairs", 0)
            stage_stats[bk]["multi_good_near_tie_states"] += meta.get("is_near_tie_multi_good", 0)

        # Skip all-fail zero-partial states from positive SFT imitation (keep only meaningful signal states)
        if meta["state_type"] == "all_fail" and meta["has_quality_diff"] == 0:
            continue

        # Hard label = primary good action (first in good_list)
        hard_act = good_list[0]
        hard_json = _canonical_target_json(hard_act)
        op_counts_hard[hard_act["op"]] += 1

        # S1: O1 observation + Hard label
        s1_rows.append({
            "state_id": st["state_id"], "task_id": st["task_id"], "subdomain": st["subdomain"],
            "stage": st["stage"], "state_type": meta["state_type"],
            "observation": st["obs_o1"], "target_json": hard_json, "sample_weight": 1.0,
        })
        # S2: O3+O2+V1 observation + Hard label
        s2_rows.append({
            "state_id": st["state_id"], "task_id": st["task_id"], "subdomain": st["subdomain"],
            "stage": st["stage"], "state_type": meta["state_type"],
            "observation": st["obs_o3_o2_v1"], "target_json": hard_json, "sample_weight": 1.0,
        })
        # S3 / S4: O3+O2+V1 observation + Multi-Good-Action supervision (normalized per state!)
        w_each = round(1.0 / len(good_list), 4)
        for g_idx, g_act in enumerate(good_list):
            g_json = _canonical_target_json(g_act)
            op_counts_multi[g_act["op"]] += 1
            g_args = json.loads(g_json)["args"]
            for ak, av in g_args.items():
                arg_counts[f"{ak}={av}"] += 1
            s3_rows.append({
                "state_id": f"{st['state_id']}__g{g_idx}", "base_state_id": st["state_id"],
                "task_id": st["task_id"], "subdomain": st["subdomain"],
                "stage": st["stage"], "state_type": meta["state_type"],
                "observation": st["obs_o3_o2_v1"], "target_json": g_json, "sample_weight": w_each,
            })

    # Write datasets
    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _dump(H4_DATA_DIR / "sft_s1_o1_hard.jsonl", s1_rows)
    _dump(H4_DATA_DIR / "sft_s2_o3_hard.jsonl", s2_rows)
    _dump(H4_DATA_DIR / "sft_s3_o3_multigood.jsonl", s3_rows)
    _dump(H4_DATA_DIR / "sft_s4_o3_multigood_weighted.jsonl", s3_rows)

    # Exact tokenizer input/output lengths and 5-category target token shares (1x vs 3x nominal weight)
    in_lens_o1, in_lens_o3, out_lens = [], [], []
    tok_cat_totals = collections.Counter()
    for r1, r2 in zip(s1_rows, s2_rows):
        in_lens_o1.append(len(tok.encode(json.dumps(r1["observation"], ensure_ascii=False), add_special_tokens=False)))
        in_lens_o3.append(len(tok.encode(json.dumps(r2["observation"], ensure_ascii=False), add_special_tokens=False)))
    for r3 in s3_rows:
        out_lens.append(len(tok.encode(r3["target_json"], add_special_tokens=False)))
        c = _classify_target_tokens(tok, r3["target_json"])
        for k, v in c.items():
            tok_cat_totals[k] += v

    tot_out_toks = max(1, sum(tok_cat_totals.values()))
    raw_share = {k: round(v / tot_out_toks, 4) for k, v in tok_cat_totals.items()}
    # Compute exact nominal loss weight share under 3x weighting on (op_name + key_arg + ref_id)
    w_mult = {"format": 1.0, "op_name": 3.0, "key_arg": 3.0, "ref_id": 3.0, "free_text": 1.0}
    weighted_sum = sum(tok_cat_totals[k] * w_mult[k] for k in tok_cat_totals)
    weighted_share_3x = {k: round((tok_cat_totals[k] * w_mult[k]) / max(1e-9, weighted_sum), 4) for k in tok_cat_totals}

    def _pcts(arr: list[int]) -> dict[str, float]:
        if not arr:
            return {}
        return {"mean": round(float(np.mean(arr)), 1), "p50": round(float(np.percentile(arr, 50)), 1), "p95": round(float(np.percentile(arr, 95)), 1), "max": int(max(arr))}

    gate = {
        "schema_version": "h4_sft_data_stats_gate_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_sizes": {"raw_branch_states": len(raw_states), "s1_o1_hard": len(s1_rows), "s2_o3_hard": len(s2_rows), "s3_s4_o3_multigood": len(s3_rows)},
        "by_subdomain_tasks": {k: len(v) for k, v in sorted(by_subdomain_tasks.items())},
        "by_subdomain_states": dict(sorted(by_subdomain_states.items())),
        "by_stage_states": dict(by_stage_counts),
        "initial_vs_mid_episode_stats": {k: dict(v) for k, v in stage_stats.items()},
        "op_distribution_hard": dict(op_counts_hard),
        "op_distribution_multigood": dict(op_counts_multi),
        "key_argument_supervision_counts": dict(arg_counts),
        "good_action_set_size_mean": round(float(np.mean(good_set_sizes)), 3),
        "v1_verifier_coverage_by_subdomain": {k: round(v1_cov[k] / max(1, by_subdomain_states[k]), 4) for k in sorted(by_subdomain_states.keys())},
        "input_token_lengths_o1": _pcts(in_lens_o1),
        "input_token_lengths_o3_o2_v1": _pcts(in_lens_o3),
        "output_token_lengths": _pcts(out_lens),
        "target_token_5category_audit_qwen3_tokenizer": {
            "raw_token_counts": dict(tok_cat_totals),
            "raw_token_share_1x": raw_share,
            "nominal_loss_weight_share_3x_decision_tokens": weighted_share_3x,
            "decision_tokens_combined_1x_share": round(raw_share["op_name"] + raw_share["key_arg"] + raw_share["ref_id"], 4),
            "decision_tokens_combined_3x_nominal_share": round(weighted_share_3x["op_name"] + weighted_share_3x["key_arg"] + weighted_share_3x["ref_id"], 4),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p = H4_AUDIT_DIR / "sft_data_stats_gate.json"
    out_p.write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[P4] Wrote {out_p} in {gate['elapsed_sec']}s")
    print(json.dumps({
        "dataset_sizes": gate["dataset_sizes"],
        "initial_vs_mid": gate["initial_vs_mid_episode_stats"],
        "op_multigood": gate["op_distribution_multigood"],
        "token_audit": gate["target_token_5category_audit_qwen3_tokenizer"],
    }, indent=2))


if __name__ == "__main__":
    main()
