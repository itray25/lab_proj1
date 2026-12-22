"""Phase 9 (v2): Train S4_17b_o3_multigood_w3x_v2, Evaluate Val230 (Static & Dynamic with fast step-batched API),
Run Requirements 1-4 Audits:
  1. Paired win/tie/loss + exact two-sided McNemar p for S4_06b, S4_17b, S2_17b vs Dynamic Verifier Rule
  2. Case-by-case breakdown of S4 losses on logic_csp & unique wins on code_gen/math
  3. RL curriculum pool exposure audit (32 rescuable_differentiated tasks)
  4. P2 Stagnation shared-prefix branch experiment (focusing on post-V1-verifier strategy switching)

Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4_v2/audits/:
  - s4_scaling_and_rule_comparison.json
  - stagnation_branch_value_matrix.parquet
  - p2_stagnation_summary.json
  - rl_pool_exposure_audit.json
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt, train_one_sft_run
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split
from vnext_h4_v2 import (
    H4V2_AUDIT_DIR,
    H4V2_DATA_DIR,
    H4V2_EVAL_DIR,
    H4V2_SFT_DIR,
    H4V2_STATES_DIR,
    MODEL_17B_DIR,
    assert_frozen_manifest_integrity,
)
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, VAL_EVAL_V2, _make_v2_state_from_c0
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

TRAIN_BRANCH_V2 = H4V2_STATES_DIR / "train_branch_states_v2.jsonl"


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_tail), 4)


def _paired_stats(rows_a: dict[str, dict[str, Any]], rows_b: dict[str, dict[str, Any]], n_boot: int = 1000) -> dict[str, Any]:
    tids = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    wins = sum(1 for t in tids if rows_a[t]["det_passed"] == 1 and rows_b[t]["det_passed"] == 0)
    losses = sum(1 for t in tids if rows_a[t]["det_passed"] == 0 and rows_b[t]["det_passed"] == 1)
    ties = len(tids) - wins - losses
    diffs = np.array([rows_a[t]["det_passed"] - rows_b[t]["det_passed"] for t in tids], dtype=float)
    rng = np.random.default_rng(42)
    bmeans = [float(rng.choice(diffs, len(diffs), replace=True).mean()) for _ in range(n_boot)]
    return {
        "n": len(tids),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "net_diff_pp": round(float(diffs.mean() * 100), 2),
        "ci95_pp": [round(float(np.percentile(bmeans, 2.5) * 100), 2), round(float(np.percentile(bmeans, 97.5) * 100), 2)],
        "mcnemar_exact_two_sided_p": _exact_mcnemar_p(wins, losses),
    }


def step1_train_and_eval_s4_17b() -> dict[str, Any]:
    """Train S4_17b_o3_multigood_w3x_v2 with IDENTICAL protocol to S4_06b_v2 and eval on Val230 (step-batched API)."""
    import vnext_h4.p5_train_sft_matrix as p5mod
    orig_dir = p5mod.H4_SFT_DIR
    p5mod.H4_SFT_DIR = H4V2_SFT_DIR
    try:
        train_res = train_one_sft_run(
            "S4_17b_o3_multigood_w3x_v2",
            MODEL_17B_DIR,
            H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl",
            decision_token_weight=3.0,
            max_opt_steps=160,
        )
    finally:
        p5mod.H4_SFT_DIR = orig_dir

    # Load Val230 tasks & frozen v2 c0
    val_tasks = load_h4_split("val")
    c0_map = {
        o["task_id"]: o
        for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    done_keys = {
        (o["method"], o["task_id"])
        for o in [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    }

    rname = "S4_17b_o3_multigood_w3x_v2"
    need_any = any((f"L_LLM_{mt}_{rname}", t.task_id) not in done_keys for mt in ("Dynamic", "Static") for t in val_tasks)
    if not need_any:
        print(f"[P9:{rname}] Already evaluated on Val230.", flush=True)
        return train_res

    t0 = time.time()
    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=4)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_17B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_17B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(H4V2_SFT_DIR / rname / "final"))
    model.eval()

    llm_in = llm_out = 0
    for mt in ("Dynamic", "Static"):
        mkey = f"L_LLM_{mt}_{rname}"
        todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
        if not todo:
            continue
        print(f"[P9:GPU:{mkey}] Evaluating {len(todo)} Val230 tasks (step-batched 12-thread API)...", flush=True)
        max_s = 1 if mt == "Static" else 3
        # Process in chunks of 24 tasks: GPU decides current step for all active tasks in chunk, then 12 threads execute API steps!
        for c_start in range(0, len(todo), 24):
            chunk = todo[c_start : c_start + 24]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}

            for step_round in range(max_s):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < max_s]
                if not active:
                    break
                # 1. GPU serial decisions for active tasks
                pending_actions = []
                for t in active:
                    st = states[t.task_id]
                    obs = rt.get_observation(st, "o3_o2_v1")
                    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                    new_ids = gen[0, enc["input_ids"].shape[1]:]
                    meta_t[t.task_id]["ctrl_tok"] += int(enc["input_ids"].shape[1] + len(new_ids))
                    op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                    meta_t[t.task_id]["tot"] += 1
                    if op is not None:
                        meta_t[t.task_id]["valid"] += 1
                    else:
                        op, a = "Commit", {"cid": select_best_h4_cid(st)}
                    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                        a = {"cid": select_best_h4_cid(st)}
                    pending_actions.append((t, st, op, a))

                # 2. 12-thread concurrent API execution (exact same sample_offset=200 + st.step_idx!)
                def _exec_step(item):
                    t, st, op, a = item
                    rt.step(st, op, a, sample_offset=200 + st.step_idx)
                    if mt == "Static" and op == "Decompose":
                        rt.step(st, "Merge", {}, sample_offset=205)
                    return t.task_id

                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(_exec_step, pending_actions))

            # Grade & persist chunk
            for t in chunk:
                st = states[t.task_id]
                llm_in += st.api_in_tokens; llm_out += st.api_out_tokens
                mt_i = meta_t[t.task_id]
                rec = grade_episode_strict(
                    mkey, t, c0_map[t.task_id]["hidden_passed"], st,
                    valid_steps=mt_i["valid"], total_dec=mt_i["tot"], ctrl_tokens=mt_i["ctrl_tok"],
                )
                with VAL_EVAL_V2.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_keys.add((mkey, t.task_id))
            print(f"  [{mkey}] {min(c_start + 24, len(todo))}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    if llm_in or llm_out:
        record_spend("h4v2_p9_s4_17b_val230", llm_in, llm_out, note="S4_17b_v2 Static & Dynamic Val230 eval")
    return train_res


def step2_audits_and_rl_pool_analysis() -> dict[str, Any]:
    rows = [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_m = collections.defaultdict(list)
    by_m_tid: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows:
        by_m[r["method"]].append(r)
        by_m_tid[r["method"]][r["task_id"]] = r

    summaries = {m: summarize_strict_records(rs) for m, rs in sorted(by_m.items())}
    rule_map = by_m_tid["B_Dynamic_Verifier_Rule"]

    focus_models = [
        "L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2",
        "L_LLM_Static_S4_06b_o3_multigood_w3x_v2",
        "L_LLM_Dynamic_S4_17b_o3_multigood_w3x_v2",
        "L_LLM_Static_S4_17b_o3_multigood_w3x_v2",
        "L_LLM_Dynamic_S2_17b_o3_hard_v2",
        "L_LLM_Static_S2_17b_o3_hard_v2",
    ]
    vs_rule = {m: _paired_stats(by_m_tid[m], rule_map) for m in focus_models if m in by_m_tid}
    static_vs_dyn = {
        "S4_06b_v2": _paired_stats(by_m_tid["L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2"], by_m_tid["L_LLM_Static_S4_06b_o3_multigood_w3x_v2"]),
        "S4_17b_v2": _paired_stats(by_m_tid["L_LLM_Dynamic_S4_17b_o3_multigood_w3x_v2"], by_m_tid["L_LLM_Static_S4_17b_o3_multigood_w3x_v2"]),
        "S2_17b_v2": _paired_stats(by_m_tid["L_LLM_Dynamic_S2_17b_o3_hard_v2"], by_m_tid["L_LLM_Static_S2_17b_o3_hard_v2"]),
    }
    s4_17b_vs_06b = _paired_stats(
        by_m_tid["L_LLM_Dynamic_S4_17b_o3_multigood_w3x_v2"],
        by_m_tid["L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2"],
    )

    # Case-by-case breakdown of S4 (0.6B & 1.7B) losses on logic_csp and unique wins on code_gen & math vs Rule
    case_analysis = {}
    for m in ("L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2", "L_LLM_Dynamic_S4_17b_o3_multigood_w3x_v2"):
        lm = by_m_tid[m]
        logic_losses = [
            {"task_id": tid, "c0_passed": lm[tid]["c0_passed"], "llm_ops": lm[tid]["ops_seq"], "llm_detail": lm[tid]["ops_detail"], "rule_ops": rule_map[tid]["ops_seq"]}
            for tid in sorted(lm.keys())
            if lm[tid]["subdomain"] == "logic_csp" and lm[tid]["det_passed"] == 0 and rule_map[tid]["det_passed"] == 1
        ]
        code_math_wins = [
            {"task_id": tid, "subdomain": lm[tid]["subdomain"], "c0_passed": lm[tid]["c0_passed"], "llm_ops": lm[tid]["ops_seq"], "llm_detail": lm[tid]["ops_detail"], "rule_ops": rule_map[tid]["ops_seq"]}
            for tid in sorted(lm.keys())
            if lm[tid]["subdomain"] in ("code_gen", "math") and lm[tid]["det_passed"] == 1 and rule_map[tid]["det_passed"] == 0
        ]
        case_analysis[m] = {"logic_losses_vs_rule": logic_losses, "code_and_math_wins_vs_rule": code_math_wins}

    comp_out = {
        "focus_summaries": {m: summaries[m] for m in (["B_Dynamic_Verifier_Rule"] + focus_models) if m in summaries},
        "paired_vs_dynamic_verifier_rule": vs_rule,
        "static_vs_dynamic_paired": static_vs_dyn,
        "s4_17b_vs_s4_06b_dynamic_paired": s4_17b_vs_06b,
        "case_analysis_logic_losses_and_code_math_wins": case_analysis,
    }
    (H4V2_AUDIT_DIR / "s4_scaling_and_rule_comparison.json").write_text(json.dumps(comp_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Requirement 3: RL Curriculum Pool Exposure Audit (32 rescuable_differentiated tasks)
    curr = json.loads((H4V2_DATA_DIR / "rl_curriculum_v2.json").read_text(encoding="utf-8"))
    n_anch = curr["counts"]["c0_pass_anchor"]
    n_resc = curr["counts"]["rescuable_differentiated"]
    n_hard = curr["counts"]["hard_unrescued"]
    # Under 150 groups with 20% anchor (30g), 70% rescuable (105g), 10% hard (15g)
    pool_audit = {
        "profiled_train_tasks": n_anch + n_resc + n_hard,
        "unprofiled_remaining_train_tasks": 1300 - (n_anch + n_resc + n_hard),
        "strata_counts": curr["counts"],
        "exposure_at_150_groups_if_20_70_10": {
            "anchor_expected_exposures_per_task": round(30.0 / max(1, n_anch), 2),
            "rescuable_expected_exposures_per_task": round(105.0 / max(1, n_resc), 2),
            "hard_expected_exposures_per_task": round(15.0 / max(1, n_hard), 2),
            "overfitting_risk_warning": (
                f"With only {n_resc} rescuable_differentiated tasks, 70% weight over 150 groups yields "
                f"{105.0/max(1,n_resc):.2f}x repeats/task! Strongly recommend expanding the profiled Train pool "
                "by sampling 180 additional Train tasks (especially math/logic_csp/code_gen/qa_multihop) before 150g RL."
            ),
        },
    }
    (H4V2_AUDIT_DIR / "rl_pool_exposure_audit.json").write_text(json.dumps(pool_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return comp_out


def step3_p2_stagnation_branch_experiment() -> dict[str, Any]:
    """P2 Stagnation Branch Experiment (Requirement #4):
    Takes genuine Train mid-episode stagnation states where V1 repair failed (`mid_post_v1repair`, v1_passed=0 or passed=0),
    especially logic_csp & code_gen/math, and compares 6 alternative recovery branches under shared prefix!
    """
    out_pq = H4V2_AUDIT_DIR / "stagnation_branch_value_matrix.parquet"
    out_sum = H4V2_AUDIT_DIR / "p2_stagnation_summary.json"
    if out_pq.exists() and out_sum.exists():
        return json.loads(out_sum.read_text(encoding="utf-8"))

    train_map = {t.task_id: t for t in load_h4_split("train")}
    b_rows = [json.loads(l) for l in TRAIN_BRANCH_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Find genuine stagnation tasks: initial c0 failed AND first V1Repair also failed!
    stag_tids = []
    for r in b_rows:
        if r["stage"] == "mid_post_v1repair" and r["c0_passed"] == 0 and r["action_outcomes"]["Commit"]["passed"] == 0:
            stag_tids.append((r["subdomain"], r["task_id"]))
    # Prioritize logic_csp, code_gen, math, qa_multihop (up to 24 genuine Train stagnation states)
    by_sd = collections.defaultdict(list)
    for sd, tid in stag_tids:
        by_sd[sd].append(tid)
    picked = []
    for sd in ("logic_csp", "math", "code_gen", "qa_multihop", "num_composition", "code_repair"):
        picked.extend([(sd, tid) for tid in by_sd[sd][:6]])
    picked = picked[:24]
    print(f"[P2:Stagnation] Running 6-branch counterfactual experiment on {len(picked)} Train stagnation states: {dict(collections.Counter(sd for sd, _ in picked))}", flush=True)

    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=5)
    t0 = time.time()

    def _run_one_stag(item):
        sd, tid = item
        task = train_map[tid]
        # Reconstruct exact shared stagnation prefix: InitFast(c0) -> Escalate(Q=False, V1=True) [hits exact cache!]
        st_pre, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        rt.step(st_pre, "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}, sample_offset=3)
        ain, aout = st_pre.api_in_tokens, st_pre.api_out_tokens

        branches = [
            ("B1_Commit_Stop", [("Commit", {"cid": select_best_h4_cid(st_pre)})], 401),
            ("B2_Escalate_CleanRegen_QTrue", [("Escalate", {"quarantine": True, "use_v1": False, "directive": "Discard previous failed attempts and solve cleanly from scratch."})], 402),
            ("B3_Escalate_FlipQ_WithV1", [("Escalate", {"quarantine": True, "use_v1": True, "directive": "Re-solve cleanly avoiding all V1 errors."})], 403),
            ("B4_CrossVerifyV2_Then_Repair", [("CrossVerify", {"target_cid": st_pre.candidates[-1].cid}), ("Escalate", {"quarantine": False, "use_v1": True, "directive": "Use V1+V2 grounded evidence to fix every remaining flaw."})], 404),
            ("B5_Fork_k2_Diverse", [("Fork", {"k": 2})], 405),
            ("B6_Decompose_Merge", [("Decompose", {}), ("Merge", {})], 406),
        ]
        rows = []
        for bname, ops, off in branches:
            st = copy.deepcopy(st_pre)
            st.api_in_tokens = st.api_out_tokens = 0
            before_add = st.add_tokens
            for op, a in ops:
                rt.step(st, op, a, sample_offset=off)
            ain += st.api_in_tokens; aout += st.api_out_tokens
            best_cid = select_best_h4_cid(st)
            best_c = next(c for c in st.candidates if c.cid == best_cid)
            g = evaluate_hidden_h4(task, best_c.raw_text)
            rows.append({
                "task_id": tid, "subdomain": sd, "branch": bname,
                "passed": int(g["passed"]), "partial": float(g["partial"]),
                "v1_passed_after": int(best_c.v1.passed),
                "branch_add_tokens": int(st.add_tokens - before_add),
            })
        return rows, ain, aout

    all_rows = []
    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for rs, ain, aout in ex.map(_run_one_stag, picked):
            all_rows.extend(rs)
            tot_in += ain; tot_out += aout
    if tot_in or tot_out:
        record_spend("h4v2_p2_stagnation_branches", tot_in, tot_out, note="P2 24 Train stagnation states x 6 counterfactual branches")

    df = pd.DataFrame(all_rows)
    df.to_parquet(out_pq, index=False)

    by_branch = {}
    for bname, gdf in df.groupby("branch"):
        by_branch[bname] = {
            "n": int(len(gdf)),
            "rescue_pass_rate": round(float(gdf["passed"].mean()), 4),
            "passed_n": int(gdf["passed"].sum()),
            "mean_partial": round(float(gdf["partial"].mean()), 4),
            "avg_branch_tokens": round(float(gdf["branch_add_tokens"].mean()), 1),
            "by_subdomain": {sd: round(float(sg["passed"].mean()), 4) for sd, sg in gdf.groupby("subdomain")},
        }
    res = {"n_stagnation_states": len(picked), "elapsed_min": round((time.time() - t0) / 60.0, 2), "by_branch": by_branch}
    out_sum.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P2 STAGNATION 6-BRANCH SUMMARY ===")
    for b, v in sorted(by_branch.items(), key=lambda kv: -kv[1]["rescue_pass_rate"]):
        print(f"  {b:30s} | rescue={v['rescue_pass_rate']:.3f} ({v['passed_n']}/{v['n']}) tok={v['avg_branch_tokens']:6.0f} | sd={v['by_subdomain']}")
    return res


def main() -> None:
    assert_frozen_manifest_integrity()
    step1_train_and_eval_s4_17b()
    comp = step2_audits_and_rl_pool_analysis()
    p2 = step3_p2_stagnation_branch_experiment()
    print("\n=== S4 1.7B vs 0.6B vs S2 1.7B vs RULE SUMMARY ===")
    for m, s in comp["focus_summaries"].items():
        print(f"  {m:42s} | pass={s['det_pass_rate']:.3f} ({s['det_frac']}) acq={s['cand_acquisition_rate']:.3f} tok={s['avg_total_tokens']:6.0f}")
    print("S4_17b vs S4_06b Dynamic:", comp["s4_17b_vs_s4_06b_dynamic_paired"])
    print("Static vs Dynamic:", comp["static_vs_dynamic_paired"])


if __name__ == "__main__":
    main()
