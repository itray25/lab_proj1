"""P8: Contract-Enforced vnext_h4_v2 Asset Rebuild (Fail-Closed on P0-P7 Integrity Gate).
Rebuilds strictly under H4V2Runtime + strict metrics_contract + frozen dataset_manifest_h4_v1.json:
  1. Val230 shared c0 (all 6 subdomains; unchanged subdomains hit exact request-hash cache, affected subdomains resampled)
  2. Train 180-task x 4-stage (720) shared-prefix branch states under v2 prompt contract
  3. Recomputed SFT datasets (S2 hard + S4 multigood) & NEW RL task stratification / enriched pool (NEVER reusing v1 pool!)
  4. Retrained lightweight O3+O2+V1 routers + S2_17b_o3_hard_v2 + S4_06b_o3_multigood_w3x_v2
  5. Re-evaluated Val230 strong baselines (12 non-LLM/lightweight) + S2_17b_v2 & S4_06b_v2 (Static & Dynamic)
  6. Outputs v2_rebuild_summary.json & v2_training_resume_proposal.md

STRICTLY NEVER TOUCHES ANY TEST SPLIT. STRICTLY DOES NOT LAUNCH FORMAL RL.
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import gc
import json
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p4_build_sft_and_stats_gate import _canonical_target_json, _select_good_actions
from vnext_h4.p5_train_sft_matrix import format_h4_prompt, train_one_sft_run
from vnext_h4.p6_eval_val_and_select import _obs_to_light_feats, _parse_json_action
from vnext_h4.runtime_h4 import H4Candidate, H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split
from vnext_h4.verifiers import V1VerificationResult
from vnext_h4_v2 import (
    CONTRACT_VERSION,
    H4V2_AUDIT_DIR,
    H4V2_DATA_DIR,
    H4V2_EVAL_DIR,
    H4V2_SFT_DIR,
    H4V2_STATES_DIR,
    MODEL_06B_DIR,
    MODEL_17B_DIR,
    assert_frozen_manifest_integrity,
)
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

VAL_C0_V2 = H4V2_STATES_DIR / "val230_shared_c0_v2.jsonl"
TRAIN_BRANCH_V2 = H4V2_STATES_DIR / "train_branch_states_v2.jsonl"
VAL_EVAL_V2 = H4V2_EVAL_DIR / "val230_eval_v2.jsonl"


def _assert_integrity_gate_passed() -> None:
    gp = H4V2_AUDIT_DIR / "integrity_gate_results.json"
    if not gp.exists():
        raise RuntimeError("FAIL-CLOSED: integrity_gate_results.json missing. Run p2_to_p7_integrity_suite.py first.")
    res = json.loads(gp.read_text(encoding="utf-8"))
    if not res.get("all_gates_passed"):
        raise RuntimeError("FAIL-CLOSED: integrity_gate_results.json did NOT pass all gates. Aborting P8 rebuild.")
    assert_frozen_manifest_integrity()
    print("[P8] Fail-closed gate check PASSED. Proceeding with v2 rebuild.", flush=True)


def _freeze_val230_c0_v2(val_tasks: list[H4Task], prov: Provider) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if VAL_C0_V2.exists():
        for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done[o["task_id"]] = o
    todo = [t for t in val_tasks if t.task_id not in done]
    if not todo:
        print(f"[P8:ValC0] Reusing {len(done)}/230 v2 c0 records.", flush=True)
        return done

    print(f"[P8:ValC0] Sampling v2 c0 for {len(todo)}/230 Val tasks...", flush=True)
    rt = H4V2Runtime(provider=prov, max_steps=4)
    tot_in = tot_out = 0

    def _one(t: H4Task):
        st, req_h = rt.init_episode(t, sample_idx=901, thinking=False)
        c0 = st.candidates[0]
        g = evaluate_hidden_h4(t, c0.raw_text)
        rec = {
            "task_id": t.task_id, "env": t.env, "subdomain": t.subdomain,
            "request_sha256": req_h, "contract_version": CONTRACT_VERSION,
            "raw_text": c0.raw_text, "finish_reason": c0.finish_reason,
            "tokens": c0.tokens, "v1": c0.v1.to_dict(), "o3": c0.o3,
            "hidden_passed": int(g["passed"]), "hidden_partial": float(g["partial"]), "hidden_status": g["status"],
        }
        return rec, st.api_in_tokens, st.api_out_tokens

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for rec, ain, aout in ex.map(_one, todo):
            with VAL_C0_V2.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[rec["task_id"]] = rec
            tot_in += ain; tot_out += aout
    if tot_in or tot_out:
        record_spend("h4v2_p8_val230_c0", tot_in, tot_out, note="v2 Val230 shared c0 under unified prompt contract")
    return done


def _collect_train_branch_states_v2(train_tasks: list[H4Task], prov: Provider) -> list[dict[str, Any]]:
    by_sd = collections.defaultdict(list)
    for t in train_tasks:
        by_sd[t.subdomain].append(t)
    selected = [t for sd in sorted(by_sd.keys()) for t in by_sd[sd][:30]]

    done_rows: list[dict[str, Any]] = []
    done_tids: set[str] = set()
    if TRAIN_BRANCH_V2.exists():
        for l in TRAIN_BRANCH_V2.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rows.append(o)
                if o["stage"] == "mid_post_v1repair":
                    done_tids.add(o["task_id"])

    todo = [t for t in selected if t.task_id not in done_tids]
    print(f"[P8:Branch] 180 Train tasks x 4 stages (done={len(done_tids)}, todo={len(todo)})", flush=True)
    if not todo:
        return done_rows

    rt = H4V2Runtime(provider=prov, max_steps=5)
    t0 = time.time()

    def _eval_term(task: H4Task, st: H4EpisodeState) -> dict[str, Any]:
        best_cid = select_best_h4_cid(st)
        best_cand = next(c for c in st.candidates if c.cid == best_cid)
        g = evaluate_hidden_h4(task, best_cand.raw_text)
        return {
            "best_cid": best_cid, "passed": int(g["passed"]), "partial": float(g["partial"]),
            "status": g["status"], "total_tokens": int(st.init_tokens + st.add_tokens),
            "add_tokens": int(st.add_tokens), "v1_passed": int(best_cand.v1.passed),
        }

    def _collect_one(task: H4Task):
        st0, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        obs0_o1 = rt.get_observation(st0, mode="o1")
        obs0_o3 = rt.get_observation(st0, mode="o3_o2_v1")
        c0_ev = _eval_term(task, st0)
        ain, aout = st0.api_in_tokens, st0.api_out_tokens

        def _br(base_st: H4EpisodeState, acts: list[tuple[str, dict[str, Any]]], off: int):
            nonlocal ain, aout
            st = copy.deepcopy(base_st)
            st.api_in_tokens = st.api_out_tokens = 0
            for op, a in acts:
                rt.step(st, op, a, sample_offset=off)
            ain += st.api_in_tokens; aout += st.api_out_tokens
            return st, _eval_term(task, st)

        st_qt, b_qt = _br(st0, [("Escalate", {"quarantine": True, "use_v1": False})], 1)
        st_qf, b_qf = _br(st0, [("Escalate", {"quarantine": False, "use_v1": False})], 2)
        st_v1, b_v1 = _br(st0, [("Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."})], 3)
        st_fk, b_fk = _br(st0, [("Fork", {"k": 2})], 4)
        st_dc, _ = _br(st0, [("Decompose", {})], 5)
        _, b_dm = _br(st_dc, [("Merge", {})], 6)
        _, b_dc_e = _br(st_dc, [("Escalate", {"quarantine": True, "use_v1": True})], 11)
        _, b_fk_m = _br(st_fk, [("Merge", {})], 12)
        _, b_fk_e = _br(st_fk, [("Escalate", {"quarantine": True, "use_v1": True})], 13)
        _, b_v1_r2 = _br(st_v1, [("Escalate", {"quarantine": True, "use_v1": True, "directive": "Previous repair failed; re-solve cleanly from scratch."})], 14)

        recs = [
            {
                "state_id": f"{task.task_id}__s0_init", "task_id": task.task_id, "env": task.env, "subdomain": task.subdomain,
                "stage": "initial_c0", "step_idx": 0, "c0_passed": c0_ev["passed"], "contract_version": CONTRACT_VERSION,
                "obs_o1": obs0_o1, "obs_o3_o2_v1": obs0_o3,
                "action_outcomes": {
                    "Commit": {"op": "Commit", "args": {"cid": "c0"}, **c0_ev},
                    "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": False}, **b_qt},
                    "Escalate_QFalse": {"op": "Escalate", "args": {"quarantine": False, "use_v1": False}, **b_qf},
                    "Escalate_V1Repair": {"op": "Escalate", "args": {"quarantine": False, "use_v1": True}, **b_v1},
                    "Fork_k2": {"op": "Fork", "args": {"k": 2}, **b_fk},
                    "Decompose_Merge": {"op": "Decompose", "args": {}, **b_dm},
                },
            },
            {
                "state_id": f"{task.task_id}__s1_post_decompose", "task_id": task.task_id, "env": task.env, "subdomain": task.subdomain,
                "stage": "mid_post_decompose", "step_idx": 1, "c0_passed": c0_ev["passed"], "contract_version": CONTRACT_VERSION,
                "obs_o1": rt.get_observation(st_dc, "o1"), "obs_o3_o2_v1": rt.get_observation(st_dc, "o3_o2_v1"),
                "action_outcomes": {
                    "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_dc)}, **_eval_term(task, st_dc)},
                    "Merge": {"op": "Merge", "args": {}, **b_dm},
                    "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_dc_e},
                },
            },
            {
                "state_id": f"{task.task_id}__s1_post_fork", "task_id": task.task_id, "env": task.env, "subdomain": task.subdomain,
                "stage": "mid_post_fork", "step_idx": 1, "c0_passed": c0_ev["passed"], "contract_version": CONTRACT_VERSION,
                "obs_o1": rt.get_observation(st_fk, "o1"), "obs_o3_o2_v1": rt.get_observation(st_fk, "o3_o2_v1"),
                "action_outcomes": {
                    "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_fk)}, **b_fk},
                    "Merge": {"op": "Merge", "args": {}, **b_fk_m},
                    "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_fk_e},
                },
            },
            {
                "state_id": f"{task.task_id}__s1_post_v1repair", "task_id": task.task_id, "env": task.env, "subdomain": task.subdomain,
                "stage": "mid_post_v1repair", "step_idx": 1, "c0_passed": c0_ev["passed"], "contract_version": CONTRACT_VERSION,
                "obs_o1": rt.get_observation(st_v1, "o1"), "obs_o3_o2_v1": rt.get_observation(st_v1, "o3_o2_v1"),
                "action_outcomes": {
                    "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_v1)}, **b_v1},
                    "Escalate_CleanRegen": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_v1_r2},
                },
            },
        ]
        return recs, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_collect_one, t) for t in todo]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            recs, ain, aout = fut.result()
            with TRAIN_BRANCH_V2.open("a", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    done_rows.append(r)
            tot_in += ain; tot_out += aout
            if i % 30 == 0 or i == len(todo):
                print(f"  [P8:Branch] {i}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend("h4v2_p8_train_branch_180", tot_in, tot_out, note="v2 180 Train tasks shared-prefix branch states")
    return done_rows


def _build_v2_sft_rl_pools_and_routers(branch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    s2_rows, s4_rows = [], []
    op_hard, op_multi = collections.Counter(), collections.Counter()
    good_sizes = []
    rl_strata = collections.defaultdict(list)
    by_sd_c0 = collections.defaultdict(lambda: [0, 0])

    for st in branch_rows:
        good_list, meta = _select_good_actions(st)
        good_sizes.append(len(good_list))
        if st["stage"] == "initial_c0":
            by_sd_c0[st["subdomain"]][0] += int(st["c0_passed"])
            by_sd_c0[st["subdomain"]][1] += 1
            if st["c0_passed"] == 1:
                rl_strata["c0_pass_anchor"].append(st["task_id"])
            elif any(v["passed"] == 1 for v in st["action_outcomes"].values()):
                rl_strata["rescuable_differentiated"].append(st["task_id"])
            else:
                rl_strata["hard_unrescued"].append(st["task_id"])

        if meta["state_type"] == "all_fail" and meta["has_quality_diff"] == 0:
            continue

        hj = _canonical_target_json(good_list[0])
        op_hard[good_list[0]["op"]] += 1
        s2_rows.append({
            "state_id": st["state_id"], "task_id": st["task_id"], "subdomain": st["subdomain"],
            "stage": st["stage"], "state_type": meta["state_type"],
            "observation": st["obs_o3_o2_v1"], "target_json": hj, "sample_weight": 1.0,
        })
        w = round(1.0 / len(good_list), 4)
        for gi, ga in enumerate(good_list):
            gj = _canonical_target_json(ga)
            op_multi[ga["op"]] += 1
            s4_rows.append({
                "state_id": f"{st['state_id']}__g{gi}", "base_state_id": st["state_id"],
                "task_id": st["task_id"], "subdomain": st["subdomain"],
                "stage": st["stage"], "state_type": meta["state_type"],
                "observation": st["obs_o3_o2_v1"], "target_json": gj, "sample_weight": w,
            })

    s2_p = H4V2_DATA_DIR / "sft_s2_o3_hard_v2.jsonl"
    s4_p = H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl"
    s2_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in s2_rows) + "\n", encoding="utf-8")
    s4_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in s4_rows) + "\n", encoding="utf-8")

    # Save NEW v2 RL curriculum stratification (NEVER reusing v1 pool!)
    rl_pool_out = {
        "contract_version": CONTRACT_VERSION,
        "counts": {k: len(v) for k, v in rl_strata.items()},
        "strata_task_ids": dict(rl_strata),
    }
    (H4V2_DATA_DIR / "rl_curriculum_v2.json").write_text(json.dumps(rl_pool_out, indent=2), encoding="utf-8")

    # Retrain O3+O2+V1 lightweight routers strictly on v2 S2 Train data!
    init_rows = [r for r in s2_rows if r["stage"] == "initial_c0"]
    Xb_n, Xb_t, yb = [], [], []
    for r in init_rows:
        n, t = _obs_to_light_feats(r["observation"])
        Xb_n.append(n); Xb_t.append(t)
        yb.append(0 if json.loads(r["target_json"])["op"] == "Commit" else 1)
    sc_b = StandardScaler().fit(Xb_n)
    vec_b = TfidfVectorizer(max_features=250, ngram_range=(1, 2)).fit(Xb_t)
    clf_b = LogisticRegression(max_iter=1000, C=1.0).fit(np.hstack([sc_b.transform(Xb_n), vec_b.transform(Xb_t).toarray()]), yb)

    Xm_n, Xm_t, ym = [], [], []
    for r in s2_rows:
        n, t = _obs_to_light_feats(r["observation"])
        Xm_n.append(n); Xm_t.append(t)
        tj = json.loads(r["target_json"])
        op = tj["op"]
        lbl = ("Escalate_V1" if tj["args"].get("use_v1") else ("Escalate_QTrue" if tj["args"].get("quarantine", True) else "Escalate_QFalse")) if op == "Escalate" else op
        ym.append(lbl)
    sc_m = StandardScaler().fit(Xm_n)
    vec_m = TfidfVectorizer(max_features=300, ngram_range=(1, 2)).fit(Xm_t)
    clf_m = LogisticRegression(max_iter=1000, C=1.0).fit(np.hstack([sc_m.transform(Xm_n), vec_m.transform(Xm_t).toarray()]), ym)

    with (H4V2_SFT_DIR / "lightweight_o3o2_routers_v2.pkl").open("wb") as f:
        pickle.dump({"bin": {"scaler": sc_b, "vec": vec_b, "clf": clf_b}, "mc": {"scaler": sc_m, "vec": vec_m, "clf": clf_m}}, f)

    return {
        "n_branch_states": len(branch_rows),
        "n_s2_hard": len(s2_rows),
        "n_s4_multigood": len(s4_rows),
        "train_c0_pass_by_subdomain": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.1%})" for k, v in sorted(by_sd_c0.items())},
        "op_dist_hard": dict(op_hard),
        "op_dist_multigood": dict(op_multi),
        "mean_good_action_set_size": round(float(np.mean(good_sizes)), 3),
        "rl_curriculum_v2_counts": rl_pool_out["counts"],
    }


def _train_v2_sft_models() -> dict[str, Any]:
    """Train S2_17b_o3_hard_v2 and S4_06b_o3_multigood_w3x_v2 into H4V2_SFT_DIR."""
    # Temporarily redirect H4_SFT_DIR inside p5_train_sft_matrix so outputs land in H4V2_SFT_DIR!
    import vnext_h4.p5_train_sft_matrix as p5mod
    orig_dir = p5mod.H4_SFT_DIR
    p5mod.H4_SFT_DIR = H4V2_SFT_DIR
    try:
        res_s2 = train_one_sft_run("S2_17b_o3_hard_v2", MODEL_17B_DIR, H4V2_DATA_DIR / "sft_s2_o3_hard_v2.jsonl", decision_token_weight=1.0, max_opt_steps=160)
        res_06 = train_one_sft_run("S4_06b_o3_multigood_w3x_v2", MODEL_06B_DIR, H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl", decision_token_weight=3.0, max_opt_steps=160)
    finally:
        p5mod.H4_SFT_DIR = orig_dir
    return {"S2_17b_o3_hard_v2": res_s2, "S4_06b_o3_multigood_w3x_v2": res_06}


def _make_v2_state_from_c0(task: H4Task, c0_row: dict[str, Any]) -> H4EpisodeState:
    v1d = c0_row["v1"]
    v1 = V1VerificationResult(
        verifier_id=v1d["verifier_id"], passed=bool(v1d["passed"]), n_errors=int(v1d["n_errors"]),
        error_categories=list(v1d.get("error_categories", [])), details=list(v1d.get("details", [])),
        summary_text=str(v1d.get("summary_text", "")), applicable_scope=str(v1d.get("applicable_scope", "")),
    )
    st = H4EpisodeState(task=task, max_steps=4, init_tokens=int(c0_row["tokens"]))
    st.candidates.append(H4Candidate(
        cid="c0", raw_text=c0_row["raw_text"], source_op="InitFast",
        v1=v1, o3=dict(c0_row.get("o3", {})), tokens=int(c0_row["tokens"]),
        finish_reason=str(c0_row.get("finish_reason", "stop")),
    ))
    return st


def _eval_val230_v2(val_tasks: list[H4Task], c0_map: dict[str, dict[str, Any]], prov: Provider) -> dict[str, Any]:
    done_keys: set[tuple[str, str]] = set()
    all_rows: list[dict[str, Any]] = []
    if VAL_EVAL_V2.exists():
        for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                all_rows.append(o)

    def _save(r: dict[str, Any]) -> None:
        with VAL_EVAL_V2.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done_keys.add((r["method"], r["task_id"]))
        all_rows.append(r)

    with (H4V2_SFT_DIR / "lightweight_o3o2_routers_v2.pkl").open("rb") as f:
        lb = pickle.load(f)

    rt = H4V2Runtime(provider=prov, max_steps=4)
    t0 = time.time()

    def _run_baselines(task: H4Task):
        out, ain, aout = [], 0, 0
        c0 = c0_map[task.task_id]
        c0p = int(c0["hidden_passed"])

        def _rec(m: str, st: H4EpisodeState):
            nonlocal ain, aout
            ain += st.api_in_tokens; aout += st.api_out_tokens
            out.append(grade_episode_strict(m, task, c0p, st))

        if ("B_Fast", task.task_id) not in done_keys:
            _rec("B_Fast", _make_v2_state_from_c0(task, c0))
        if ("B_Deep", task.task_id) not in done_keys:
            st_d, _ = rt.init_episode(task, sample_idx=902, thinking=True)
            _rec("B_Deep", st_d)
        if ("B_Escalate_QTrue", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, 101); _rec("B_Escalate_QTrue", st)
        if ("B_Escalate_QFalse", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); rt.step(st, "Escalate", {"quarantine": False, "use_v1": False}, 102); _rec("B_Escalate_QFalse", st)
        if ("B_Domain_Quarantine", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); qf = task.subdomain not in ("math", "code_repair"); rt.step(st, "Escalate", {"quarantine": qf, "use_v1": False}, 101 if qf else 102); _rec("B_Domain_Quarantine", st)
        if ("B_BestOfN_Fork", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); rt.step(st, "Fork", {"k": 2}, 103); _rec("B_BestOfN_Fork", st)
        if ("B_Fixed_Verify_Repair", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); rt.step(st, "Escalate", {"quarantine": False, "use_v1": True}, 104); _rec("B_Fixed_Verify_Repair", st)
        if ("B_Fixed_Decompose_Merge", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0); rt.step(st, "Decompose", {}, 105); rt.step(st, "Merge", {}, 106); _rec("B_Fixed_Decompose_Merge", st)
        if ("B_Dynamic_Verifier_Rule", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0)
            if not st.candidates[0].v1.passed:
                rt.step(st, "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}, 104)
                if not st.candidates[-1].v1.passed:
                    rt.step(st, "Escalate", {"quarantine": True, "use_v1": True, "directive": "Previous repair still failed V1; re-solve cleanly."}, 107)
            _rec("B_Dynamic_Verifier_Rule", st)
        if ("L_O3O2_Selective_Escalate", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0)
            nums, txt = _obs_to_light_feats(rt.get_observation(st, "o3_o2_v1"))
            b = lb["bin"]
            p_cont = float(b["clf"].predict_proba(np.hstack([b["scaler"].transform([nums]), b["vec"].transform([txt]).toarray()]))[0, 1])
            if p_cont >= 0.45:
                use_v1 = task.subdomain in ("logic_csp", "code_repair")
                qf = task.subdomain not in ("math", "code_repair", "logic_csp")
                rt.step(st, "Escalate", {"quarantine": qf, "use_v1": use_v1}, 104 if use_v1 else (101 if qf else 102))
            _rec("L_O3O2_Selective_Escalate", st)
        if ("L_O3O2_MultiClass_Router", task.task_id) not in done_keys:
            st = _make_v2_state_from_c0(task, c0)
            nums, txt = _obs_to_light_feats(rt.get_observation(st, "o3_o2_v1"))
            mc = lb["mc"]
            lbl = str(mc["clf"].predict(np.hstack([mc["scaler"].transform([nums]), mc["vec"].transform([txt]).toarray()]))[0])
            if lbl == "Escalate_V1": rt.step(st, "Escalate", {"quarantine": False, "use_v1": True}, 104)
            elif lbl == "Escalate_QTrue": rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, 101)
            elif lbl == "Escalate_QFalse": rt.step(st, "Escalate", {"quarantine": False, "use_v1": False}, 102)
            elif lbl == "Fork": rt.step(st, "Fork", {"k": 2}, 103)
            elif lbl == "Decompose": rt.step(st, "Decompose", {}, 105); rt.step(st, "Merge", {}, 106)
            _rec("L_O3O2_MultiClass_Router", st)
        return out, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(_run_baselines, t) for t in val_tasks]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rows, ain, aout = fut.result()
            for r in rows:
                _save(r)
            tot_in += ain; tot_out += aout
            if i % 50 == 0 or i == len(val_tasks):
                print(f"  [P8:ValBaselines] {i}/{len(val_tasks)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend("h4v2_p8_val230_baselines", tot_in, tot_out, note="v2 Val230 11 baselines strict metrics")

    # GPU Eval for S2_17b_o3_hard_v2 and S4_06b_o3_multigood_w3x_v2 (both Static and Dynamic!)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    llm_specs = [
        ("S2_17b_o3_hard_v2", MODEL_17B_DIR, H4V2_SFT_DIR / "S2_17b_o3_hard_v2/final"),
        ("S4_06b_o3_multigood_w3x_v2", MODEL_06B_DIR, H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2/final"),
    ]
    llm_in = llm_out = 0
    for rname, bdir, ckpt in llm_specs:
        if not any((f"L_LLM_{mt}_{rname}", t.task_id) not in done_keys for mt in ("Dynamic", "Static") for t in val_tasks):
            continue
        tok = AutoTokenizer.from_pretrained(str(bdir), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(str(bdir), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        model = PeftModel.from_pretrained(base, str(ckpt))
        model.eval()
        for mt in ("Dynamic", "Static"):
            mkey = f"L_LLM_{mt}_{rname}"
            todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
            if not todo:
                continue
            print(f"  [P8:GPU:{mkey}] todo={len(todo)}...", flush=True)
            for idx, task in enumerate(todo, 1):
                c0 = c0_map[task.task_id]
                st = _make_v2_state_from_c0(task, c0)
                max_s = 1 if mt == "Static" else 3
                valid_d = tot_d = ctrl_t = 0
                while not st.done and st.step_idx < max_s:
                    obs = rt.get_observation(st, "o3_o2_v1")
                    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                    with torch.no_grad():
                        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                    new_ids = gen[0, enc["input_ids"].shape[1]:]
                    ctrl_t += int(enc["input_ids"].shape[1] + len(new_ids))
                    op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                    tot_d += 1
                    if op is not None:
                        valid_d += 1
                    else:
                        op, a = "Commit", {"cid": select_best_h4_cid(st)}
                    # Fail-closed guard on illegal cid from LLM
                    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                        a = {"cid": select_best_h4_cid(st)}
                    rt.step(st, op, a, sample_offset=200 + st.step_idx)
                    if mt == "Static" and op == "Decompose":
                        rt.step(st, "Merge", {}, sample_offset=205)
                llm_in += st.api_in_tokens; llm_out += st.api_out_tokens
                _save(grade_episode_strict(mkey, task, c0["hidden_passed"], st, valid_steps=valid_d, total_dec=tot_d, ctrl_tokens=ctrl_t))
                if idx % 60 == 0 or idx == len(todo):
                    print(f"    [{mkey}] {idx}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    if llm_in or llm_out:
        record_spend("h4v2_p8_val230_llm", llm_in, llm_out, note="v2 Val230 S2_17b & S4_06b eval")

    # Strict fail-closed summary across all methods
    by_m = collections.defaultdict(list)
    for r in all_rows:
        by_m[r["method"]].append(r)
    return {m: summarize_strict_records(rs) for m, rs in sorted(by_m.items())}


def main() -> None:
    t0 = time.time()
    _assert_integrity_gate_passed()
    prov = Provider()
    train_tasks = load_h4_split("train")
    val_tasks = load_h4_split("val")

    c0_map = _freeze_val230_c0_v2(val_tasks, prov)
    branch_rows = _collect_train_branch_states_v2(train_tasks, prov)
    data_stats = _build_v2_sft_rl_pools_and_routers(branch_rows)
    sft_stats = _train_v2_sft_models()
    val_summary = _eval_val230_v2(val_tasks, c0_map, prov)

    rebuild_sum = {
        "schema_version": "v2_rebuild_summary_v1",
        "contract_version": CONTRACT_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "formal_rl_launched": False,
        "test_splits_touched": False,
        "train_data_and_curriculum_v2": data_stats,
        "sft_training_v2": sft_stats,
        "val230_strict_metrics_v2": val_summary,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (H4V2_AUDIT_DIR / "v2_rebuild_summary.json").write_text(json.dumps(rebuild_sum, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write v2_training_resume_proposal.md
    lines = [
        "# VNext H4 v2 Rebuild Summary & Training Resume Proposal",
        "",
        f"- **Contract Version**: `{CONTRACT_VERSION}` | **All P0–P7 Integrity Gates**: `PASSED`",
        "- **Formal RL Launched**: `FALSE` (Awaiting researcher review & approval) | **Test Splits Touched**: `FALSE`",
        "",
        "## 1. Rebuilt Train Data & New RL Curriculum Statistics (6 Subdomains, Post-Fix)",
        "",
        f"- Total Branch States: `{data_stats['n_branch_states']}` (`S2 hard={data_stats['n_s2_hard']}`, `S4 multigood={data_stats['n_s4_multigood']}`, mean good-action set size=`{data_stats['mean_good_action_set_size']}`)",
        f"- Train `c0` Pass Rate by Subdomain: `{json.dumps(data_stats['train_c0_pass_by_subdomain'])}`",
        f"- NEW v2 RL Curriculum Strata (180 profiled Train tasks): `{json.dumps(data_stats['rl_curriculum_v2_counts'])}`",
        "",
        "## 2. Rebuilt Val 230 Strict Metrics (Zero Silent Fallbacks, Explicit Denominators)",
        "",
        "| Method | Det Pass@1 [95% CI] | Acq (`any`) | Sel\\|Acq | Missed | Rescue | Regress [Wilson CI] | AvgTok | CodeGen | Repair | Math | QA | DROP | Logic |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, s in sorted(val_summary.items(), key=lambda kv: -kv[1]["det_pass_rate"]):
        sd = s["by_subdomain"]
        sel_s = f"{s['selection_rate_given_any_det']:.1%}" if s["selection_rate_given_any_det"] is not None else "N/A"
        lines.append(
            f"| `{m}` | **{s['det_pass_rate']:.1%}** ({s['det_frac']}) {s['det_ci95']} | {s['cand_acquisition_rate']:.1%} ({s['cand_acquisition_frac']}) | "
            f"{sel_s} | {s['acquired_but_missed_count']} | {s['rescue_frac']} | {s['regression_frac']} {s['regression_wilson_ci95']} | {s['avg_total_tokens']:.0f} | "
            f"{sd.get('code_gen',{}).get('pass_rate',0):.1%} | {sd.get('code_repair',{}).get('pass_rate',0):.1%} | {sd.get('math',{}).get('pass_rate',0):.1%} | "
            f"{sd.get('qa_multihop',{}).get('pass_rate',0):.1%} | {sd.get('num_composition',{}).get('pass_rate',0):.1%} | {sd.get('logic_csp',{}).get('pass_rate',0):.1%} |"
        )
    lines += [
        "",
        "## 3. Proposed Next Step (Pending Researcher Approval)",
        "",
        "1. Review the rebuilt v2 `Val 230` baselines, `S2_17b_o3_hard_v2`, and `S4_06b_o3_multigood_w3x_v2` (especially restored `qa_multihop` and true `cand_acquisition_rate` / `acquired_but_missed`).",
        "2. Confirm whether `S2_17b_o3_hard_v2` (or an updated SFT candidate) should serve as the unified RL initialization.",
        "3. Upon approval, launch P2 stagnation branch experiments and P3/P4 multi-seed `pure_pass_v1` RL expansion (`seed=42, 1024`, `G=4` 150g vs `G=8` 75g) strictly on the new v2 curriculum (`rl_curriculum_v2.json`).",
    ]
    (H4V2_AUDIT_DIR / "v2_training_resume_proposal.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[P8] Rebuild complete in {rebuild_sum['elapsed_min']}m. Formal RL NOT started.")


if __name__ == "__main__":
    main()
