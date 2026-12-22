"""S5 Step 2: Broad + Deep SFT/Value/Preference Data Expansion (240 New Tasks + 60 New Mid + 120 Tier-A Verifications).

Strictly Train-split ONLY (0 overlap with historical 180, Val230, or Test).
Strictly freezes all historical vnext_h4_v2 assets. Resumable per-record via append-only JSONL.
Logs any_cand_passed, followup_policy, compute_budget_steps, evidence_tier (A/B/C), and n_independent_samples.

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_unified_scale/:
  - raw/blockA_240_new_tasks.jsonl
  - raw/blockB_60_new_mid_states.jsonl
  - raw/blockC_120_tierA_verifications.jsonl
  - data/s5_unified_generation.jsonl
  - data/s5_unified_value.jsonl
  - data/s5_unified_preference.jsonl
  - s5_expansion_summary.json
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p4_build_sft_and_stats_gate import _canonical_target_json, _select_good_actions
from vnext_h4.runtime_h4 import H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split
from vnext_h4_v2 import CONTRACT_VERSION, H4V2_STATES_DIR
from vnext_h4_v2.runtime_v2 import H4V2Runtime

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale"
RAW_DIR = S5_DIR / "raw"
DATA_DIR = S5_DIR / "data"
RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_A_PATH = RAW_DIR / "blockA_240_new_tasks.jsonl"
BLOCK_B_PATH = RAW_DIR / "blockB_60_new_mid_states.jsonl"
BLOCK_C_PATH = RAW_DIR / "blockC_120_tierA_verifications.jsonl"


def _eval_term_full(task: H4Task, st: H4EpisodeState) -> dict[str, Any]:
    """Evaluate BOTH best_cid AND any_cand_passed (closing historical Gap G4!)."""
    best_cid = select_best_h4_cid(st)
    best_cand = next(c for c in st.candidates if c.cid == best_cid)
    g_best = evaluate_hidden_h4(task, best_cand.raw_text)
    any_pass = int(g_best["passed"])
    if any_pass == 0:
        for c in st.candidates:
            if c.cid != best_cid:
                if evaluate_hidden_h4(task, c.raw_text)["passed"] == 1:
                    any_pass = 1
                    break
    return {
        "best_cid": best_cid,
        "passed": int(g_best["passed"]),
        "any_cand_passed": any_pass,
        "partial": float(g_best["partial"]),
        "status": g_best["status"],
        "total_tokens": int(st.init_tokens + st.add_tokens),
        "add_tokens": int(st.add_tokens),
        "v1_passed": int(best_cand.v1.passed),
    }


def _br(rt: H4V2Runtime, task: H4Task, base_st: H4EpisodeState, acts: list[tuple[str, dict[str, Any]]], off: int) -> tuple[H4EpisodeState, dict[str, Any], int, int]:
    st = copy.deepcopy(base_st)
    st.api_in_tokens = st.api_out_tokens = 0
    for op, a in acts:
        rt.step(st, op, a, sample_offset=off)
    return st, _eval_term_full(task, st), st.api_in_tokens, st.api_out_tokens


def run_block_a_240(task_map: dict[str, H4Task], plan: dict[str, Any], prov: Provider) -> list[dict[str, Any]]:
    """Block A: 240 fresh natural-distribution Train tasks (40/subdomain)."""
    selected_ids = [tid for sd in sorted(plan["s5_expansion_plan"]["new_240_task_ids_by_subdomain"]) for tid in plan["s5_expansion_plan"]["new_240_task_ids_by_subdomain"][sd]]
    done_rows: list[dict[str, Any]] = []
    done_tids: set[str] = set()
    if BLOCK_A_PATH.exists():
        for l in BLOCK_A_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rows.append(o)
                done_tids.add(o["task_id"])

    todo = [task_map[tid] for tid in selected_ids if tid not in done_tids]
    print(f"[S5:BlockA] 240 new Train tasks (done={len(done_tids)}, todo={len(todo)})", flush=True)
    if not todo:
        return done_rows

    rt = H4V2Runtime(provider=prov, max_steps=5)
    t0 = time.time()
    rng_seed_map = {tid: (hash(tid) % 10 < 3) for tid in selected_ids}  # Deterministic 30% natural c0_pass anchor full-branch

    def _one(task: H4Task):
        st0, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        obs0 = rt.get_observation(st0, "o3_o2_v1")
        c0_ev = _eval_term_full(task, st0)
        ain, aout = st0.api_in_tokens, st0.api_out_tokens

        outcomes: dict[str, Any] = {"Commit": {"op": "Commit", "args": {"cid": "c0"}, **c0_ev}}
        full_branch = (c0_ev["passed"] == 0) or rng_seed_map[task.task_id]
        if full_branch:
            _, b_qt, i1, o1 = _br(rt, task, st0, [("Escalate", {"quarantine": True, "use_v1": False})], 1)
            _, b_v1, i2, o2 = _br(rt, task, st0, [("Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."})], 3)
            _, b_fk, i3, o3 = _br(rt, task, st0, [("Fork", {"k": 2})], 4)
            st_dc, _, i4, o4 = _br(rt, task, st0, [("Decompose", {})], 5)
            _, b_dm, i5, o5 = _br(rt, task, st_dc, [("Merge", {})], 6)
            ain += i1 + i2 + i3 + i4 + i5
            aout += o1 + o2 + o3 + o4 + o5
            outcomes["Escalate_QTrue"] = {"op": "Escalate", "args": {"quarantine": True, "use_v1": False}, **b_qt}
            outcomes["Escalate_V1Repair"] = {"op": "Escalate", "args": {"quarantine": False, "use_v1": True}, **b_v1}
            outcomes["Fork_k2"] = {"op": "Fork", "args": {"k": 2}, **b_fk}
            outcomes["Decompose_Merge"] = {"op": "Decompose", "args": {}, **b_dm}
        else:
            # Clean natural c0_pass anchor: lightweight 1 contrast branch
            _, b_qt, i1, o1 = _br(rt, task, st0, [("Escalate", {"quarantine": True, "use_v1": False})], 1)
            ain += i1; aout += o1
            outcomes["Escalate_QTrue"] = {"op": "Escalate", "args": {"quarantine": True, "use_v1": False}, **b_qt}

        rec = {
            "state_id": f"{task.task_id}__s0_init",
            "task_id": task.task_id,
            "env": task.env,
            "subdomain": task.subdomain,
            "stage": "initial_c0",
            "step_idx": 0,
            "c0_passed": c0_ev["passed"],
            "full_branch": full_branch,
            "contract_version": CONTRACT_VERSION,
            "obs_o3_o2_v1": obs0,
            "action_outcomes": outcomes,
        }
        return rec, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_one, t) for t in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec, ain, aout = fut.result()
            with BLOCK_A_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_rows.append(rec)
            tot_in += ain; tot_out += aout
            if idx % 40 == 0 or idx == len(todo):
                print(f"  [BlockA] {idx}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend("s5_blockA_240_new_tasks", tot_in, tot_out, note="S5 broad 240 new Train tasks")
    return done_rows


def run_block_b_60_mid(task_map: dict[str, H4Task], block_a_rows: list[dict[str, Any]], prov: Provider) -> list[dict[str, Any]]:
    """Block B: 60 new early mid-states (10/subdomain across mid_post_decompose, mid_post_fork, mid_post_merge)."""
    done_rows: list[dict[str, Any]] = []
    done_sids: set[str] = set()
    if BLOCK_B_PATH.exists():
        for l in BLOCK_B_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rows.append(o)
                done_sids.add(o["state_id"])

    # Pick 10 tasks per subdomain from Block A (prioritizing c0_passed==0 + natural mix)
    by_sd = collections.defaultdict(list)
    for r in block_a_rows:
        by_sd[r["subdomain"]].append(r)

    targets: list[tuple[str, str]] = []  # (task_id, target_stage)
    stage_cycle = ["mid_post_decompose", "mid_post_fork", "mid_post_merge"]
    for sd in sorted(by_sd.keys()):
        # Sort so c0_passed==0 come first (informative early mid-states), then natural c0_pass
        ordered = sorted(by_sd[sd], key=lambda x: (x["c0_passed"], x["task_id"]))[:10]
        for i, r in enumerate(ordered):
            targets.append((r["task_id"], stage_cycle[i % 3]))

    todo = [(tid, stg) for tid, stg in targets if f"{tid}__{stg}" not in done_sids]
    print(f"[S5:BlockB] 60 new early mid-states (done={len(done_sids)}, todo={len(todo)})", flush=True)
    if not todo:
        return done_rows

    rt = H4V2Runtime(provider=prov, max_steps=5)
    t0 = time.time()

    def _one(item: tuple[str, str]):
        tid, stg = item
        task = task_map[tid]
        st0, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        c0_ev = _eval_term_full(task, st0)
        ain, aout = st0.api_in_tokens, st0.api_out_tokens

        if stg == "mid_post_decompose":
            st_mid, _, i0, o0 = _br(rt, task, st0, [("Decompose", {})], 5)
            step_idx = 1
        elif stg == "mid_post_fork":
            st_mid, _, i0, o0 = _br(rt, task, st0, [("Fork", {"k": 2})], 4)
            step_idx = 1
        else:  # mid_post_merge (closes Gap G3!)
            st_fk, _, i0a, o0a = _br(rt, task, st0, [("Fork", {"k": 2})], 4)
            st_mid, _, i0b, o0b = _br(rt, task, st_fk, [("Merge", {})], 12)
            i0, o0 = i0a + i0b, o0a + o0b
            step_idx = 2
        ain += i0; aout += o0

        obs_mid = rt.get_observation(st_mid, "o3_o2_v1")
        ev_c = _eval_term_full(task, st_mid)
        _, ev_m, i1, o1 = _br(rt, task, st_mid, [("Merge", {})], 21)
        _, ev_e, i2, o2 = _br(rt, task, st_mid, [("Escalate", {"quarantine": True, "use_v1": True})], 22)
        ain += i1 + i2; aout += o1 + o2

        rec = {
            "state_id": f"{tid}__{stg}",
            "task_id": tid,
            "env": task.env,
            "subdomain": task.subdomain,
            "stage": stg,
            "step_idx": step_idx,
            "c0_passed": c0_ev["passed"],
            "contract_version": CONTRACT_VERSION,
            "obs_o3_o2_v1": obs_mid,
            "action_outcomes": {
                "Commit": {"op": "Commit", "args": {"cid": ev_c["best_cid"]}, **ev_c},
                "Merge": {"op": "Merge", "args": {}, **ev_m},
                "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **ev_e},
            },
        }
        return rec, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_one, item) for item in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec, ain, aout = fut.result()
            with BLOCK_B_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_rows.append(rec)
            tot_in += ain; tot_out += aout
            if idx % 20 == 0 or idx == len(todo):
                print(f"  [BlockB] {idx}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend("s5_blockB_60_new_mid", tot_in, tot_out, note="S5 60 new early mid-states incl. mid_post_merge")
    return done_rows


def run_block_c_120_tierA(
    task_map: dict[str, H4Task],
    hist_rows: list[dict[str, Any]],
    block_a_rows: list[dict[str, Any]],
    block_b_rows: list[dict[str, Any]],
    prov: Provider,
) -> list[dict[str, Any]]:
    """Block C: 120 high-value states deep multi-sample Tier-A verification (n=2 extra independent repeats -> n=3 total!)."""
    done_rows: list[dict[str, Any]] = []
    done_sids: set[str] = set()
    if BLOCK_C_PATH.exists():
        for l in BLOCK_C_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rows.append(o)
                done_sids.add(o["state_id"])

    # 1. Select 60 historical high-value mid states (all 34 E vs M differentiated + 26 v1_fail math/logic/codegen mid states)
    hist_mid = [r for r in hist_rows if r["stage"] in ("mid_post_decompose", "mid_post_fork")]
    hist_diff = [r for r in hist_mid if r["action_outcomes"]["Escalate_QTrue"]["passed"] != r["action_outcomes"]["Merge"]["passed"]]
    hist_diff_ids = {r["state_id"] for r in hist_diff}
    hist_extra = [
        r for r in hist_mid
        if r["state_id"] not in hist_diff_ids
        and r["c0_passed"] == 0
        and r["subdomain"] in ("math", "logic_csp", "code_gen", "qa_multihop")
    ][: max(0, 60 - len(hist_diff))]
    sel_hist = (hist_diff + hist_extra)[:60]

    # 2. Select 60 newly discovered high-value states (all Block B mid states where c0_passed==0 or diff, topped up from Block A differentiated init)
    new_mid_cand = sorted(
        block_b_rows,
        key=lambda r: (
            0 if r["action_outcomes"]["Escalate_QTrue"]["passed"] != r["action_outcomes"]["Merge"]["passed"] else 1,
            r["c0_passed"],
            r["state_id"],
        ),
    )[:40]
    new_init_cand = sorted(
        [r for r in block_a_rows if r.get("full_branch") and r["c0_passed"] == 0],
        key=lambda r: (
            0 if r["action_outcomes"]["Escalate_QTrue"]["passed"] != r["action_outcomes"]["Escalate_V1Repair"]["passed"] else 1,
            r["state_id"],
        ),
    )[:20]

    targets = []
    for r in sel_hist:
        targets.append(("hist", r))
    for r in new_mid_cand:
        targets.append(("new_mid", r))
    for r in new_init_cand:
        targets.append(("new_init", r))

    todo = [(src, r) for src, r in targets if r["state_id"] not in done_sids]
    print(f"[S5:BlockC] 120 Tier-A multi-sample verifications (done={len(done_sids)}, todo={len(todo)})", flush=True)
    if not todo:
        return done_rows

    rt = H4V2Runtime(provider=prov, max_steps=5)
    t0 = time.time()

    def _one(item: tuple[str, dict[str, Any]]):
        src, r = item
        tid = r["task_id"]
        stg = r["stage"]
        task = task_map[tid]
        st0, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        ain, aout = st0.api_in_tokens, st0.api_out_tokens

        # Reconstruct exact shared prefix (hits provider_cache for 0 extra cost!)
        if stg == "initial_c0":
            st_base = st0
        elif stg == "mid_post_decompose":
            st_base, _, i0, o0 = _br(rt, task, st0, [("Decompose", {})], 5)
            ain += i0; aout += o0
        elif stg == "mid_post_fork":
            st_base, _, i0, o0 = _br(rt, task, st0, [("Fork", {"k": 2})], 4)
            ain += i0; aout += o0
        else:  # mid_post_merge
            st_fk, _, i0a, o0a = _br(rt, task, st0, [("Fork", {"k": 2})], 4)
            st_base, _, i0b, o0b = _br(rt, task, st_fk, [("Merge", {})], 12)
            ain += i0a + i0b; aout += o0a + o0b

        # Top-2 competitive 1-step actions with n=2 independent repeats (distinct sample_offsets 301, 302!)
        if stg == "initial_c0":
            comp_actions = [
                ("Escalate_QTrue", "Escalate", {"quarantine": True, "use_v1": False}),
                ("Escalate_V1Repair", "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}),
            ]
        else:
            comp_actions = [
                ("Merge", "Merge", {}),
                ("Escalate_QTrue", "Escalate", {"quarantine": True, "use_v1": True}),
            ]

        multi_res = {}
        for akey, op, args in comp_actions:
            base_ao = r["action_outcomes"][akey]
            passes = [int(base_ao["passed"])]
            partials = [float(base_ao["partial"])]
            any_passes = [int(base_ao.get("any_cand_passed", base_ao["passed"]))]
            for rep_off in (301, 302):
                _, ev, i_r, o_r = _br(rt, task, st_base, [(op, args)], rep_off)
                ain += i_r; aout += o_r
                passes.append(int(ev["passed"]))
                partials.append(float(ev["partial"]))
                any_passes.append(int(ev["any_cand_passed"]))
            multi_res[akey] = {
                "op": op,
                "args": {k: v for k, v in args.items() if k != "directive"},
                "n_independent_samples": len(passes),
                "passes_list": passes,
                "q_hat_pass": round(sum(passes) / len(passes), 4),
                "q_hat_partial": round(sum(partials) / len(partials), 4),
                "any_cand_pass_rate": round(sum(any_passes) / len(any_passes), 4),
            }

        rec = {
            "state_id": r["state_id"],
            "source_group": src,
            "task_id": tid,
            "subdomain": r["subdomain"],
            "stage": stg,
            "step_idx": int(r["step_idx"]),
            "c0_passed": int(r["c0_passed"]),
            "contract_version": CONTRACT_VERSION,
            "evidence_tier": "A",
            "obs_o3_o2_v1": r["obs_o3_o2_v1"],
            "tierA_outcomes": multi_res,
        }
        return rec, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_one, item) for item in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec, ain, aout = fut.result()
            with BLOCK_C_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_rows.append(rec)
            tot_in += ain; tot_out += aout
            if idx % 30 == 0 or idx == len(todo):
                print(f"  [BlockC] {idx}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend("s5_blockC_120_tierA_verify", tot_in, tot_out, note="S5 120 high-value Tier-A multi-sample verifications")
    return done_rows


def build_unified_s5_dataset(
    block_a_rows: list[dict[str, Any]],
    block_b_rows: list[dict[str, Any]],
    block_c_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Merge historical unified data + Blocks A/B/C into final S5 unified Generation/Value/Preference files."""
    hist_gen = [json.loads(l) for l in (DATA_DIR / "unified_historical_generation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hist_val = [json.loads(l) for l in (DATA_DIR / "unified_historical_value.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hist_pref = [json.loads(l) for l in (DATA_DIR / "unified_historical_preference.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tierA_by_sid = {r["state_id"]: r for r in block_c_rows}

    new_gen = []
    new_val = []
    new_pref = []

    # Process Block A & Block B into Generation + Value + Tier-B/C Preference
    for src_name, rows in [("s5_blockA_240", block_a_rows), ("s5_blockB_60mid", block_b_rows)]:
        for st in rows:
            sid = st["state_id"]
            # Generation (MultiGood SFT labels using identical _select_good_actions contract!)
            good_list, meta = _select_good_actions(st)
            if not (meta["state_type"] == "all_fail" and meta["has_quality_diff"] == 0):
                w = round(1.0 / len(good_list), 4)
                for gi, ga in enumerate(good_list):
                    gj = _canonical_target_json(ga)
                    op = ga["op"]
                    h_steps = 0 if op == "Commit" else (2 if (st["stage"] == "initial_c0" and op == "Decompose") else 1)
                    mu = "mu_immediate_stop" if h_steps == 0 else ("mu_2step_decompose_merge" if h_steps == 2 else "mu_1step_then_select_best")
                    new_gen.append({
                        "schema_version": "s5_unified_v1",
                        "record_type": "generation",
                        "source_batch": src_name,
                        "contract_version": CONTRACT_VERSION,
                        "state_id": sid,
                        "sample_id": f"{sid}__g{gi}",
                        "task_id": st["task_id"],
                        "subdomain": st["subdomain"],
                        "stage": st["stage"],
                        "step_idx": int(st["step_idx"]),
                        "remaining_steps": 5 - int(st["step_idx"]),
                        "state_type": meta["state_type"],
                        "observation": st["obs_o3_o2_v1"],
                        "target_json": gj,
                        "target_op": op,
                        "followup_policy": mu,
                        "compute_budget_steps": h_steps,
                        "evidence_tier": "A" if sid in tierA_by_sid else ("B" if h_steps == 1 else "C"),
                        "n_independent_samples": 3 if sid in tierA_by_sid else 1,
                        "sample_weight": w,
                        "any_cand_passed": ga.get("any_cand_passed"),
                    })

            # Value rows
            for akey, arec in st["action_outcomes"].items():
                op = arec["op"]
                h_steps = 0 if op == "Commit" else (2 if (st["stage"] == "initial_c0" and akey == "Decompose_Merge") else 1)
                mu = "mu_immediate_stop" if h_steps == 0 else ("mu_2step_decompose_merge" if h_steps == 2 else "mu_1step_then_select_best")
                new_val.append({
                    "schema_version": "s5_unified_v1",
                    "record_type": "value",
                    "source_batch": src_name,
                    "contract_version": CONTRACT_VERSION,
                    "state_id": sid,
                    "task_id": st["task_id"],
                    "subdomain": st["subdomain"],
                    "stage": st["stage"],
                    "step_idx": int(st["step_idx"]),
                    "remaining_steps": 5 - int(st["step_idx"]),
                    "c0_passed": int(st["c0_passed"]),
                    "observation": st["obs_o3_o2_v1"],
                    "action_key": akey,
                    "op": op,
                    "canonical_json": _canonical_target_json(arec),
                    "followup_policy": mu,
                    "compute_budget_steps": h_steps,
                    "evidence_tier": "B" if h_steps == 1 else "C",
                    "n_independent_samples": 1,
                    "q_hat_pass": float(arec["passed"]),
                    "q_hat_partial": float(arec["partial"]),
                    "v1_passed_after": int(arec["v1_passed"]),
                    "total_tokens": int(arec["total_tokens"]),
                    "add_tokens": int(arec["add_tokens"]),
                    "any_cand_passed": arec.get("any_cand_passed"),
                })

            # Equal-horizon Tier-B Preference pairs from Block A & B (if NOT superseded by Tier A)
            if sid not in tierA_by_sid:
                acts = st["action_outcomes"]
                keys = sorted(acts.keys())
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        ka, kb = keys[i], keys[j]
                        ra, rb = acts[ka], acts[kb]
                        ha = 0 if ra["op"] == "Commit" else (2 if (st["stage"] == "initial_c0" and ka == "Decompose_Merge") else 1)
                        hb = 0 if rb["op"] == "Commit" else (2 if (st["stage"] == "initial_c0" and kb == "Decompose_Merge") else 1)
                        dq = float(ra["passed"]) - float(rb["passed"])
                        if dq == 0.0:
                            continue
                        eq_h = int(ha == 1 and hb == 1)
                        if dq > 0:
                            ap, op_p, jp, qp, an, op_n, jn, qn = ka, ra["op"], _canonical_target_json(ra), float(ra["passed"]), kb, rb["op"], _canonical_target_json(rb), float(rb["passed"])
                        else:
                            ap, op_p, jp, qp, an, op_n, jn, qn = kb, rb["op"], _canonical_target_json(rb), float(rb["passed"]), ka, ra["op"], _canonical_target_json(ra), float(ra["passed"])
                        new_pref.append({
                            "schema_version": "s5_unified_v1",
                            "record_type": "preference",
                            "source_batch": src_name,
                            "contract_version": CONTRACT_VERSION,
                            "state_id": sid,
                            "task_id": st["task_id"],
                            "subdomain": st["subdomain"],
                            "stage": st["stage"],
                            "step_idx": int(st["step_idx"]),
                            "remaining_steps": 5 - int(st["step_idx"]),
                            "observation": st["obs_o3_o2_v1"],
                            "pair_type": "Escalate_vs_Merge_mid_1step" if {ka, kb} == {"Escalate_QTrue", "Merge"} else f"{op_p}_vs_{op_n}",
                            "action_pos": ap, "op_pos": op_p, "json_pos": jp, "q_pos": qp,
                            "action_neg": an, "op_neg": op_n, "json_neg": jn, "q_neg": qn,
                            "delta_q_pass": round(qp - qn, 4),
                            "is_equal_horizon_1step": eq_h,
                            "followup_policy": "mu_1step_then_select_best" if eq_h else "unequal_horizon_mixed",
                            "compute_budget_steps": 1 if eq_h else -1,
                            "evidence_tier": "B" if eq_h else "C",
                            "n_independent_samples": 1,
                        })

    # Process Block C (Tier-A multi-sample n=3) -> add upgraded Tier-A Value + Tier-A Preference rows!
    tierA_diff_pairs = 0
    tierA_em_e_gt_m = 0
    tierA_em_m_gt_e = 0
    for r in block_c_rows:
        sid = r["state_id"]
        outs = r["tierA_outcomes"]
        for akey, orec in outs.items():
            new_val.append({
                "schema_version": "s5_unified_v1",
                "record_type": "value",
                "source_batch": "s5_blockC_tierA",
                "contract_version": CONTRACT_VERSION,
                "state_id": sid,
                "task_id": r["task_id"],
                "subdomain": r["subdomain"],
                "stage": r["stage"],
                "step_idx": int(r["step_idx"]),
                "remaining_steps": 5 - int(r["step_idx"]),
                "c0_passed": int(r["c0_passed"]),
                "observation": r["obs_o3_o2_v1"],
                "action_key": akey,
                "op": orec["op"],
                "canonical_json": _canonical_target_json({"op": orec["op"], "args": orec["args"]}),
                "followup_policy": "mu_1step_then_select_best",
                "compute_budget_steps": 1,
                "evidence_tier": "A",
                "n_independent_samples": int(orec["n_independent_samples"]),
                "q_hat_pass": float(orec["q_hat_pass"]),
                "q_hat_partial": float(orec["q_hat_partial"]),
                "any_cand_passed": float(orec["any_cand_pass_rate"]),
            })
        keys = sorted(outs.keys())
        if len(keys) == 2:
            ka, kb = keys[0], keys[1]
            ra, rb = outs[ka], outs[kb]
            dq = round(float(ra["q_hat_pass"]) - float(rb["q_hat_pass"]), 4)
            if abs(dq) >= 0.30:  # At least 1/3 multi-sample margin
                tierA_diff_pairs += 1
                if dq > 0:
                    ap, op_p, jp, qp, an, op_n, jn, qn = ka, ra["op"], _canonical_target_json({"op": ra["op"], "args": ra["args"]}), float(ra["q_hat_pass"]), kb, rb["op"], _canonical_target_json({"op": rb["op"], "args": rb["args"]}), float(rb["q_hat_pass"])
                else:
                    ap, op_p, jp, qp, an, op_n, jn, qn = kb, rb["op"], _canonical_target_json({"op": rb["op"], "args": rb["args"]}), float(rb["q_hat_pass"]), ka, ra["op"], _canonical_target_json({"op": ra["op"], "args": ra["args"]}), float(ra["q_hat_pass"])
                if {ka, kb} == {"Escalate_QTrue", "Merge"}:
                    if op_p == "Escalate":
                        tierA_em_e_gt_m += 1
                    else:
                        tierA_em_m_gt_e += 1
                new_pref.append({
                    "schema_version": "s5_unified_v1",
                    "record_type": "preference",
                    "source_batch": "s5_blockC_tierA",
                    "contract_version": CONTRACT_VERSION,
                    "state_id": sid,
                    "task_id": r["task_id"],
                    "subdomain": r["subdomain"],
                    "stage": r["stage"],
                    "step_idx": int(r["step_idx"]),
                    "remaining_steps": 5 - int(r["step_idx"]),
                    "observation": r["obs_o3_o2_v1"],
                    "pair_type": "Escalate_vs_Merge_mid_1step" if {ka, kb} == {"Escalate_QTrue", "Merge"} else "Escalate_param_variant",
                    "action_pos": ap, "op_pos": op_p, "json_pos": jp, "q_pos": qp,
                    "action_neg": an, "op_neg": op_n, "json_neg": jn, "q_neg": qn,
                    "delta_q_pass": round(qp - qn, 4),
                    "is_equal_horizon_1step": 1,
                    "followup_policy": "mu_1step_then_select_best",
                    "compute_budget_steps": 1,
                    "evidence_tier": "A",
                    "n_independent_samples": 3,
                })

    # Remove superseded Tier-B historical pairs for states upgraded to Tier A
    hist_pref_kept = [p for p in hist_pref if not (p["state_id"] in tierA_by_sid and p["pair_type"] == "Escalate_vs_Merge_mid_1step")]

    all_gen = hist_gen + new_gen
    all_val = hist_val + new_val
    all_pref = hist_pref_kept + new_pref

    (DATA_DIR / "s5_unified_generation.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_gen) + "\n", encoding="utf-8")
    (DATA_DIR / "s5_unified_value.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_val) + "\n", encoding="utf-8")
    (DATA_DIR / "s5_unified_preference.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_pref) + "\n", encoding="utf-8")

    summary = {
        "schema_version": "s5_expansion_summary_v1",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "block_counts": {
            "blockA_new_tasks": len(block_a_rows),
            "blockB_new_mid_states": len(block_b_rows),
            "blockC_tierA_verified_states": len(block_c_rows),
        },
        "unified_dataset_totals": {
            "total_unique_train_tasks": len({r["task_id"] for r in all_val}),
            "generation_rows": len(all_gen),
            "value_rows": len(all_val),
            "preference_rows_total": len(all_pref),
            "preference_by_tier": dict(collections.Counter(r["evidence_tier"] for r in all_pref)),
            "tierA_strict_diff_pairs": tierA_diff_pairs,
            "tierA_mid_E_gt_M": tierA_em_e_gt_m,
            "tierA_mid_M_gt_E": tierA_em_m_gt_e,
        },
        "generation_op_distribution": dict(collections.Counter(r["target_op"] for r in all_gen)),
    }
    (S5_DIR / "s5_expansion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    t0 = time.time()
    plan = json.loads((S5_DIR / "s5_sampling_plan_and_budget.json").read_text(encoding="utf-8"))
    train_tasks = load_h4_split("train")
    task_map = {t.task_id: t for t in train_tasks}
    hist_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    prov = Provider()
    a_rows = run_block_a_240(task_map, plan, prov)
    b_rows = run_block_b_60_mid(task_map, a_rows, prov)
    c_rows = run_block_c_120_tierA(task_map, hist_rows, a_rows, b_rows, prov)
    summary = build_unified_s5_dataset(a_rows, b_rows, c_rows)
    print(f"\n[S5:02] COMPLETE in {(time.time()-t0)/60:.1f}m!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
