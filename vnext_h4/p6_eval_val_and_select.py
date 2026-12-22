"""Phase 6: Comprehensive Val230 Evaluation Across ALL 10 Non-Learned + 4 Learned Baselines
& Controlled Static vs Multi-Step Dynamic LLM Routing Ablation (Sections 8 & 9).

Non-learned baselines (all sharing identical Val230 c0 and fair V1 selector):
  1. B_Fast
  2. B_Deep
  3. B_Escalate_QTrue
  4. B_Escalate_QFalse
  5. B_Domain_Quarantine (Math/CodeRepair Q=False, QA/CodeGen/Logic Q=True)
  6. B_BestOfN_Fork (Fork k=2 + V1 selector)
  7. B_Fixed_Verify_Repair (V1 feedback -> Deep Repair)
  8. B_Fixed_Decompose_Merge
  9. B_Domain_Best_Fixed (per-subdomain fixed pipeline)
 10. B_Dynamic_Verifier_Rule (V1 pass -> stop; V1 fail -> V1 Repair -> if still V1 fail, Clean Regen)

Learned methods:
 11. L_O3O2_Selective_Escalate (lightweight binary LR)
 12. L_O3O2_MultiClass_Router (lightweight multi-class LR)
 13. L_LLM_Static_<run_name> (step=0 static routing ONLY -> commit)
 14. L_LLM_Dynamic_<run_name> (full multi-step dynamic routing with mid-episode V1/O3/O2 feedback)

Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4/eval_runs/:
  - val230_eval_results.jsonl (resumable)
  - val230_eval_summary.json (with Wilson 95% CIs on regression & Bootstrap 95% CIs on Pass@1)
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import LLMRequest, Provider
from vnext_h4 import H4_EVAL_DIR, H4_SFT_DIR, H4_STATES_DIR, MODEL_06B_DIR, MODEL_17B_DIR, MODEL_4B_DIR
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import (
    ALL_H4_OPS,
    H4Candidate,
    H4EpisodeState,
    H4Runtime,
    get_h4_system_prompt,
    h4_worker_budget,
    select_best_h4_cid,
)
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, evaluate_v1_public_h4, load_h4_split
from vnext_h4.verifiers import V1VerificationResult, extract_o3_dict

VAL_C0_PATH = H4_STATES_DIR / "val230_shared_c0.jsonl"


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _boot_ci(vals: list[int | float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    arr = np.array(vals, dtype=float)
    rng = np.random.default_rng(seed)
    ms = [float(rng.choice(arr, len(arr), replace=True).mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(ms, 2.5)), 4), round(float(np.percentile(ms, 97.5)), 4)]


def _make_state_from_c0(task: H4Task, c0_row: dict[str, Any]) -> H4EpisodeState:
    v1d = c0_row["v1"]
    v1 = V1VerificationResult(
        verifier_id=v1d["verifier_id"],
        passed=bool(v1d["passed"]),
        n_errors=int(v1d["n_errors"]),
        error_categories=list(v1d.get("error_categories", [])),
        details=list(v1d.get("details", [])),
        summary_text=str(v1d.get("summary_text", "")),
        applicable_scope=str(v1d.get("applicable_scope", "")),
    )
    st = H4EpisodeState(task=task, max_steps=4, init_tokens=int(c0_row["tokens"]))
    st.candidates.append(H4Candidate(
        cid="c0", raw_text=c0_row["raw_text"], source_op="InitFast",
        v1=v1, o3=dict(c0_row.get("o3", {})), tokens=int(c0_row["tokens"]),
        finish_reason=str(c0_row.get("finish_reason", "stop")),
    ))
    return st


def _parse_json_action(raw: str) -> tuple[str | None, dict[str, Any]]:
    if not raw:
        return None, {}
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None, {}
    try:
        obj = json.loads(m.group(0))
        op = str(obj.get("op", ""))
        args = obj.get("args", {})
        if op in ALL_H4_OPS and isinstance(args, dict):
            return op, args
    except Exception:
        pass
    return None, {}


def _obs_to_light_feats(obs: dict[str, Any]) -> tuple[list[float], str]:
    sd = obs.get("subdomain", "")
    sds = ["code_gen", "code_repair", "math", "qa_multihop", "num_composition", "logic_csp"]
    sd_oh = [1.0 if sd == x else 0.0 for x in sds]
    cands = obs.get("candidates", [])
    last_c = cands[-1] if cands else {}
    o3 = obs.get("O3_structural", {})
    nums = sd_oh + [
        float(obs.get("step", 0)),
        float(len(cands)),
        1.0 if last_c.get("v1_passed") else 0.0,
        float(last_c.get("v1_n_errors", 0)) / 10.0,
        1.0 if last_c.get("finish_reason") == "length" else 0.0,
        float(last_c.get("tokens", 0)) / 4000.0,
        float(o3.get("uncertain_cnt", 0)) / 5.0,
        float(o3.get("raw_chars", 0)) / 2000.0,
        float(o3.get("ans_in_para", 0.5)),
        float(o3.get("para_overlap", 0.5)),
        float(o3.get("boxed_ok", 0.5)),
    ]
    v1_txt = " ".join(v.get("summary", "") for v in obs.get("V1_deterministic", []))
    txt = f"{sd} {v1_txt} {obs.get('O2_latest_snippet', '')}"
    return nums, txt


def _grade_state(method: str, task: H4Task, c0_passed: int, st: H4EpisodeState, valid_steps: int = 1, total_dec: int = 1, ctrl_tok: int = 0) -> dict[str, Any]:
    best_cid = select_best_h4_cid(st)
    chosen_cid = st.committed_cid if (st.committed_cid and any(c.cid == st.committed_cid for c in st.candidates)) else best_cid
    chosen_cand = next(c for c in st.candidates if c.cid == chosen_cid)
    best_cand = next(c for c in st.candidates if c.cid == best_cid)

    g_chosen = evaluate_hidden_h4(task, chosen_cand.raw_text)
    g_det = g_chosen if chosen_cid == best_cid else evaluate_hidden_h4(task, best_cand.raw_text)
    all_grades = [evaluate_hidden_h4(task, c.raw_text)["passed"] for c in st.candidates]
    any_passed = int(any(p == 1 for p in all_grades))
    return {
        "method": method,
        "task_id": task.task_id,
        "env": task.env,
        "subdomain": task.subdomain,
        "c0_passed": int(c0_passed),
        "chosen_passed": int(g_chosen["passed"]),
        "det_passed": int(g_det["passed"]),
        "any_cand_passed": any_passed,
        "det_partial": float(g_det["partial"]),
        "hidden_status": g_det["status"],
        "n_candidates": len(st.candidates),
        "steps": st.step_idx,
        "ops_seq": [h["op"] for h in st.ops_history],
        "ops_detail": st.ops_history,
        "valid_json_rate": round(valid_steps / max(1, total_dec), 4),
        "init_tokens": int(st.init_tokens),
        "add_tokens": int(st.add_tokens),
        "controller_tokens": int(ctrl_tok),
        "total_tokens": int(st.init_tokens + st.add_tokens + ctrl_tok),
    }


def evaluate_split(split_name: str, eval_llm_runs: list[tuple[str, Path, str]]) -> dict[str, Any]:
    t0 = time.time()
    out_jsonl = H4_EVAL_DIR / f"{split_name}_eval_results.jsonl"
    out_sum = H4_EVAL_DIR / f"{split_name}_eval_summary.json"
    c0_cache = VAL_C0_PATH if split_name == "val" else (H4_STATES_DIR / f"{split_name}_shared_c0.jsonl")

    tasks = load_h4_split(split_name)
    prov = Provider()
    rt = H4Runtime(provider=prov, max_steps=4)

    # Ensure shared c0 exists for this split
    c0_map: dict[str, dict[str, Any]] = {}
    if c0_cache.exists():
        for l in c0_cache.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                c0_map[o["task_id"]] = o
    todo_c0 = [t for t in tasks if t.task_id not in c0_map]
    if todo_c0:
        print(f"[P6:{split_name}] Generating shared c0 for {len(todo_c0)} tasks...", flush=True)
        c_in = c_out = 0
        def _mk_c0(t: H4Task):
            st = rt.init_episode(t, sample_idx=901)
            c0 = st.candidates[0]
            g = evaluate_hidden_h4(t, c0.raw_text)
            rec = {
                "task_id": t.task_id, "env": t.env, "subdomain": t.subdomain,
                "raw_text": c0.raw_text, "finish_reason": c0.finish_reason,
                "tokens": c0.tokens, "v1": c0.v1.to_dict(), "o3": c0.o3,
                "hidden_passed": int(g["passed"]), "hidden_partial": float(g["partial"]), "hidden_status": g["status"],
            }
            return rec, st.api_in_tokens, st.api_out_tokens
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for rec, ain, aout in ex.map(_mk_c0, todo_c0):
                with c0_cache.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                c0_map[rec["task_id"]] = rec
                c_in += ain; c_out += aout
        if c_in or c_out:
            record_spend(f"h4_p6_{split_name}_c0", c_in, c_out, note=f"Shared c0 for {split_name}")

    done_keys: set[tuple[str, str]] = set()
    all_rows: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                all_rows.append(o)

    def _save(r: dict[str, Any]) -> None:
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done_keys.add((r["method"], r["task_id"]))
        all_rows.append(r)

    # Load lightweight routers if trained
    light_bundle = None
    light_pkl = H4_SFT_DIR / "lightweight_o3o2_routers.pkl"
    if light_pkl.exists():
        with light_pkl.open("rb") as f:
            light_bundle = pickle.load(f)

    # ---- PART A: 10 Non-Learned + 2 Lightweight Baselines (14 workers) ----
    def _run_non_llm(task: H4Task) -> tuple[list[dict[str, Any]], int, int]:
        out: list[dict[str, Any]] = []
        ain = aout = 0
        c0 = c0_map[task.task_id]
        c0p = int(c0["hidden_passed"])

        def _rec(m: str, st: H4EpisodeState):
            nonlocal ain, aout
            ain += st.api_in_tokens; aout += st.api_out_tokens
            out.append(_grade_state(m, task, c0p, st))

        # 1. B_Fast
        if ("B_Fast", task.task_id) not in done_keys:
            _rec("B_Fast", _make_state_from_c0(task, c0))

        # 2. B_Deep (direct, no c0)
        if ("B_Deep", task.task_id) not in done_keys:
            st_d = H4EpisodeState(task=task, max_steps=1)
            resp = rt._call(st_d, get_h4_system_prompt(task, False), task.prompt_text, thinking=True, max_tokens=h4_worker_budget(task, "deep"), temperature=0.35, sample_idx=902)
            v1 = evaluate_v1_public_h4(task, resp.text, resp.finish_reason)
            st_d.init_tokens = int(resp.total_tokens)
            st_d.candidates.append(H4Candidate("c0_deep", resp.text, "InitDeep", v1, extract_o3_dict(task.subdomain, resp.text, task.paragraphs), int(resp.total_tokens), resp.finish_reason))
            _rec("B_Deep", st_d)

        # 3. B_Escalate_QTrue
        if ("B_Escalate_QTrue", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, sample_offset=101)
            _rec("B_Escalate_QTrue", st)

        # 4. B_Escalate_QFalse
        if ("B_Escalate_QFalse", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            rt.step(st, "Escalate", {"quarantine": False, "use_v1": False}, sample_offset=102)
            _rec("B_Escalate_QFalse", st)

        # 5. B_Domain_Quarantine
        if ("B_Domain_Quarantine", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            q_flag = task.subdomain not in ("math", "code_repair")
            rt.step(st, "Escalate", {"quarantine": q_flag, "use_v1": False}, sample_offset=101 if q_flag else 102)
            _rec("B_Domain_Quarantine", st)

        # 6. B_BestOfN_Fork
        if ("B_BestOfN_Fork", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            rt.step(st, "Fork", {"k": 2}, sample_offset=103)
            _rec("B_BestOfN_Fork", st)

        # 7. B_Fixed_Verify_Repair
        if ("B_Fixed_Verify_Repair", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            rt.step(st, "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}, sample_offset=104)
            _rec("B_Fixed_Verify_Repair", st)

        # 8. B_Fixed_Decompose_Merge
        if ("B_Fixed_Decompose_Merge", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            rt.step(st, "Decompose", {}, sample_offset=105)
            rt.step(st, "Merge", {}, sample_offset=106)
            _rec("B_Fixed_Decompose_Merge", st)

        # 9. B_Domain_Best_Fixed
        if ("B_Domain_Best_Fixed", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            if task.subdomain == "num_composition":
                rt.step(st, "Decompose", {}, sample_offset=105)
                rt.step(st, "Merge", {}, sample_offset=106)
            elif task.subdomain in ("logic_csp", "code_repair", "planning_ood"):
                rt.step(st, "Escalate", {"quarantine": False, "use_v1": True}, sample_offset=104)
            elif task.subdomain == "math":
                rt.step(st, "Escalate", {"quarantine": False, "use_v1": False}, sample_offset=102)
            else:
                rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, sample_offset=101)
            _rec("B_Domain_Best_Fixed", st)

        # 10. B_Dynamic_Verifier_Rule (strongest handwritten feedback rule!)
        if ("B_Dynamic_Verifier_Rule", task.task_id) not in done_keys:
            st = _make_state_from_c0(task, c0)
            if not st.candidates[0].v1.passed:
                rt.step(st, "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}, sample_offset=104)
                if not st.candidates[-1].v1.passed:
                    rt.step(st, "Escalate", {"quarantine": True, "use_v1": True, "directive": "Previous repair still failed V1; re-solve cleanly from scratch."}, sample_offset=107)
            _rec("B_Dynamic_Verifier_Rule", st)

        # 11 & 12. Lightweight O3+O2+V1 Routers
        if light_bundle is not None:
            if ("L_O3O2_Selective_Escalate", task.task_id) not in done_keys:
                st = _make_state_from_c0(task, c0)
                obs = rt.get_observation(st, mode="o3_o2_v1")
                nums, txt = _obs_to_light_feats(obs)
                b = light_bundle["bin"]
                X = np.hstack([b["scaler"].transform([nums]), b["vec"].transform([txt]).toarray()])
                p_cont = float(b["clf"].predict_proba(X)[0, 1])
                if p_cont >= 0.45:
                    use_v1 = task.subdomain in ("logic_csp", "code_repair", "planning_ood")
                    q_f = task.subdomain not in ("math", "code_repair", "logic_csp")
                    rt.step(st, "Escalate", {"quarantine": q_f, "use_v1": use_v1}, sample_offset=104 if use_v1 else (101 if q_f else 102))
                _rec("L_O3O2_Selective_Escalate", st)

            if ("L_O3O2_MultiClass_Router", task.task_id) not in done_keys:
                st = _make_state_from_c0(task, c0)
                obs = rt.get_observation(st, mode="o3_o2_v1")
                nums, txt = _obs_to_light_feats(obs)
                mc = light_bundle["mc"]
                X = np.hstack([mc["scaler"].transform([nums]), mc["vec"].transform([txt]).toarray()])
                pred_lbl = str(mc["clf"].predict(X)[0])
                if pred_lbl == "Escalate_V1":
                    rt.step(st, "Escalate", {"quarantine": False, "use_v1": True}, sample_offset=104)
                elif pred_lbl == "Escalate_QTrue":
                    rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, sample_offset=101)
                elif pred_lbl == "Escalate_QFalse":
                    rt.step(st, "Escalate", {"quarantine": False, "use_v1": False}, sample_offset=102)
                elif pred_lbl == "Fork":
                    rt.step(st, "Fork", {"k": 2}, sample_offset=103)
                elif pred_lbl == "Decompose":
                    rt.step(st, "Decompose", {}, sample_offset=105)
                    rt.step(st, "Merge", {}, sample_offset=106)
                _rec("L_O3O2_MultiClass_Router", st)

        return out, ain, aout

    tot_in = tot_out = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(_run_non_llm, t) for t in tasks]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rows, ain, aout = fut.result()
            for r in rows:
                _save(r)
            tot_in += ain; tot_out += aout
            if i % 40 == 0 or i == len(tasks):
                print(f"  [P6:{split_name}:Baselines] tasks {i}/{len(tasks)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if tot_in or tot_out:
        record_spend(f"h4_p6_{split_name}_baselines", tot_in, tot_out, note=f"H4 {split_name} 12 non-LLM & lightweight baselines")

    # ---- PART B: GPU LLM Controllers (Static step=0 vs Dynamic multi-step!) ----
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    # Group by base model to load each base ONCE
    by_base: dict[Path, list[tuple[str, Path, str]]] = collections.defaultdict(list)
    for rname, ckpt_dir, obs_mode in eval_llm_runs:
        if not (ckpt_dir / "adapter_config.json").exists():
            continue
        bdir = MODEL_06B_DIR if "06b" in rname else (MODEL_4B_DIR if "4b" in rname else MODEL_17B_DIR)
        by_base[bdir].append((rname, ckpt_dir, obs_mode))

    llm_in = llm_out = 0
    for bdir, run_list in by_base.items():
        # Check if anything left to run for this base model
        need = False
        for rname, _, _ in run_list:
            for mode_tag in ("Dynamic", "Static"):
                m_key = f"L_LLM_{mode_tag}_{rname}"
                if any((m_key, t.task_id) not in done_keys for t in tasks):
                    need = True
        if not need:
            continue

        print(f"[P6:{split_name}:GPU] Loading {bdir.name}...", flush=True)
        tok = AutoTokenizer.from_pretrained(str(bdir), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(str(bdir), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        base.eval()
        holder = None

        for rname, ckpt_dir, obs_mode in run_list:
            if holder is None:
                holder = PeftModel.from_pretrained(base, str(ckpt_dir), adapter_name=rname)
            else:
                holder.load_adapter(str(ckpt_dir), adapter_name=rname)
            holder.set_adapter(rname)
            holder.eval()

            # Evaluate BOTH Static (step=0 decision only) and Dynamic (multi-step up to 3 steps) for the flagship runs,
            # and Dynamic for all ablation runs!
            modes_to_eval = ["Dynamic", "Static"] if ("S4_" in rname or "R" in rname) else ["Dynamic"]
            for mode_tag in modes_to_eval:
                m_key = f"L_LLM_{mode_tag}_{rname}"
                todo = [t for t in tasks if (m_key, t.task_id) not in done_keys]
                if not todo:
                    continue
                print(f"  [P6:{split_name}:{m_key}] todo={len(todo)}...", flush=True)
                for idx, task in enumerate(todo, 1):
                    c0 = c0_map[task.task_id]
                    st = _make_state_from_c0(task, c0)
                    max_s = 1 if mode_tag == "Static" else 3
                    valid_dec = total_dec = ctrl_tok = 0
                    while not st.done and st.step_idx < max_s:
                        obs = rt.get_observation(st, mode=obs_mode)
                        prompt = format_h4_prompt(tok, obs)
                        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                        with torch.no_grad():
                            gen = holder.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                        new_ids = gen[0, enc["input_ids"].shape[1]:]
                        ctrl_tok += int(enc["input_ids"].shape[1] + len(new_ids))
                        raw_dec = tok.decode(new_ids, skip_special_tokens=True).strip()
                        op, a = _parse_json_action(raw_dec)
                        total_dec += 1
                        if op is not None:
                            valid_dec += 1
                        else:
                            op, a = "Commit", {"cid": select_best_h4_cid(st)}
                        rt.step(st, op, a, sample_offset=200 + st.step_idx)
                        # For Static mode: if step 0 chose Decompose, automatically follow with Merge so Static can complete Decompose->Merge fairly!
                        if mode_tag == "Static" and op == "Decompose":
                            rt.step(st, "Merge", {}, sample_offset=205)
                    llm_in += st.api_in_tokens; llm_out += st.api_out_tokens
                    _save(_grade_state(m_key, task, c0["hidden_passed"], st, valid_dec, total_dec, ctrl_tok))
                    if idx % 50 == 0 or idx == len(todo):
                        print(f"    [{m_key}] {idx}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

        del holder, base
        gc.collect()
        torch.cuda.empty_cache()

    if llm_in or llm_out:
        record_spend(f"h4_p6_{split_name}_llm", llm_in, llm_out, note=f"H4 {split_name} LLM controllers")

    # ---- Summarize all methods ----
    by_m = collections.defaultdict(list)
    for r in all_rows:
        by_m[r["method"]].append(r)

    msum = {}
    for m, rs in sorted(by_m.items()):
        n = len(rs)
        c0_ok = [r for r in rs if r["c0_passed"] == 1]
        c0_fail = [r for r in rs if r["c0_passed"] == 0]
        reg_k = sum(1 for r in c0_ok if r["det_passed"] == 0)
        resc_k = sum(1 for r in c0_fail if r["det_passed"] == 1)
        by_sd = {
            sd: round(float(np.mean([r["det_passed"] for r in rs if r["subdomain"] == sd])), 4)
            for sd in sorted(set(r["subdomain"] for r in rs))
        }
        any_k = sum(int(r.get("any_cand_passed", r["det_passed"])) for r in rs)
        det_k = sum(int(r["det_passed"]) for r in rs)
        msum[m] = {
            "n": n,
            "det_pass_rate": round(float(np.mean([r["det_passed"] for r in rs])), 4),
            "det_ci95": _boot_ci([r["det_passed"] for r in rs]),
            "chosen_pass_rate": round(float(np.mean([r["chosen_passed"] for r in rs])), 4),
            "cand_acquisition_rate": round(any_k / max(1, n), 4),
            "selection_rate_given_any": round(det_k / max(1, any_k), 4),
            "rescue_rate": round(resc_k / max(1, len(c0_fail)), 4),
            "rescue_frac": f"{resc_k}/{len(c0_fail)}",
            "regression_rate": round(reg_k / max(1, len(c0_ok)), 4),
            "regression_frac": f"{reg_k}/{len(c0_ok)}",
            "regression_wilson_ci95": _wilson_ci(reg_k, len(c0_ok)),
            "valid_json_rate": round(float(np.mean([r["valid_json_rate"] for r in rs])), 4),
            "avg_steps": round(float(np.mean([r["steps"] for r in rs])), 2),
            "avg_init_tokens": round(float(np.mean([r["init_tokens"] for r in rs])), 1),
            "avg_add_tokens": round(float(np.mean([r["add_tokens"] for r in rs])), 1),
            "avg_controller_tokens": round(float(np.mean([r["controller_tokens"] for r in rs])), 1),
            "avg_total_tokens": round(float(np.mean([r["total_tokens"] for r in rs])), 1),
            "by_subdomain": by_sd,
        }

    out = {"split": split_name, "n_tasks": len(tasks), "elapsed_min": round((time.time() - t0) / 60.0, 2), "methods": msum}
    out_sum.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== P6 {split_name.upper()} SUMMARY ===")
    for m, s in msum.items():
        print(f"  {m:34s} | pass={s['det_pass_rate']:.3f} {s['det_ci95']} resc={s['rescue_frac']:6s} reg={s['regression_frac']:6s} {s['regression_wilson_ci95']} tok={s['avg_total_tokens']:6.0f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--rl-only", action="store_true")
    args = parser.parse_args()

    from vnext_h4 import H4_RL_DIR
    if args.baselines_only:
        llm_runs = []
    elif args.rl_only:
        llm_runs = [
            ("R1_uniform_r5", H4_RL_DIR / "R1_uniform_r5/final", "o3_o2_v1"),
            ("R2_uniform_pure_pass", H4_RL_DIR / "R2_uniform_pure_pass/final", "o3_o2_v1"),
            ("R3_enriched_r5", H4_RL_DIR / "R3_enriched_r5/final", "o3_o2_v1"),
            ("R4_enriched_pure_pass", H4_RL_DIR / "R4_enriched_pure_pass/final", "o3_o2_v1"),
        ]
    else:
        llm_runs = [
            ("S1_17b_o1_hard", H4_SFT_DIR / "S1_17b_o1_hard/final", "o1"),
            ("S2_17b_o3_hard", H4_SFT_DIR / "S2_17b_o3_hard/final", "o3_o2_v1"),
            ("S3_17b_o3_multigood", H4_SFT_DIR / "S3_17b_o3_multigood/final", "o3_o2_v1"),
            ("S4_17b_o3_multigood_w3x", H4_SFT_DIR / "S4_17b_o3_multigood_w3x/final", "o3_o2_v1"),
            ("S4_06b_o3_multigood_w3x", H4_SFT_DIR / "S4_06b_o3_multigood_w3x/final", "o3_o2_v1"),
            ("S4_4b_o3_multigood_w3x", H4_SFT_DIR / "S4_4b_o3_multigood_w3x/final", "o3_o2_v1"),
        ]
    evaluate_split(args.split, llm_runs)


if __name__ == "__main__":
    main()
