"""F6: Val230 Full Matrix Evaluation of VG_S5_expanded + S5-A / S5-B / S5-C / S5-D (+ Static Controls).

Strictly identical V2 contract to all frozen baselines (val230_shared_c0_v2, H4V2Runtime(max_steps=4),
step_idx < 3, select_best_h4_cid, grade_episode_strict). Resumable per (method, task_id).
NEVER modifies val230_eval_v2.jsonl. NEVER touches any formal Test split.

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/:
  - s5_val230_eval.jsonl
  - s5_val230_comparison.json
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import estimate_cost_rmb, record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import load_h4_split
from vnext_h4_v2 import H4V2_EVAL_DIR, H4V2_SFT_DIR, MODEL_06B_DIR
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, VAL_EVAL_V2, _make_v2_state_from_c0
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict
from vnext_h4_v2.s5_final.scripts.f3_train_vg_s5_expanded import INIT_ACTIONS, MID_ACTIONS, extract_f3_vec
from vnext_h4_v2.state_value_learning.scripts.svl_05_p6_eval_value_guided import (
    _s4_fallback_action,
    _s4_pick_escalate_args,
)

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_FINAL = PROJECT_ROOT / "vnext_h4_v2" / "s5_final"
MODEL_DIR = S5_FINAL / "models"
OUT_JSONL = S5_FINAL / "s5_val230_eval.jsonl"
OUT_CMP = S5_FINAL / "s5_val230_comparison.json"
P6_JSONL = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning" / "p6_val230_value_guided.jsonl"
RL_JSONL = H4V2_EVAL_DIR / "val230_rl_seed42_eval_v2.jsonl"


def _decide_vg_s5(
    bundle: dict[str, Any],
    s4_model: Any,
    tok: Any,
    st: H4EpisodeState,
    obs: dict[str, Any],
    subdomain: str,
    static_only: bool = False,
) -> tuple[str, dict[str, Any], str, int]:
    """Expanded VG_S5_expanded with universal V1-pass stopping prior (fixes P6's 5/5 over-compute regressions!)
    and expanded mid-state coverage (mid_post_decompose, mid_post_fork, mid_post_merge)."""
    v1s = obs.get("V1_deterministic", [])
    any_v1_pass = any(bool(v.get("passed")) for v in v1s)

    if st.step_idx == 0:
        # Universal V1-pass stopping guard (identical to S4 & Dynamic Verifier Rule's 0/142 regression discipline!)
        if any_v1_pass:
            return "Commit", {"cid": select_best_h4_cid(st)}, "vg_s5_v1_pass_commit_stop", 0
        x, _ = extract_f3_vec(obs, subdomain, "initial_c0", bundle["o3_keys"])
        xs = bundle["sc_init"].transform(x.reshape(1, -1))
        q = {ak: float(bundle["init_models"][ak].predict_proba(xs)[0, 1]) for ak in INIT_ACTIONS}
        best_ak = max([k for k in INIT_ACTIONS if k != "Commit"], key=lambda k: q[k])
        if best_ak == "Fork_k2":
            return "Fork", {"k": 2}, "vg_s5_init_argmax", 0
        if best_ak == "Decompose_Merge":
            return "Decompose", {}, "vg_s5_init_argmax", 0
        if best_ak == "Escalate_QTrue":
            return "Escalate", {"quarantine": True, "use_v1": False}, "vg_s5_init_argmax", 0
        if best_ak == "Escalate_QFalse":
            return "Escalate", {"quarantine": False, "use_v1": False}, "vg_s5_init_argmax", 0
        return "Escalate", {"quarantine": False, "use_v1": True}, "vg_s5_init_argmax", 0

    if static_only:
        return "Commit", {"cid": select_best_h4_cid(st)}, "vg_s5_static_stop", 0

    if any_v1_pass:
        return "Commit", {"cid": select_best_h4_cid(st)}, "vg_s5_mid_v1_stop", 0

    last_op = st.ops_history[-1]["op"] if st.ops_history else ""
    if last_op in ("Decompose", "Fork", "Merge"):
        stg = "mid_post_decompose" if last_op == "Decompose" else ("mid_post_fork" if last_op == "Fork" else "mid_post_merge")
        x, _ = extract_f3_vec(obs, subdomain, stg, bundle["o3_keys"])
        xs = bundle["sc_mid"].transform(x.reshape(1, -1))
        q = {ak: float(bundle["mid_models"][ak].predict_proba(xs)[0, 1]) for ak in MID_ACTIONS}
        # Only Merge or Escalate when V1 still failing!
        if q["Merge"] >= q["Escalate_QTrue"] and (len(st.candidates) >= 2 or st.artifacts):
            return "Merge", {}, f"vg_s5_{stg}_merge", 0
        args_e, ctok = _s4_pick_escalate_args(s4_model, tok, format_h4_prompt(tok, obs))
        return "Escalate", args_e, f"vg_s5_{stg}_escalate_s4args", ctok

    op, a, ctok = _s4_fallback_action(s4_model, tok, st, obs)
    return op, a, "vg_s5_uncovered_s4_fallback", ctok


def _eval_vg_method(
    mkey: str,
    static_only: bool,
    bundle: dict[str, Any],
    s4_model: Any,
    tok: Any,
    val_tasks: list[Any],
    c0_map: dict[str, Any],
    done_keys: set[tuple[str, str]],
    all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
    if not todo:
        return {"cache_hits": 0, "new_calls": 0, "in_tok": 0, "out_tok": 0}
    prov = Provider()
    ch = cm = 0
    og = prov.generate
    def _tr(*args, **kwargs):
        nonlocal ch, cm
        resp = og(*args, **kwargs)
        if getattr(resp, "cache_hit", False) or getattr(resp, "cached", False):
            ch += 1
        else:
            cm += 1
        return resp
    prov.generate = _tr
    rt = H4V2Runtime(provider=prov, max_steps=4)
    t0 = time.time()
    tin = tout = 0
    print(f"[F6:{mkey}] Evaluating {len(todo)}/230 Val230 tasks...", flush=True)

    for c_start in range(0, len(todo), 32):
        chunk = todo[c_start : c_start + 32]
        states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
        meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0, "sources": []} for t in chunk}
        max_iters = 1 if static_only else 3
        for _ in range(max_iters):
            active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
            if not active:
                break
            pending = []
            for t in active:
                st = states[t.task_id]
                obs = rt.get_observation(st, "o3_o2_v1")
                op, a, src, ctok = _decide_vg_s5(bundle, s4_model, tok, st, obs, t.subdomain, static_only=static_only)
                meta_t[t.task_id]["tot"] += 1
                meta_t[t.task_id]["valid"] += 1
                meta_t[t.task_id]["ctrl_tok"] += ctok
                meta_t[t.task_id]["sources"].append(src)
                pending.append((t, st, op, a))
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))

        for t in chunk:
            st = states[t.task_id]
            tin += st.api_in_tokens; tout += st.api_out_tokens
            mt = meta_t[t.task_id]
            rec = grade_episode_strict(mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt["valid"], total_dec=mt["tot"], ctrl_tokens=mt["ctrl_tok"])
            rec["decision_sources"] = mt["sources"]
            with OUT_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            all_rows.append(rec)
            done_keys.add((mkey, t.task_id))
        print(f"  [{mkey}] {min(c_start+32, len(todo))}/{len(todo)} ({(time.time()-t0)/60:.1f}m) hit={ch} new={cm}", flush=True)
    if tin or tout:
        record_spend(f"s5_f6_{mkey}", tin, tout, note=f"F6 Val230 eval of {mkey}")
    return {"cache_hits": ch, "new_calls": cm, "in_tok": tin, "out_tok": tout, "est_rmb": round(estimate_cost_rmb(tin, tout), 4)}


def _eval_llm_method(
    mkey: str,
    ckpt_path: Path,
    static_only: bool,
    base: Any,
    holder: Any,
    tok: Any,
    val_tasks: list[Any],
    c0_map: dict[str, Any],
    done_keys: set[tuple[str, str]],
    all_rows: list[dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
    if not todo:
        return holder, {"cache_hits": 0, "new_calls": 0, "in_tok": 0, "out_tok": 0}
    aname = mkey.replace(".", "_")
    if holder is None:
        holder = PeftModel.from_pretrained(base, str(ckpt_path), adapter_name=aname)
    elif aname not in holder.peft_config:
        holder.load_adapter(str(ckpt_path), adapter_name=aname)
    holder.set_adapter(aname)
    holder.eval()

    prov = Provider()
    ch = cm = 0
    og = prov.generate
    def _tr(*args, **kwargs):
        nonlocal ch, cm
        resp = og(*args, **kwargs)
        if getattr(resp, "cache_hit", False) or getattr(resp, "cached", False):
            ch += 1
        else:
            cm += 1
        return resp
    prov.generate = _tr
    rt = H4V2Runtime(provider=prov, max_steps=4)
    t0 = time.time()
    tin = tout = 0
    print(f"[F6:{mkey}] Evaluating {len(todo)}/230 Val230 tasks (static={static_only})...", flush=True)

    for c_start in range(0, len(todo), 32):
        chunk = todo[c_start : c_start + 32]
        states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
        meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}
        max_iters = 1 if static_only else 3
        for _ in range(max_iters):
            active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
            if not active:
                break
            pending = []
            for t in active:
                st = states[t.task_id]
                obs = rt.get_observation(st, "o3_o2_v1")
                enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                with torch.no_grad():
                    gen = holder.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                new_ids = gen[0, enc["input_ids"].shape[1] :]
                meta_t[t.task_id]["ctrl_tok"] += int(enc["input_ids"].shape[1] + len(new_ids))
                op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                meta_t[t.task_id]["tot"] += 1
                if op is not None:
                    meta_t[t.task_id]["valid"] += 1
                else:
                    op, a = "Commit", {"cid": select_best_h4_cid(st)}
                if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                    a = {"cid": select_best_h4_cid(st)}
                pending.append((t, st, op, a))
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))

        for t in chunk:
            st = states[t.task_id]
            tin += st.api_in_tokens; tout += st.api_out_tokens
            mt = meta_t[t.task_id]
            rec = grade_episode_strict(mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt["valid"], total_dec=mt["tot"], ctrl_tokens=mt["ctrl_tok"])
            with OUT_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            all_rows.append(rec)
            done_keys.add((mkey, t.task_id))
        print(f"  [{mkey}] {min(c_start+32, len(todo))}/{len(todo)} ({(time.time()-t0)/60:.1f}m) hit={ch} new={cm}", flush=True)
    if tin or tout:
        record_spend(f"s5_f6_{mkey}", tin, tout, note=f"F6 Val230 eval of {mkey}")
    return holder, {"cache_hits": ch, "new_calls": cm, "in_tok": tin, "out_tok": tout, "est_rmb": round(estimate_cost_rmb(tin, tout), 4)}


def main() -> None:
    t0 = time.time()
    val_tasks = load_h4_split("val")
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    with (MODEL_DIR / "vg_s5_expanded.pkl").open("rb") as f:
        vg_bundle = pickle.load(f)

    done_keys: set[tuple[str, str]] = set()
    s5_rows: list[dict[str, Any]] = []
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                s5_rows.append(o)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    # Load frozen S4 for VG_S5_expanded arg synthesis
    holder = PeftModel.from_pretrained(base, str(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"), adapter_name="S4_orig")
    holder.set_adapter("S4_orig")
    holder.eval()

    cost_stats = {}
    cost_stats["VG_S5_expanded_Dynamic"] = _eval_vg_method("VG_S5_expanded_Dynamic", False, vg_bundle, holder, tok, val_tasks, c0_map, done_keys, s5_rows)
    cost_stats["VG_S5_expanded_Static"] = _eval_vg_method("VG_S5_expanded_Static", True, vg_bundle, holder, tok, val_tasks, c0_map, done_keys, s5_rows)

    llm_list = [
        ("S5_A_expanded_sft_Dynamic", MODEL_DIR / "S5_A_expanded_sft" / "final", False),
        ("S5_B_gen_pref_Dynamic", MODEL_DIR / "S5_B_gen_pref" / "final", False),
        ("S5_C_gen_value_Dynamic", MODEL_DIR / "S5_C_gen_value" / "final", False),
        ("S5_D_joint_gen_val_pref_Dynamic", MODEL_DIR / "S5_D_joint_gen_val_pref" / "final", False),
    ]
    for mkey, cpath, is_st in llm_list:
        if (cpath / "adapter_config.json").exists():
            holder, cs = _eval_llm_method(mkey, cpath, is_st, base, holder, tok, val_tasks, c0_map, done_keys, s5_rows)
            cost_stats[mkey] = cs

    # Evaluate Static control for the highest-scoring S5 generative model!
    s5_gen_scores = {}
    for mkey, cpath, _ in llm_list:
        rs = [r for r in s5_rows if r["method"] == mkey]
        if len(rs) == 230:
            s5_gen_scores[mkey] = (sum(r["det_passed"] for r in rs), cpath)
    if s5_gen_scores:
        best_gen_m = max(s5_gen_scores.keys(), key=lambda k: s5_gen_scores[k][0])
        best_cpath = s5_gen_scores[best_gen_m][1]
        st_mkey = best_gen_m.replace("_Dynamic", "_Static")
        holder, cs = _eval_llm_method(st_mkey, best_cpath, True, base, holder, tok, val_tasks, c0_map, done_keys, s5_rows)
        cost_stats[st_mkey] = cs

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    # Build full paired comparison table against all frozen V2 baselines!
    base_rows = [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    p6_rows = [json.loads(l) for l in P6_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()] if P6_JSONL.exists() else []
    rl_rows = [json.loads(l) for l in RL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()] if RL_JSONL.exists() else []

    by_m_tid: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    by_m_list: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in base_rows + rl_rows + p6_rows + s5_rows:
        by_m_tid[r["method"]][r["task_id"]] = r
        by_m_list[r["method"]].append(r)

    s4_dyn = by_m_tid["L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2"]
    s4_sta = by_m_tid["L_LLM_Static_S4_06b_o3_multigood_w3x_v2"]
    rule_dyn = by_m_tid["B_Dynamic_Verifier_Rule"]
    p6_map = by_m_tid["ValueGuided_O3O2V1_S4"]

    comp = {}
    evaluated_methods = sorted({r["method"] for r in s5_rows})
    for m in evaluated_methods:
        rs = by_m_list[m]
        if len(rs) < 230:
            continue
        s = summarize_strict_records(rs)
        ops_dist = dict(collections.Counter(op for r in rs for op in r["ops_seq"]))
        src_dist = dict(collections.Counter(src for r in rs for src in r.get("decision_sources", [])))
        comp[m] = {
            "summary": s,
            "ops_distribution": ops_dist,
            "decision_source_distribution": src_dist,
            "cost_and_cache": cost_stats.get(m, {}),
            "vs_S4_Dynamic": _paired_stats(by_m_tid[m], s4_dyn),
            "vs_S4_Static": _paired_stats(by_m_tid[m], s4_sta),
            "vs_Dynamic_Rule": _paired_stats(by_m_tid[m], rule_dyn),
            "vs_P6_ValueGuided_S4": _paired_stats(by_m_tid[m], p6_map),
        }

    # Add Dynamic vs Static paired stats for VG_S5_expanded and best S5
    dyn_vs_static = {}
    if "VG_S5_expanded_Dynamic" in by_m_tid and "VG_S5_expanded_Static" in by_m_tid:
        dyn_vs_static["VG_S5_expanded"] = _paired_stats(by_m_tid["VG_S5_expanded_Dynamic"], by_m_tid["VG_S5_expanded_Static"])
    for m in evaluated_methods:
        if m.endswith("_Static") and m != "VG_S5_expanded_Static":
            dm = m.replace("_Static", "_Dynamic")
            if dm in by_m_tid:
                dyn_vs_static[dm.replace("_Dynamic", "")] = _paired_stats(by_m_tid[dm], by_m_tid[m])

    out = {
        "schema_version": "s5_val230_comparison_v1",
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "methods": comp,
        "dynamic_vs_static_paired": dyn_vs_static,
    }
    OUT_CMP.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== F6 VAL230 COMPARISON COMPLETE in {out['elapsed_min']}m ===")
    for m, d in comp.items():
        s = d["summary"]
        vs_s4 = d["vs_S4_Dynamic"]
        vs_r = d["vs_Dynamic_Rule"]
        print(f"  {m:34s} | {s['det_frac']} ({s['det_pass_rate']:.2%}) | Acq={s['cand_acquisition_frac']} Miss={s['acquired_but_missed_count']} Reg={s['regression_frac']} | vsS4={vs_s4['wins']}W/{vs_s4['losses']}L | vsRule={vs_r['wins']}W/{vs_r['losses']}L | ops={d['ops_distribution']}")


if __name__ == "__main__":
    main()
