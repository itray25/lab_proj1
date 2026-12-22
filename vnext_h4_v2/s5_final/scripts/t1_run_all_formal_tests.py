"""Formal Test Runner: All 4 Frozen Test Splits (General Test 230 -> Orch Test 150 -> Planning OOD 50 -> Legacy Test 90).

Strictly frozen models, runtime (H4V2Runtime max_steps=4, step_idx<3), shared c0 (sample_idx=901),
deterministic selector (select_best_h4_cid), unified bf16 inference precision, and strict metrics_contract.
Resumable per (split, method, task_id). ZERO modifications to any model/threshold/rule based on Test!

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/formal_test/:
  - {split}_shared_c0.jsonl
  - {split}_eval.jsonl
  - formal_test_all4_summary.json
  - formal_test_final_report.md
"""
from __future__ import annotations

import collections
import concurrent.futures
import gc
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import estimate_cost_rmb, record_spend
from v31.dataset import load_split
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split
from vnext_h4_v2 import CONTRACT_VERSION, H4V2_SFT_DIR, MODEL_06B_DIR, assert_frozen_manifest_integrity
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import _make_v2_state_from_c0
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict
from vnext_h4_v2.s5_final.scripts.f6_val230_eval_s5_matrix import _decide_vg_s5

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_FINAL = PROJECT_ROOT / "vnext_h4_v2" / "s5_final"
TEST_DIR = S5_FINAL / "formal_test"
TEST_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = S5_FINAL / "models"


def _load_any_test_split(split_name: str) -> list[H4Task]:
    if split_name in ("general_test", "orch_test", "planning_ood"):
        return load_h4_split(split_name)
    if split_name == "legacy_test90":
        out: list[H4Task] = []
        sd_map = {"code": "code_gen", "math": "math", "qa": "qa_multihop"}
        for env in ("code", "math", "qa"):
            for t31 in load_split(env, "test"):
                out.append(H4Task(
                    task_id=t31.id,
                    env=env,
                    subdomain=sd_map[env],
                    source=f"legacy_v31_{env}_test",
                    prompt_text=t31.prompt_text,
                    paragraphs=list(t31.paragraphs or []),
                    raw_v31_task=t31,
                ))
        return out
    raise ValueError(f"Unknown test split: {split_name}")


def _freeze_shared_c0(split_name: str, tasks: list[H4Task], prov: Provider) -> dict[str, dict[str, Any]]:
    c0_path = TEST_DIR / f"{split_name}_shared_c0.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if c0_path.exists():
        for l in c0_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done[o["task_id"]] = o
    todo = [t for t in tasks if t.task_id not in done]
    if not todo:
        print(f"[Test:{split_name}] Reusing {len(done)}/{len(tasks)} frozen shared c0 records.", flush=True)
        return done

    print(f"[Test:{split_name}] Sampling frozen shared c0 for {len(todo)}/{len(tasks)} tasks...", flush=True)
    rt = H4V2Runtime(provider=prov, max_steps=4)
    tin = tout = 0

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
            with c0_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[rec["task_id"]] = rec
            tin += ain; tout += aout
    if tin or tout:
        record_spend(f"formal_test_{split_name}_c0", tin, tout, note=f"Formal test {split_name} frozen shared c0")
    return done


def _eval_split(
    split_name: str,
    base: Any,
    holder: Any,
    tok: Any,
    vg_bundle: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    t0 = time.time()
    tasks = _load_any_test_split(split_name)
    prov = Provider()
    c0_map = _freeze_shared_c0(split_name, tasks, prov)

    eval_path = TEST_DIR / f"{split_name}_eval.jsonl"
    done_keys: set[tuple[str, str]] = set()
    rows_all: list[dict[str, Any]] = []
    if eval_path.exists():
        for l in eval_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                rows_all.append(o)

    def _save(r: dict[str, Any]) -> None:
        with eval_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done_keys.add((r["method"], r["task_id"]))
        rows_all.append(r)

    # 1. Non-LLM baselines (parallel 14 threads): B_Fast, B_Escalate_QTrue, B_Fixed_Verify_Repair, B_Dynamic_Verifier_Rule
    b_methods = ["B_Fast", "B_Escalate_QTrue", "B_Fixed_Verify_Repair", "B_Dynamic_Verifier_Rule"]
    if any((m, t.task_id) not in done_keys for m in b_methods for t in tasks):
        print(f"[Test:{split_name}] Running 4 non-LLM strong baselines on {len(tasks)} tasks...", flush=True)
        rt = H4V2Runtime(provider=prov, max_steps=4)
        tin = tout = 0

        def _run_b(task: H4Task):
            out, ain, aout = [], 0, 0
            c0 = c0_map[task.task_id]
            c0p = int(c0["hidden_passed"])
            def _rec(m: str, st: H4EpisodeState):
                nonlocal ain, aout
                ain += st.api_in_tokens; aout += st.api_out_tokens
                out.append(grade_episode_strict(m, task, c0p, st))

            if ("B_Fast", task.task_id) not in done_keys:
                _rec("B_Fast", _make_v2_state_from_c0(task, c0))
            if ("B_Escalate_QTrue", task.task_id) not in done_keys:
                st = _make_v2_state_from_c0(task, c0); rt.step(st, "Escalate", {"quarantine": True, "use_v1": False}, 101); _rec("B_Escalate_QTrue", st)
            if ("B_Fixed_Verify_Repair", task.task_id) not in done_keys:
                st = _make_v2_state_from_c0(task, c0); rt.step(st, "Escalate", {"quarantine": False, "use_v1": True}, 104); _rec("B_Fixed_Verify_Repair", st)
            if ("B_Dynamic_Verifier_Rule", task.task_id) not in done_keys:
                st = _make_v2_state_from_c0(task, c0)
                if not st.candidates[0].v1.passed:
                    rt.step(st, "Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."}, 104)
                    if not st.candidates[-1].v1.passed:
                        rt.step(st, "Escalate", {"quarantine": True, "use_v1": True, "directive": "Previous repair still failed V1; re-solve cleanly."}, 107)
                _rec("B_Dynamic_Verifier_Rule", st)
            return out, ain, aout

        with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
            for rs, ain, aout in ex.map(_run_b, tasks):
                for r in rs:
                    _save(r)
                tin += ain; tout += aout
        if tin or tout:
            record_spend(f"formal_test_{split_name}_baselines", tin, tout, note=f"Formal test {split_name} 4 baselines")

    # 2. VG_S5_expanded_Dynamic (uses frozen S4_orig for Escalate arg synthesis)
    cost_map: dict[str, Any] = {}
    vg_mkey = "VG_S5_expanded_Dynamic"
    todo_vg = [t for t in tasks if (vg_mkey, t.task_id) not in done_keys]
    if todo_vg:
        holder.set_adapter("S4_orig")
        holder.eval()
        p_vg = Provider()
        ch = cm = 0
        og = p_vg.generate
        def _tr_vg(*args, **kwargs):
            nonlocal ch, cm
            resp = og(*args, **kwargs)
            if getattr(resp, "cache_hit", False) or getattr(resp, "cached", False): ch += 1
            else: cm += 1
            return resp
        p_vg.generate = _tr_vg
        rt = H4V2Runtime(provider=p_vg, max_steps=4)
        tin = tout = 0
        mt0 = time.time()
        print(f"[Test:{split_name}] Running {vg_mkey} on {len(todo_vg)} tasks...", flush=True)
        for c_start in range(0, len(todo_vg), 32):
            chunk = todo_vg[c_start : c_start + 32]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0, "sources": []} for t in chunk}
            for _ in range(3):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
                if not active: break
                pending = []
                for t in active:
                    st = states[t.task_id]
                    obs = rt.get_observation(st, "o3_o2_v1")
                    op, a, src, ctok = _decide_vg_s5(vg_bundle, holder, tok, st, obs, t.subdomain, static_only=False)
                    meta_t[t.task_id]["tot"] += 1; meta_t[t.task_id]["valid"] += 1; meta_t[t.task_id]["ctrl_tok"] += ctok; meta_t[t.task_id]["sources"].append(src)
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))
            for t in chunk:
                st = states[t.task_id]
                tin += st.api_in_tokens; tout += st.api_out_tokens
                mt = meta_t[t.task_id]
                rec = grade_episode_strict(vg_mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt["valid"], total_dec=mt["tot"], ctrl_tokens=mt["ctrl_tok"])
                rec["decision_sources"] = mt["sources"]
                _save(rec)
        if tin or tout:
            record_spend(f"formal_test_{split_name}_{vg_mkey}", tin, tout, note=f"Formal test {split_name} {vg_mkey}")
        cost_map[vg_mkey] = {"cache_hits": ch, "new_calls": cm, "in_tok": tin, "out_tok": tout, "est_rmb": round(estimate_cost_rmb(tin, tout), 4), "elapsed_min": round((time.time() - mt0) / 60, 2)}

    # 3. Frozen LLM Controllers: S4_06b_v2 (Dynamic & Static) + S5_B_gen_pref (Dynamic & Static)
    llm_specs = [
        ("S4_06b_v2_Dynamic", "S4_orig", False),
        ("S4_06b_v2_Static", "S4_orig", True),
        ("S5_B_gen_pref_Dynamic", "S5_B", False),
        ("S5_B_gen_pref_Static", "S5_B", True),
    ]
    for mkey, aname, is_st in llm_specs:
        todo = [t for t in tasks if (mkey, t.task_id) not in done_keys]
        if not todo:
            continue
        holder.set_adapter(aname)
        holder.eval()
        p_llm = Provider()
        ch = cm = 0
        og = p_llm.generate
        def _tr_llm(*args, **kwargs):
            nonlocal ch, cm
            resp = og(*args, **kwargs)
            if getattr(resp, "cache_hit", False) or getattr(resp, "cached", False): ch += 1
            else: cm += 1
            return resp
        p_llm.generate = _tr_llm
        rt = H4V2Runtime(provider=p_llm, max_steps=4)
        tin = tout = 0
        mt0 = time.time()
        print(f"[Test:{split_name}] Running {mkey} on {len(todo)} tasks (static={is_st})...", flush=True)
        for c_start in range(0, len(todo), 32):
            chunk = todo[c_start : c_start + 32]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}
            for _ in range(1 if is_st else 3):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
                if not active: break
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
                    if op is not None: meta_t[t.task_id]["valid"] += 1
                    else: op, a = "Commit", {"cid": select_best_h4_cid(st)}
                    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                        a = {"cid": select_best_h4_cid(st)}
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))
            for t in chunk:
                st = states[t.task_id]
                tin += st.api_in_tokens; tout += st.api_out_tokens
                mt = meta_t[t.task_id]
                _save(grade_episode_strict(mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt["valid"], total_dec=mt["tot"], ctrl_tokens=mt["ctrl_tok"]))
        if tin or tout:
            record_spend(f"formal_test_{split_name}_{mkey}", tin, tout, note=f"Formal test {split_name} {mkey}")
        cost_map[mkey] = {"cache_hits": ch, "new_calls": cm, "in_tok": tin, "out_tok": tout, "est_rmb": round(estimate_cost_rmb(tin, tout), 4), "elapsed_min": round((time.time() - mt0) / 60, 2)}

    # Summarize split
    by_m_list: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_m_tid: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in rows_all:
        by_m_list[r["method"]].append(r)
        by_m_tid[r["method"]][r["task_id"]] = r

    m_summary = {}
    for m, rs in sorted(by_m_list.items()):
        if len(rs) < len(tasks):
            continue
        s = summarize_strict_records(rs)
        m_summary[m] = {
            "summary": s,
            "ops_distribution": dict(collections.Counter(op for r in rs for op in r["ops_seq"])),
            "cost_and_cache": cost_map.get(m, {}),
            "vs_B_Fast": _paired_stats(by_m_tid[m], by_m_tid["B_Fast"]) if "B_Fast" in by_m_tid else None,
            "vs_B_Dynamic_Verifier_Rule": _paired_stats(by_m_tid[m], by_m_tid["B_Dynamic_Verifier_Rule"]) if "B_Dynamic_Verifier_Rule" in by_m_tid else None,
            "vs_S4_Dynamic": _paired_stats(by_m_tid[m], by_m_tid["S4_06b_v2_Dynamic"]) if "S4_06b_v2_Dynamic" in by_m_tid else None,
        }
    paired_special = {}
    if "S5_B_gen_pref_Dynamic" in by_m_tid and "S5_B_gen_pref_Static" in by_m_tid:
        paired_special["S5_B_Dynamic_vs_Static"] = _paired_stats(by_m_tid["S5_B_gen_pref_Dynamic"], by_m_tid["S5_B_gen_pref_Static"])
    if "S4_06b_v2_Dynamic" in by_m_tid and "S4_06b_v2_Static" in by_m_tid:
        paired_special["S4_Dynamic_vs_Static"] = _paired_stats(by_m_tid["S4_06b_v2_Dynamic"], by_m_tid["S4_06b_v2_Static"])
    if "S5_B_gen_pref_Dynamic" in by_m_tid and "VG_S5_expanded_Dynamic" in by_m_tid:
        paired_special["S5_B_vs_VG_S5"] = _paired_stats(by_m_tid["S5_B_gen_pref_Dynamic"], by_m_tid["VG_S5_expanded_Dynamic"])

    split_out = {"split": split_name, "n_tasks": len(tasks), "elapsed_min": round((time.time() - t0) / 60, 2), "methods": m_summary, "paired_special": paired_special}
    print(f"\n=== FORMAL TEST [{split_name}] ({len(tasks)} tasks) COMPLETE in {split_out['elapsed_min']}m ===", flush=True)
    for m, d in m_summary.items():
        s = d["summary"]
        print(f"  {m:28s} | {s['det_frac']} ({s['det_pass_rate']:.2%}) | Acq={s['cand_acquisition_frac']} Miss={s['acquired_but_missed_count']} Reg={s['regression_frac']} | Steps={s['avg_steps']} AddTok={s['avg_add_tokens']:.0f}", flush=True)
    return holder, split_out


def main() -> None:
    t0 = time.time()
    assert_frozen_manifest_integrity()
    with (MODEL_DIR / "vg_s5_expanded.pkl").open("rb") as f:
        vg_bundle = pickle.load(f)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    holder = PeftModel.from_pretrained(base, str(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"), adapter_name="S4_orig")
    holder.load_adapter(str(MODEL_DIR / "S5_B_gen_pref" / "final"), adapter_name="S5_B")

    all_splits_out = {}
    for sp in ("general_test", "orch_test", "planning_ood", "legacy_test90"):
        holder, sp_res = _eval_split(sp, base, holder, tok, vg_bundle)
        all_splits_out[sp] = sp_res
        # Persist incrementally after each split!
        (TEST_DIR / "formal_test_all4_summary.json").write_text(json.dumps({"schema_version": "s5_formal_test_all4_v1", "total_elapsed_min": round((time.time() - t0) / 60, 2), "splits": all_splits_out}, ensure_ascii=False, indent=2), encoding="utf-8")

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    # Write formal_test_final_report.md
    md_parts = ["# Formal Test Final Report (All 4 Frozen Test Splits)\n"]
    for sp in ("general_test", "orch_test", "planning_ood", "legacy_test90"):
        sp_d = all_splits_out[sp]
        md_parts.append(f"## {sp} (`n = {sp_d['n_tasks']}`)\n")
        md_parts.append("| Method | Pass@1 | Acq / Miss | Rescue | Regress | Avg Steps | Avg Add Tok | vs S4 Dyn (W/L, p) | vs Rule (W/L, p) |")
        md_parts.append("|---|---:|---:|---:|---:|---:|---:|---|---|")
        for m, d in sp_d["methods"].items():
            s = d["summary"]
            vs4 = d["vs_S4_Dynamic"] or {}
            vr = d["vs_B_Dynamic_Verifier_Rule"] or {}
            md_parts.append(
                f"| `{m}` | **{s['det_frac']}** ({s['det_pass_rate']:.2%}) | {s['cand_acquisition_frac']} / {s['acquired_but_missed_count']} | "
                f"{s['rescue_frac']} | {s['regression_frac']} | {s['avg_steps']:.2f} | {s['avg_add_tokens']:.0f} | "
                f"{vs4.get('wins','-')}/{vs4.get('losses','-')} (p={vs4.get('mcnemar_exact_two_sided_p','-')}) | "
                f"{vr.get('wins','-')}/{vr.get('losses','-')} (p={vr.get('mcnemar_exact_two_sided_p','-')}) |"
            )
        md_parts.append(f"\nPaired Dynamic vs Static / Head-to-Head: `{json.dumps(sp_d['paired_special'])}`\n")
    (TEST_DIR / "formal_test_final_report.md").write_text("\n".join(md_parts), encoding="utf-8")
    print(f"\n[FormalTest] ALL 4 SPLITS COMPLETE in {(time.time()-t0)/60:.1f}m!")


if __name__ == "__main__":
    main()
