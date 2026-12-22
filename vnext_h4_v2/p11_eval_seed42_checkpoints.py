"""Phase 11 (v2): Priority Evaluation of RL_0.6B_G4_150g_seed42 Checkpoints on Val230
+ 23-Contrast-Group Forensic Audit + Fixed-State Policy Probability Shift Probe.
STRICTLY ZERO Test touch, ZERO new RL training, ZERO auto-resume.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gc
import json
import math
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
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import ALL_H4_OPS, select_best_h4_cid
from vnext_h4.task_loader import load_h4_split
from vnext_h4_v2 import H4V2_AUDIT_DIR, H4V2_DATA_DIR, H4V2_EVAL_DIR, H4V2_ROOT, H4V2_SFT_DIR, MODEL_06B_DIR
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, VAL_EVAL_V2, _make_v2_state_from_c0
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

RL_DIR = H4V2_ROOT / "rl_runs" / "RL_0.6B_G4_150g_seed42"
RL_EVAL_JSONL = H4V2_EVAL_DIR / "val230_rl_seed42_eval_v2.jsonl"


def eval_checkpoints(ckpt_list: list[tuple[str, Path]]) -> dict[str, Any]:
    val_tasks = load_h4_split("val")
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    done_keys: set[tuple[str, str]] = set()
    all_rows: list[dict[str, Any]] = []
    if RL_EVAL_JSONL.exists():
        for l in RL_EVAL_JSONL.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                all_rows.append(o)

    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=4)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    holder = None
    tot_in = tot_out = 0
    t0 = time.time()

    for mkey, ckpt in ckpt_list:
        if not (ckpt / "adapter_config.json").exists():
            print(f"[WARN] Missing checkpoint {ckpt}", flush=True)
            continue
        todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
        if not todo:
            print(f"[P11:{mkey}] Already evaluated 230/230.", flush=True)
            continue
        aname = mkey.replace(".", "_")
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(ckpt), adapter_name=aname)
        else:
            holder.load_adapter(str(ckpt), adapter_name=aname)
        holder.set_adapter(aname)
        holder.eval()
        print(f"[P11:{mkey}] Evaluating {len(todo)} Val230 tasks (12-thread step-batched API)...", flush=True)

        for c_start in range(0, len(todo), 32):
            chunk = todo[c_start : c_start + 32]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}
            for _ in range(3):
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
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))

            for t in chunk:
                st = states[t.task_id]
                tot_in += st.api_in_tokens; tot_out += st.api_out_tokens
                mt_i = meta_t[t.task_id]
                rec = grade_episode_strict(
                    mkey, t, c0_map[t.task_id]["hidden_passed"], st,
                    valid_steps=mt_i["valid"], total_dec=mt_i["tot"], ctrl_tokens=mt_i["ctrl_tok"],
                )
                with RL_EVAL_JSONL.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_rows.append(rec)
                done_keys.add((mkey, t.task_id))
            print(f"  [{mkey}] {min(c_start + 32, len(todo))}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()
    if tot_in or tot_out:
        record_spend("h4v2_p11_seed42_ckpt_eval", tot_in, tot_out, note="Priority Val230 eval of RL seed42 checkpoints")

    # Build paired report against S4_06b_v2 (SFT init) and B_Dynamic_Verifier_Rule
    base_rows = [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_m_tid: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    by_m_list: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in base_rows + all_rows:
        by_m_tid[r["method"]][r["task_id"]] = r
        by_m_list[r["method"]].append(r)

    sft_map = by_m_tid["L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2"]
    rule_map = by_m_tid["B_Dynamic_Verifier_Rule"]

    report = {}
    for mkey, _ in ckpt_list:
        if mkey not in by_m_list or len(by_m_list[mkey]) < 230:
            continue
        rs = by_m_list[mkey]
        s = summarize_strict_records(rs)
        ops_dist = collections.Counter(op for r in rs for op in r["ops_seq"])
        logic_merge3 = sum(1 for r in rs if r["subdomain"] == "logic_csp" and r["ops_seq"] == ["Merge", "Merge", "Merge"])
        logic_esc = sum(1 for r in rs if r["subdomain"] == "logic_csp" and "Escalate" in r["ops_seq"])
        report[mkey] = {
            "summary": s,
            "vs_sft_init": _paired_stats(by_m_tid[mkey], sft_map),
            "vs_dynamic_rule": _paired_stats(by_m_tid[mkey], rule_map),
            "ops_distribution": dict(ops_dist),
            "logic_merge3_count": logic_merge3,
            "logic_uses_escalate_count": logic_esc,
        }
    return report


def audit_23_contrast_groups_and_policy_shift() -> dict[str, Any]:
    """Zero-API audit of all 23 contrast RL groups + fixed-state action probability shift (SFT vs G36/G75/G120/G150)."""
    log_rows = [json.loads(l) for l in (RL_DIR / "rl_train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    curr = json.loads((H4V2_DATA_DIR / "rl_curriculum_v2.json").read_text(encoding="utf-8"))
    strata_sets = {k: set(v) for k, v in curr["strata_task_ids"].items()}

    contrast_rows = [r for r in log_rows if r.get("updated")]
    by_stratum = collections.Counter()
    by_sd = collections.Counter()
    for r in contrast_rows:
        tid = r["task_id"]
        st_name = "fresh_unprofiled_train"
        for k, s in strata_sets.items():
            if tid in s:
                st_name = k
                break
        by_stratum[st_name] += 1
        by_sd[r["subdomain"]] += 1

    # Fixed-state probability shift probe on 12 representative Val states (incl. the 5 logic_csp Merge3 cases!)
    val_rows = [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    val_tasks = {t.task_id: t for t in load_h4_split("val")}
    rt = H4V2Runtime(provider=None, max_steps=4)

    probe_tids = [
        "lgp-test-4x6-32", "lgp-test-5x4-18", "lgp-test-5x6-23", "lgp-test-6x3-2", "lgp-test-6x5-3",
        "lcb_3032", "lcb_3765", "omni_1968", "omni_775",
    ]
    probe_obs = []
    for tid in probe_tids:
        if tid in val_tasks and tid in c0_map:
            st = _make_v2_state_from_c0(val_tasks[tid], c0_map[tid])
            probe_obs.append((tid, val_tasks[tid].subdomain, rt.get_observation(st, "o3_o2_v1")))

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    ckpt_map = [
        ("SFT_06b_v2", H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2/final"),
        ("RL_G036", RL_DIR / "step_0036"),
        ("RL_G075", RL_DIR / "step_0075"),
        ("RL_G120", RL_DIR / "step_0120"),
        ("RL_G150", RL_DIR / "step_0150"),
    ]
    prob_shift = {}
    holder = None
    for cname, cpath in ckpt_map:
        if not (cpath / "adapter_config.json").exists():
            continue
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(cpath), adapter_name=cname)
        else:
            holder.load_adapter(str(cpath), adapter_name=cname)
        holder.set_adapter(cname)
        holder.eval()

        op_means = collections.defaultdict(list)
        logic_means = collections.defaultdict(list)
        for tid, sd, obs in probe_obs:
            p_ids = tok.encode(format_h4_prompt(tok, obs), add_special_tokens=False)
            lps = []
            for op in ALL_H4_OPS:
                s_ids = tok.encode(f'{{"op": "{op}"', add_special_tokens=False)
                inp = torch.tensor([p_ids + s_ids], dtype=torch.long, device="cuda")
                with torch.no_grad():
                    out = holder(input_ids=inp, use_cache=False)
                    sub_lp = F.log_softmax(out.logits[0, len(p_ids) - 1 : len(p_ids) + len(s_ids) - 1, :].float(), dim=-1)
                    lp = sum(float(sub_lp[j, t_id].item()) for j, t_id in enumerate(s_ids))
                lps.append(lp)
                del inp, out, sub_lp
            mx = max(lps)
            exps = [math.exp(x - mx) for x in lps]
            Z = sum(exps)
            for op, e in zip(ALL_H4_OPS, exps):
                p = e / Z
                op_means[op].append(p)
                if sd == "logic_csp":
                    logic_means[op].append(p)
        prob_shift[cname] = {
            "all9_mean_probs": {op: round(float(np.mean(op_means[op])), 4) for op in ALL_H4_OPS},
            "logic5_merge3_cases_mean_probs": {op: round(float(np.mean(logic_means[op])), 4) for op in ALL_H4_OPS},
        }
    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "total_groups": len(log_rows),
        "total_contrast_updates": len(contrast_rows),
        "contrast_by_curriculum_stratum": dict(by_stratum),
        "contrast_by_subdomain": dict(by_sd),
        "fixed_state_policy_prob_shift": prob_shift,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["g150", "all"], default="g150")
    args = parser.parse_args()

    if args.mode == "g150":
        rep = eval_checkpoints([("RL_0.6B_G4_s42_g150", RL_DIR / "step_0150")])
        (H4V2_AUDIT_DIR / "rl_seed42_g150_priority.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== PRIORITY G150 VAL230 RESULT ===")
        print(json.dumps(rep, indent=2))
    else:
        ckpts = [
            ("RL_0.6B_G4_s42_g036", RL_DIR / "step_0036"),
            ("RL_0.6B_G4_s42_g075", RL_DIR / "step_0075"),
            ("RL_0.6B_G4_s42_g120", RL_DIR / "step_0120"),
            ("RL_0.6B_G4_s42_g150", RL_DIR / "step_0150"),
        ]
        rep = eval_checkpoints(ckpts)
        forensic = audit_23_contrast_groups_and_policy_shift()
        full = {"checkpoints_val230": rep, "forensic_23_updates_and_prob_shift": forensic}
        (H4V2_AUDIT_DIR / "rl_seed42_full_curve_and_forensic.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== FULL SEED42 CURVE & FORENSIC AUDIT ===")
        for m, v in rep.items():
            s = v["summary"]
            print(f"  {m:24s} | pass={s['det_pass_rate']:.3f} ({s['det_frac']}) vs_sft={v['vs_sft_init']['wins']}W/{v['vs_sft_init']['losses']}L ({v['vs_sft_init']['net_diff_pp']:+.2f}pp, p={v['vs_sft_init']['mcnemar_exact_two_sided_p']}) vs_rule={v['vs_dynamic_rule']['wins']}W/{v['vs_dynamic_rule']['losses']}L | logic_merge3={v['logic_merge3_count']} logic_esc={v['logic_uses_escalate_count']} tok={s['avg_total_tokens']:.0f}")
        print("\n=== FIXED-STATE POLICY PROB SHIFT ===")
        print(json.dumps(forensic["fixed_state_policy_prob_shift"], indent=2))


if __name__ == "__main__":
    main()
