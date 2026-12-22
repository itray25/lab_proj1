"""P4: Global Bias vs State-Conditioned Learning Probe (S4, RL_G036, RL_G150, D1, D2, D3).

Evaluates all 6 checkpoints on:
  - Probe Set A: Original 18 fixed states from p12_collapse_forensic_probe.py (Logic/Math/Code x Init/Mid)
  - Probe Set B: Train-internal Fold-0 held-out mid states (72 states) + all 34 Tier-B differentiated mid states
                 (strictly tagged is_heldout_fold0=True/False) + Fold-0 initial_c0 Commit-anchor states (36 states).

Computes:
  - d_theta(s) = log[pi_theta(Escalate | s) / pi_theta(Merge | s)]
  - Delta_d(s) = d_theta(s) - d_S4(s)
  - P4.1 Energy & Variance Decomposition: Global Constant Bias b vs Domain Offset b_sd vs State-Conditioned Residual
  - P4.2 Conditional Alignment: corr(Delta_d, Delta_Q), probability shifts on E>M vs M>E states,
         within-domain discrimination, Commit retention, and KL/entropy vs S4.

ZERO new Worker API calls. ZERO Test access.

Outputs under d:/dasanshang/proj/vnext_h4_v2/state_value_learning/:
  - conditional_policy_probe_results.json
  - global_bias_vs_state_conditioned_learning.md
"""
from __future__ import annotations

import collections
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
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import H4V2_ROOT, H4V2_SFT_DIR, H4V2_STATES_DIR, MODEL_06B_DIR
from vnext_h4_v2.p12_collapse_forensic_probe import FULL_ACTIONS, build_fixed_probe_states

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"
CKPT_ROOT = SVL_DIR / "checkpoints"
RL_DIR = H4V2_ROOT / "rl_runs" / "RL_0.6B_G4_150g_seed42"


def _entropy_bits(probs: dict[str, float]) -> float:
    return round(float(-sum(p * math.log2(p) for p in probs.values() if p > 1e-12)), 4)


def _kl_bits(p: dict[str, float], q: dict[str, float]) -> float:
    return round(float(sum(p[k] * math.log2(max(p[k], 1e-12) / max(q[k], 1e-12)) for k in p if p[k] > 1e-12)), 4)


def _score_suffixes(model: Any, tok: Any, prompt_ids: list[int], items: list[tuple[str, str]]) -> tuple[dict[str, float], dict[str, float]]:
    """Exact suffix log-probs using prompt KV-cache (1 prompt forward pass instead of 6 -> 6x faster, exact math)."""
    raw_lps = {}
    with torch.no_grad():
        p_inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        p_out = model(input_ids=p_inp, use_cache=True)
        pkv_base = p_out.past_key_values
        first_lp = F.log_softmax(p_out.logits[0, -1, :].float(), dim=-1)
        for k, suf in items:
            s_ids = tok.encode(suf, add_special_tokens=False)
            lp = float(first_lp[s_ids[0]].item())
            if len(s_ids) > 1:
                # Clone/crop cache safely via copy.deepcopy only if needed; for DynamicCache, score short suffix directly
                import copy as _copy
                pkv = _copy.deepcopy(pkv_base)
                s_inp = torch.tensor([s_ids[:-1]], dtype=torch.long, device="cuda")
                s_out = model(input_ids=s_inp, past_key_values=pkv, use_cache=False)
                sub_lp = F.log_softmax(s_out.logits[0, :, :].float(), dim=-1)
                for j, tid in enumerate(s_ids[1:]):
                    lp += float(sub_lp[j, tid].item())
                del pkv, s_inp, s_out, sub_lp
            raw_lps[k] = lp
        del p_inp, p_out, pkv_base, first_lp
    mx = max(raw_lps.values())
    exps = {k: math.exp(v - mx) for k, v in raw_lps.items()}
    Z = sum(exps.values())
    probs = {k: round(e / Z, 6) for k, e in exps.items()}
    return probs, raw_lps


def _decompose_delta_d(records: list[dict[str, Any]]) -> dict[str, Any]:
    """P4.1 Decomposition of Delta_d(s) = d_theta(s) - d_S4(s)."""
    if not records:
        return {}
    dd = np.array([r["delta_d"] for r in records], dtype=float)
    sds = np.array([r["subdomain"] for r in records])
    dq = np.array([r["delta_q"] for r in records], dtype=float)

    b_global = float(dd.mean())
    tot_energy = float(np.mean(dd ** 2))
    var_tot = float(np.var(dd))
    global_energy_share = float((b_global ** 2) / tot_energy) if tot_energy > 1e-12 else 0.0

    # Domain-level offsets
    sd_means = {sd: float(dd[sds == sd].mean()) for sd in np.unique(sds)}
    pred_sd = np.array([sd_means[sd] for sd in sds], dtype=float)
    resid_sd = dd - pred_sd
    var_resid_sd = float(np.var(resid_sd))
    domain_energy_share = float(np.mean(pred_sd ** 2) / tot_energy) if tot_energy > 1e-12 else 0.0
    domain_r2_around_mean = float(1.0 - var_resid_sd / var_tot) if var_tot > 1e-12 else 0.0

    # Correlation with empirical Delta_Q (total and after removing domain offset!)
    has_dq = np.isfinite(dq) and (np.std(dq) > 1e-8) if isinstance(dq, float) else (np.all(np.isfinite(dq)) and np.std(dq) > 1e-8)
    corr_total = round(float(np.corrcoef(dd, dq)[0, 1]), 4) if (has_dq and np.std(dd) > 1e-8) else 0.0
    corr_within_domain = round(float(np.corrcoef(resid_sd, dq)[0, 1]), 4) if (has_dq and np.std(resid_sd) > 1e-8) else 0.0

    return {
        "n_states": int(len(records)),
        "global_bias_b": round(b_global, 4),
        "std_delta_d": round(float(np.std(dd)), 4),
        "total_shift_rms": round(math.sqrt(tot_energy), 4),
        "global_constant_energy_share": round(global_energy_share, 4),
        "domain_offset_energy_share": round(domain_energy_share, 4),
        "state_residual_energy_share": round(max(0.0, 1.0 - domain_energy_share), 4),
        "domain_r2_of_variance": round(domain_r2_around_mean, 4),
        "by_subdomain_mean_delta_d": {sd: round(v, 4) for sd, v in sorted(sd_means.items())},
        "corr_delta_d_with_delta_q": corr_total,
        "corr_within_domain_resid_with_delta_q": corr_within_domain,
    }


def main() -> None:
    t0 = time.time()
    split_meta = json.loads((SVL_DIR / "internal_split_180tasks.json").read_text(encoding="utf-8"))
    tid_to_fold = split_meta["tid_to_fold"]
    val_fold = int(split_meta["fixed_internal_val_fold"])

    branch_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Probe Set A: Original 18 fixed probes (Logic/Math/Code x Init/Mid)
    probes_18 = build_fixed_probe_states()
    for p in probes_18:
        p["probe_group"] = "orig18"
        p["delta_q"] = np.nan
        p["em_label"] = "unknown_val_probe"
        p["is_heldout_fold0"] = True

    # Probe Set B: Fold-0 held-out mid states (72) + any remaining Tier-B differentiated mid states from Folds 1-4
    probes_mid = []
    seen_ids = set()
    for r in branch_rows:
        if r["stage"] not in ("mid_post_decompose", "mid_post_fork"):
            continue
        is_f0 = tid_to_fold[r["task_id"]] == val_fold
        qe = r["action_outcomes"]["Escalate_QTrue"]["passed"]
        qm = r["action_outcomes"]["Merge"]["passed"]
        dq = float(qe - qm)
        if not is_f0 and dq == 0.0:
            continue
        lbl = "E_gt_M" if dq > 0 else ("M_gt_E" if dq < 0 else ("Tie_P" if qe == 1 else "Tie_F"))
        probes_mid.append({
            "id": r["state_id"],
            "probe_group": "mid_tierB",
            "subdomain": r["subdomain"],
            "stage": r["stage"],
            "obs": r["obs_o3_o2_v1"],
            "delta_q": dq,
            "em_label": lbl,
            "is_heldout_fold0": is_f0,
            "c0_passed": int(r["c0_passed"]),
        })
        seen_ids.add(r["state_id"])

    # Probe Set C: Fold-0 initial_c0 states (36) for Commit retention check
    probes_init = []
    for r in branch_rows:
        if r["stage"] == "initial_c0" and tid_to_fold[r["task_id"]] == val_fold:
            v1s = r["obs_o3_o2_v1"].get("V1_deterministic", [])
            v1p = int(bool(v1s[-1].get("passed", False))) if v1s else 0
            probes_init.append({
                "id": r["state_id"],
                "probe_group": "fold0_init",
                "subdomain": r["subdomain"],
                "stage": "initial_c0",
                "obs": r["obs_o3_o2_v1"],
                "delta_q": np.nan,
                "em_label": f"c0pass={r['c0_passed']}_v1={v1p}",
                "is_heldout_fold0": True,
                "c0_passed": int(r["c0_passed"]),
                "v1_passed": v1p,
            })

    all_probes = probes_18 + probes_mid + probes_init
    print(f"[P4] Total probes: {len(all_probes)} (orig18={len(probes_18)}, mid_tierB={len(probes_mid)}, fold0_init={len(probes_init)})", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    ckpts = [
        ("D0_S4_orig", H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"),
        ("RL_G036", RL_DIR / "step_0036"),
        ("RL_G150", RL_DIR / "step_0150"),
        ("D1_sft_cont", CKPT_ROOT / "D1_sft_cont"),
        ("D2_pref_only", CKPT_ROOT / "D2_pref_only"),
        ("D3_sft_replay_pref", CKPT_ROOT / "D3_sft_replay_pref"),
    ]
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]

    # Pre-encode prompts once
    prompt_ids_map = {p["id"]: tok.encode(format_h4_prompt(tok, p["obs"]), add_special_tokens=False) for p in all_probes}

    per_ckpt: dict[str, dict[str, Any]] = {}
    holder = None
    for cname, cpath in ckpts:
        ct0 = time.time()
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(cpath), adapter_name=cname)
        else:
            holder.load_adapter(str(cpath), adapter_name=cname)
        holder.set_adapter(cname)
        holder.eval()

        st_map = {}
        for pr in all_probes:
            p_ids = prompt_ids_map[pr["id"]]
            p_ops, raw_lps = _score_suffixes(holder, tok, p_ids, op_items)
            d_em = float(raw_lps["Escalate"] - raw_lps["Merge"])
            st_map[pr["id"]] = {
                "probe_group": pr["probe_group"],
                "subdomain": pr["subdomain"],
                "stage": pr["stage"],
                "is_heldout_fold0": pr["is_heldout_fold0"],
                "em_label": pr["em_label"],
                "delta_q": None if (isinstance(pr["delta_q"], float) and math.isnan(pr["delta_q"])) else pr["delta_q"],
                "op_probs": p_ops,
                "d_em_logit": round(d_em, 5),
                "entropy_bits": _entropy_bits(p_ops),
                "greedy_op": max(p_ops.items(), key=lambda kv: kv[1])[0],
            }
        per_ckpt[cname] = st_map
        print(f"  [P4] Probed {cname} on {len(all_probes)} states in {time.time()-ct0:.1f}s", flush=True)

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    # Compute Delta_d(s), P4.1 decomposition, and P4.2 conditional alignment vs D0_S4_orig
    s4_ref = per_ckpt["D0_S4_orig"]
    analysis: dict[str, Any] = {}
    for cname, st_map in per_ckpt.items():
        # Orig18 decomposition
        o18_recs = []
        mid_f0_recs = []
        mid_diff_all_recs = []
        mid_diff_f0_recs = []
        init_f0_recs = []

        for pr in all_probes:
            pid = pr["id"]
            cur = st_map[pid]
            ref = s4_ref[pid]
            dd = cur["d_em_logit"] - ref["d_em_logit"]
            kl = _kl_bits(cur["op_probs"], ref["op_probs"])
            rec = {
                "id": pid,
                "subdomain": pr["subdomain"],
                "stage": pr["stage"],
                "em_label": pr["em_label"],
                "delta_q": pr["delta_q"] if not (isinstance(pr["delta_q"], float) and math.isnan(pr["delta_q"])) else np.nan,
                "d_em": cur["d_em_logit"],
                "delta_d": dd,
                "p_E": cur["op_probs"]["Escalate"],
                "p_M": cur["op_probs"]["Merge"],
                "p_C": cur["op_probs"]["Commit"],
                "d_p_E": cur["op_probs"]["Escalate"] - ref["op_probs"]["Escalate"],
                "d_p_M": cur["op_probs"]["Merge"] - ref["op_probs"]["Merge"],
                "d_p_C": cur["op_probs"]["Commit"] - ref["op_probs"]["Commit"],
                "kl": kl,
                "entropy": cur["entropy_bits"],
                "greedy_op": cur["greedy_op"],
            }
            if pr["probe_group"] == "orig18":
                o18_recs.append(rec)
            elif pr["probe_group"] == "mid_tierB":
                if pr["is_heldout_fold0"]:
                    mid_f0_recs.append(rec)
                    if pr["em_label"] in ("E_gt_M", "M_gt_E"):
                        mid_diff_f0_recs.append(rec)
                if pr["em_label"] in ("E_gt_M", "M_gt_E"):
                    mid_diff_all_recs.append(rec)
            elif pr["probe_group"] == "fold0_init":
                rec["c0_passed"] = pr["c0_passed"]
                rec["v1_passed"] = pr["v1_passed"]
                init_f0_recs.append(rec)

        def _shift_by_label(recs: list[dict[str, Any]]) -> dict[str, Any]:
            out_l = {}
            for lbl in ("E_gt_M", "M_gt_E", "Tie_P", "Tie_F"):
                sub = [r for r in recs if r["em_label"] == lbl]
                if not sub:
                    continue
                out_l[lbl] = {
                    "n": len(sub),
                    "mean_d_em": round(float(np.mean([r["d_em"] for r in sub])), 4),
                    "mean_delta_d": round(float(np.mean([r["delta_d"] for r in sub])), 4),
                    "mean_p_E": round(float(np.mean([r["p_E"] for r in sub])), 4),
                    "mean_p_M": round(float(np.mean([r["p_M"] for r in sub])), 4),
                    "mean_d_p_E": round(float(np.mean([r["d_p_E"] for r in sub])), 4),
                    "mean_d_p_M": round(float(np.mean([r["d_p_M"] for r in sub])), 4),
                }
            return out_l

        # Within-domain code_gen E>M vs M>E check (all 10 diff states in code_gen)
        cg_e = [r["delta_d"] for r in mid_diff_all_recs if r["subdomain"] == "code_gen" and r["em_label"] == "E_gt_M"]
        cg_m = [r["delta_d"] for r in mid_diff_all_recs if r["subdomain"] == "code_gen" and r["em_label"] == "M_gt_E"]

        # Commit retention on Fold-0 initial_c0
        c0_pass_recs = [r for r in init_f0_recs if r["c0_passed"] == 1]
        v1_fail_recs = [r for r in init_f0_recs if r["v1_passed"] == 0]

        analysis[cname] = {
            "orig18_decomposition": _decompose_delta_d(o18_recs),
            "orig18_mean_kl_bits": round(float(np.mean([r["kl"] for r in o18_recs])), 4),
            "orig18_mean_entropy_bits": round(float(np.mean([r["entropy"] for r in o18_recs])), 4),
            "fold0_mid72_decomposition": _decompose_delta_d(mid_f0_recs),
            "fold0_mid72_by_label": _shift_by_label(mid_f0_recs),
            "all34_diff_mid_decomposition": _decompose_delta_d(mid_diff_all_recs),
            "all34_diff_mid_by_label": _shift_by_label(mid_diff_all_recs),
            "fold0_diff_mid_by_label": _shift_by_label(mid_diff_f0_recs),
            "within_domain_codegen_delta_d": {
                "n_E_gt_M": len(cg_e),
                "mean_delta_d_E_gt_M": round(float(np.mean(cg_e)), 4) if cg_e else 0.0,
                "n_M_gt_E": len(cg_m),
                "mean_delta_d_M_gt_E": round(float(np.mean(cg_m)), 4) if cg_m else 0.0,
                "separation_E_minus_M": round(float(np.mean(cg_e) - np.mean(cg_m)), 4) if (cg_e and cg_m) else 0.0,
            },
            "fold0_init_commit_retention": {
                "c0_pass_n": len(c0_pass_recs),
                "c0_pass_mean_P_Commit": round(float(np.mean([r["p_C"] for r in c0_pass_recs])), 4),
                "c0_pass_greedy_Commit_rate": round(float(np.mean([r["greedy_op"] == "Commit" for r in c0_pass_recs])), 4),
                "v1_fail_n": len(v1_fail_recs),
                "v1_fail_mean_P_Commit": round(float(np.mean([r["p_C"] for r in v1_fail_recs])), 4),
                "v1_fail_mean_P_Escalate": round(float(np.mean([r["p_E"] for r in v1_fail_recs])), 4),
            },
        }

    out = {
        "schema_version": "svl_conditional_policy_probe_results_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "probe_counts": {"orig18": len(probes_18), "mid_tierB": len(probes_mid), "fold0_init": len(probes_init)},
        "summary_by_checkpoint": analysis,
    }
    (SVL_DIR / "conditional_policy_probe_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write global_bias_vs_state_conditioned_learning.md
    rows_o18 = []
    rows_f0 = []
    rows_34 = []
    for cname in ("D0_S4_orig", "RL_G036", "RL_G150", "D1_sft_cont", "D2_pref_only", "D3_sft_replay_pref"):
        a = analysis[cname]
        o = a["orig18_decomposition"]
        f0 = a["fold0_mid72_decomposition"]
        a34 = a["all34_diff_mid_decomposition"]
        l34 = a["all34_diff_mid_by_label"]
        lf0 = a["fold0_mid72_by_label"]
        cg = a["within_domain_codegen_delta_d"]
        cr = a["fold0_init_commit_retention"]

        rows_o18.append(
            f"| `{cname}` | {o['global_bias_b']:+.3f} | {o['std_delta_d']:.3f} | {o['global_constant_energy_share']:.1%} | "
            f"{o['domain_offset_energy_share']:.1%} | {o['state_residual_energy_share']:.1%} | {a['orig18_mean_kl_bits']:.3f} | {a['orig18_mean_entropy_bits']:.3f} |"
        )
        rows_f0.append(
            f"| `{cname}` | {f0['global_bias_b']:+.3f} | {f0['global_constant_energy_share']:.1%} | {f0['corr_delta_d_with_delta_q']:+.3f} | "
            f"{f0['corr_within_domain_resid_with_delta_q']:+.3f} | {lf0.get('E_gt_M',{}).get('mean_delta_d',0):+.3f} | "
            f"{lf0.get('M_gt_E',{}).get('mean_delta_d',0):+.3f} | {cr['c0_pass_mean_P_Commit']:.3f} |"
        )
        rows_34.append(
            f"| `{cname}` | {a34['global_bias_b']:+.3f} | {a34['corr_delta_d_with_delta_q']:+.3f} | "
            f"{l34.get('E_gt_M',{}).get('mean_delta_d',0):+.3f} | {l34.get('M_gt_E',{}).get('mean_delta_d',0):+.3f} | "
            f"{cg['mean_delta_d_E_gt_M']:+.3f} vs {cg['mean_delta_d_M_gt_E']:+.3f} (sep={cg['separation_E_minus_M']:+.3f}) |"
        )

    md = f"""# P4: Global Bias vs State-Conditioned Learning Probe Report

Metric: $d_\\theta(s) = \\log \\frac{{\\pi_\\theta(\\text{{Escalate}} \\mid s)}}{{\\pi_\\theta(\\text{{Merge}} \\mid s)}}$ and $\\Delta d(s) = d_\\theta(s) - d_{{\\text{{S4}}}}(s)$.

## 1. P4.1 Global Bias Decomposition on Original 18 Fixed Probes (Logic / Math / Code × Init / Mid)

| Checkpoint | Global Bias $b$ | $\\text{{Std}}(\\Delta d)$ | Global Constant Energy Share | Domain Offset Energy Share | State Residual Share | Mean KL vs S4 (bits) | Mean Entropy (bits) |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows_o18)}

## 2. P4.2 Held-Out Unseen Fold-0 Mid States (`n=72`, Strictly Unseen in P3) + Commit Retention

| Checkpoint | Global Bias $b$ | Global Const Energy | $\\text{{corr}}(\\Delta d, \\Delta Q)$ | Within-Domain $\\text{{corr}}(\\epsilon, \\Delta Q)$ | $\\overline{{\\Delta d}}$ on `E>M` | $\\overline{{\\Delta d}}$ on `M>E` | `c0_pass` $P(\\text{{Commit}})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows_f0)}

## 3. All 34 Strict Tier-B Differentiated Mid States (28 `E>M`, 6 `M>E`; Includes Train Folds for Capacity Check)

| Checkpoint | Global Bias $b$ | $\\text{{corr}}(\\Delta d, \\Delta Q)$ | $\\overline{{\\Delta d}}$ on `E>M` (28) | $\\overline{{\\Delta d}}$ on `M>E` (6) | Within-Domain `code_gen` `E>M` vs `M>E` |
|---|---:|---:|---:|---:|---|
{chr(10).join(rows_34)}

## 4. Subdomain Mean $\\Delta d(s)$ on Original 18 Fixed Probes (Checking Cross-Domain Collapse vs Selectivity)
```json
{json.dumps({k: analysis[k]['orig18_decomposition']['by_subdomain_mean_delta_d'] for k in analysis}, indent=2)}
```
"""
    (SVL_DIR / "global_bias_vs_state_conditioned_learning.md").write_text(md, encoding="utf-8")

    print(f"\n[P4] Completed in {time.time()-t0:.1f}s (ZERO API calls).")
    for cname in ("D0_S4_orig", "RL_G036", "RL_G150", "D1_sft_cont", "D2_pref_only", "D3_sft_replay_pref"):
        a = analysis[cname]
        o = a["orig18_decomposition"]
        f0 = a["fold0_mid72_decomposition"]
        a34 = a["all34_diff_mid_decomposition"]
        print(f"  {cname:20s} | Orig18: b={o['global_bias_b']:+.2f} globE={o['global_constant_energy_share']:.1%} KL={a['orig18_mean_kl_bits']:.3f} | Fold0-72: corr={f0['corr_delta_d_with_delta_q']:+.3f} wd_corr={f0['corr_within_domain_resid_with_delta_q']:+.3f} | All34: corr={a34['corr_delta_d_with_delta_q']:+.3f}")


if __name__ == "__main__":
    main()
