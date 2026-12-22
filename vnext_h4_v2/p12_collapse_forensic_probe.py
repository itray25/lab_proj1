"""Phase 12 (v2): Zero-API Deep Forensic Probe of Action-Preference Collapse (Items 1-8).
Evaluates SFT, G36, G75, G120, G150 on identical fixed states across:
  - Logic / Math / Code x Initial (step=0) & Mid-episode (step=1 post-Merge / post-V1)
Computes:
  1. 6-op conditional probabilities P(op | s)
  2. Full action+key-arg probabilities: Commit(c0), Merge, Escalate(Q=True,V1=False), Escalate(Q=False,V1=True)
  3. Shannon policy entropy H(P) and exact KL divergence D_KL(P_RL || P_SFT)
  4. Greedy collapse vs full probability distribution collapse comparison
  5. Interval-level (0->36, 36->75, 75->120, 120->150) update decomposition by subdomain
  6. Code-level audit of missing KL/reference penalty, missing SFT replay, and uniform multi-step credit assignment

Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4_v2/audits/:
  - rl_collapse_forensic_probe.json
  - rl_seed42_collapse_diagnostic_report.md
"""
from __future__ import annotations

import collections
import copy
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
from vnext_h4.runtime_h4 import ALL_H4_OPS, H4Candidate
from vnext_h4.task_loader import load_h4_split
from vnext_h4.verifiers import V1VerificationResult
from vnext_h4_v2 import H4V2_AUDIT_DIR, H4V2_DATA_DIR, H4V2_EVAL_DIR, H4V2_ROOT, H4V2_SFT_DIR, MODEL_06B_DIR
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, VAL_EVAL_V2, _make_v2_state_from_c0
from vnext_h4_v2.runtime_v2 import H4V2Runtime

RL_DIR = H4V2_ROOT / "rl_runs" / "RL_0.6B_G4_150g_seed42"
RL_EVAL_JSONL = H4V2_EVAL_DIR / "val230_rl_seed42_eval_v2.jsonl"

FULL_ACTIONS = [
    ("Commit_c0", '{"op": "Commit", "args": {"cid": "c0"}}'),
    ("Merge", '{"op": "Merge", "args": {}}'),
    ("Escalate_QTrue", '{"op": "Escalate", "args": {"quarantine": true, "use_v1": false}}'),
    ("Escalate_V1Repair", '{"op": "Escalate", "args": {"quarantine": false, "use_v1": true}}'),
    ("Fork_k2", '{"op": "Fork", "args": {"k": 2}}'),
    ("Decompose", '{"op": "Decompose", "args": {}}'),
]


def _entropy_bits(probs: dict[str, float]) -> float:
    return round(float(-sum(p * math.log2(p) for p in probs.values() if p > 1e-12)), 4)


def _kl_bits(p: dict[str, float], q: dict[str, float]) -> float:
    return round(float(sum(p[k] * math.log2(max(p[k], 1e-12) / max(q[k], 1e-12)) for k in p if p[k] > 1e-12)), 4)


def _score_suffix_set(model: Any, tok: Any, prompt_ids: list[int], items: list[tuple[str, str]]) -> dict[str, float]:
    lps = []
    for _, suf in items:
        s_ids = tok.encode(suf, add_special_tokens=False)
        inp = torch.tensor([prompt_ids + s_ids], dtype=torch.long, device="cuda")
        with torch.no_grad():
            out = model(input_ids=inp, use_cache=False)
            sub_lp = F.log_softmax(out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(s_ids) - 1, :].float(), dim=-1)
            lp = sum(float(sub_lp[j, tid].item()) for j, tid in enumerate(s_ids))
        lps.append(lp)
        del inp, out, sub_lp
    mx = max(lps)
    exps = [math.exp(x - mx) for x in lps]
    Z = sum(exps)
    return {k: round(e / Z, 6) for (k, _), e in zip(items, exps)}


def build_fixed_probe_states() -> list[dict[str, Any]]:
    """Construct 18 fixed probe states: Logic(3) + Math(3) + Code(3) x [Initial step=0, Mid step=1 post-failed-Merge]."""
    val_tasks = {t.task_id: t for t in load_h4_split("val")}
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    rt = H4V2Runtime(provider=None, max_steps=4)

    tids_by_sd = {
        "logic_csp": ["lgp-test-4x6-32", "lgp-test-5x4-18", "lgp-test-6x5-3"],
        "math": ["omni_1968", "omni_3559", "omni_775"],
        "code_gen": ["lcb_3032", "lcb_3765", "lcb_abc386_d"],
    }
    probes = []
    for sd, tids in tids_by_sd.items():
        for tid in tids:
            if tid not in val_tasks or tid not in c0_map:
                continue
            st0 = _make_v2_state_from_c0(val_tasks[tid], c0_map[tid])
            probes.append({"id": f"{sd}__init__{tid}", "subdomain": sd, "stage": "initial", "obs": rt.get_observation(st0, "o3_o2_v1")})

            # Construct deterministic mid-episode state (step=1 after a failed Merge attempt with persistent V1 failure!)
            st1 = copy.deepcopy(st0)
            st1.step_idx = 1
            st1.ops_history.append({"step": 1, "op": "Merge", "args": {}})
            c0 = st1.candidates[0]
            st1.candidates.append(H4Candidate(
                cid="c1", raw_text=c0.raw_text, source_op="Merge",
                v1=V1VerificationResult(c0.v1.verifier_id, False, max(1, c0.v1.n_errors), c0.v1.error_categories, c0.v1.details, c0.v1.summary_text),
                o3=c0.o3, tokens=c0.tokens, finish_reason="stop",
            ))
            probes.append({"id": f"{sd}__mid_post_merge__{tid}", "subdomain": sd, "stage": "mid_post_merge", "obs": rt.get_observation(st1, "o3_o2_v1")})
    return probes


def main() -> None:
    t0 = time.time()
    probes = build_fixed_probe_states()
    print(f"[P12] Built {len(probes)} fixed probe states (Logic/Math/Code x initial/mid_post_merge)", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    ckpts = [
        ("SFT_06b_v2", H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2/final"),
        ("RL_G036", RL_DIR / "step_0036"),
        ("RL_G075", RL_DIR / "step_0075"),
        ("RL_G120", RL_DIR / "step_0120"),
        ("RL_G150", RL_DIR / "step_0150"),
    ]
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]

    per_ckpt_states: dict[str, dict[str, Any]] = {}
    holder = None
    for cname, cpath in ckpts:
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(cpath), adapter_name=cname)
        else:
            holder.load_adapter(str(cpath), adapter_name=cname)
        holder.set_adapter(cname)
        holder.eval()
        st_map = {}
        for pr in probes:
            p_ids = tok.encode(format_h4_prompt(tok, pr["obs"]), add_special_tokens=False)
            p_ops = _score_suffix_set(holder, tok, p_ids, op_items)
            p_full = _score_suffix_set(holder, tok, p_ids, FULL_ACTIONS)
            st_map[pr["id"]] = {
                "subdomain": pr["subdomain"],
                "stage": pr["stage"],
                "op_probs": p_ops,
                "full_action_probs": p_full,
                "entropy_bits": _entropy_bits(p_ops),
                "greedy_op": max(p_ops.items(), key=lambda kv: kv[1])[0],
            }
        per_ckpt_states[cname] = st_map

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate by (checkpoint, subdomain, stage) + compute KL vs SFT_06b_v2
    sft_ref = per_ckpt_states["SFT_06b_v2"]
    summary_grid: dict[str, Any] = {}
    for cname, st_map in per_ckpt_states.items():
        by_group: dict[str, Any] = {}
        for sd in ("logic_csp", "math", "code_gen"):
            for stage in ("initial", "mid_post_merge"):
                sub = [v for v in st_map.values() if v["subdomain"] == sd and v["stage"] == stage]
                sub_ids = [k for k, v in st_map.items() if v["subdomain"] == sd and v["stage"] == stage]
                kls = [_kl_bits(st_map[pid]["op_probs"], sft_ref[pid]["op_probs"]) for pid in sub_ids]
                by_group[f"{sd}__{stage}"] = {
                    "n": len(sub),
                    "P_Merge": round(float(np.mean([v["op_probs"]["Merge"] for v in sub])), 4),
                    "P_Escalate": round(float(np.mean([v["op_probs"]["Escalate"] for v in sub])), 4),
                    "P_Commit": round(float(np.mean([v["op_probs"]["Commit"] for v in sub])), 4),
                    "P_Escalate_V1Repair": round(float(np.mean([v["full_action_probs"]["Escalate_V1Repair"] for v in sub])), 4),
                    "P_Escalate_QTrue": round(float(np.mean([v["full_action_probs"]["Escalate_QTrue"] for v in sub])), 4),
                    "mean_entropy_bits": round(float(np.mean([v["entropy_bits"] for v in sub])), 4),
                    "mean_kl_vs_sft_bits": round(float(np.mean(kls)), 4),
                    "greedy_ops": dict(collections.Counter(v["greedy_op"] for v in sub)),
                }
        summary_grid[cname] = by_group

    # Audit 23 contrast updates by interval (0->36, 36->75, 75->120, 120->150) & subdomain
    logs = [json.loads(l) for l in (RL_DIR / "rl_train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    intervals = [("001_036", 1, 36), ("037_075", 37, 75), ("076_120", 76, 120), ("121_150", 121, 150)]
    interval_audit = {}
    for lbl, lo, hi in intervals:
        upds = [r for r in logs if lo <= r["group"] <= hi and r.get("updated")]
        interval_audit[lbl] = {
            "n_updates": len(upds),
            "by_subdomain": dict(collections.Counter(r["subdomain"] for r in upds)),
            "mean_param_delta_norm": round(float(np.mean([r["param_delta_norm"] for r in upds])), 5) if upds else 0.0,
            "tasks": [{"g": r["group"], "sd": r["subdomain"], "tid": r["task_id"], "passes": r["passes"], "d_norm": r["param_delta_norm"]} for r in upds],
        }

    # Load full longitudinal Val230 curve if available
    curve_path = H4V2_AUDIT_DIR / "rl_seed42_full_curve_and_forensic.json"
    curve_data = json.loads(curve_path.read_text(encoding="utf-8")) if curve_path.exists() else {}

    out = {
        "schema_version": "rl_collapse_forensic_probe_v2",
        "elapsed_sec": round(time.time() - t0, 2),
        "implementation_audit": {
            "kl_reference_penalty_enabled": False,
            "sft_replay_enabled": False,
            "per_update_checkpoints_saved": False,
            "saved_milestone_checkpoints": [36, 75, 120, 150],
            "credit_assignment_formula": "Uniform terminal advantage `adv * mean_nll_step / total_steps` across all target tokens (no KL anchor, no token-level op/arg separation).",
            "rollout_action_logging_note": "rl_train_log.jsonl recorded group passes, grad_norm, clip_factor, and param_delta_norm, but did NOT persist per-rollout action strings; therefore exact attribution of each contrast group to action-diff vs Worker-sampling-stochasticity cannot be reconstructed post-hoc and must be explicitly logged in any revised RL run.",
            "cross_domain_single_update_attribution_note": "Because only milestone checkpoints (36/75/120/150) were saved, single-update cross-domain causal attribution is NOT possible; only interval-level drift vs interval update mix can be observed.",
        },
        "interval_23_updates_audit": interval_audit,
        "fixed_state_prob_and_kl_grid": summary_grid,
        "val230_longitudinal_curve": curve_data.get("checkpoints_val230", {}),
    }
    (H4V2_AUDIT_DIR / "rl_collapse_forensic_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FIXED-STATE P(Merge) / P(Escalate) / Entropy / KL vs SFT ===")
    for cname in ("SFT_06b_v2", "RL_G036", "RL_G075", "RL_G120", "RL_G150"):
        g = summary_grid[cname]
        print(f"\n[{cname}]")
        for k, v in g.items():
            print(f"  {k:28s} | P(Merge)={v['P_Merge']:.3f} P(Esc)={v['P_Escalate']:.3f} (V1Rep={v['P_Escalate_V1Repair']:.3f}, QTrue={v['P_Escalate_QTrue']:.3f}) | H={v['mean_entropy_bits']:.3f} KL={v['mean_kl_vs_sft_bits']:.3f} | greedy={v['greedy_ops']}")


if __name__ == "__main__":
    main()
