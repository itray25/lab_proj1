"""P3: Offline State-Level Preference Learning Controlled Ablation (D0, D1, D2, D3).

Unified Frozen Init: S4_06b_o3_multigood_w3x_v2/final (NEVER overwritten).
Strictly trained on Train-internal Folds 1-4 (144 tasks); Fold 0 (36 tasks) is strictly held out.
ZERO Val230 exposure, ZERO Test access, ZERO new Worker API calls.

Explicit Action Log-Prob Specification (avoiding unnormalized JSON length bias):
  - Cross-primitive pairs (op_a != op_b):
      d_theta(s) = [log pi(op_prefix(a+) | s) - log pi(op_prefix(a-) | s)]
                   + 0.5 * [mean_logp(full(a+) | s) - mean_logp(full(a-) | s)]
  - Same-primitive arg-variant pairs (op_a == op_b):
      d_theta(s) = log pi(args(a+) | s, op) - log pi(args(a-) | s, op)

Outputs under d:/dasanshang/proj/vnext_h4_v2/state_value_learning/:
  - checkpoints/D1_sft_cont/
  - checkpoints/D2_pref_only/
  - checkpoints/D3_sft_replay_pref/
  - offline_preference_training_summary.json
  - offline_training_ablation.md
"""
from __future__ import annotations

import collections
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import H4V2_DATA_DIR, H4V2_SFT_DIR, H4V2_STATES_DIR, MODEL_06B_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"
CKPT_ROOT = SVL_DIR / "checkpoints"
CKPT_ROOT.mkdir(parents=True, exist_ok=True)
S4_INIT_PATH = H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_fresh_s4_trainable(tok: Any) -> tuple[Any, Any, dict[str, torch.Tensor]]:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(MODEL_06B_DIR),
        quantization_config=bnb,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(S4_INIT_PATH), is_trainable=True)
    model.train()
    init_snap = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    return base, model, init_snap


def _param_delta_norm(model: Any, init_snap: dict[str, torch.Tensor]) -> float:
    sq = 0.0
    for n, p in model.named_parameters():
        if p.requires_grad and n in init_snap:
            diff = p.detach().float().cpu() - init_snap[n]
            sq += float(diff.pow(2).sum().item())
    return round(math.sqrt(sq), 5)


def _seq_logprob(model: Any, prompt_ids: list[int], target_ids: list[int], mean_norm: bool = False) -> torch.Tensor:
    inp = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device="cuda")
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(target_ids) - 1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(target_ids, dtype=torch.long, device="cuda")
    tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return tok_lp.mean() if mean_norm else tok_lp.sum()


def _sft_nll_loss(model: Any, prompt_ids: list[int], target_ids: list[int]) -> torch.Tensor:
    return -_seq_logprob(model, prompt_ids, target_ids, mean_norm=True)


def _pref_margin_and_loss(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    op_pos: str,
    json_pos: str,
    op_neg: str,
    json_neg: str,
    weight: float,
    beta: float = 0.5,
) -> tuple[torch.Tensor, float]:
    """Length-bias-controlled preference margin d_theta(s) in 2 forward passes (exact same math, 2x faster)."""
    def _eval_action(op_name: str, full_json: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        full_ids = tok.encode(full_json, add_special_tokens=False)
        pref_len = len(tok.encode(f'{{"op": "{op_name}"', add_special_tokens=False))
        op_arg_prefix_len = len(tok.encode(f'{{"op": "{op_name}", "args": ', add_special_tokens=False))
        inp = torch.tensor([prompt_ids + full_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(full_ids) - 1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        tgt = torch.tensor(full_ids, dtype=torch.long, device="cuda")
        tok_lp = log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        lp_op = tok_lp[:pref_len].sum()
        mlp_full = tok_lp.mean()
        mlp_args = tok_lp[op_arg_prefix_len:].mean() if op_arg_prefix_len < len(full_ids) else tok_lp.mean()
        return lp_op, mlp_full, mlp_args

    lp_op_pos, mlp_pos, mlp_arg_pos = _eval_action(op_pos, json_pos)
    lp_op_neg, mlp_neg, mlp_arg_neg = _eval_action(op_neg, json_neg)
    if op_pos != op_neg:
        d = (lp_op_pos - lp_op_neg) + 0.5 * (mlp_pos - mlp_neg)
    else:
        d = mlp_arg_pos - mlp_arg_neg

    loss = -weight * F.logsigmoid(beta * d)
    return loss, float(d.detach().item())


def _eval_heldout_metrics(
    model: Any,
    tok: Any,
    val_sft_rows: list[dict[str, Any]],
    val_states: list[dict[str, Any]],
    d0_op_probs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Evaluate SFT retention NLL, valid JSON rate, op entropy, and KL vs D0 on Fold-0 held-out states."""
    model.eval()
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]

    # 1. Held-out SFT NLL (36 Fold-0 SFT examples)
    sft_nlls = []
    with torch.no_grad():
        for r in val_sft_rows[:36]:
            p_ids = tok.encode(format_h4_prompt(tok, r["observation"]), add_special_tokens=False)
            t_ids = tok.encode(r["target_json"], add_special_tokens=False)
            sft_nlls.append(float(_sft_nll_loss(model, p_ids, t_ids).item()))

    # 2. Op probs, entropy, KL vs D0 on 24 Fold-0 states + greedy valid JSON on 12 Fold-0 states
    op_probs_map: dict[str, dict[str, float]] = {}
    entropies = []
    kls = []
    valid_json_cnt = 0
    eval_subset = val_states[:24]
    json_n = min(12, len(eval_subset))
    with torch.no_grad():
        for idx, st in enumerate(eval_subset):
            p_ids = tok.encode(format_h4_prompt(tok, st["obs_o3_o2_v1"]), add_special_tokens=False)
            lps = []
            for _, suf in op_items:
                s_ids = tok.encode(suf, add_special_tokens=False)
                lps.append(float(_seq_logprob(model, p_ids, s_ids, mean_norm=False).item()))
            mx = max(lps)
            exps = [math.exp(x - mx) for x in lps]
            Z = sum(exps)
            probs = {k: e / Z for (k, _), e in zip(op_items, exps)}
            op_probs_map[st["state_id"]] = probs
            ent = -sum(p * math.log2(p) for p in probs.values() if p > 1e-12)
            entropies.append(ent)
            if d0_op_probs and st["state_id"] in d0_op_probs:
                q = d0_op_probs[st["state_id"]]
                kl = sum(probs[k] * math.log2(max(probs[k], 1e-12) / max(q[k], 1e-12)) for k in probs if probs[k] > 1e-12)
                kls.append(kl)

            if idx < json_n:
                inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
                gen = model.generate(input_ids=inp, max_new_tokens=28, do_sample=False, pad_token_id=tok.eos_token_id)
                txt = tok.decode(gen[0, len(p_ids) :], skip_special_tokens=True).strip()
                try:
                    obj = json.loads(txt)
                    if isinstance(obj, dict) and obj.get("op") in ALL_H4_OPS and isinstance(obj.get("args"), dict):
                        valid_json_cnt += 1
                except Exception:
                    pass
                del inp, gen

    metrics = {
        "heldout_sft_nll": round(float(np.mean(sft_nlls)), 4),
        "heldout_valid_json_rate": round(valid_json_cnt / max(1, json_n), 4),
        "heldout_valid_json_count": f"{valid_json_cnt}/{json_n}",
        "heldout_mean_entropy_bits": round(float(np.mean(entropies)), 4),
        "heldout_mean_kl_vs_s4_bits": round(float(np.mean(kls)), 4) if kls else 0.0,
    }
    return metrics, op_probs_map


def _build_training_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    split_meta = json.loads((SVL_DIR / "internal_split_180tasks.json").read_text(encoding="utf-8"))
    tid_to_fold = split_meta["tid_to_fold"]
    val_fold = int(split_meta["fixed_internal_val_fold"])

    branch_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    state_by_id = {r["state_id"]: r for r in branch_rows}

    s4_rows = [json.loads(l) for l in (H4V2_DATA_DIR / "sft_s4_o3_multigood_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tr_sft = [r for r in s4_rows if tid_to_fold[r["task_id"]] != val_fold]
    va_sft = [r for r in s4_rows if tid_to_fold[r["task_id"]] == val_fold]
    va_states = [r for r in branch_rows if tid_to_fold[r["task_id"]] == val_fold]

    pref_df = pd.read_parquet(SVL_DIR / "action_preference_matrix.parquet")
    # Strictly Tier-B equal-horizon 1-step strict-diff pairs in Folds 1-4!
    tr_pref_df = pref_df[
        (pref_df["pair_reliability_tier"] == "B")
        & (pref_df["is_strict_diff"] == 1)
        & (pref_df["task_id"].map(tid_to_fold) != val_fold)
    ].copy()

    # Build preference examples with explicit direction-aware weights (preventing 28:6 E>M imbalance from causing global Escalate drift)
    em_pos_e = int(((tr_pref_df["pair_type"] == "Escalate_vs_Merge_mid_1step") & (tr_pref_df["delta_q_pass"] > 0)).sum())
    em_pos_m = int(((tr_pref_df["pair_type"] == "Escalate_vs_Merge_mid_1step") & (tr_pref_df["delta_q_pass"] < 0)).sum())
    # Upweight minority Merge>Escalate modestly (capped at 3.0x so single noisy samples don't explode)
    m_gt_e_weight = min(3.0, round(em_pos_e / max(1, em_pos_m), 2)) if em_pos_m > 0 else 1.0

    tr_prefs = []
    pair_type_counts = collections.Counter()
    dir_counts = collections.Counter()
    for _, row in tr_pref_df.iterrows():
        st = state_by_id[row["state_id"]]
        if row["delta_q_pass"] > 0:
            op_pos, json_pos, op_neg, json_neg = row["op_a"], row["canonical_a"], row["op_b"], row["canonical_b"]
        else:
            op_pos, json_pos, op_neg, json_neg = row["op_b"], row["canonical_b"], row["op_a"], row["canonical_a"]

        w = 1.0
        if row["pair_type"] == "Escalate_vs_Merge_mid_1step":
            if op_pos == "Merge":
                w = m_gt_e_weight
                dir_counts["Merge_gt_Escalate_mid"] += 1
            else:
                dir_counts["Escalate_gt_Merge_mid"] += 1
        elif row["pair_type"] == "Escalate_param_variant":
            dir_counts["Escalate_param_variant_init"] += 1
        else:
            dir_counts[f"{op_pos}_gt_{op_neg}"] += 1

        pair_type_counts[row["pair_type"]] += 1
        tr_prefs.append({
            "state_id": row["state_id"],
            "task_id": row["task_id"],
            "subdomain": row["subdomain"],
            "stage": row["stage"],
            "pair_type": row["pair_type"],
            "obs": st["obs_o3_o2_v1"],
            "op_pos": op_pos,
            "json_pos": json_pos,
            "op_neg": op_neg,
            "json_neg": json_neg,
            "weight": w,
        })

    data_stats = {
        "n_train_tasks": 144,
        "n_val_tasks": 36,
        "n_train_sft_rows": len(tr_sft),
        "n_val_sft_rows": len(va_sft),
        "n_train_tierB_pref_pairs": len(tr_prefs),
        "train_pref_pair_types": dict(pair_type_counts),
        "train_pref_directions": dict(dir_counts),
        "minority_M_gt_E_weight_cap3x": m_gt_e_weight,
    }
    return tr_sft, va_sft, va_states, tr_prefs, data_stats


def _run_config(
    name: str,
    mode: str,
    tok: Any,
    tr_sft: list[dict[str, Any]],
    va_sft: list[dict[str, Any]],
    va_states: list[dict[str, Any]],
    tr_prefs: list[dict[str, Any]],
    d0_op_probs: dict[str, dict[str, float]] | None,
    n_steps: int = 40,
    batch_sft: int = 4,
    batch_pref: int = 4,
    lr: float = 2e-5,
    alpha_pref: float = 0.5,
    beta_pref: float = 0.5,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    t0 = time.time()
    _set_seed(42)
    base, model, init_snap = _load_fresh_s4_trainable(tok)

    if mode == "D0":
        metrics, op_probs = _eval_heldout_metrics(model, tok, va_sft, va_states, d0_op_probs=None)
        res = {
            "config": name,
            "mode": mode,
            "n_steps": 0,
            "pref_exposures": 0,
            "sft_exposures": 0,
            "param_delta_norm": 0.0,
            "elapsed_sec": round(time.time() - t0, 2),
            "heldout_metrics": metrics,
        }
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
        return res, op_probs

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(42)

    sft_losses, pref_losses, grad_norms = [], [], []
    sft_grad_shares, pref_grad_shares, margins = [], [], []
    sft_exp = pref_exp = 0

    for step in range(1, n_steps + 1):
        opt.zero_grad()
        sft_g_norm = 0.0
        pref_g_norm = 0.0
        step_sft_l = 0.0
        step_pref_l = 0.0

        if mode in ("D1", "D3"):
            batch_s = [tr_sft[rng.randrange(len(tr_sft))] for _ in range(batch_sft)]
            sft_exp += len(batch_s)
            for ex in batch_s:
                p_ids = tok.encode(format_h4_prompt(tok, ex["observation"]), add_special_tokens=False)
                t_ids = tok.encode(ex["target_json"], add_special_tokens=False)
                loss_s = _sft_nll_loss(model, p_ids, t_ids) / len(batch_s)
                loss_s.backward()
                step_sft_l += float(loss_s.detach().item())
            sft_g_norm = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.grad is not None))
            sft_losses.append(step_sft_l)

        if mode in ("D2", "D3"):
            # Snapshot sft grads if D3 to measure exact relative gradient share
            sft_grads = None
            if mode == "D3":
                sft_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
                opt.zero_grad()

            batch_p = [tr_prefs[rng.randrange(len(tr_prefs))] for _ in range(batch_pref)]
            pref_exp += len(batch_p)
            scale = alpha_pref if mode == "D3" else 1.0
            for ex in batch_p:
                p_ids = tok.encode(format_h4_prompt(tok, ex["obs"]), add_special_tokens=False)
                loss_p, d_val = _pref_margin_and_loss(
                    model, tok, p_ids, ex["op_pos"], ex["json_pos"], ex["op_neg"], ex["json_neg"], ex["weight"], beta=beta_pref
                )
                (scale * loss_p / len(batch_p)).backward()
                step_pref_l += float(loss_p.detach().item()) / len(batch_p)
                margins.append(d_val)
            pref_g_norm = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.grad is not None))
            pref_losses.append(step_pref_l)

            if mode == "D3" and sft_grads is not None:
                for n, p in model.named_parameters():
                    if n in sft_grads and p.grad is not None:
                        p.grad.add_(sft_grads[n])

        tot_gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0).item())
        grad_norms.append(tot_gn)
        if sft_g_norm + pref_g_norm > 1e-12:
            sft_grad_shares.append(sft_g_norm / (sft_g_norm + pref_g_norm))
            pref_grad_shares.append(pref_g_norm / (sft_g_norm + pref_g_norm))
        opt.step()

    dnorm = _param_delta_norm(model, init_snap)
    save_dir = CKPT_ROOT / name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))

    metrics, op_probs = _eval_heldout_metrics(model, tok, va_sft, va_states, d0_op_probs=d0_op_probs)
    res = {
        "config": name,
        "mode": mode,
        "n_steps": n_steps,
        "lr": lr,
        "alpha_pref": alpha_pref if mode == "D3" else (1.0 if mode == "D2" else 0.0),
        "beta_pref": beta_pref if mode in ("D2", "D3") else 0.0,
        "sft_exposures": sft_exp,
        "pref_exposures": pref_exp,
        "mean_sft_loss_first10": round(float(np.mean(sft_losses[:10])), 4) if sft_losses else None,
        "mean_sft_loss_last10": round(float(np.mean(sft_losses[-10:])), 4) if sft_losses else None,
        "mean_pref_loss_first10": round(float(np.mean(pref_losses[:10])), 4) if pref_losses else None,
        "mean_pref_loss_last10": round(float(np.mean(pref_losses[-10:])), 4) if pref_losses else None,
        "mean_margin_first20": round(float(np.mean(margins[:20])), 4) if margins else None,
        "mean_margin_last20": round(float(np.mean(margins[-20:])), 4) if margins else None,
        "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
        "mean_sft_grad_share": round(float(np.mean(sft_grad_shares)), 4) if sft_grad_shares else 0.0,
        "mean_pref_grad_share": round(float(np.mean(pref_grad_shares)), 4) if pref_grad_shares else 0.0,
        "param_delta_norm": dnorm,
        "elapsed_sec": round(time.time() - t0, 2),
        "checkpoint_dir": str(save_dir),
        "heldout_metrics": metrics,
    }
    del opt, model, base
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  [P3:{name}] done in {res['elapsed_sec']}s | ||Δθ||={dnorm} | SFT_NLL={metrics['heldout_sft_nll']} | JSON={metrics['heldout_valid_json_count']} | H={metrics['heldout_mean_entropy_bits']} | KL={metrics['heldout_mean_kl_vs_s4_bits']}", flush=True)
    return res, op_probs


def main() -> None:
    t0 = time.time()
    tr_sft, va_sft, va_states, tr_prefs, data_stats = _build_training_data()
    print(f"[P3] Train SFT={len(tr_sft)}, Val SFT={len(va_sft)}, Train Tier-B Pref Pairs={len(tr_prefs)}", flush=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)

    runs = {}
    res_d0, d0_probs = _run_config("D0_s4_orig", "D0", tok, tr_sft, va_sft, va_states, tr_prefs, d0_op_probs=None)
    runs["D0_s4_orig"] = res_d0

    # Matched n_steps=30, batch_pref=4 (120 pref exposures ~= 1 epoch of 123 Tier-B pairs), calibrated lr=2e-5
    res_d1, _ = _run_config("D1_sft_cont", "D1", tok, tr_sft, va_sft, va_states, tr_prefs, d0_op_probs=d0_probs, n_steps=30, batch_sft=4, lr=2e-5)
    runs["D1_sft_cont"] = res_d1

    res_d2, _ = _run_config("D2_pref_only", "D2", tok, tr_sft, va_sft, va_states, tr_prefs, d0_op_probs=d0_probs, n_steps=30, batch_pref=4, lr=2e-5, beta_pref=0.5)
    runs["D2_pref_only"] = res_d2

    res_d3, _ = _run_config("D3_sft_replay_pref", "D3", tok, tr_sft, va_sft, va_states, tr_prefs, d0_op_probs=d0_probs, n_steps=30, batch_sft=4, batch_pref=4, lr=2e-5, alpha_pref=0.5, beta_pref=0.5)
    runs["D3_sft_replay_pref"] = res_d3

    summary = {
        "schema_version": "svl_offline_preference_training_summary_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "init_checkpoint": str(S4_INIT_PATH),
        "original_s4_overwritten": False,
        "action_logprob_formula": {
            "cross_primitive": "d(s) = [log pi(op_prefix(a+)|s) - log pi(op_prefix(a-)|s)] + 0.5 * [mean_logp(full(a+)|s) - mean_logp(full(a-)|s)]",
            "same_primitive_diff_args": "d(s) = mean_logp(args(a+)|s, op) - mean_logp(args(a-)|s, op)",
            "length_bias_mitigation": "Primitive-level comparison uses fixed-schema op prefix + length-normalized full JSON; never raw unnormalized multi-length JSON log-prob.",
        },
        "data_stats": data_stats,
        "runs": runs,
    }
    (SVL_DIR / "offline_preference_training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write offline_training_ablation.md
    rows = []
    for k in ("D0_s4_orig", "D1_sft_cont", "D2_pref_only", "D3_sft_replay_pref"):
        r = runs[k]
        hm = r["heldout_metrics"]
        rows.append(
            f"| `{k}` | {r['n_steps']} | {r['sft_exposures']} / {r['pref_exposures']} | {r['param_delta_norm']:.4f} | "
            f"{r.get('mean_sft_grad_share', 0.0):.2f} / {r.get('mean_pref_grad_share', 0.0):.2f} | "
            f"{hm['heldout_sft_nll']:.4f} | {hm['heldout_valid_json_count']} | {hm['heldout_mean_entropy_bits']:.3f} | {hm['heldout_mean_kl_vs_s4_bits']:.4f} |"
        )

    md = f"""# P3: Offline State-Level Preference Learning Ablation Report

- **Unified Init**: `S4_06b_o3_multigood_w3x_v2/final` (strictly frozen, never overwritten).
- **Split**: Train = Folds 1–4 (`144` Train tasks, `{data_stats['n_train_sft_rows']}` SFT rows, `{data_stats['n_train_tierB_pref_pairs']}` strict Tier-B preference pairs). Held-out Eval = Fold 0 (`36` Train tasks, `{data_stats['n_val_sft_rows']}` SFT rows). **Zero Val230/Test leakage, zero API calls.**
- **Preference Pair Composition**: `{json.dumps(data_stats['train_pref_directions'])}` (minority `Merge > Escalate` capped weight = `{data_stats['minority_M_gt_E_weight_cap3x']}x`).
- **Action Log-Prob Formula**:
  - Cross-primitive: `d(s) = [log pi(op_prefix(a+)|s) - log pi(op_prefix(a-)|s)] + 0.5 * [mean_logp(full(a+)|s) - mean_logp(full(a-)|s)]` (eliminates raw JSON length confounding).
  - Same-primitive arg variants: `d(s) = mean_logp(args(a+)|s, op) - mean_logp(args(a-)|s, op)`.

## Controlled Matrix Comparison (Matched Steps & Preference Exposures)

| Config | Steps | SFT / Pref Exposures | `||Δθ||` | Grad Share (SFT / Pref) | Held-out SFT NLL | Valid JSON (Fold-0) | Entropy (bits) | KL vs S4 (bits) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Key Training Diagnostics
```json
{json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'checkpoint_dir'} for k, v in runs.items()}, indent=2)}
```
"""
    (SVL_DIR / "offline_training_ablation.md").write_text(md, encoding="utf-8")
    print(f"[P3] Completed all 4 configs in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
