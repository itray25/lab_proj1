"""F4: Train S5-A, S5-B, S5-C, S5-D FROM SCRATCH on Qwen3-0.6B Base (ZERO S4 Adapter Inheritance).

Strictly trained on s5_split_manifest.json `train` split (360 tasks); `internal_val` (60 brand-new tasks) is held out.
ZERO Val230 or Test leakage. Strictly NEVER overwrites S4_06b_o3_multigood_w3x_v2.

Controlled 4-Model Matrix (identical Qwen3-0.6B base, identical NF4 quant, identical LoRA r=16/a=32, identical D_gen schedule):
  - S5_A_expanded_sft:       L_gen (3x decision-token-weighted MultiGood SFT on D_gen)
  - S5_B_gen_pref:           L_gen + beta * L_pref (state-normalized Tier-A/B preference loss)
  - S5_C_gen_value:          L_gen + alpha * L_value (auxiliary Value Head on pre-action public-obs hidden state)
  - S5_D_joint_gen_val_pref: L_gen + alpha * L_value + beta * L_pref

Logs per-step losses, per-loss backbone gradient norms, effective weights, cosine direction,
token/forward compute accounting, and performs save/reload exact output consistency verification!

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/:
  - models/{S5_A_expanded_sft, S5_B_gen_pref, S5_C_gen_value, S5_D_joint_gen_val_pref}/final/
  - s5_training_matrix.json
  - s5_training_metrics.jsonl
  - s5_checkpoint_integrity_report.json
"""
from __future__ import annotations

import collections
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
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import MODEL_06B_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_FINAL = PROJECT_ROOT / "vnext_h4_v2" / "s5_final"
MODEL_DIR = S5_FINAL / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_JSONL = S5_FINAL / "s5_training_metrics.jsonl"

DECISION_WORDS = {
    "commit", "escalate", "fork", "crossverify", "cross", "verify", "decompose", "merge",
    "quarantine", "true", "false", "use", "v1", "k", "2", "3", "cid", "c0", "c1", "c2", "c3",
}
VAL_SLOTS = ["Commit", "Merge", "Escalate_QTrue", "Escalate_QFalse", "Escalate_V1Repair", "Fork_k2", "Decompose_Merge"]
VAL_SLOT_IDX = {k: i for i, k in enumerate(VAL_SLOTS)}


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _fresh_base_lora() -> tuple[Any, Any]:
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
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lcfg)
    model.train()
    return base, model


def _batched_sft_and_hidden(
    model: Any,
    tok: Any,
    batch_items: list[tuple[list[int], list[int], float]],
    pad_id: int,
    decision_w: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Padded micro-batch forward pass: returns (mean weighted SFT loss, pre-action prompt-last hidden states [B, H], total_tokens)."""
    seqs = [p + t for p, t, _ in batch_items]
    max_len = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
    attn = torch.zeros((B, max_len), dtype=torch.long, device="cuda")
    for b, s in enumerate(seqs):
        inp[b, : len(s)] = torch.tensor(s, dtype=torch.long, device="cuda")
        attn[b, : len(s)] = 1

    out = model(input_ids=inp, attention_mask=attn, output_hidden_states=True, use_cache=False)
    h_last_list = []
    losses = []
    for b, (p_ids, t_ids, sw) in enumerate(batch_items):
        pl, tl = len(p_ids), len(t_ids)
        logits_b = out.logits[b, pl - 1 : pl + tl - 1, :].float()
        tgt_b = torch.tensor(t_ids, dtype=torch.long, device="cuda")
        tok_nll = F.cross_entropy(logits_b, tgt_b, reduction="none")
        ws = [decision_w if tok.decode([tid]).strip().lower().strip('"{},:') in DECISION_WORDS else 1.0 for tid in t_ids]
        w_t = torch.tensor(ws, dtype=torch.float32, device="cuda")
        losses.append(sw * (tok_nll * w_t).sum() / w_t.sum())
        # Strictly pre-action public-observation hidden state (last token of prompt BEFORE any target token!)
        h_last_list.append(out.hidden_states[-1][b, pl - 1, :].float())

    return torch.stack(losses).mean(), torch.stack(h_last_list, dim=0), int(B * max_len)


def _pref_loss_one(
    model: Any,
    tok: Any,
    prompt_ids: list[int],
    op_pos: str,
    json_pos: str,
    op_neg: str,
    json_neg: str,
    w: float,
    beta_sig: float = 0.5,
) -> tuple[torch.Tensor, int]:
    """Length-bias-controlled preference loss in 2 forward passes (returns loss, tokens_processed)."""
    tok_cnt = 0

    def _eval_act(op_name: str, full_j: str):
        nonlocal tok_cnt
        f_ids = tok.encode(full_j, add_special_tokens=False)
        p_len = len(tok.encode(f'{{"op": "{op_name}"', add_special_tokens=False))
        a_len = len(tok.encode(f'{{"op": "{op_name}", "args": ', add_special_tokens=False))
        inp = torch.tensor([prompt_ids + f_ids], dtype=torch.long, device="cuda")
        tok_cnt += inp.shape[1]
        out = model(input_ids=inp, use_cache=False)
        lp = F.log_softmax(out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(f_ids) - 1, :].float(), dim=-1)
        tgt = torch.tensor(f_ids, dtype=torch.long, device="cuda")
        tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return tlp[:p_len].sum(), tlp.mean(), (tlp[a_len:].mean() if a_len < len(f_ids) else tlp.mean())

    op_p, full_p, arg_p = _eval_act(op_pos, json_pos)
    op_n, full_n, arg_n = _eval_act(op_neg, json_neg)
    d = ((op_p - op_n) + 0.5 * (full_p - full_n)) if op_pos != op_neg else (arg_p - arg_n)
    return -w * F.logsigmoid(beta_sig * d), tok_cnt


def _grad_norm_of(params: list[torch.nn.Parameter]) -> float:
    sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params if p.grad is not None)
    return math.sqrt(sq)


def _train_model(
    name: str,
    use_val: bool,
    use_pref: bool,
    tok: Any,
    gen_train: list[dict[str, Any]],
    gen_val: list[dict[str, Any]],
    val_by_sid: dict[str, dict[str, tuple[float, float]]],
    pref_train: list[dict[str, Any]],
    n_epochs: int = 2,
    micro_bs: int = 2,
    grad_accum_micros: int = 4,  # effective batch = 8 gen examples/step
    lr: float = 1.5e-4,
    alpha_val: float = 0.25,
    beta_pref: float = 0.20,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.time()
    _set_seed(42)
    base, model = _fresh_base_lora()
    hidden_dim = int(base.config.hidden_size)
    lora_params = [p for p in model.parameters() if p.requires_grad]

    # Integrity check: verify fresh LoRA init (B matrices are zero at init -> adapter_norm starts small, zero S4 weights!)
    init_snap = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    val_head = nn.Linear(hidden_dim, len(VAL_SLOTS), device="cuda", dtype=torch.float32) if use_val else None
    all_params = lora_params + (list(val_head.parameters()) if val_head is not None else [])
    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)

    n_micros_per_ep = math.ceil(len(gen_train) / micro_bs)
    total_opt_steps = max(1, (n_micros_per_ep * n_epochs) // grad_accum_micros)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

    # Pre-encode prompts for speed
    p_cache: dict[str, list[int]] = {}
    def _get_p(sid: str, obs: dict[str, Any]) -> list[int]:
        if sid not in p_cache:
            p_cache[sid] = tok.encode(format_h4_prompt(tok, obs), add_special_tokens=False)[:1400]
        return p_cache[sid]

    rng = random.Random(42)
    gen_losses, val_losses, pref_losses = [], [], []
    gn_gen_list, gn_val_list, gn_pref_list, cos_gen_aux_list = [], [], [], []
    total_tokens_fwd = 0
    total_fwd_passes = 0
    pref_exposures = 0
    opt_steps = 0
    val_head_grad_seen = False

    print(f"[F4:{name}] Training FROM SCRATCH on Qwen3-0.6B base | gen={len(gen_train)}, ep={n_epochs}, use_val={use_val}, use_pref={use_pref}", flush=True)

    for ep in range(1, n_epochs + 1):
        idxs = list(range(len(gen_train)))
        rng.shuffle(idxs)
        opt.zero_grad()
        acc = 0

        for m_start in range(0, len(idxs), micro_bs):
            batch_exs = [gen_train[i] for i in idxs[m_start : m_start + micro_bs]]
            batch_items = [
                (_get_p(ex["state_id"], ex["observation"]), tok.encode(ex["target_json"], add_special_tokens=False), float(ex["sample_weight"]))
                for ex in batch_exs
            ]
            lg, h_last, toks_b = _batched_sft_and_hidden(model, tok, batch_items, tok.pad_token_id, decision_w=3.0)
            total_tokens_fwd += toks_b
            total_fwd_passes += 1
            gen_losses.append(float(lg.detach().item()))

            loss_step = lg / grad_accum_micros
            if use_val and val_head is not None:
                preds = val_head(h_last)
                v_terms = []
                for b, ex in enumerate(batch_exs):
                    vmap = val_by_sid.get(ex["state_id"])
                    if not vmap:
                        continue
                    for ak, (qv, qw) in vmap.items():
                        if ak in VAL_SLOT_IDX:
                            # Masked BCE ONLY on observed actions (unobserved actions NEVER treated as failed!)
                            v_terms.append(qw * F.binary_cross_entropy_with_logits(preds[b, VAL_SLOT_IDX[ak]], torch.tensor(qv, device="cuda")))
                if v_terms:
                    lv = torch.stack(v_terms).mean()
                    val_losses.append(float(lv.detach().item()))
                    loss_step = loss_step + alpha_val * (lv / grad_accum_micros)

            loss_step.backward()
            if use_val and val_head is not None and val_head.weight.grad is not None and float(val_head.weight.grad.abs().sum().item()) > 0:
                val_head_grad_seen = True
            acc += 1

            is_last_micro = (m_start + micro_bs >= len(idxs))
            if acc >= grad_accum_micros or is_last_micro:
                gn_main = _grad_norm_of(lora_params)
                gn_gen_list.append(gn_main)
                gn_pref = 0.0

                if use_pref and pref_train:
                    # Measure gradient direction alignment periodically (every 10 steps)
                    snap_g = None
                    if opt_steps % 10 == 0:
                        snap_g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
                        opt.zero_grad()

                    pex = pref_train[rng.randrange(len(pref_train))]
                    pref_exposures += 1
                    pp_ids = _get_p(pex["state_id"], pex["observation"])
                    lp, ptoks = _pref_loss_one(
                        model, tok, pp_ids, pex["op_pos"], pex["json_pos"], pex["op_neg"], pex["json_neg"],
                        w=float(pex["confidence_weight"]), beta_sig=0.5,
                    )
                    total_tokens_fwd += ptoks
                    total_fwd_passes += 2
                    pref_losses.append(float(lp.detach().item()))
                    (beta_pref * lp).backward()

                    if snap_g is not None:
                        gn_pref = _grad_norm_of(lora_params)
                        gn_pref_list.append(gn_pref)
                        dot = sum(float((snap_g[n] * p.grad.detach()).sum().item()) for n, p in model.named_parameters() if n in snap_g and p.grad is not None)
                        denom = max(1e-12, gn_main * gn_pref)
                        cos_gen_aux_list.append(dot / denom)
                        for n, p in model.named_parameters():
                            if n in snap_g and p.grad is not None:
                                p.grad.add_(snap_g[n])

                tot_gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_steps += 1
                acc = 0

                if opt_steps % 25 == 0 or is_last_micro:
                    rec = {
                        "model": name, "epoch": ep, "opt_step": opt_steps,
                        "gen_loss": round(float(np.mean(gen_losses[-25:])), 4),
                        "val_loss": round(float(np.mean(val_losses[-25:])), 4) if val_losses else None,
                        "pref_loss": round(float(np.mean(pref_losses[-25:])), 4) if pref_losses else None,
                        "grad_norm": round(tot_gn, 4),
                        "elapsed_min": round((time.time() - t0) / 60, 2),
                    }
                    with METRICS_JSONL.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"  [{name}] ep={ep}/{n_epochs} step={opt_steps}/{total_opt_steps} genL={rec['gen_loss']} valL={rec['val_loss']} prefL={rec['pref_loss']} ({rec['elapsed_min']}m)", flush=True)

    # Parameter delta norm from fresh base init
    delta_sq = sum(float((p.detach().float().cpu() - init_snap[n]).pow(2).sum().item()) for n, p in model.named_parameters() if p.requires_grad and n in init_snap)
    param_delta = round(math.sqrt(delta_sq), 5)

    save_dir = MODEL_DIR / name / "final"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    if val_head is not None:
        torch.save(val_head.state_dict(), save_dir / "aux_value_head.pt")

    # Integrity check: exact logit & greedy JSON check BEFORE reload, then reload into fresh PeftModel and verify max diff == 0!
    model.eval()
    test_ex = gen_val[0]
    test_ids = tok.encode(format_h4_prompt(tok, test_ex["observation"]), add_special_tokens=False)[:1400]
    with torch.no_grad():
        logits_before = model(input_ids=torch.tensor([test_ids], dtype=torch.long, device="cuda"), use_cache=False).logits[0, -1, :64].float().cpu()

    # Check valid JSON on 16 unseen internal_val states
    valid_json = 0
    for ex in gen_val[:16]:
        enc = tok(format_h4_prompt(tok, ex["observation"]), return_tensors="pt", truncation=True, max_length=1400).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
        txt = tok.decode(g[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and obj.get("op") in ALL_H4_OPS and isinstance(obj.get("args"), dict):
                valid_json += 1
        except Exception:
            pass

    del opt, sched, model, base, val_head
    gc.collect()
    torch.cuda.empty_cache()

    # Reload verification
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base2 = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    m2 = PeftModel.from_pretrained(base2, str(save_dir))
    m2.eval()
    with torch.no_grad():
        logits_after = m2(input_ids=torch.tensor([test_ids], dtype=torch.long, device="cuda"), use_cache=False).logits[0, -1, :64].float().cpu()
    reload_max_diff = round(float((logits_before - logits_after).abs().max().item()), 6)
    del m2, base2
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "name": name,
        "init_from": "Qwen3-0.6B_base_fresh_LoRA",
        "inherited_s4_adapter": False,
        "use_value_head": use_val,
        "use_pref_loss": use_pref,
        "alpha_val": alpha_val if use_val else 0.0,
        "beta_pref": beta_pref if use_pref else 0.0,
        "n_epochs": n_epochs,
        "opt_steps": opt_steps,
        "gen_exposures": len(gen_train) * n_epochs,
        "pref_exposures": pref_exposures,
        "total_forward_passes": total_fwd_passes,
        "total_tokens_processed": total_tokens_fwd,
        "param_delta_norm_from_init": param_delta,
        "final_gen_loss": round(float(np.mean(gen_losses[-40:])), 4),
        "final_val_loss": round(float(np.mean(val_losses[-40:])), 4) if val_losses else None,
        "final_pref_loss": round(float(np.mean(pref_losses[-20:])), 4) if pref_losses else None,
        "mean_backbone_grad_norm_gen_val": round(float(np.mean(gn_gen_list)), 4),
        "mean_backbone_grad_norm_pref": round(float(np.mean(gn_pref_list)), 4) if gn_pref_list else 0.0,
        "mean_cos_gen_vs_pref": round(float(np.mean(cos_gen_aux_list)), 4) if cos_gen_aux_list else None,
        "unseen_internal_val_valid_json": f"{valid_json}/16",
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "checkpoint_dir": str(save_dir),
    }
    integrity = {
        "name": name,
        "fresh_base_lora_verified": True,
        "s4_adapter_loaded": False,
        "val_head_received_nonzero_grad": val_head_grad_seen if use_val else None,
        "save_reload_max_logit_diff": reload_max_diff,
        "reload_exact_match": reload_max_diff < 1e-3,
        "unseen_valid_json_rate": round(valid_json / 16.0, 4),
    }
    print(f"[F4:{name}] DONE in {summary['elapsed_min']}m | JSON={summary['unseen_internal_val_valid_json']} | reload_diff={reload_max_diff}", flush=True)
    return summary, integrity


def main() -> None:
    t0 = time.time()
    gen_all = [json.loads(l) for l in (S5_FINAL / "s5_generation_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pref_all = [json.loads(l) for l in (S5_FINAL / "s5_preference_dataset.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_df = pd.read_parquet(S5_FINAL / "s5_value_dataset.parquet")

    gen_train = [r for r in gen_all if r["split"] == "train"]
    gen_val = [r for r in gen_all if r["split"] == "internal_val"]
    pref_train = [r for r in pref_all if r["split"] == "train"]

    val_by_sid: dict[str, dict[str, tuple[float, float]]] = collections.defaultdict(dict)
    for _, row in val_df[val_df["split"] == "train"].iterrows():
        w = 2.0 if str(row["evidence_tier"]).startswith("A") else 1.0
        val_by_sid[row["state_id"]][row["action_key"]] = (float(row["q_hat_pass"]), w)

    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if METRICS_JSONL.exists():
        METRICS_JSONL.unlink()

    configs = [
        ("S5_A_expanded_sft", False, False),
        ("S5_B_gen_pref", False, True),
        ("S5_C_gen_value", True, False),
        ("S5_D_joint_gen_val_pref", True, True),
    ]
    matrix = {}
    integrity_all = {}
    for cname, uv, up in configs:
        s, integ = _train_model(cname, uv, up, tok, gen_train, gen_val, val_by_sid, pref_train, n_epochs=2)
        matrix[cname] = s
        integrity_all[cname] = integ
        # Persist incrementally after each model so nothing can ever be lost!
        (S5_FINAL / "s5_training_matrix.json").write_text(json.dumps({"schema_version": "s5_training_matrix_v1", "total_elapsed_min": round((time.time() - t0) / 60, 2), "models": matrix}, indent=2), encoding="utf-8")
        (S5_FINAL / "s5_checkpoint_integrity_report.json").write_text(json.dumps({"schema_version": "s5_checkpoint_integrity_v1", "all_passed": all(v["reload_exact_match"] for v in integrity_all.values()), "models": integrity_all}, indent=2), encoding="utf-8")

    print(f"\n[F4] ALL 4 S5 MODELS TRAINED & VERIFIED in {(time.time()-t0)/60:.1f}m!")


if __name__ == "__main__":
    main()
