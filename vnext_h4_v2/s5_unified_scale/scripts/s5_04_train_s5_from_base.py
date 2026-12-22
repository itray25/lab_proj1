"""S5 Step 4: Train S5 Generative Controllers FROM SCRATCH on Qwen3-0.6B Base (NO incremental fine-tuning on S4!).

Trains two strictly controlled models on the unified expanded S5 dataset (420 Train tasks, 0 Val230/Test leakage):
  1. S5_A_expanded_sft: Fresh LoRA (r=16, alpha=32) on Qwen3-0.6B base, 3x decision-token-weighted MultiGood SFT.
  2. S5_B_joint_gen_val_pref: Fresh LoRA (r=16, alpha=32) on Qwen3-0.6B base, trained jointly with:
       - L_Gen: 3x decision-token-weighted MultiGood SFT loss (unified generation rows)
       - L_Val: Auxiliary multi-action Q-value head on last-token hidden state (BCE against empirical q_hat_pass,
                directly training the hidden representation to encode E vs M & multi-action value!)
       - L_Pref: Length-bias-controlled op-prefix + conditional-arg preference loss on Tier-A (w=2.0) & Tier-B (w=0.5) pairs

Strictly NEVER overwrites S4_06b_o3_multigood_w3x_v2 or any historical checkpoint.
Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_unified_scale/models/:
  - S5_A_expanded_sft/final/
  - S5_B_joint_gen_val_pref/final/
  - s5_training_summary.json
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import MODEL_06B_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale"
DATA_DIR = S5_DIR / "data"
MODEL_DIR = S5_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DECISION_WORDS = {"commit", "escalate", "fork", "crossverify", "cross", "verify", "decompose", "merge", "quarantine", "true", "false", "use", "v1", "k", "2", "3", "cid", "c0", "c1", "c2", "c3"}
VAL_ACTION_SLOTS = ["Commit", "Merge", "Escalate_QTrue", "Escalate_V1Repair", "Fork_k2", "Decompose_Merge"]
VAL_SLOT_IDX = {k: i for i, k in enumerate(VAL_ACTION_SLOTS)}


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


def _weighted_sft_loss(model: Any, tok: Any, prompt_ids: list[int], target_ids: list[int], sample_w: float = 1.0, decision_w: float = 3.0) -> tuple[torch.Tensor, torch.Tensor]:
    """3x decision-token-weighted SFT loss + returns last prompt hidden state for auxiliary Value head."""
    inp = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device="cuda")
    out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
    logits = out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(target_ids) - 1, :].float()
    tgt = torch.tensor(target_ids, dtype=torch.long, device="cuda")
    tok_nll = F.cross_entropy(logits, tgt, reduction="none")

    weights = []
    for tid in target_ids:
        pc = tok.decode([tid]).strip().lower().strip('"{},:')
        weights.append(decision_w if pc in DECISION_WORDS else 1.0)
    w_t = torch.tensor(weights, dtype=torch.float32, device="cuda")
    loss = sample_w * (tok_nll * w_t).sum() / w_t.sum()
    h_prompt_last = out.hidden_states[-1][0, len(prompt_ids) - 1, :].float()
    return loss, h_prompt_last


def _pref_loss(model: Any, tok: Any, prompt_ids: list[int], op_pos: str, json_pos: str, op_neg: str, json_neg: str, w: float, beta: float = 0.5) -> torch.Tensor:
    def _eval_act(op_name: str, full_j: str):
        f_ids = tok.encode(full_j, add_special_tokens=False)
        p_len = len(tok.encode(f'{{"op": "{op_name}"', add_special_tokens=False))
        a_len = len(tok.encode(f'{{"op": "{op_name}", "args": ', add_special_tokens=False))
        inp = torch.tensor([prompt_ids + f_ids], dtype=torch.long, device="cuda")
        out = model(input_ids=inp, use_cache=False)
        lp = F.log_softmax(out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(f_ids) - 1, :].float(), dim=-1)
        tgt = torch.tensor(f_ids, dtype=torch.long, device="cuda")
        tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return tlp[:p_len].sum(), tlp.mean(), (tlp[a_len:].mean() if a_len < len(f_ids) else tlp.mean())

    op_p, full_p, arg_p = _eval_act(op_pos, json_pos)
    op_n, full_n, arg_n = _eval_act(op_neg, json_neg)
    d = ((op_p - op_n) + 0.5 * (full_p - full_n)) if op_pos != op_neg else (arg_p - arg_n)
    return -w * F.logsigmoid(beta * d)


def _train_one_s5(
    name: str,
    joint_mode: bool,
    tok: Any,
    gen_rows: list[dict[str, Any]],
    val_by_sid: dict[str, dict[str, tuple[float, float]]],
    pref_rows: list[dict[str, Any]],
    n_epochs: int = 2,
    grad_accum: int = 8,
    lr: float = 1.5e-4,
) -> dict[str, Any]:
    t0 = time.time()
    _set_seed(42)
    base, model = _fresh_base_lora()
    hidden_dim = int(base.config.hidden_size)

    val_head = nn.Linear(hidden_dim, len(VAL_ACTION_SLOTS), device="cuda", dtype=torch.float32) if joint_mode else None
    params = [p for p in model.parameters() if p.requires_grad] + (list(val_head.parameters()) if val_head is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    total_opt_steps = max(1, (len(gen_rows) * n_epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

    rng = random.Random(42)
    gen_losses, val_losses, pref_losses = [], [], []
    opt_steps = 0
    pref_exposures = 0

    print(f"[S5:04:{name}] Starting from-scratch Qwen3-0.6B LoRA training | gen={len(gen_rows)}, epochs={n_epochs}, est_opt_steps={total_opt_steps}, joint={joint_mode}", flush=True)

    for ep in range(1, n_epochs + 1):
        idxs = list(range(len(gen_rows)))
        rng.shuffle(idxs)
        opt.zero_grad()
        acc = 0
        for i_step, gi in enumerate(idxs, 1):
            ex = gen_rows[gi]
            p_ids = tok.encode(format_h4_prompt(tok, ex["observation"]), add_special_tokens=False)[:1450]
            t_ids = tok.encode(ex["target_json"], add_special_tokens=False)
            sw = float(ex.get("sample_weight", 1.0)) * (1.5 if ex.get("evidence_tier") == "A" else 1.0)
            loss_g, h_last = _weighted_sft_loss(model, tok, p_ids, t_ids, sample_w=sw, decision_w=3.0)
            total_l = loss_g / grad_accum
            gen_losses.append(float(loss_g.detach().item()))

            if joint_mode and val_head is not None and ex["state_id"] in val_by_sid:
                v_map = val_by_sid[ex["state_id"]]
                preds = val_head(h_last)
                v_terms = []
                for ak, (q_val, q_w) in v_map.items():
                    if ak in VAL_SLOT_IDX:
                        slot = VAL_SLOT_IDX[ak]
                        v_terms.append(q_w * F.binary_cross_entropy_with_logits(preds[slot], torch.tensor(q_val, device="cuda")))
                if v_terms:
                    lv = torch.stack(v_terms).mean()
                    total_l = total_l + 0.25 * (lv / grad_accum)
                    val_losses.append(float(lv.detach().item()))

            total_l.backward()
            acc += 1

            if acc >= grad_accum or i_step == len(idxs):
                # In joint mode, add 1 calibrated Tier-A/B preference pair per optimizer step!
                if joint_mode and pref_rows:
                    pex = pref_rows[rng.randrange(len(pref_rows))]
                    pref_exposures += 1
                    pp_ids = tok.encode(format_h4_prompt(tok, pex["observation"]), add_special_tokens=False)[:1450]
                    pw = (1.5 if pex["evidence_tier"] == "A" else 0.4) * min(1.0, abs(float(pex["delta_q_pass"])))
                    lp = _pref_loss(model, tok, pp_ids, pex["op_pos"], pex["json_pos"], pex["op_neg"], pex["json_neg"], w=pw, beta=0.5)
                    (0.30 * lp).backward()
                    pref_losses.append(float(lp.detach().item()))

                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                opt_steps += 1
                acc = 0

                if opt_steps % 40 == 0 or i_step == len(idxs):
                    print(
                        f"  [{name}] ep={ep}/{n_epochs} step={opt_steps}/{total_opt_steps} "
                        f"genL={np.mean(gen_losses[-40:]):.4f} "
                        f"valL={(np.mean(val_losses[-40:]) if val_losses else 0.0):.4f} "
                        f"prefL={(np.mean(pref_losses[-20:]) if pref_losses else 0.0):.4f} "
                        f"elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )

    save_dir = MODEL_DIR / name / "final"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    if val_head is not None:
        torch.save(val_head.state_dict(), save_dir / "aux_value_head.pt")

    # Quick 12-state JSON validity check
    model.eval()
    valid_json = 0
    for ex in gen_rows[:12]:
        enc = tok(format_h4_prompt(tok, ex["observation"]), return_tensors="pt", truncation=True, max_length=1450).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
        txt = tok.decode(g[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and obj.get("op") in ALL_H4_OPS and isinstance(obj.get("args"), dict):
                valid_json += 1
        except Exception:
            pass

    res = {
        "name": name,
        "init": "Qwen3-0.6B_base_fresh_LoRA",
        "joint_gen_val_pref": joint_mode,
        "n_gen_rows": len(gen_rows),
        "n_epochs": n_epochs,
        "opt_steps": opt_steps,
        "pref_exposures": pref_exposures,
        "final_gen_loss": round(float(np.mean(gen_losses[-50:])), 4),
        "final_val_loss": round(float(np.mean(val_losses[-50:])), 4) if val_losses else None,
        "final_pref_loss": round(float(np.mean(pref_losses[-30:])), 4) if pref_losses else None,
        "smoke_valid_json": f"{valid_json}/12",
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "checkpoint_dir": str(save_dir),
    }
    del opt, sched, model, base, val_head
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[S5:04:{name}] DONE in {res['elapsed_min']}m | JSON={res['smoke_valid_json']} | saved to {save_dir}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    gen_rows = [json.loads(l) for l in (DATA_DIR / "s5_unified_generation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (DATA_DIR / "s5_unified_value.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pref_all = [json.loads(l) for l in (DATA_DIR / "s5_unified_preference.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Only Tier-A and Tier-B equal-horizon preference pairs for joint supervision!
    pref_ab = [p for p in pref_all if p["evidence_tier"] in ("A", "B") and int(p.get("is_equal_horizon_1step", 1)) == 1]

    # Map state_id -> {action_key: (q_hat_pass, weight)} preferring Tier A
    val_by_sid: dict[str, dict[str, tuple[float, float]]] = collections.defaultdict(dict)
    for r in val_rows:
        sid, ak = r["state_id"], r["action_key"]
        w = 2.0 if r["evidence_tier"] == "A" else 1.0
        if ak not in val_by_sid[sid] or w > val_by_sid[sid][ak][1]:
            val_by_sid[sid][ak] = (float(r["q_hat_pass"]), w)

    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    res_a = _train_one_s5("S5_A_expanded_sft", False, tok, gen_rows, val_by_sid, pref_ab, n_epochs=2, grad_accum=8, lr=1.5e-4)
    res_b = _train_one_s5("S5_B_joint_gen_val_pref", True, tok, gen_rows, val_by_sid, pref_ab, n_epochs=2, grad_accum=8, lr=1.5e-4)

    summary = {
        "schema_version": "s5_from_base_training_summary_v1",
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "data_counts": {"gen_rows": len(gen_rows), "val_states": len(val_by_sid), "pref_tierAB_pairs": len(pref_ab)},
        "S5_A_expanded_sft": res_a,
        "S5_B_joint_gen_val_pref": res_b,
    }
    (MODEL_DIR / "s5_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[S5:04] ALL S5 MODELS COMPLETE in {summary['elapsed_min']}m!")


if __name__ == "__main__":
    main()
