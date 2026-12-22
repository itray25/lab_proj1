"""Phase 5: Controlled H4 SFT Ablation Matrix (S1->S2->S3->S4 on Qwen3-1.7B + 0.6B/4B Scaling + O3+O2 Lightweight Routers).
Implements Sections 6 & 7:
  - S1: New quality-first branch states, HARD labels, O1 obs, 1x loss (Qwen3-1.7B)
  - S2: Identical states & HARD labels, O3+O2+V1 obs, 1x loss (Qwen3-1.7B)
  - S3: S2 + Multi-Good-Action supervision, 1x loss (Qwen3-1.7B)
  - S4: S3 + 3x token weighting on op-name / key-arg / ref-id tokens (Qwen3-1.7B), logging exact per-category CE contribution!
  - Scaling controls on S4 config: Qwen3-0.6B and Qwen3-4B
  - Lightweight controls: O3+O2+V1 Binary Selective Escalation LR & Multi-Class Action Router LR (strictly fit on Train branch states!)

All checkpoints & training logs saved under d:/dasanshang/proj/edit_pilot/vnext_h4/sft_runs/.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4 import H4_DATA_DIR, H4_SFT_DIR, MODEL_06B_DIR, MODEL_17B_DIR, MODEL_4B_DIR
from vnext_h4.p4_build_sft_and_stats_gate import H4_CTRL_SYSTEM_PROMPT

OP_WORDS = {"commit", "escalate", "fork", "crossverify", "cross", "verify", "decompose", "merge"}
ARG_WORDS = {"quarantine", "true", "false", "use", "v1", "k", "2", "3", "cid", "target", "args", "op"}


def format_h4_prompt(tok: Any, obs: dict[str, Any]) -> str:
    msgs = [
        {"role": "system", "content": H4_CTRL_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(obs, ensure_ascii=False)},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _token_category(piece: str) -> str:
    s = piece.strip().lower()
    clean = s.strip('"{}[]:, ')
    if not clean:
        return "format"
    if clean in ("c0", "c1", "c2", "c3", "e0", "a0") or (clean.startswith("c") and clean[1:].isdigit()):
        return "ref_id"
    if clean in OP_WORDS:
        return "op_name"
    if clean in ARG_WORDS or clean in ("_", "_v1", "1"):
        return "key_arg"
    return "free_text"


def train_one_sft_run(
    run_name: str,
    base_dir: Path,
    data_path: Path,
    *,
    decision_token_weight: float = 1.0,
    max_opt_steps: int = 180,
    grad_accum: int = 8,
    lr: float = 1.5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = H4_SFT_DIR / run_name
    final_dir = out_dir / "final"
    meta_path = out_dir / "train_summary.json"
    if (final_dir / "adapter_config.json").exists() and meta_path.exists():
        print(f"[P5:{run_name}] Already trained, reusing {final_dir}", flush=True)
        return json.loads(meta_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Pre-tokenize dataset with exact per-token category weights
    samples = []
    for r in rows:
        p_txt = format_h4_prompt(tok, r["observation"])
        t_txt = r["target_json"] + tok.eos_token
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        t_ids = tok.encode(t_txt, add_special_tokens=False)
        # Truncate prompt head if > 1400 tokens to guarantee 8GB VRAM safety
        if len(p_ids) > 1400:
            p_ids = p_ids[:200] + p_ids[-1200:]
        full_ids = p_ids + t_ids
        cats = [_token_category(tok.decode([tid])) for tid in t_ids]
        w_tok = [
            decision_token_weight if c in ("op_name", "key_arg", "ref_id") else 1.0
            for c in cats
        ]
        samples.append({
            "input_ids": full_ids,
            "prompt_len": len(p_ids),
            "target_cats": cats,
            "target_weights": w_tok,
            "sample_weight": float(r.get("sample_weight", 1.0)),
        })

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_micro = max_opt_steps * grad_accum
    cat_ce_sum = {"format": 0.0, "op_name": 0.0, "key_arg": 0.0, "ref_id": 0.0, "free_text": 0.0}
    cat_ce_cnt = {"format": 0, "op_name": 0, "key_arg": 0, "ref_id": 0, "free_text": 0}
    losses = []

    print(f"[P5:{run_name}] base={base_dir.name} n_samples={len(samples)} steps={max_opt_steps} (exposures={total_micro/max(1,len(samples)):.2f}x) w_dec={decision_token_weight}", flush=True)

    order: list[int] = []
    micro_idx = 0
    opt.zero_grad()

    for opt_step in range(1, max_opt_steps + 1):
        # Cosine LR with 10% warmup
        if opt_step <= max(1, int(0.1 * max_opt_steps)):
            cur_lr = lr * opt_step / max(1, int(0.1 * max_opt_steps))
        else:
            prog = (opt_step - int(0.1 * max_opt_steps)) / max(1, max_opt_steps - int(0.1 * max_opt_steps))
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        step_loss = 0.0
        for _ in range(grad_accum):
            if not order:
                order = list(range(len(samples)))
                random.shuffle(order)
            s = samples[order.pop()]
            micro_idx += 1

            inp = torch.tensor([s["input_ids"]], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False)
            p_len = s["prompt_len"]
            # Target logits correspond to positions [p_len - 1 .. len(full) - 2]
            t_logits = out.logits[0, p_len - 1 : -1, :].float()
            t_labels = inp[0, p_len:]
            ce_per_tok = F.cross_entropy(t_logits, t_labels, reduction="none")
            w_t = torch.tensor(s["target_weights"], dtype=torch.float32, device="cuda")
            loss = (ce_per_tok * w_t).sum() / w_t.sum().clamp_min(1e-6)
            loss = loss * s["sample_weight"] / grad_accum
            loss.backward()
            step_loss += float(loss.item())

            # Track actual per-category cross-entropy contribution on final 30% of steps
            if opt_step > int(0.7 * max_opt_steps):
                ce_vals = ce_per_tok.detach().cpu().tolist()
                for c_name, ce_v in zip(s["target_cats"], ce_vals):
                    cat_ce_sum[c_name] += ce_v
                    cat_ce_cnt[c_name] += 1

            del inp, out, t_logits, ce_per_tok, w_t, loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(step_loss)
        if opt_step % 15 == 0 or opt_step == max_opt_steps:
            print(f"  [P5:{run_name}] step {opt_step}/{max_opt_steps} loss={np.mean(losses[-20:]):.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tok.save_pretrained(str(final_dir))

    tot_ce = max(1e-9, sum(cat_ce_sum.values()))
    summary = {
        "run_name": run_name,
        "base_model": base_dir.name,
        "data_path": str(data_path),
        "n_samples": len(samples),
        "max_opt_steps": max_opt_steps,
        "grad_accum": grad_accum,
        "exposures_per_sample": round(total_micro / max(1, len(samples)), 3),
        "decision_token_weight": decision_token_weight,
        "final_loss_avg20": round(float(np.mean(losses[-20:])), 4),
        "late_stage_actual_ce_share_by_category": {k: round(cat_ce_sum[k] / tot_ce, 4) for k in cat_ce_sum},
        "late_stage_mean_ce_by_category": {k: round(cat_ce_sum[k] / max(1, cat_ce_cnt[k]), 4) for k in cat_ce_sum},
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    meta_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def train_lightweight_o3o2_routers() -> dict[str, Any]:
    """Train O3+O2+V1 Binary Selective Escalation LR and Multi-Class Action Router LR strictly on Train S2 data."""
    rows = [json.loads(l) for l in (H4_DATA_DIR / "sft_s2_o3_hard.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    init_rows = [r for r in rows if r["stage"] == "initial_c0"]

    def _obs_to_text_and_num(obs: dict[str, Any]) -> tuple[list[float], str]:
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

    # 1. Binary Selective Escalation (initial_c0: Commit=0 vs Continue=1)
    X_bin_num, X_bin_txt, y_bin = [], [], []
    for r in init_rows:
        n, t = _obs_to_text_and_num(r["observation"])
        X_bin_num.append(n); X_bin_txt.append(t)
        op = json.loads(r["target_json"])["op"]
        y_bin.append(0 if op == "Commit" else 1)

    sc_bin = StandardScaler().fit(X_bin_num)
    vec_bin = TfidfVectorizer(max_features=250, ngram_range=(1, 2)).fit(X_bin_txt)
    X_bin = np.hstack([sc_bin.transform(X_bin_num), vec_bin.transform(X_bin_txt).toarray()])
    clf_bin = LogisticRegression(max_iter=1000, C=1.0).fit(X_bin, y_bin)

    # 2. Multi-class action router (all states: Commit / Escalate_QTrue / Escalate_QFalse / Escalate_V1 / Fork / Decompose / Merge)
    X_mc_num, X_mc_txt, y_mc = [], [], []
    for r in rows:
        n, t = _obs_to_text_and_num(r["observation"])
        X_mc_num.append(n); X_mc_txt.append(t)
        tj = json.loads(r["target_json"])
        op = tj["op"]
        if op == "Escalate":
            a = tj.get("args", {})
            lbl = "Escalate_V1" if a.get("use_v1") else ("Escalate_QTrue" if a.get("quarantine", True) else "Escalate_QFalse")
        else:
            lbl = op
        y_mc.append(lbl)

    sc_mc = StandardScaler().fit(X_mc_num)
    vec_mc = TfidfVectorizer(max_features=300, ngram_range=(1, 2)).fit(X_mc_txt)
    X_mc = np.hstack([sc_mc.transform(X_mc_num), vec_mc.transform(X_mc_txt).toarray()])
    clf_mc = LogisticRegression(max_iter=1000, C=1.0).fit(X_mc, y_mc)

    bundle = {
        "bin": {"scaler": sc_bin, "vec": vec_bin, "clf": clf_bin},
        "mc": {"scaler": sc_mc, "vec": vec_mc, "clf": clf_mc},
    }
    out_pkl = H4_SFT_DIR / "lightweight_o3o2_routers.pkl"
    with out_pkl.open("wb") as f:
        pickle.dump(bundle, f)
    info = {
        "n_init_states_bin": len(init_rows),
        "bin_continue_rate": round(float(np.mean(y_bin)), 4),
        "n_all_states_mc": len(rows),
        "mc_classes": list(clf_mc.classes_),
    }
    (H4_SFT_DIR / "lightweight_routers_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("[P5] Trained lightweight O3+O2+V1 routers:", info, flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="all", help="all | ablation_17b | scaling | light")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    if args.only in ("all", "light"):
        results["lightweight_routers"] = train_lightweight_o3o2_routers()

    if args.only in ("all", "ablation_17b"):
        # Progressive ablation on Qwen3-1.7B: S1 -> S2 -> S3 -> S4
        ablation_runs = [
            ("S1_17b_o1_hard", MODEL_17B_DIR, H4_DATA_DIR / "sft_s1_o1_hard.jsonl", 1.0),
            ("S2_17b_o3_hard", MODEL_17B_DIR, H4_DATA_DIR / "sft_s2_o3_hard.jsonl", 1.0),
            ("S3_17b_o3_multigood", MODEL_17B_DIR, H4_DATA_DIR / "sft_s3_o3_multigood.jsonl", 1.0),
            ("S4_17b_o3_multigood_w3x", MODEL_17B_DIR, H4_DATA_DIR / "sft_s4_o3_multigood_weighted.jsonl", 3.0),
        ]
        for rname, bdir, dpath, dw in ablation_runs:
            results[rname] = train_one_sft_run(rname, bdir, dpath, decision_token_weight=dw, max_opt_steps=160)

    if args.only in ("all", "scaling"):
        # Scaling controls on S4 config: Qwen3-0.6B and Qwen3-4B
        for rname, bdir in [("S4_06b_o3_multigood_w3x", MODEL_06B_DIR), ("S4_4b_o3_multigood_w3x", MODEL_4B_DIR)]:
            if bdir.exists():
                results[rname] = train_one_sft_run(rname, bdir, H4_DATA_DIR / "sft_s4_o3_multigood_weighted.jsonl", decision_token_weight=3.0, max_opt_steps=160)

    (H4_SFT_DIR / "sft_matrix_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== PHASE 5 SFT MATRIX SUMMARY ===")
    for k, v in results.items():
        if isinstance(v, dict) and "final_loss_avg20" in v:
            print(f"  {k:28s} | loss={v['final_loss_avg20']:.4f} | CE_share={v['late_stage_actual_ce_share_by_category']} | {v['elapsed_min']}m")


if __name__ == "__main__":
    main()
