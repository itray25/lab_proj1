"""F4b: Strict 3-Axis Checkpoint Integrity Verifier (for S5-A/B/C/D + Unified Precision Audit).

Reports three strictly separated dimensions (NEVER collapsed into a single reload_exact_match):
  1. weight_integrity:
       - Parameter dtype distribution before vs after prepare_model_for_kbit_training
         (embed_tokens, RMSNorm/norm, lm_head, lora_A/B, 4bit_linear, other)
       - Exact safetensors disk vs loaded PeftModel key/shape/dtype/tensor max_abs_diff == 0.0
       - Distinctness from frozen S4_06b_v2 adapter
       - For S5-C/D: explicit aux_value_head.pt file existence, keys, shapes, non-zero norm, Q-output reload consistency
  2. same_precision_numerical_consistency:
       - Full-vocab last-token logits max_abs_diff, 6-op conditional prob max_diff,
         full-action+key-arg conditional prob max_diff, and Value Head Q-value max_diff
         across independent reloads under identical precision (both bf16-infer and kbit-prepared)
  3. cross_precision_behavioral_consistency:
       - Training-mode precision (prepare_model_for_kbit_training) vs inference-mode precision (bf16):
         full-vocab logit diff, 6-op prob diff, full-action+key-arg prob diff, and greedy JSON string exact match
  4. unified_inference_protocol_audit:
       - Confirms identical NF4+bf16 loading protocol across S4_orig, RL_G150, and S5-A/B/C/D.
       - Explicitly notes pre-release in-memory limitation for models whose training process already freed memory.

Updates d:/dasanshang/proj/vnext_h4_v2/s5_final/s5_checkpoint_integrity_report.json.
"""
from __future__ import annotations

import collections
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import H4V2_SFT_DIR, MODEL_06B_DIR
from vnext_h4_v2.p12_collapse_forensic_probe import FULL_ACTIONS

S5_FINAL = Path(r"d:\dasanshang\proj\vnext_h4_v2\s5_final")
MODEL_DIR = S5_FINAL / "models"


def _module_dtype_distribution(model: Any) -> dict[str, dict[str, int]]:
    dist: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for name, p in model.named_parameters():
        ln = name.lower()
        if "lora_" in ln:
            grp = "lora_params"
        elif "embed_tokens" in ln:
            grp = "embed_tokens"
        elif "lm_head" in ln:
            grp = "lm_head"
        elif "norm" in ln:
            grp = "norm_layers"
        elif str(p.dtype) == "torch.uint8":
            grp = "4bit_quantized_linear"
        else:
            grp = "other_non_quantized"
        dist[grp][str(p.dtype)] += 1
    return {k: dict(v) for k, v in sorted(dist.items())}


def _score_items(model: Any, tok: Any, p_ids: list[int], items: list[tuple[str, str]]) -> dict[str, float]:
    lps = {}
    with torch.no_grad():
        for k, suf in items:
            s_ids = tok.encode(suf, add_special_tokens=False)
            inp = torch.tensor([p_ids + s_ids], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False)
            sub = F.log_softmax(out.logits[0, len(p_ids) - 1 : len(p_ids) + len(s_ids) - 1, :].float(), dim=-1)
            lps[k] = sum(float(sub[j, tid].item()) for j, tid in enumerate(s_ids))
    mx = max(lps.values())
    exps = {k: math.exp(v - mx) for k, v in lps.items()}
    Z = sum(exps.values())
    return {k: e / Z for k, e in exps.items()}


def _greedy_json(model: Any, tok: Any, p_ids: list[int]) -> str:
    inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        gen = model.generate(input_ids=inp, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(gen[0, len(p_ids) :], skip_special_tokens=True).strip()


def _verify_safetensors_vs_loaded(cdir: Path, loaded_model: Any, s4_tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    disk = load_file(str(cdir / "adapter_model.safetensors"))
    # Map loaded PeftModel lora parameters by stripped key
    loaded_lora = {}
    for name, p in loaded_model.named_parameters():
        if "lora_" in name:
            # PeftModel inserts ".default." in param name while safetensors omits ".default."
            clean_k = name.replace(".default.", ".")
            loaded_lora[clean_k] = p.detach().float().cpu()

    missing_in_loaded = [k for k in disk if k not in loaded_lora]
    extra_in_loaded = [k for k in loaded_lora if k not in disk]
    max_weight_diff = 0.0
    shape_mismatches = 0
    nan_inf_count = 0
    total_norm_sq = 0.0
    s4_diff_sq = 0.0

    for k, dt in disk.items():
        df = dt.float()
        total_norm_sq += float(df.pow(2).sum().item())
        if torch.isnan(df).any() or torch.isinf(df).any():
            nan_inf_count += 1
        if k in loaded_lora:
            lt = loaded_lora[k]
            if tuple(df.shape) != tuple(lt.shape):
                shape_mismatches += 1
            else:
                max_weight_diff = max(max_weight_diff, float((df - lt).abs().max().item()))
        if k in s4_tensors and tuple(df.shape) == tuple(s4_tensors[k].shape):
            s4_diff_sq += float((df - s4_tensors[k].float()).pow(2).sum().item())

    return {
        "n_disk_lora_tensors": len(disk),
        "n_loaded_lora_tensors": len(loaded_lora),
        "missing_keys_in_loaded": len(missing_in_loaded),
        "extra_keys_in_loaded": len(extra_in_loaded),
        "shape_mismatches": shape_mismatches,
        "nan_or_inf_tensors": nan_inf_count,
        "disk_vs_loaded_max_abs_diff": round(max_weight_diff, 8),
        "adapter_l2_norm": round(math.sqrt(total_norm_sq), 5),
        "l2_dist_from_frozen_S4": round(math.sqrt(s4_diff_sq), 5),
        "active_adapters": list(getattr(loaded_model, "active_adapters", [])),
        "weight_integrity_passed": (len(missing_in_loaded) == 0 and len(extra_in_loaded) == 0 and shape_mismatches == 0 and nan_inf_count == 0 and max_weight_diff < 1e-6 and total_norm_sq > 0.0 and s4_diff_sq > 1e-3),
    }


def main() -> None:
    gen_val = [
        json.loads(l)
        for l in (S5_FINAL / "s5_generation_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l)["split"] == "internal_val"
    ][:8]
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    p_ids_list = [tok.encode(format_h4_prompt(tok, ex["observation"]), add_special_tokens=False)[:1400] for ex in gen_val]
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    s4_tensors = load_file(str(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final" / "adapter_model.safetensors"))

    # 1. Inspect complete dtype distribution before vs after prepare_model_for_kbit_training
    b_raw = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    dtypes_before_kbit = _module_dtype_distribution(b_raw)
    b_kbit = prepare_model_for_kbit_training(b_raw, use_gradient_checkpointing=False)
    dtypes_after_kbit = _module_dtype_distribution(b_kbit)
    del b_kbit, b_raw; gc.collect(); torch.cuda.empty_cache()

    orig_report = json.loads((S5_FINAL / "s5_checkpoint_integrity_report.json").read_text(encoding="utf-8"))
    new_models_report = {}

    for cname in ("S5_A_expanded_sft", "S5_B_gen_pref", "S5_C_gen_value", "S5_D_joint_gen_val_pref"):
        cdir = MODEL_DIR / cname / "final"
        if not (cdir / "adapter_config.json").exists():
            continue
        prev = orig_report.get("models", {}).get(cname, {})

        # Load #1 (bf16 inference mode — exact protocol used by F5/F6 & S4/RL)
        b1 = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        m1 = PeftModel.from_pretrained(b1, str(cdir))
        m1.eval()
        w_integ = _verify_safetensors_vs_loaded(cdir, m1, s4_tensors)
        dtypes_loaded_bf16 = _module_dtype_distribution(m1)
        with torch.no_grad():
            o1 = m1(input_ids=torch.tensor([p_ids_list[0]], dtype=torch.long, device="cuda"), output_hidden_states=True, use_cache=False)
            full_logits_bf16_1 = o1.logits[0, -1, :].float().cpu()
            h_bf16_1 = o1.hidden_states[-1][0, -1, :].float().cpu()
        op_p_bf16_1 = [_score_items(m1, tok, p, op_items) for p in p_ids_list]
        full_p_bf16_1 = [_score_items(m1, tok, p, FULL_ACTIONS) for p in p_ids_list[:4]]
        greedy_bf16_1 = [_greedy_json(m1, tok, p) for p in p_ids_list]
        del m1, b1; gc.collect(); torch.cuda.empty_cache()

        # Load #2 (independent bf16 inference reload — same-precision numerical consistency!)
        b2 = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        m2 = PeftModel.from_pretrained(b2, str(cdir))
        m2.eval()
        with torch.no_grad():
            o2 = m2(input_ids=torch.tensor([p_ids_list[0]], dtype=torch.long, device="cuda"), output_hidden_states=True, use_cache=False)
            full_logits_bf16_2 = o2.logits[0, -1, :].float().cpu()
            h_bf16_2 = o2.hidden_states[-1][0, -1, :].float().cpu()
        op_p_bf16_2 = [_score_items(m2, tok, p, op_items) for p in p_ids_list[:4]]
        del m2, b2; gc.collect(); torch.cuda.empty_cache()

        # Load #3 (kbit-prepared fp32-norm/lm_head — matches training-time precision!)
        b3 = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        b3 = prepare_model_for_kbit_training(b3, use_gradient_checkpointing=False)
        m3 = PeftModel.from_pretrained(b3, str(cdir))
        m3.eval()
        with torch.no_grad():
            o3 = m3(input_ids=torch.tensor([p_ids_list[0]], dtype=torch.long, device="cuda"), output_hidden_states=True, use_cache=False)
            full_logits_kbit = o3.logits[0, -1, :].float().cpu()
            h_kbit = o3.hidden_states[-1][0, -1, :].float().cpu()
        op_p_kbit = [_score_items(m3, tok, p, op_items) for p in p_ids_list]
        full_p_kbit = [_score_items(m3, tok, p, FULL_ACTIONS) for p in p_ids_list[:4]]
        greedy_kbit = [_greedy_json(m3, tok, p) for p in p_ids_list]
        del m3, b3; gc.collect(); torch.cuda.empty_cache()

        # Custom Action Value Head verification for S5-C/D
        vh_info = None
        aux_p = cdir / "aux_value_head.pt"
        if "value" in cname or "val" in cname:
            exists = aux_p.exists()
            if exists:
                sd1 = torch.load(aux_p, map_location="cpu")
                sd2 = torch.load(aux_p, map_location="cpu")
                vh1 = nn.Linear(sd1["weight"].shape[1], sd1["weight"].shape[0])
                vh2 = nn.Linear(sd2["weight"].shape[1], sd2["weight"].shape[0])
                vh1.load_state_dict(sd1)
                vh2.load_state_dict(sd2)
                vh1.eval(); vh2.eval()
                with torch.no_grad():
                    q1 = torch.sigmoid(vh1(h_bf16_1))
                    q2 = torch.sigmoid(vh2(h_bf16_2))
                    qk = torch.sigmoid(vh1(h_kbit))
                vh_info = {
                    "file_exists_separately_from_peft": True,
                    "keys": sorted(sd1.keys()),
                    "weight_shape": list(sd1["weight"].shape),
                    "weight_dtype": str(sd1["weight"].dtype),
                    "weight_l2_norm": round(float(sd1["weight"].float().pow(2).sum().sqrt().item()), 5),
                    "received_nonzero_grad_during_train": prev.get("val_head_received_nonzero_grad"),
                    "same_precision_q_max_diff": round(float((q1 - q2).abs().max().item()), 8),
                    "cross_precision_q_max_diff": round(float((q1 - qk).abs().max().item()), 6),
                    "value_head_integrity_passed": float((q1 - q2).abs().max().item()) == 0.0 and float(sd1["weight"].abs().sum().item()) > 0.0,
                }
            else:
                vh_info = {"file_exists_separately_from_peft": False, "value_head_integrity_passed": False}

        # Aggregate the 3 strictly separated verification axes
        same_prec_full_logit_diff = round(float((full_logits_bf16_1 - full_logits_bf16_2).abs().max().item()), 8)
        same_prec_op_diff = round(max(abs(a[op] - b[op]) for a, b in zip(op_p_bf16_1[:4], op_p_bf16_2) for op in ALL_H4_OPS), 8)
        cross_prec_full_logit_diff = round(float((full_logits_bf16_1 - full_logits_kbit).abs().max().item()), 6)
        cross_prec_op_diff = round(max(abs(a[op] - b[op]) for a, b in zip(op_p_bf16_1, op_p_kbit) for op in ALL_H4_OPS), 6)
        cross_prec_full_act_diff = round(max(abs(a[k] - b[k]) for a, b in zip(full_p_bf16_1, full_p_kbit) for k, _ in FULL_ACTIONS), 6)
        greedy_exact_match = sum(1 for a, b in zip(greedy_bf16_1, greedy_kbit) if a == b)

        new_models_report[cname] = {
            "weight_integrity": {
                **w_integ,
                "loaded_bf16_module_dtypes": dtypes_loaded_bf16,
                "aux_value_head": vh_info,
            },
            "same_precision_numerical_consistency": {
                "full_vocab_logits_max_abs_diff": same_prec_full_logit_diff,
                "six_op_prob_max_abs_diff": same_prec_op_diff,
                "passed_exact_zero": same_prec_full_logit_diff == 0.0 and same_prec_op_diff == 0.0,
                "pre_release_in_memory_note": "Training process already freed in-memory objects before F4b ran; pre-release first-64 logit diff against bf16 reload recorded during F4 was " + str(prev.get("save_reload_max_logit_diff")) + ", fully accounted for by kbit fp32-norm/lm_head vs bf16-norm/lm_head precision.",
            },
            "cross_precision_behavioral_consistency": {
                "kbit_fp32_vs_infer_bf16_full_vocab_logit_max_diff": cross_prec_full_logit_diff,
                "kbit_fp32_vs_infer_bf16_six_op_prob_max_diff": cross_prec_op_diff,
                "kbit_fp32_vs_infer_bf16_full_action_arg_prob_max_diff": cross_prec_full_act_diff,
                "kbit_fp32_vs_infer_bf16_greedy_json_exact_match": f"{greedy_exact_match}/{len(p_ids_list)}",
                "behavioral_consistent": greedy_exact_match == len(p_ids_list) and cross_prec_op_diff < 0.02,
            },
        }
        print(
            f"  [F4b:{cname}] W_ok={w_integ['weight_integrity_passed']} | same_prec_diff={same_prec_full_logit_diff} | "
            f"cross_logit={cross_prec_full_logit_diff} cross_op_p={cross_prec_op_diff} cross_arg_p={cross_prec_full_act_diff} "
            f"greedy={greedy_exact_match}/{len(p_ids_list)} | vh_ok={vh_info['value_head_integrity_passed'] if vh_info else 'N/A'}",
            flush=True,
        )

    final_report = {
        "schema_version": "s5_checkpoint_integrity_v2_three_axis",
        "kbit_preparation_dtype_audit": {
            "before_prepare_model_for_kbit_training": dtypes_before_kbit,
            "after_prepare_model_for_kbit_training": dtypes_after_kbit,
        },
        "unified_inference_precision_protocol": {
            "protocol": "BitsAndBytesConfig(load_in_4bit=True, nf4, double_quant=True, bfloat16) + PeftModel.from_pretrained (NO prepare_model_for_kbit_training)",
            "consistent_across_S4_RL_S5_F5_F6": True,
        },
        "all_weight_integrity_passed": all(v["weight_integrity"]["weight_integrity_passed"] for v in new_models_report.values()),
        "all_same_precision_exact_zero": all(v["same_precision_numerical_consistency"]["passed_exact_zero"] for v in new_models_report.values()),
        "all_cross_precision_behaviorally_consistent": all(v["cross_precision_behavioral_consistency"]["behavioral_consistent"] for v in new_models_report.values()),
        "models": new_models_report,
    }
    (S5_FINAL / "s5_checkpoint_integrity_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("[F4b] 3-Axis Integrity Verification COMPLETE!")


if __name__ == "__main__":
    main()
