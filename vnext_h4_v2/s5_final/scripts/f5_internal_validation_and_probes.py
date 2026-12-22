"""F5: Fast Internal Validation, Absolute & Relative Policy Probes, and Value Representation Check.

Evaluates S4_orig, S5_A, S5_B, S5_C, S5_D on a compact high-leverage 60-state probe set:
  - Original 18 fixed probes (Logic/Math/Code x Init/Mid)
  - 18 unseen internal_val natural states (3/subdomain)
  - 12 mid_post_merge states (new stage!)
  - 12 Tier-A bidirectional E vs M states (6 E>M, 6 M>E)
Plus F5.2 frozen hidden representation probe (linear + nonlinear MLP) on S5_C/S5_D vs S4_orig (AUROC 0.494)
and direct evaluation of S5_C's trained aux_value_head.pt!

Zero new API calls. Zero Val230/Test leakage.
Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/:
  - s5_internal_validation.json
  - s5_conditional_learning_diagnostics.md
"""
from __future__ import annotations

import collections
import copy
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

warnings.filterwarnings("ignore")

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.runtime_h4 import ALL_H4_OPS
from vnext_h4_v2 import H4V2_SFT_DIR, H4V2_STATES_DIR, MODEL_06B_DIR
from vnext_h4_v2.p12_collapse_forensic_probe import build_fixed_probe_states

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_FINAL = PROJECT_ROOT / "vnext_h4_v2" / "s5_final"
RAW_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale" / "raw"
MODEL_DIR = S5_FINAL / "models"


def _score_ops_kv(model: Any, tok: Any, prompt_ids: list[int], op_items: list[tuple[str, str]]) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    """Single prompt pass with KV-cache -> returns (op_probs, raw_lps, pre_action_hidden_vec)."""
    raw_lps = {}
    with torch.no_grad():
        p_inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        p_out = model(input_ids=p_inp, output_hidden_states=True, use_cache=True)
        pkv_base = p_out.past_key_values
        first_lp = F.log_softmax(p_out.logits[0, -1, :].float(), dim=-1)
        h_last = p_out.hidden_states[-1][0, -1, :].float().cpu().numpy()
        for k, suf in op_items:
            s_ids = tok.encode(suf, add_special_tokens=False)
            lp = float(first_lp[s_ids[0]].item())
            if len(s_ids) > 1:
                pkv = copy.deepcopy(pkv_base)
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
    return probs, raw_lps, h_last


def main() -> None:
    t0 = time.time()
    val_df = pd.read_parquet(S5_FINAL / "s5_value_dataset.parquet")
    obs_map: dict[str, dict[str, Any]] = {}
    for p in [
        H4V2_STATES_DIR / "train_branch_states_v2.jsonl",
        RAW_DIR / "blockA_240_new_tasks.jsonl",
        RAW_DIR / "blockB_60_new_mid_states.jsonl",
    ]:
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                obs_map[o["state_id"]] = o["obs_o3_o2_v1"]

    # Build compact 60-state probe set
    probes = []
    for p in build_fixed_probe_states():
        probes.append({"id": p["id"], "group": "orig18", "subdomain": p["subdomain"], "stage": p["stage"], "obs": p["obs"], "dq": np.nan, "c0_pass": -1})

    # 18 unseen internal_val initial_c0 natural states (3 per subdomain)
    iv_init = val_df[(val_df["split"] == "internal_val") & (val_df["stage"] == "initial_c0") & (val_df["action_key"] == "Commit")]
    for sd, grp in iv_init.groupby("subdomain"):
        for _, r in grp.head(3).iterrows():
            probes.append({"id": r["state_id"], "group": "unseen_natural_init", "subdomain": sd, "stage": "initial_c0", "obs": obs_map[r["state_id"]], "dq": np.nan, "c0_pass": int(r["c0_passed"])})

    # Mid E vs M table (for Tier-A bidirectional + mid_post_merge + F5.2 hidden repr probe!)
    mid_piv = val_df[val_df["stage"].isin(["mid_post_decompose", "mid_post_fork", "mid_post_merge"])].pivot_table(
        index=["state_id", "task_id", "subdomain", "stage", "split"], columns="action_key", values="q_hat_pass", aggfunc="first"
    ).reset_index().dropna(subset=["Escalate_QTrue", "Merge"])
    mid_piv["dq"] = mid_piv["Escalate_QTrue"] - mid_piv["Merge"]

    # 12 mid_post_merge states
    for _, r in mid_piv[mid_piv["stage"] == "mid_post_merge"].head(12).iterrows():
        probes.append({"id": r["state_id"], "group": "mid_post_merge", "subdomain": r["subdomain"], "stage": "mid_post_merge", "obs": obs_map[r["state_id"]], "dq": float(r["dq"]), "c0_pass": -1})

    # 20 bidirectional E vs M states (10 E>M + 10 M>E)
    e_gt_m = mid_piv[mid_piv["dq"] >= 0.30].head(10)
    m_gt_e = mid_piv[mid_piv["dq"] <= -0.30].head(10)
    seen_p = {p["id"] for p in probes}
    for _, r in pd.concat([e_gt_m, m_gt_e]).iterrows():
        if r["state_id"] not in seen_p:
            probes.append({"id": r["state_id"], "group": "bidir_em_mid", "subdomain": r["subdomain"], "stage": r["stage"], "obs": obs_map[r["state_id"]], "dq": float(r["dq"]), "c0_pass": -1})
            seen_p.add(r["state_id"])

    # Also add ~40 neutral mid states so F5.2 hidden probe has ~70 mid states (with task_id for GroupKFold!)
    mid_tid_map = dict(zip(mid_piv["state_id"], mid_piv["task_id"]))
    for _, r in mid_piv[mid_piv["dq"] == 0.0].head(35).iterrows():
        if r["state_id"] not in seen_p:
            probes.append({"id": r["state_id"], "group": "neutral_mid_repr", "subdomain": r["subdomain"], "stage": r["stage"], "obs": obs_map[r["state_id"]], "dq": 0.0, "c0_pass": -1})
            seen_p.add(r["state_id"])

    print(f"[F5] Total compact probes: {len(probes)}", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    ckpts = [
        ("S4_orig", H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"),
        ("S5_A_expanded_sft", MODEL_DIR / "S5_A_expanded_sft" / "final"),
        ("S5_B_gen_pref", MODEL_DIR / "S5_B_gen_pref" / "final"),
        ("S5_C_gen_value", MODEL_DIR / "S5_C_gen_value" / "final"),
        ("S5_D_joint_gen_val_pref", MODEL_DIR / "S5_D_joint_gen_val_pref" / "final"),
    ]
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]
    p_ids_map = {p["id"]: tok.encode(format_h4_prompt(tok, p["obs"]), add_special_tokens=False)[:1400] for p in probes}

    per_ckpt = {}
    hidden_by_ckpt: dict[str, dict[str, np.ndarray]] = {}
    holder = None
    for cname, cpath in ckpts:
        if not (cpath / "adapter_config.json").exists():
            continue
        ct0 = time.time()
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(cpath), adapter_name=cname)
        else:
            holder.load_adapter(str(cpath), adapter_name=cname)
        holder.set_adapter(cname)
        holder.eval()

        st_map = {}
        h_map = {}
        for pr in probes:
            probs, raw_lps, h_vec = _score_ops_kv(holder, tok, p_ids_map[pr["id"]], op_items)
            st_map[pr["id"]] = {
                "group": pr["group"],
                "subdomain": pr["subdomain"],
                "stage": pr["stage"],
                "dq": None if (isinstance(pr["dq"], float) and math.isnan(pr["dq"])) else pr["dq"],
                "c0_pass": pr["c0_pass"],
                "op_probs": probs,
                "d_em": round(float(raw_lps["Escalate"] - raw_lps["Merge"]), 5),
                "greedy_op": max(probs.items(), key=lambda kv: kv[1])[0],
            }
            h_map[pr["id"]] = h_vec
        per_ckpt[cname] = st_map
        hidden_by_ckpt[cname] = h_map
        print(f"  [F5] Probed {cname} in {time.time()-ct0:.1f}s", flush=True)

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()

    # F5.1 & F5.2 Analysis
    s4_ref = per_ckpt["S4_orig"]
    mid_probe_ids = [p["id"] for p in probes if p["id"] in mid_tid_map]
    y_mid_dq = np.array([next(p["dq"] for p in probes if p["id"] == sid) for sid in mid_probe_ids], dtype=float)
    g_mid_tid = np.array([mid_tid_map[sid] for sid in mid_probe_ids])
    diff_mask = np.abs(y_mid_dq) >= 0.30
    y_diff_bin = (y_mid_dq[diff_mask] > 0).astype(int)

    summary = {}
    for cname, st_map in per_ckpt.items():
        # Orig18 delta_d vs S4
        o18_dd = np.array([st_map[p["id"]]["d_em"] - s4_ref[p["id"]]["d_em"] for p in probes if p["group"] == "orig18"])
        b_o18 = float(o18_dd.mean())
        tot_e = float(np.mean(o18_dd ** 2))
        glob_share = float((b_o18 ** 2) / tot_e) if tot_e > 1e-12 else 0.0

        # Absolute d_em and relative delta_d correlation with empirical dq on mid states!
        abs_d = np.array([st_map[sid]["d_em"] for sid in mid_probe_ids])
        rel_dd = np.array([st_map[sid]["d_em"] - s4_ref[sid]["d_em"] for sid in mid_probe_ids])
        abs_corr = round(float(np.corrcoef(abs_d, y_mid_dq)[0, 1]), 4) if np.std(abs_d) > 1e-8 else 0.0
        rel_corr = round(float(np.corrcoef(rel_dd, y_mid_dq)[0, 1]), 4) if np.std(rel_dd) > 1e-8 else 0.0
        abs_auroc = round(float(roc_auc_score(y_diff_bin, abs_d[diff_mask])), 4) if len(np.unique(y_diff_bin)) == 2 else 0.5

        # Mean absolute d_em on E>M vs M>E
        d_on_e = round(float(abs_d[y_mid_dq >= 0.30].mean()), 4)
        d_on_m = round(float(abs_d[y_mid_dq <= -0.30].mean()), 4)

        # Unseen natural c0_pass Commit retention
        c0p_probs = [st_map[p["id"]]["op_probs"]["Commit"] for p in probes if p["group"] == "unseen_natural_init" and p["c0_pass"] == 1]

        # F5.2 Frozen hidden representation probe (linear Ridge + nonlinear MLP via 5-fold GroupKFold)
        X_h = np.vstack([hidden_by_ckpt[cname][sid] for sid in mid_probe_ids])
        gkf = GroupKFold(n_splits=5)
        oof_lin = np.zeros(len(mid_probe_ids))
        oof_mlp = np.zeros(len(mid_probe_ids))
        for tr, va in gkf.split(X_h, y_mid_dq, g_mid_tid):
            sc = StandardScaler().fit(X_h[tr])
            oof_lin[va] = Ridge(alpha=500.0).fit(sc.transform(X_h[tr]), y_mid_dq[tr]).predict(sc.transform(X_h[va]))
            pca = PCA(n_components=min(24, len(tr) - 1), random_state=42).fit(sc.transform(X_h[tr]))
            oof_mlp[va] = MLPRegressor(hidden_layer_sizes=(32,), alpha=2.0, max_iter=300, random_state=42).fit(
                pca.transform(sc.transform(X_h[tr])), y_mid_dq[tr]
            ).predict(pca.transform(sc.transform(X_h[va])))

        lin_auroc = round(float(roc_auc_score(y_diff_bin, oof_lin[diff_mask])), 4) if len(np.unique(y_diff_bin)) == 2 else 0.5
        mlp_auroc = round(float(roc_auc_score(y_diff_bin, oof_mlp[diff_mask])), 4) if len(np.unique(y_diff_bin)) == 2 else 0.5

        # Direct aux_value_head.pt check for S5_C / S5_D
        aux_head_auroc = None
        aux_p = MODEL_DIR / cname / "final" / "aux_value_head.pt"
        if aux_p.exists():
            sd_w = torch.load(aux_p, map_location="cpu")
            W = sd_w["weight"].numpy()  # [7, H]; slot 1=Merge, slot 2=Escalate_QTrue
            b = sd_w["bias"].numpy()
            logits_v = X_h @ W.T + b
            probs_v = 1.0 / (1.0 + np.exp(-logits_v))
            pred_dq_head = probs_v[:, 2] - probs_v[:, 1]
            aux_head_auroc = round(float(roc_auc_score(y_diff_bin, pred_dq_head[diff_mask])), 4) if len(np.unique(y_diff_bin)) == 2 else 0.5

        summary[cname] = {
            "orig18_delta_d_mean_b": round(b_o18, 4),
            "orig18_global_const_energy": round(glob_share, 4),
            "mid_abs_d_corr_with_dq": abs_corr,
            "mid_abs_d_diff_auroc": abs_auroc,
            "mid_rel_dd_corr_with_dq": rel_corr,
            "mid_abs_d_on_E_gt_M": d_on_e,
            "mid_abs_d_on_M_gt_E": d_on_m,
            "mid_abs_d_separation_E_minus_M": round(d_on_e - d_on_m, 4),
            "unseen_c0_pass_mean_P_Commit": round(float(np.mean(c0p_probs)), 4) if c0p_probs else 0.0,
            "hidden_repr_linear_probe_auroc": lin_auroc,
            "hidden_repr_mlp_probe_auroc": mlp_auroc,
            "aux_value_head_em_auroc": aux_head_auroc,
        }

    out = {"schema_version": "s5_internal_validation_v1", "elapsed_sec": round(time.time() - t0, 2), "n_probes": len(probes), "n_mid_diff_probes": int(diff_mask.sum()), "models": summary}
    (S5_FINAL / "s5_internal_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = []
    for cname, v in summary.items():
        rows.append(
            f"| `{cname}` | {v['mid_abs_d_diff_auroc']:.3f} | {v['mid_abs_d_corr_with_dq']:+.3f} | {v['mid_abs_d_separation_E_minus_M']:+.3f} | "
            f"{v['orig18_delta_d_mean_b']:+.2f} ({v['orig18_global_const_energy']:.1%}) | {v['hidden_repr_linear_probe_auroc']:.3f} / {v['hidden_repr_mlp_probe_auroc']:.3f} | "
            f"{str(v['aux_value_head_em_auroc'])} | {v['unseen_c0_pass_mean_P_Commit']:.3f} |"
        )
    md = f"""# F5: S5 Internal Validation & State-Conditioned Representation Diagnostics

| Model | Abs $d(s)$ `E vs M` AUROC | Abs $\\text{{corr}}(d, \\Delta Q)$ | Abs Sep (`E>M` - `M>E`) | Orig18 $\\Delta d$ vs S4 ($b$, Glob%) | Hidden Repr Probe (Lin / MLP AUROC) | Aux Value Head AUROC | Unseen `c0_pass` $P(\\text{{Commit}})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}
"""
    (S5_FINAL / "s5_conditional_learning_diagnostics.md").write_text(md, encoding="utf-8")
    print(f"\n[F5] Completed in {time.time()-t0:.1f}s!")
    for cname, v in summary.items():
        print(f"  {cname:24s} | abs_AUROC={v['mid_abs_d_diff_auroc']:.3f} abs_r={v['mid_abs_d_corr_with_dq']:+.3f} sep={v['mid_abs_d_separation_E_minus_M']:+.3f} | repr_lin={v['hidden_repr_linear_probe_auroc']:.3f} repr_mlp={v['hidden_repr_mlp_probe_auroc']:.3f} aux={v['aux_value_head_em_auroc']} | P(Commit)={v['unseen_c0_pass_mean_P_Commit']:.3f}")


if __name__ == "__main__":
    main()
