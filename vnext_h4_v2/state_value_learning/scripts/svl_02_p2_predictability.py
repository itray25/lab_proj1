"""P2 & P5-Foundation: Zero-API State Value Predictability Benchmark & Observational Aliasing Audit.

Evaluates whether O3+O2+V1 observations (and frozen S4_06b_v2 hidden states) contain learnable
state-conditioned action-value signal beyond global bias and domain-only routing.

Strictly ZERO new Worker API calls. Strictly Train-internal 5-fold Group CV by task_id
(0 Val230 leakage, 0 Test access). Saves fixed Fold-0 internal validation split for P3/P4/P5.

Outputs under d:/dasanshang/proj/vnext_h4_v2/state_value_learning/:
  - internal_split_180tasks.json
  - cache/s4_hidden_720.npy
  - state_value_predictability_results.json
  - observation_discrimination_report.md
"""
from __future__ import annotations

import collections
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
from peft import PeftModel
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

warnings.filterwarnings("ignore")

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4_v2 import H4V2_SFT_DIR, H4V2_STATES_DIR, MODEL_06B_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"
CACHE_DIR = SVL_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return round(float(ece), 4)


def _pairwise_rank_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(y_true)
    wins = total = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[i] != y_true[j]:
                total += 1
                diff_t = y_true[i] - y_true[j]
                diff_p = y_pred[i] - y_pred[j]
                if diff_t * diff_p > 0:
                    wins += 1
                elif diff_p == 0:
                    wins += 0.5
    return round(float(wins / max(1, total)), 4)


def _extract_structured_features(branch_rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Build (1) history-only matrix, (2) full O3+V1 numeric matrix, (3) text snippets for TF-IDF."""
    subdomains = sorted({r["subdomain"] for r in branch_rows})
    stages = sorted({r["stage"] for r in branch_rows})
    sd_idx = {s: i for i, s in enumerate(subdomains)}
    st_idx = {s: i for i, s in enumerate(stages)}

    X_hist = []
    X_num = []
    texts = []
    o3_keys = sorted({
        k
        for r in branch_rows
        for k, v in (r["obs_o3_o2_v1"].get("O3_structural") or {}).items()
        if isinstance(v, (int, float, bool))
    })

    for r in branch_rows:
        obs = r["obs_o3_o2_v1"]
        cands = obs.get("candidates", [])
        v1s = obs.get("V1_deterministic", [])
        o3 = obs.get("O3_structural") or {}

        # History-only: stage one-hot + step + n_cands + source_op flags
        st_oh = [1.0 if st_idx[r["stage"]] == i else 0.0 for i in range(len(stages))]
        src_ops = [c.get("source_op", "") for c in cands]
        hist_vec = st_oh + [
            float(obs.get("step", 0)),
            float(len(cands)),
            float(sum(1 for x in src_ops if "Decompose" in x)),
            float(sum(1 for x in src_ops if "Fork" in x)),
            float(sum(1 for x in src_ops if "Escalate" in x)),
        ]
        X_hist.append(hist_vec)

        # Full O3+V1 numeric features + subdomain + stage
        sd_oh = [1.0 if sd_idx[r["subdomain"]] == i else 0.0 for i in range(len(subdomains))]
        latest_v1 = v1s[-1] if v1s else {}
        c0_v1 = v1s[0] if v1s else {}
        v1_pass_cnt = sum(1 for v in v1s if v.get("passed"))
        v1_err_min = min((v.get("n_errors", 0) for v in v1s), default=0)
        v1_err_max = max((v.get("n_errors", 0) for v in v1s), default=0)
        v1_err_latest = int(latest_v1.get("n_errors", 0))
        v1_err_c0 = int(c0_v1.get("n_errors", 0))
        v1_err_delta = v1_err_latest - v1_err_c0
        toks = [c.get("tokens", 0) for c in cands]
        trunc_cnt = sum(1 for c in cands if c.get("finish_reason") != "stop")

        num_vec = sd_oh + hist_vec + [
            float(bool(latest_v1.get("passed", False))),
            float(bool(c0_v1.get("passed", False))),
            float(v1_pass_cnt > 0),
            float(v1_pass_cnt),
            float(v1_err_latest),
            float(v1_err_c0),
            float(v1_err_min),
            float(v1_err_max),
            float(v1_err_delta),
            float(sum(toks)),
            float(toks[-1] if toks else 0),
            float(trunc_cnt),
            float(len(obs.get("artifacts", []))),
            float(len(obs.get("V2_grounded_evidence", []))),
            float(len(obs.get("O2_latest_snippet", ""))),
        ] + [float(o3.get(k, 0.0)) for k in o3_keys]
        X_num.append(num_vec)

        v1_txt = " ".join(v.get("summary", "") for v in v1s)
        snip = str(obs.get("O2_latest_snippet", ""))[:500]
        texts.append(f"{r['subdomain']} {r['stage']} {v1_txt} {snip}")

    return np.asarray(X_hist, dtype=np.float32), np.asarray(X_num, dtype=np.float32), texts, o3_keys


def _extract_or_load_s4_hidden(branch_rows: list[dict[str, Any]]) -> np.ndarray:
    """Extract last-token hidden states from frozen S4_06b_o3_multigood_w3x_v2 (cached on disk)."""
    cache_p = CACHE_DIR / "s4_hidden_720.npy"
    if cache_p.exists():
        arr = np.load(cache_p)
        if arr.shape[0] == len(branch_rows):
            print(f"[P2] Loaded cached frozen S4 hidden states: {arr.shape}", flush=True)
            return arr

    t0 = time.time()
    print("[P2] Extracting frozen S4_06b_v2 hidden states for 720 Train states on GPU...", flush=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2/final"))
    model.eval()

    vecs = []
    with torch.no_grad():
        for idx, r in enumerate(branch_rows):
            prompt = format_h4_prompt(tok, r["obs_o3_o2_v1"])
            ids = tok.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
            h_last = out.hidden_states[-1][0, -1, :].float().cpu().numpy()
            vecs.append(h_last)
            del inp, out
            if (idx + 1) % 180 == 0:
                print(f"  [P2:Hidden] {idx+1}/{len(branch_rows)} ({time.time()-t0:.1f}s)", flush=True)

    arr = np.vstack(vecs).astype(np.float32)
    np.save(cache_p, arr)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[P2] Saved frozen S4 hidden states {arr.shape} in {time.time()-t0:.1f}s", flush=True)
    return arr


def _build_group_folds(branch_rows: list[dict[str, Any]]) -> dict[str, int]:
    """5-fold stratified group split by task_id (0 task overlap across folds)."""
    task_info = {}
    for r in branch_rows:
        tid = r["task_id"]
        if tid not in task_info:
            task_info[tid] = {"subdomain": r["subdomain"], "has_em_diff": 0}
        if r["stage"] in ("mid_post_decompose", "mid_post_fork"):
            ao = r["action_outcomes"]
            if ao["Escalate_QTrue"]["passed"] != ao["Merge"]["passed"]:
                task_info[tid]["has_em_diff"] = 1

    tids = sorted(task_info.keys())
    strat = [f"{task_info[t]['subdomain']}_{task_info[t]['has_em_diff']}" for t in tids]
    # Fallback to subdomain if any stratum < 5
    cnts = collections.Counter(strat)
    strat_clean = [s if cnts[s] >= 5 else task_info[t]["subdomain"] for t, s in zip(tids, strat)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tid_to_fold: dict[str, int] = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(tids, strat_clean)):
        for vi in val_idx:
            tid_to_fold[tids[vi]] = fold_idx

    split_meta = {
        "schema_version": "svl_internal_split_180tasks_v1",
        "n_tasks": len(tids),
        "n_folds": 5,
        "fixed_internal_val_fold": 0,
        "fold_task_counts": dict(collections.Counter(tid_to_fold.values())),
        "tid_to_fold": tid_to_fold,
    }
    (SVL_DIR / "internal_split_180tasks.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    return tid_to_fold


def _eval_regression_cv(
    idx_mask: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    subdomains: np.ndarray,
    X_hist: np.ndarray,
    X_num: np.ndarray,
    texts: list[str],
    X_s4: np.ndarray,
) -> dict[str, Any]:
    """5-fold Group CV comparing 7 predictors on continuous ΔQ regression + pairwise ranking."""
    sel = np.where(idx_mask)[0]
    y_s = y[sel]
    f_s = folds[sel]
    sd_s = subdomains[sel]

    model_names = [
        "M1_GlobalFixed",
        "M2_DomainRouter",
        "M3_HistoryOnly_Ridge",
        "M4_O3O2V1_Numeric_Ridge",
        "M5_O3O2V1_NumTFIDF_MLP",
        "M6_FrozenS4_Hidden_Ridge",
        "M7_FrozenS4_Hidden_MLP",
    ]
    oof_preds = {m: np.zeros(len(sel), dtype=float) for m in model_names}

    for fold in range(5):
        tr = np.where(f_s != fold)[0]
        va = np.where(f_s == fold)[0]
        tr_g, va_g = sel[tr], sel[va]

        # M1: Global mean
        oof_preds["M1_GlobalFixed"][va] = float(y_s[tr].mean())

        # M2: Domain mean
        sd_means = {sd: float(y_s[tr][sd_s[tr] == sd].mean()) for sd in np.unique(sd_s[tr])}
        g_mean = float(y_s[tr].mean())
        oof_preds["M2_DomainRouter"][va] = [sd_means.get(sd, g_mean) for sd in sd_s[va]]

        # M3: History-only Ridge
        sc_h = StandardScaler().fit(X_hist[tr_g])
        reg_h = Ridge(alpha=10.0).fit(sc_h.transform(X_hist[tr_g]), y_s[tr])
        oof_preds["M3_HistoryOnly_Ridge"][va] = reg_h.predict(sc_h.transform(X_hist[va_g]))

        # M4: O3+O2+V1 Numeric Ridge
        sc_n = StandardScaler().fit(X_num[tr_g])
        reg_n = Ridge(alpha=30.0).fit(sc_n.transform(X_num[tr_g]), y_s[tr])
        oof_preds["M4_O3O2V1_Numeric_Ridge"][va] = reg_n.predict(sc_n.transform(X_num[va_g]))

        # M5: O3+O2+V1 Numeric + TF-IDF MLP
        vec = TfidfVectorizer(max_features=120, ngram_range=(1, 2)).fit([texts[i] for i in tr_g])
        Xtr_m5 = np.hstack([sc_n.transform(X_num[tr_g]), vec.transform([texts[i] for i in tr_g]).toarray()])
        Xva_m5 = np.hstack([sc_n.transform(X_num[va_g]), vec.transform([texts[i] for i in va_g]).toarray()])
        mlp_5 = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=300, random_state=42).fit(Xtr_m5, y_s[tr])
        oof_preds["M5_O3O2V1_NumTFIDF_MLP"][va] = mlp_5.predict(Xva_m5)

        # M6: Frozen S4 Hidden + PCA/Ridge
        sc_s4 = StandardScaler().fit(X_s4[tr_g])
        reg_s4 = Ridge(alpha=500.0).fit(sc_s4.transform(X_s4[tr_g]), y_s[tr])
        oof_preds["M6_FrozenS4_Hidden_Ridge"][va] = reg_s4.predict(sc_s4.transform(X_s4[va_g]))

        # M7: Frozen S4 Hidden + PCA(32) + MLP
        pca = PCA(n_components=min(32, len(tr) - 1), random_state=42).fit(sc_s4.transform(X_s4[tr_g]))
        mlp_7 = MLPRegressor(hidden_layer_sizes=(32,), alpha=2.0, max_iter=300, random_state=42).fit(
            pca.transform(sc_s4.transform(X_s4[tr_g])), y_s[tr]
        )
        oof_preds["M7_FrozenS4_Hidden_MLP"][va] = mlp_7.predict(pca.transform(sc_s4.transform(X_s4[va_g])))

    res = {}
    diff_mask = y_s != 0
    y_bin = (y_s[diff_mask] > 0).astype(int)
    for m in model_names:
        p = oof_preds[m]
        mae = round(float(mean_absolute_error(y_s, p)), 4)
        mse = round(float(mean_squared_error(y_s, p)), 4)
        corr = round(float(np.corrcoef(y_s, p)[0, 1]), 4) if np.std(p) > 1e-8 and np.std(y_s) > 1e-8 else 0.0
        pr_acc = _pairwise_rank_acc(y_s, p)

        # On differentiated subset (y != 0)
        p_diff = p[diff_mask]
        auroc = round(float(roc_auc_score(y_bin, p_diff)), 4) if len(np.unique(y_bin)) == 2 else 0.5
        # Threshold at 0.0 (natural sign of ΔQ) and median-calibrated
        pred_cls = (p_diff >= 0.0).astype(int)
        acc_diff = round(float(accuracy_score(y_bin, pred_cls)), 4) if len(y_bin) else 0.0
        bal_acc = round(float(balanced_accuracy_score(y_bin, pred_cls)), 4) if len(np.unique(y_bin)) == 2 else 0.5
        # Sigmoid prob for ECE
        prob_diff = 1.0 / (1.0 + np.exp(-3.0 * p_diff))
        ece = _ece(y_bin, prob_diff)

        # Within-domain pairwise rank accuracy (only domains with >=2 distinct y values)
        wd_ranks = {}
        for sd in sorted(np.unique(sd_s)):
            sm = sd_s == sd
            if len(np.unique(y_s[sm])) >= 2:
                wd_ranks[sd] = _pairwise_rank_acc(y_s[sm], p[sm])

        res[m] = {
            "n_states": int(len(y_s)),
            "n_diff_states": int(diff_mask.sum()),
            "mae": mae,
            "mse": mse,
            "pearson_r": corr,
            "pairwise_rank_acc": pr_acc,
            "diff_subset_acc_sign0": acc_diff,
            "diff_subset_balanced_acc": bal_acc,
            "diff_subset_auroc": auroc,
            "diff_subset_ece": ece,
            "within_domain_rank_acc": wd_ranks,
            "mean_within_domain_rank_acc": round(float(np.mean(list(wd_ranks.values()))), 4) if wd_ranks else 0.5,
        }
    return res


def _eval_binary_cv(
    idx_mask: np.ndarray,
    y_bin: np.ndarray,
    folds: np.ndarray,
    subdomains: np.ndarray,
    X_hist: np.ndarray,
    X_num: np.ndarray,
    texts: list[str],
    X_s4: np.ndarray,
) -> dict[str, Any]:
    """5-fold Group CV for binary classification (e.g., Compute_Rescues_Over_Commit)."""
    sel = np.where(idx_mask)[0]
    y_s = y_bin[sel].astype(int)
    f_s = folds[sel]
    sd_s = subdomains[sel]

    model_names = [
        "M1_GlobalFixed",
        "M2_DomainRouter",
        "M3_HistoryOnly_LR",
        "M4_O3O2V1_Numeric_LR",
        "M5_O3O2V1_NumTFIDF_MLP",
        "M6_FrozenS4_Hidden_LR",
        "M7_FrozenS4_Hidden_MLP",
    ]
    oof_probs = {m: np.zeros(len(sel), dtype=float) for m in model_names}

    for fold in range(5):
        tr = np.where(f_s != fold)[0]
        va = np.where(f_s == fold)[0]
        tr_g, va_g = sel[tr], sel[va]

        g_rate = float(y_s[tr].mean())
        oof_probs["M1_GlobalFixed"][va] = g_rate

        sd_rates = {sd: float(y_s[tr][sd_s[tr] == sd].mean()) for sd in np.unique(sd_s[tr])}
        oof_probs["M2_DomainRouter"][va] = [sd_rates.get(sd, g_rate) for sd in sd_s[va]]

        sc_h = StandardScaler().fit(X_hist[tr_g])
        clf_h = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500).fit(sc_h.transform(X_hist[tr_g]), y_s[tr])
        oof_probs["M3_HistoryOnly_LR"][va] = clf_h.predict_proba(sc_h.transform(X_hist[va_g]))[:, 1]

        sc_n = StandardScaler().fit(X_num[tr_g])
        clf_n = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500).fit(sc_n.transform(X_num[tr_g]), y_s[tr])
        oof_probs["M4_O3O2V1_Numeric_LR"][va] = clf_n.predict_proba(sc_n.transform(X_num[va_g]))[:, 1]

        vec = TfidfVectorizer(max_features=120, ngram_range=(1, 2)).fit([texts[i] for i in tr_g])
        Xtr_m5 = np.hstack([sc_n.transform(X_num[tr_g]), vec.transform([texts[i] for i in tr_g]).toarray()])
        Xva_m5 = np.hstack([sc_n.transform(X_num[va_g]), vec.transform([texts[i] for i in va_g]).toarray()])
        mlp_5 = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=300, random_state=42).fit(Xtr_m5, y_s[tr])
        oof_probs["M5_O3O2V1_NumTFIDF_MLP"][va] = mlp_5.predict_proba(Xva_m5)[:, 1]

        sc_s4 = StandardScaler().fit(X_s4[tr_g])
        clf_s4 = LogisticRegression(C=0.02, class_weight="balanced", max_iter=500).fit(sc_s4.transform(X_s4[tr_g]), y_s[tr])
        oof_probs["M6_FrozenS4_Hidden_LR"][va] = clf_s4.predict_proba(sc_s4.transform(X_s4[va_g]))[:, 1]

        pca = PCA(n_components=min(32, len(tr) - 1), random_state=42).fit(sc_s4.transform(X_s4[tr_g]))
        mlp_7 = MLPClassifier(hidden_layer_sizes=(32,), alpha=2.0, max_iter=300, random_state=42).fit(
            pca.transform(sc_s4.transform(X_s4[tr_g])), y_s[tr]
        )
        oof_probs["M7_FrozenS4_Hidden_MLP"][va] = mlp_7.predict_proba(pca.transform(sc_s4.transform(X_s4[va_g])))[:, 1]

    res = {}
    for m in model_names:
        pr = oof_probs[m]
        pred = (pr >= 0.5).astype(int)
        res[m] = {
            "n_states": int(len(y_s)),
            "pos_rate": round(float(y_s.mean()), 4),
            "accuracy": round(float(accuracy_score(y_s, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_s, pred)), 4),
            "auroc": round(float(roc_auc_score(y_s, pr)), 4) if len(np.unique(y_s)) == 2 else 0.5,
            "ece": _ece(y_s, pr),
        }
    return res


def _eval_multi_action_q_predictor(
    branch_rows: list[dict[str, Any]],
    folds: np.ndarray,
    X_num: np.ndarray,
    X_s4: np.ndarray,
) -> dict[str, Any]:
    """P5 foundation: Predict full vector Q(s, a) for all legal actions in mid_post_* (Commit, Merge, Escalate_QTrue)
    and initial_c0 (6 actions), measuring expected Pass@1 under predicted argmax vs Fixed / Domain / Oracle."""
    out = {}
    for group_name, stage_set, action_keys in [
        ("mid_3action_Commit_Merge_Escalate", {"mid_post_decompose", "mid_post_fork"}, ["Commit", "Merge", "Escalate_QTrue"]),
        ("initial_6action_full", {"initial_c0"}, ["Commit", "Escalate_QTrue", "Escalate_QFalse", "Escalate_V1Repair", "Fork_k2", "Decompose_Merge"]),
    ]:
        sel = np.array([i for i, r in enumerate(branch_rows) if r["stage"] in stage_set])
        Y = np.array([[branch_rows[i]["action_outcomes"][ak]["passed"] for ak in action_keys] for i in sel], dtype=float)
        f_s = folds[sel]
        sd_s = np.array([branch_rows[i]["subdomain"] for i in sel])

        preds = {
            "GlobalBestFixed": np.zeros_like(Y),
            "DomainBestRouter": np.zeros_like(Y),
            "O3O2V1_Numeric_LR": np.zeros_like(Y),
            "FrozenS4_Hidden_LR": np.zeros_like(Y),
        }
        for fold in range(5):
            tr = np.where(f_s != fold)[0]
            va = np.where(f_s == fold)[0]
            tr_g, va_g = sel[tr], sel[va]

            sc_n = StandardScaler().fit(X_num[tr_g])
            sc_s = StandardScaler().fit(X_s4[tr_g])
            for k in range(len(action_keys)):
                yk = Y[tr, k].astype(int)
                preds["GlobalBestFixed"][va, k] = float(yk.mean())
                for sd in np.unique(sd_s[va]):
                    m_tr = sd_s[tr] == sd
                    m_va = va[sd_s[va] == sd]
                    preds["DomainBestRouter"][m_va, k] = float(yk[m_tr].mean()) if m_tr.any() else float(yk.mean())
                if len(np.unique(yk)) == 2:
                    cn = LogisticRegression(C=0.2, max_iter=500).fit(sc_n.transform(X_num[tr_g]), yk)
                    preds["O3O2V1_Numeric_LR"][va, k] = cn.predict_proba(sc_n.transform(X_num[va_g]))[:, 1]
                    cs = LogisticRegression(C=0.02, max_iter=500).fit(sc_s.transform(X_s4[tr_g]), yk)
                    preds["FrozenS4_Hidden_LR"][va, k] = cs.predict_proba(sc_s.transform(X_s4[va_g]))[:, 1]
                else:
                    preds["O3O2V1_Numeric_LR"][va, k] = float(yk.mean())
                    preds["FrozenS4_Hidden_LR"][va, k] = float(yk.mean())

        oracle_pass = float(Y.max(axis=1).mean())
        single_action_rates = {ak: round(float(Y[:, k].mean()), 4) for k, ak in enumerate(action_keys)}
        m_summary = {}
        for mname, P in preds.items():
            chosen = P.argmax(axis=1)
            achieved_pass = float(np.mean([Y[i, chosen[i]] for i in range(len(sel))]))
            brier = round(float(np.mean((Y - P) ** 2)), 4)
            # Differentiated states only (where not all actions equal)
            diff_m = Y.max(axis=1) > Y.min(axis=1)
            diff_acc = float(np.mean([Y[i, chosen[i]] == Y[i].max() for i in np.where(diff_m)[0]])) if diff_m.any() else 0.0
            m_summary[mname] = {
                "expected_pass_rate": round(achieved_pass, 4),
                "diff_states_optimal_choice_rate": round(diff_acc, 4),
                "brier_mse": brier,
                "chosen_action_dist": {action_keys[k]: int((chosen == k).sum()) for k in range(len(action_keys))},
            }
        out[group_name] = {
            "n_states": int(len(sel)),
            "n_diff_states": int((Y.max(axis=1) > Y.min(axis=1)).sum()),
            "oracle_pass_rate": round(oracle_pass, 4),
            "single_action_pass_rates": single_action_rates,
            "models": m_summary,
        }
    return out


def _observational_aliasing_audit(branch_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify states with identical coarse observable signature (subdomain, stage, v1_passed, n_errors_bucket)
    yet opposite E vs M outcomes — proving fundamental observational aliasing."""
    buckets = collections.defaultdict(lambda: {"E_gt_M": 0, "M_gt_E": 0, "Tie_P": 0, "Tie_F": 0})
    for r in branch_rows:
        if r["stage"] not in ("mid_post_decompose", "mid_post_fork"):
            continue
        v1s = r["obs_o3_o2_v1"].get("V1_deterministic", [])
        lv1 = v1s[-1] if v1s else {}
        v1p = int(bool(lv1.get("passed", False)))
        nerr = int(lv1.get("n_errors", 0))
        eb = "0" if nerr == 0 else ("1" if nerr == 1 else "2+")
        key = f"{r['subdomain']}|{r['stage']}|v1={v1p}|err={eb}"
        qe = r["action_outcomes"]["Escalate_QTrue"]["passed"]
        qm = r["action_outcomes"]["Merge"]["passed"]
        if qe > qm:
            buckets[key]["E_gt_M"] += 1
        elif qm > qe:
            buckets[key]["M_gt_E"] += 1
        elif qe == 1:
            buckets[key]["Tie_P"] += 1
        else:
            buckets[key]["Tie_F"] += 1

    aliased = {k: v for k, v in buckets.items() if v["E_gt_M"] > 0 and v["M_gt_E"] > 0}
    v1_pass_hidden_fail = sum(
        1 for r in branch_rows
        if r["stage"] == "initial_c0"
        and bool((r["obs_o3_o2_v1"].get("V1_deterministic") or [{}])[-1].get("passed", False))
        and r["c0_passed"] == 0
    )
    v1_pass_total_init = sum(
        1 for r in branch_rows
        if r["stage"] == "initial_c0"
        and bool((r["obs_o3_o2_v1"].get("V1_deterministic") or [{}])[-1].get("passed", False))
    )
    return {
        "n_coarse_buckets_mid": len(buckets),
        "n_aliased_buckets_with_both_E_and_M_wins": len(aliased),
        "aliased_buckets": aliased,
        "initial_c0_v1_false_positive_rate": {
            "v1_passed_but_hidden_failed": v1_pass_hidden_fail,
            "total_v1_passed_initial": v1_pass_total_init,
            "rate": round(v1_pass_hidden_fail / max(1, v1_pass_total_init), 4),
        },
    }


def main() -> None:
    t0 = time.time()
    branch_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    tid_to_fold = _build_group_folds(branch_rows)
    folds = np.array([tid_to_fold[r["task_id"]] for r in branch_rows], dtype=int)
    subdomains = np.array([r["subdomain"] for r in branch_rows])
    stages = np.array([r["stage"] for r in branch_rows])

    X_hist, X_num, texts, o3_keys = _extract_structured_features(branch_rows)
    X_s4 = _extract_or_load_s4_hidden(branch_rows)

    # Target 1: Mid-stage strict Tier-B ΔQ(s) = Q(E) - Q(M)
    mid_mask = np.isin(stages, ["mid_post_decompose", "mid_post_fork"])
    dq_mid_em = np.zeros(len(branch_rows), dtype=float)
    for i, r in enumerate(branch_rows):
        if mid_mask[i]:
            dq_mid_em[i] = r["action_outcomes"]["Escalate_QTrue"]["passed"] - r["action_outcomes"]["Merge"]["passed"]
    t1_mid_em = _eval_regression_cv(mid_mask, dq_mid_em, folds, subdomains, X_hist, X_num, texts, X_s4)

    # Target 2: All-stage Compute-Rescues-Over-Commit (1 if max_non_commit > Commit else 0)
    all_mask = np.ones(len(branch_rows), dtype=bool)
    y_rescue = np.array([
        int(max(v["passed"] for k, v in r["action_outcomes"].items() if v["op"] != "Commit") > r["action_outcomes"]["Commit"]["passed"])
        for r in branch_rows
    ], dtype=int)
    t2_rescue_all = _eval_binary_cv(all_mask, y_rescue, folds, subdomains, X_hist, X_num, texts, X_s4)

    # Target 2b: Initial-stage only Compute-Rescues-Over-Commit
    init_mask = stages == "initial_c0"
    t2b_rescue_init = _eval_binary_cv(init_mask, y_rescue, folds, subdomains, X_hist, X_num, texts, X_s4)

    # Target 3: Initial-stage Escalate param variant ΔQ = Q(V1Repair) - Q(QTrue)
    dq_init_arg = np.zeros(len(branch_rows), dtype=float)
    for i, r in enumerate(branch_rows):
        if init_mask[i]:
            dq_init_arg[i] = r["action_outcomes"]["Escalate_V1Repair"]["passed"] - r["action_outcomes"]["Escalate_QTrue"]["passed"]
    t3_init_arg = _eval_regression_cv(init_mask, dq_init_arg, folds, subdomains, X_hist, X_num, texts, X_s4)

    # Target 4 (P5): Full vector Q(s, a) prediction & expected Pass@1
    t4_multi_q = _eval_multi_action_q_predictor(branch_rows, folds, X_num, X_s4)

    # Observational aliasing audit
    aliasing = _observational_aliasing_audit(branch_rows)

    results = {
        "schema_version": "svl_state_value_predictability_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "cv_protocol": "5-fold Stratified GroupKFold by task_id (180 Train tasks, 0 Val230 overlap, 0 Test access)",
        "n_o3_numeric_features": int(X_num.shape[1]),
        "s4_hidden_dim": int(X_s4.shape[1]),
        "target1_mid_tierB_deltaQ_E_minus_M": t1_mid_em,
        "target2_all_stages_compute_rescues_commit": t2_rescue_all,
        "target2b_initial_only_compute_rescues_commit": t2b_rescue_init,
        "target3_initial_tierB_deltaQ_V1Repair_minus_QTrue": t3_init_arg,
        "target4_multi_action_Q_vector_p5": t4_multi_q,
        "observational_aliasing_audit": aliasing,
    }
    (SVL_DIR / "state_value_predictability_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write observation_discrimination_report.md
    def _tbl_reg(d: dict[str, Any]) -> str:
        lines = ["| Predictor | MAE | Pearson r | Pairwise Rank Acc | Diff AUROC | Diff BalAcc | ECE | Mean Within-Domain Rank |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m, v in d.items():
            lines.append(f"| `{m}` | {v['mae']:.4f} | {v['pearson_r']:+.4f} | {v['pairwise_rank_acc']:.4f} | {v['diff_subset_auroc']:.4f} | {v['diff_subset_balanced_acc']:.4f} | {v['diff_subset_ece']:.4f} | {v['mean_within_domain_rank_acc']:.4f} |")
        return "\n".join(lines)

    def _tbl_bin(d: dict[str, Any]) -> str:
        lines = ["| Predictor | Accuracy | Balanced Acc | AUROC | ECE |", "|---|---:|---:|---:|---:|"]
        for m, v in d.items():
            lines.append(f"| `{m}` | {v['accuracy']:.4f} | {v['balanced_accuracy']:.4f} | {v['auroc']:.4f} | {v['ece']:.4f} |")
        return "\n".join(lines)

    t4m = t4_multi_q["mid_3action_Commit_Merge_Escalate"]
    t4i = t4_multi_q["initial_6action_full"]
    md = f"""# P2: State Value Predictability & Observation Discrimination Report

- **Protocol**: 5-fold Stratified Group CV by `task_id` across 180 Train tasks (720 states). Zero Val230 leakage, zero Test access, **zero new Worker API calls**.
- **Feature Spaces**: History-only (`{X_hist.shape[1]}` dims), Structured `O3+V1` numeric (`{X_num.shape[1]}` dims), `O3+V1+O2` TF-IDF, and Frozen `S4_06b_v2` last-token hidden representation (`{X_s4.shape[1]}` dims).

## 1. Primary Target: Mid-Stage Strict Tier-B $\\Delta Q(s) = Q(s, E) - Q(s, M)$ (360 states, 34 diff: 28 E>M, 6 M>E)

{_tbl_reg(t1_mid_em)}

## 2. Secondary Target: When Does Additional Compute Rescue Over `Commit`? (All 720 States)

{_tbl_bin(t2_rescue_all)}

### Initial-Stage Only (`initial_c0`, 180 States)

{_tbl_bin(t2b_rescue_init)}

## 3. Same-Primitive Arg Target: Initial `Escalate_V1Repair` vs `Escalate_QTrue` (180 States)

{_tbl_reg(t3_init_arg)}

## 4. P5 Multi-Action Vector $\\mathbf{{Q}}(s)$ Predictor Comparison (Out-of-Sample Expected Pass@1)

### Mid-Stage (`Commit`, `Merge`, `Escalate_QTrue` — 360 States; Oracle = {t4m['oracle_pass_rate']:.4f})
- Single-action baselines: `{json.dumps(t4m['single_action_pass_rates'])}`
```json
{json.dumps(t4m['models'], indent=2)}
```

### Initial-Stage (6 Actions — 180 States; Oracle = {t4i['oracle_pass_rate']:.4f})
- Single-action baselines: `{json.dumps(t4i['single_action_pass_rates'])}`
```json
{json.dumps(t4i['models'], indent=2)}
```

## 5. Observational Aliasing Audit

- Coarse mid-stage buckets `(subdomain, stage, v1_passed, n_errors_bucket)` with **both** `E > M` and `M > E` outcomes: **{aliasing['n_aliased_buckets_with_both_E_and_M_wins']} / {aliasing['n_coarse_buckets_mid']}**.
- Aliased buckets: `{json.dumps(aliasing['aliased_buckets'], indent=2)}`
- Initial `c0` **V1 False Positive Rate** (`v1_passed=True` yet `hidden_passed=0`): **{aliasing['initial_c0_v1_false_positive_rate']['v1_passed_but_hidden_failed']} / {aliasing['initial_c0_v1_false_positive_rate']['total_v1_passed_initial']} ({aliasing['initial_c0_v1_false_positive_rate']['rate']:.1%})**.
"""
    (SVL_DIR / "observation_discrimination_report.md").write_text(md, encoding="utf-8")

    print(f"\n[P2] Completed in {time.time()-t0:.1f}s (ZERO API calls).")
    print("--- Target 1: Mid Tier-B ΔQ(E-M) ---")
    for m, v in t1_mid_em.items():
        print(f"  {m:28s} | MAE={v['mae']:.4f} r={v['pearson_r']:+.3f} rank={v['pairwise_rank_acc']:.3f} diff_AUROC={v['diff_subset_auroc']:.3f} wd_rank={v['mean_within_domain_rank_acc']:.3f}")
    print("--- Target 2: Compute Rescues Commit (All 720) ---")
    for m, v in t2_rescue_all.items():
        print(f"  {m:28s} | Acc={v['accuracy']:.3f} BalAcc={v['balanced_accuracy']:.3f} AUROC={v['auroc']:.3f} ECE={v['ece']:.3f}")
    print("--- Target 4 (P5): Mid 3-Action Expected Pass@1 (Oracle=%.4f) ---" % t4m["oracle_pass_rate"])
    print("  Single-action:", t4m["single_action_pass_rates"])
    for m, v in t4m["models"].items():
        print(f"  {m:22s} | ExpPass={v['expected_pass_rate']:.4f} DiffOpt={v['diff_states_optimal_choice_rate']:.3f} Brier={v['brier_mse']:.4f} dist={v['chosen_action_dist']}")


if __name__ == "__main__":
    main()
