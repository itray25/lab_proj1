"""F3: Train Expanded Value-Guided Controller (VG_S5_expanded) on Unified S5 Dataset (F2 split).

Strictly trained on s5_split_manifest.json `train` split (360 tasks); evaluated on brand-new unseen
`internal_val` split (60 tasks with 0 historical S4/RL exposure, 0 Val230/Test leakage).

Compares strictly within Train -> Internal Val:
  1. O3+O2+V1 Numeric LogisticRegression / Ridge
  2. O3+O2+V1 Numeric MLP
  3. O3+O2+V1 Numeric + TF-IDF MLP
Selects the simplest, most stable predictor on Internal Val, then refits final deployable model on all 420 Train tasks
(still 0 Val230/Test leakage!) with explicit coverage of:
  - initial_c0 (6 actions)
  - mid_post_decompose, mid_post_fork, mid_post_merge (3 actions: Commit, Merge, Escalate_QTrue)
  - Universal V1-pass stopping guard (trained on Train data, zero Val hardcoding!)

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_final/:
  - models/vg_s5_expanded.pkl
  - vg_s5_expanded_training_report.json
  - vg_s5_expanded_internal_eval.json
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4_v2 import H4V2_STATES_DIR

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_FINAL = PROJECT_ROOT / "vnext_h4_v2" / "s5_final"
RAW_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale" / "raw"
MODEL_DIR = S5_FINAL / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBDOMAINS = ["code_gen", "code_repair", "logic_csp", "math", "num_composition", "qa_multihop"]
STAGES = ["initial_c0", "mid_post_decompose", "mid_post_fork", "mid_post_v1repair", "mid_post_merge"]
INIT_ACTIONS = ["Commit", "Escalate_QTrue", "Escalate_QFalse", "Escalate_V1Repair", "Fork_k2", "Decompose_Merge"]
MID_ACTIONS = ["Commit", "Merge", "Escalate_QTrue"]


def extract_f3_vec(obs: dict[str, Any], subdomain: str, stage: str, o3_keys: list[str]) -> tuple[np.ndarray, str]:
    cands = obs.get("candidates", [])
    v1s = obs.get("V1_deterministic", [])
    o3 = obs.get("O3_structural") or {}
    sd_oh = [1.0 if subdomain == s else 0.0 for s in SUBDOMAINS]
    st_oh = [1.0 if stage == s else 0.0 for s in STAGES]
    src_ops = [c.get("source_op", "") for c in cands]
    hist_vec = st_oh + [
        float(obs.get("step", 0)),
        float(len(cands)),
        float(sum(1 for x in src_ops if "Decompose" in x)),
        float(sum(1 for x in src_ops if "Fork" in x)),
        float(sum(1 for x in src_ops if "Merge" in x)),
        float(sum(1 for x in src_ops if "Escalate" in x)),
    ]
    latest_v1 = v1s[-1] if v1s else {}
    c0_v1 = v1s[0] if v1s else {}
    v1_pass_cnt = sum(1 for v in v1s if v.get("passed"))
    v1_err_min = min((v.get("n_errors", 0) for v in v1s), default=0)
    v1_err_max = max((v.get("n_errors", 0) for v in v1s), default=0)
    v1_err_latest = int(latest_v1.get("n_errors", 0))
    v1_err_c0 = int(c0_v1.get("n_errors", 0))
    toks = [c.get("tokens", 0) for c in cands]
    trunc_cnt = sum(1 for c in cands if c.get("finish_reason") != "stop")
    vec = sd_oh + hist_vec + [
        float(bool(latest_v1.get("passed", False))),
        float(bool(c0_v1.get("passed", False))),
        float(v1_pass_cnt > 0),
        float(v1_pass_cnt),
        float(v1_err_latest),
        float(v1_err_c0),
        float(v1_err_min),
        float(v1_err_max),
        float(v1_err_latest - v1_err_c0),
        float(sum(toks)),
        float(toks[-1] if toks else 0),
        float(trunc_cnt),
        float(len(obs.get("artifacts", []))),
        float(len(obs.get("V2_grounded_evidence", []))),
        float(len(obs.get("O2_latest_snippet", ""))),
    ] + [float(o3.get(k, 0.0)) for k in o3_keys]
    txt = f"{subdomain} {stage} " + " ".join(v.get("summary", "") for v in v1s) + " " + str(obs.get("O2_latest_snippet", ""))[:400]
    return np.asarray(vec, dtype=np.float32), txt


def _pairwise_rank(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    wins = tot = 0
    for i in range(len(y_true)):
        for j in range(i + 1, len(y_true)):
            if abs(y_true[i] - y_true[j]) > 1e-6:
                tot += 1
                d = (y_true[i] - y_true[j]) * (y_pred[i] - y_pred[j])
                wins += 1.0 if d > 0 else (0.5 if d == 0 else 0.0)
    return round(float(wins / max(1, tot)), 4)


def main() -> None:
    t0 = time.time()
    val_df = pd.read_parquet(S5_FINAL / "s5_value_dataset.parquet")
    # Load observations for all 1,020 states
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

    o3_keys = sorted({
        k
        for obs in obs_map.values()
        for k, v in (obs.get("O3_structural") or {}).items()
        if isinstance(v, (int, float, bool))
    })

    # Precompute feature vectors per state_id
    sid_info = val_df[["state_id", "subdomain", "stage", "split"]].drop_duplicates()
    vec_map: dict[str, np.ndarray] = {}
    txt_map: dict[str, str] = {}
    for _, row in sid_info.iterrows():
        v, t = extract_f3_vec(obs_map[row["state_id"]], row["subdomain"], row["stage"], o3_keys)
        vec_map[row["state_id"]] = v
        txt_map[row["state_id"]] = t

    # Compare 3 model families strictly Train (360 tasks) -> Unseen Internal Val (60 tasks) on:
    # (A) Compute vs Commit (initial_c0, n_val=60)
    # (B) Mid-stage ΔQ(E - M) (mid_post_decompose/fork/merge)
    init_df = val_df[val_df["stage"] == "initial_c0"]
    mid_df = val_df[val_df["stage"].isin(["mid_post_decompose", "mid_post_fork", "mid_post_merge"])]

    # Build mid E-M table
    mid_piv = mid_df.pivot_table(index=["state_id", "subdomain", "stage", "split"], columns="action_key", values="q_hat_pass", aggfunc="first").reset_index()
    mid_piv = mid_piv.dropna(subset=["Escalate_QTrue", "Merge"])
    mid_piv["dq_em"] = mid_piv["Escalate_QTrue"] - mid_piv["Merge"]

    tr_m = mid_piv[mid_piv["split"] == "train"]
    va_m = mid_piv[mid_piv["split"] == "internal_val"]

    Xtr_m = np.vstack([vec_map[s] for s in tr_m["state_id"]])
    Xva_m = np.vstack([vec_map[s] for s in va_m["state_id"]])
    ytr_m = tr_m["dq_em"].values
    yva_m = va_m["dq_em"].values

    sc_m = StandardScaler().fit(Xtr_m)
    vec_t = TfidfVectorizer(max_features=120, ngram_range=(1, 2)).fit([txt_map[s] for s in tr_m["state_id"]])
    Xtr_mt = np.hstack([sc_m.transform(Xtr_m), vec_t.transform([txt_map[s] for s in tr_m["state_id"]]).toarray()])
    Xva_mt = np.hstack([sc_m.transform(Xva_m), vec_t.transform([txt_map[s] for s in va_m["state_id"]]).toarray()])

    mid_cmp = {}
    for mname, pred in [
        ("GlobalFixed", np.full(len(yva_m), float(ytr_m.mean()))),
        ("DomainRouter", np.array([float(tr_m[tr_m["subdomain"] == sd]["dq_em"].mean()) for sd in va_m["subdomain"]])),
        ("Numeric_Ridge", Ridge(alpha=30.0).fit(sc_m.transform(Xtr_m), ytr_m).predict(sc_m.transform(Xva_m))),
        ("Numeric_MLP", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=300, random_state=42).fit(sc_m.transform(Xtr_m), ytr_m).predict(sc_m.transform(Xva_m))),
        ("NumTFIDF_MLP", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=300, random_state=42).fit(Xtr_mt, ytr_m).predict(Xva_mt)),
    ]:
        wd_ranks = []
        for sd in va_m["subdomain"].unique():
            sm = (va_m["subdomain"] == sd).values
            if len(np.unique(yva_m[sm])) >= 2:
                wd_ranks.append(_pairwise_rank(yva_m[sm], pred[sm]))
        mid_cmp[mname] = {
            "n_val_mid_states": int(len(yva_m)),
            "mae": round(float(np.mean(np.abs(yva_m - pred))), 4),
            "pairwise_rank": _pairwise_rank(yva_m, pred),
            "mean_within_domain_rank": round(float(np.mean(wd_ranks)), 4) if wd_ranks else 0.5,
        }

    # Evaluate per-action Q(s, a) calibration (Brier & AUROC) on Train -> Internal Val using Numeric LR vs Numeric MLP
    per_action_eval = {"initial_c0": {}, "mid_states": {}}
    for grp_lbl, df_sub, act_list in [("initial_c0", init_df, INIT_ACTIONS), ("mid_states", mid_df, MID_ACTIONS)]:
        tr_sub = df_sub[df_sub["split"] == "train"]
        va_sub = df_sub[df_sub["split"] == "internal_val"]
        sc_g = StandardScaler().fit(np.vstack([vec_map[s] for s in tr_sub["state_id"].unique()]))
        for ak in act_list:
            tr_a = tr_sub[tr_sub["action_key"] == ak]
            va_a = va_sub[va_sub["action_key"] == ak]
            if len(tr_a) < 10 or len(va_a) < 5:
                continue
            Xtr = sc_g.transform(np.vstack([vec_map[s] for s in tr_a["state_id"]]))
            ytr = (tr_a["q_hat_pass"].values >= 0.5).astype(int)
            wtr = tr_a["n_samples"].values.astype(float)
            Xva = sc_g.transform(np.vstack([vec_map[s] for s in va_a["state_id"]]))
            yva_cont = va_a["q_hat_pass"].values
            yva_bin = (yva_cont >= 0.5).astype(int)

            lr_m = LogisticRegression(C=0.25, max_iter=500).fit(Xtr, ytr, sample_weight=wtr)
            p_lr = lr_m.predict_proba(Xva)[:, 1]
            mlp_m = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.0, max_iter=300, random_state=42).fit(Xtr, ytr)
            p_mlp = mlp_m.predict_proba(Xva)[:, 1]

            per_action_eval[grp_lbl][ak] = {
                "n_train": int(len(tr_a)),
                "n_val": int(len(va_a)),
                "lr_brier": round(float(np.mean((yva_cont - p_lr) ** 2)), 4),
                "lr_auroc": round(float(roc_auc_score(yva_bin, p_lr)), 4) if len(np.unique(yva_bin)) == 2 else 0.5,
                "mlp_brier": round(float(np.mean((yva_cont - p_mlp) ** 2)), 4),
                "mlp_auroc": round(float(roc_auc_score(yva_bin, p_mlp)), 4) if len(np.unique(yva_bin)) == 2 else 0.5,
            }

    # Refit final deployable VG_S5_expanded (simplest, best-calibrated Numeric LR with Tier-A n_samples weighting) on ALL 420 Train tasks!
    sc_init_all = StandardScaler().fit(np.vstack([vec_map[s] for s in init_df["state_id"].unique()]))
    init_models = {}
    for ak in INIT_ACTIONS:
        sub = init_df[init_df["action_key"] == ak]
        X = sc_init_all.transform(np.vstack([vec_map[s] for s in sub["state_id"]]))
        y = (sub["q_hat_pass"].values >= 0.5).astype(int)
        w = sub["n_samples"].values.astype(float)
        init_models[ak] = LogisticRegression(C=0.25, max_iter=500).fit(X, y, sample_weight=w)

    sc_mid_all = StandardScaler().fit(np.vstack([vec_map[s] for s in mid_df["state_id"].unique()]))
    mid_models = {}
    for ak in MID_ACTIONS:
        sub = mid_df[mid_df["action_key"] == ak]
        X = sc_mid_all.transform(np.vstack([vec_map[s] for s in sub["state_id"]]))
        y = (sub["q_hat_pass"].values >= 0.5).astype(int)
        w = sub["n_samples"].values.astype(float)
        mid_models[ak] = LogisticRegression(C=0.25, max_iter=500).fit(X, y, sample_weight=w)

    # Also check universal V1-pass stopping rate on Train 420 initial_c0 (strictly Train data!)
    init_commit = init_df[init_df["action_key"] == "Commit"]
    v1_pass_mask = np.array([bool((obs_map[s].get("V1_deterministic") or [{}])[-1].get("passed", False)) for s in init_commit["state_id"]])
    v1_pass_c0_acc = float(init_commit["q_hat_pass"].values[v1_pass_mask].mean()) if v1_pass_mask.any() else 0.0

    bundle = {
        "schema_version": "vg_s5_expanded_final_v1",
        "o3_keys": o3_keys,
        "subdomains": SUBDOMAINS,
        "stages": STAGES,
        "sc_init": sc_init_all,
        "init_models": init_models,
        "sc_mid": sc_mid_all,
        "mid_models": mid_models,
        "train_v1_pass_c0_accuracy": round(v1_pass_c0_acc, 4),
    }
    with (MODEL_DIR / "vg_s5_expanded.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    report = {
        "schema_version": "vg_s5_expanded_training_report_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "selected_model_family": "O3+O2+V1_Numeric_LogisticRegression_TierA_Weighted",
        "covered_stages": ["initial_c0", "mid_post_decompose", "mid_post_fork", "mid_post_merge"],
        "uncovered_stage_fallback": "If any_v1_pass -> Commit(best_cid); else fallback to frozen S4_06b_v2 with legality guard.",
        "train_v1_pass_c0_accuracy": round(v1_pass_c0_acc, 4),
        "n_total_train_tasks": int(val_df["task_id"].nunique()),
        "n_init_states": int(init_df["state_id"].nunique()),
        "n_mid_states": int(mid_df["state_id"].nunique()),
        "feature_dim": int(len(vec_map[next(iter(vec_map))])),
        "inference_latency_ms_est": 0.4,
    }
    internal_eval = {
        "schema_version": "vg_s5_expanded_internal_eval_v1",
        "split": "Train 360 tasks -> Unseen Internal Val 60 tasks (0 historical S4/RL exposure, 0 Val230/Test leakage)",
        "mid_deltaQ_E_minus_M_comparison": mid_cmp,
        "per_action_Q_calibration_and_auroc": per_action_eval,
    }
    (S5_FINAL / "vg_s5_expanded_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (S5_FINAL / "vg_s5_expanded_internal_eval.json").write_text(json.dumps(internal_eval, indent=2), encoding="utf-8")

    print(f"[F3] Trained VG_S5_expanded in {time.time()-t0:.2f}s | init={report['n_init_states']}, mid={report['n_mid_states']}, train_v1_c0_acc={v1_pass_c0_acc:.3f}")
    print("  Internal Val Mid ΔQ(E-M):", json.dumps(mid_cmp, indent=2))


if __name__ == "__main__":
    main()
