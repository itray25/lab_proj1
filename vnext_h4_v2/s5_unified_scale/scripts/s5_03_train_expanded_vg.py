"""S5 Step 3: Train Expanded Value-Guided Controller (VG_S5_expanded) on Unified S5 Dataset.

Trained strictly on Train tasks (180 historical + 240 new = 420 Train tasks, 0 Val230/Test leakage).
Uses Tier-A multi-sample weights (3.0x) vs Tier-B (1.0x) and explicitly covers:
  - initial_c0 (6 actions)
  - mid_post_decompose / mid_post_fork / mid_post_merge (3 actions: Commit, Merge, Escalate_QTrue)

Outputs under d:/dasanshang/proj/vnext_h4_v2/s5_unified_scale/models/:
  - vg_s5_expanded.pkl
  - vg_s5_expanded_cv_summary.json
"""
from __future__ import annotations

import collections
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4_v2.state_value_learning.scripts.svl_05_p6_eval_value_guided import (
    INIT_ACTIONS,
    MID_ACTIONS,
    SUBDOMAINS,
)

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
S5_DIR = PROJECT_ROOT / "vnext_h4_v2" / "s5_unified_scale"
DATA_DIR = S5_DIR / "data"
MODEL_DIR = S5_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

S5_STAGES = ["initial_c0", "mid_post_decompose", "mid_post_fork", "mid_post_v1repair", "mid_post_merge"]


def extract_s5_obs_vec(obs: dict[str, Any], subdomain: str, stage: str, o3_keys: list[str]) -> np.ndarray:
    cands = obs.get("candidates", [])
    v1s = obs.get("V1_deterministic", [])
    o3 = obs.get("O3_structural") or {}
    sd_oh = [1.0 if subdomain == s else 0.0 for s in SUBDOMAINS]
    st_oh = [1.0 if stage == s else 0.0 for s in S5_STAGES]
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
    return np.asarray(vec, dtype=np.float32)


def main() -> None:
    t0 = time.time()
    val_rows = [json.loads(l) for l in (DATA_DIR / "s5_unified_value.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Deduplicate (state_id, action_key), preferring Tier A (n=3) over Tier B/C (n=1)!
    best_by_sa: dict[tuple[str, str], dict[str, Any]] = {}
    for r in val_rows:
        key = (r["state_id"], r["action_key"])
        prev = best_by_sa.get(key)
        if prev is None or int(r["n_independent_samples"]) > int(prev["n_independent_samples"]):
            best_by_sa[key] = r
    clean_rows = list(best_by_sa.values())

    o3_keys = sorted({
        k
        for r in clean_rows
        for k, v in (r["observation"].get("O3_structural") or {}).items()
        if isinstance(v, (int, float, bool))
    })

    # Fit per-action LogisticRegression (with Tier-A sample_weight = n_independent_samples)
    init_by_ak: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    mid_by_ak: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in clean_rows:
        if r["stage"] == "initial_c0" and r["action_key"] in INIT_ACTIONS:
            init_by_ak[r["action_key"]].append(r)
        elif r["stage"] in ("mid_post_decompose", "mid_post_fork", "mid_post_merge") and r["action_key"] in MID_ACTIONS:
            mid_by_ak[r["action_key"]].append(r)

    def _fit_block(by_ak: dict[str, list[dict[str, Any]]], action_list: list[str]) -> tuple[StandardScaler, dict[str, Any], dict[str, Any]]:
        all_obs_rows = [r for ak in action_list for r in by_ak[ak]]
        X_all = np.vstack([extract_s5_obs_vec(r["observation"], r["subdomain"], r["stage"], o3_keys) for r in all_obs_rows])
        sc = StandardScaler().fit(X_all)

        models = {}
        cv_stats = {}
        for ak in action_list:
            rows = by_ak[ak]
            X = sc.transform(np.vstack([extract_s5_obs_vec(r["observation"], r["subdomain"], r["stage"], o3_keys) for r in rows]))
            # Soft target q_hat_pass in [0,1] -> binarize >=0.5 for LogisticRegression with confidence weight = n * (1 + |2q-1|)
            y = np.array([1 if float(r["q_hat_pass"]) >= 0.5 else 0 for r in rows], dtype=int)
            w = np.array([float(r["n_independent_samples"]) * (0.5 + abs(float(r["q_hat_pass"]) - 0.5)) for r in rows], dtype=float)
            g = np.array([r["task_id"] for r in rows])

            # 5-fold GroupKFold OOF AUROC check
            gkf = GroupKFold(n_splits=5)
            oof = np.zeros(len(rows), dtype=float)
            for tr, va in gkf.split(X, y, g):
                if len(np.unique(y[tr])) < 2:
                    oof[va] = float(y[tr].mean())
                else:
                    c = LogisticRegression(C=0.25, max_iter=500).fit(X[tr], y[tr], sample_weight=w[tr])
                    oof[va] = c.predict_proba(X[va])[:, 1]
            auroc = round(float(roc_auc_score(y, oof)), 4) if len(np.unique(y)) == 2 else 0.5
            brier = round(float(np.mean((np.array([float(r["q_hat_pass"]) for r in rows]) - oof) ** 2)), 4)
            clf_full = LogisticRegression(C=0.25, max_iter=500).fit(X, y, sample_weight=w)
            models[ak] = clf_full
            cv_stats[ak] = {
                "n_rows": len(rows),
                "n_tierA": sum(1 for r in rows if r["evidence_tier"] == "A"),
                "oof_auroc": auroc,
                "oof_brier": brier,
            }
        return sc, models, cv_stats

    sc_init, init_models, init_cv = _fit_block(init_by_ak, INIT_ACTIONS)
    sc_mid, mid_models, mid_cv = _fit_block(mid_by_ak, MID_ACTIONS)

    bundle = {
        "schema_version": "vg_s5_expanded_v1",
        "o3_keys": o3_keys,
        "stages": S5_STAGES,
        "sc_init": sc_init,
        "init_models": init_models,
        "sc_mid": sc_mid,
        "mid_models": mid_models,
    }
    with (MODEL_DIR / "vg_s5_expanded.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    summary = {
        "schema_version": "vg_s5_expanded_cv_summary_v1",
        "elapsed_sec": round(time.time() - t0, 2),
        "n_unique_train_tasks": len({r["task_id"] for r in clean_rows}),
        "n_unique_state_action_rows": len(clean_rows),
        "feature_dim": int(len(o3_keys) + len(SUBDOMAINS) + len(S5_STAGES) + 21),
        "initial_6action_cv": init_cv,
        "mid_3action_cv": mid_cv,
    }
    (MODEL_DIR / "vg_s5_expanded_cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[S5:03] Trained VG_S5_expanded in {time.time()-t0:.2f}s | tasks={summary['n_unique_train_tasks']} | rows={len(clean_rows)}")
    print("  Init CV:", init_cv)
    print("  Mid CV:", mid_cv)


if __name__ == "__main__":
    main()
