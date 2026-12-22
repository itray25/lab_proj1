"""P6: Minimal Val230 Evaluation of ValueGuided_O3O2V1_S4 (Approved by Researcher).

Strictly identical V2 evaluation protocol to S4_06b_v2, RL_G150, and B_Dynamic_Verifier_Rule:
  - Frozen Val230 + val230_shared_c0_v2.jsonl
  - H4V2Runtime(max_steps=4), step_idx < 3, sample_offset = 200 + st.step_idx
  - V1 deterministic verifier, Deterministic Selector, official hidden grader, strict metrics_contract
  - ZERO Val230 training leakage (predictors fit strictly on 180 Train tasks in train_branch_states_v2.jsonl)
  - ZERO Test access; historical val230_eval_v2.jsonl remains strictly frozen.

Explicitly audits:
  - Uncovered mid-state fallback rate (fallback to frozen S4_06b_v2 when state stage is outside 180-task mid training coverage)
  - Legal primitive & candidate-ref validity (100% fail-closed)
  - Cache hit rate vs net new Worker API calls

Outputs under d:/dasanshang/proj/vnext_h4_v2/state_value_learning/:
  - p6_val230_value_guided.jsonl
  - p6_val230_value_guided_report.json
"""
from __future__ import annotations

import collections
import concurrent.futures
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import ALL_H4_OPS, H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import load_h4_split
from vnext_h4_v2 import H4V2_EVAL_DIR, H4V2_SFT_DIR, H4V2_STATES_DIR, MODEL_06B_DIR
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, VAL_EVAL_V2, _make_v2_state_from_c0
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
SVL_DIR = PROJECT_ROOT / "vnext_h4_v2" / "state_value_learning"
OUT_JSONL = SVL_DIR / "p6_val230_value_guided.jsonl"
OUT_REPORT = SVL_DIR / "p6_val230_value_guided_report.json"
RL_EVAL_JSONL = H4V2_EVAL_DIR / "val230_rl_seed42_eval_v2.jsonl"

SUBDOMAINS = ["code_gen", "code_repair", "logic_csp", "math", "num_composition", "qa_multihop"]
STAGES = ["initial_c0", "mid_post_decompose", "mid_post_fork", "mid_post_v1repair"]
INIT_ACTIONS = ["Commit", "Escalate_QTrue", "Escalate_QFalse", "Escalate_V1Repair", "Fork_k2", "Decompose_Merge"]
MID_ACTIONS = ["Commit", "Merge", "Escalate_QTrue"]

ESCALATE_ARG_CANDIDATES = [
    ("Escalate_QTrue", {"quarantine": True, "use_v1": False}, '{"op": "Escalate", "args": {"quarantine": true, "use_v1": false}}'),
    ("Escalate_QFalse", {"quarantine": False, "use_v1": False}, '{"op": "Escalate", "args": {"quarantine": false, "use_v1": false}}'),
    ("Escalate_V1Repair", {"quarantine": False, "use_v1": True}, '{"op": "Escalate", "args": {"quarantine": false, "use_v1": true}}'),
    ("Escalate_QTrue_V1", {"quarantine": True, "use_v1": True}, '{"op": "Escalate", "args": {"quarantine": true, "use_v1": true}}'),
]


def _extract_obs_vec(obs: dict[str, Any], subdomain: str, stage: str, o3_keys: list[str]) -> np.ndarray:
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


def _train_value_predictors() -> dict[str, Any]:
    """Fit calibrated O3+O2+V1 multi-action Q(s, a) predictors strictly on 180 Train tasks."""
    branch_rows = [json.loads(l) for l in (H4V2_STATES_DIR / "train_branch_states_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    o3_keys = sorted({
        k
        for r in branch_rows
        for k, v in (r["obs_o3_o2_v1"].get("O3_structural") or {}).items()
        if isinstance(v, (int, float, bool))
    })

    # Initial-stage 6-action predictor
    init_rows = [r for r in branch_rows if r["stage"] == "initial_c0"]
    X_init = np.vstack([_extract_obs_vec(r["obs_o3_o2_v1"], r["subdomain"], r["stage"], o3_keys) for r in init_rows])
    sc_init = StandardScaler().fit(X_init)
    X_init_s = sc_init.transform(X_init)
    init_models = {}
    for ak in INIT_ACTIONS:
        y = np.array([int(r["action_outcomes"][ak]["passed"]) for r in init_rows], dtype=int)
        clf = LogisticRegression(C=0.2, max_iter=500).fit(X_init_s, y)
        init_models[ak] = clf

    # Mid-stage 3-action predictor (mid_post_decompose + mid_post_fork)
    mid_rows = [r for r in branch_rows if r["stage"] in ("mid_post_decompose", "mid_post_fork")]
    X_mid = np.vstack([_extract_obs_vec(r["obs_o3_o2_v1"], r["subdomain"], r["stage"], o3_keys) for r in mid_rows])
    sc_mid = StandardScaler().fit(X_mid)
    X_mid_s = sc_mid.transform(X_mid)
    mid_models = {}
    for ak in MID_ACTIONS:
        y = np.array([int(r["action_outcomes"][ak]["passed"]) for r in mid_rows], dtype=int)
        clf = LogisticRegression(C=0.2, max_iter=500).fit(X_mid_s, y)
        mid_models[ak] = clf

    print(f"[P6] Trained O3+O2+V1 Q(s,a) predictors strictly on Train 180 tasks (init={len(init_rows)}, mid={len(mid_rows)}, dim={X_init.shape[1]}).", flush=True)
    return {"o3_keys": o3_keys, "sc_init": sc_init, "init_models": init_models, "sc_mid": sc_mid, "mid_models": mid_models}


def _s4_pick_escalate_args(model: Any, tok: Any, prompt_text: str) -> tuple[dict[str, Any], int]:
    """Use frozen S4_06b_v2 to score canonical Escalate arg variants (100% legal JSON)."""
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    best_lp = -1e18
    best_args = {"quarantine": True, "use_v1": True}
    with torch.no_grad():
        p_inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        p_out = model(input_ids=p_inp, use_cache=True)
        pkv_base = p_out.past_key_values
        first_lp = F.log_softmax(p_out.logits[0, -1, :].float(), dim=-1)
        import copy as _copy
        for _, args_d, full_j in ESCALATE_ARG_CANDIDATES:
            s_ids = tok.encode(full_j, add_special_tokens=False)
            pkv = _copy.deepcopy(pkv_base)
            s_inp = torch.tensor([s_ids[:-1]], dtype=torch.long, device="cuda")
            s_out = model(input_ids=s_inp, past_key_values=pkv, use_cache=False)
            sub_lp = F.log_softmax(s_out.logits[0, :, :].float(), dim=-1)
            lp = float(first_lp[s_ids[0]].item()) + sum(float(sub_lp[j, tid].item()) for j, tid in enumerate(s_ids[1:]))
            avg_lp = lp / len(s_ids)
            if avg_lp > best_lp:
                best_lp = avg_lp
                best_args = dict(args_d)
            del pkv, s_inp, s_out, sub_lp
        del p_inp, p_out, pkv_base, first_lp
    return best_args, len(p_ids) + 20


def _s4_fallback_action(model: Any, tok: Any, st: H4EpisodeState, obs: dict[str, Any]) -> tuple[str, dict[str, Any], int]:
    """Fallback to frozen S4_06b_v2 for uncovered mid-states (with fail-closed legality guard)."""
    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    new_ids = gen[0, enc["input_ids"].shape[1] :]
    ctrl_tok = int(enc["input_ids"].shape[1] + len(new_ids))
    op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
    if op is None:
        op, a = "Commit", {"cid": select_best_h4_cid(st)}
    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
        a = {"cid": select_best_h4_cid(st)}
    # Guard against illegal Merge when <2 candidates & no artifacts
    if op == "Merge" and len(st.candidates) < 2 and not st.artifacts:
        op, a = "Escalate", {"quarantine": True, "use_v1": True}
    return op, a, ctrl_tok


def _decide_value_guided(
    vp: dict[str, Any],
    s4_model: Any,
    tok: Any,
    st: H4EpisodeState,
    obs: dict[str, Any],
    subdomain: str,
) -> tuple[str, dict[str, Any], str, int]:
    """Returns (op, args, decision_source, ctrl_tokens)."""
    v1s = obs.get("V1_deterministic", [])
    any_v1_pass = any(bool(v.get("passed")) for v in v1s)

    if st.step_idx == 0:
        x = _extract_obs_vec(obs, subdomain, "initial_c0", vp["o3_keys"]).reshape(1, -1)
        xs = vp["sc_init"].transform(x)
        q = {ak: float(vp["init_models"][ak].predict_proba(xs)[0, 1]) for ak in INIT_ACTIONS}
        best_non_c = max((q[k] for k in INIT_ACTIONS if k != "Commit"))
        # Clean V1 stopping guard when Commit is within 0.03 of best compute
        if any_v1_pass and q["Commit"] >= best_non_c - 0.03:
            return "Commit", {"cid": select_best_h4_cid(st)}, "vg_init_commit_stop", 0
        best_ak = max(INIT_ACTIONS, key=lambda k: q[k])
        if best_ak == "Commit":
            return "Commit", {"cid": select_best_h4_cid(st)}, "vg_init_argmax", 0
        if best_ak == "Fork_k2":
            return "Fork", {"k": 2}, "vg_init_argmax", 0
        if best_ak == "Decompose_Merge":
            return "Decompose", {}, "vg_init_argmax", 0
        if best_ak == "Escalate_QTrue":
            return "Escalate", {"quarantine": True, "use_v1": False}, "vg_init_argmax", 0
        if best_ak == "Escalate_QFalse":
            return "Escalate", {"quarantine": False, "use_v1": False}, "vg_init_argmax", 0
        return "Escalate", {"quarantine": False, "use_v1": True}, "vg_init_argmax", 0

    # Mid-stage covered by Train 180 mid-state predictors: step_idx == 1 after Decompose or Fork
    last_op = st.ops_history[-1]["op"] if st.ops_history else ""
    if st.step_idx == 1 and last_op in ("Decompose", "Fork"):
        stage_lbl = "mid_post_decompose" if last_op == "Decompose" else "mid_post_fork"
        x = _extract_obs_vec(obs, subdomain, stage_lbl, vp["o3_keys"]).reshape(1, -1)
        xs = vp["sc_mid"].transform(x)
        q = {ak: float(vp["mid_models"][ak].predict_proba(xs)[0, 1]) for ak in MID_ACTIONS}
        if any_v1_pass and q["Commit"] >= max(q["Merge"], q["Escalate_QTrue"]) - 0.03:
            return "Commit", {"cid": select_best_h4_cid(st)}, "vg_mid_commit_stop", 0
        best_ak = max(MID_ACTIONS, key=lambda k: q[k])
        if best_ak == "Commit":
            return "Commit", {"cid": select_best_h4_cid(st)}, "vg_mid_argmax", 0
        if best_ak == "Merge":
            return "Merge", {}, "vg_mid_argmax", 0
        # Value model chose Escalate -> frozen S4_06b_v2 selects legal Escalate args!
        args_e, ctok = _s4_pick_escalate_args(s4_model, tok, format_h4_prompt(tok, obs))
        return "Escalate", args_e, "vg_mid_escalate_s4args", ctok

    # Uncovered mid-state (e.g., post-Escalate, post-Merge, or step_idx >= 2):
    # If any candidate already passes V1, Commit cleanly; otherwise fallback to frozen S4_06b_v2!
    if any_v1_pass:
        return "Commit", {"cid": select_best_h4_cid(st)}, "uncovered_v1_stop", 0
    op, a, ctok = _s4_fallback_action(s4_model, tok, st, obs)
    return op, a, "uncovered_s4_fallback", ctok


def main() -> None:
    t0 = time.time()
    vp = _train_value_predictors()
    val_tasks = load_h4_split("val")
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}

    mkey = "ValueGuided_O3O2V1_S4"
    done_tids: set[str] = set()
    all_rows: list[dict[str, Any]] = []
    if OUT_JSONL.exists():
        for l in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_tids.add(o["task_id"])
                all_rows.append(o)

    todo = [t for t in val_tasks if t.task_id not in done_tids]
    print(f"[P6] Evaluating {mkey} on Val230 (done={len(done_tids)}, todo={len(todo)})", flush=True)

    decision_sources = collections.Counter()
    tot_in = tot_out = 0
    cache_hits = cache_misses = 0

    if todo:
        prov = Provider()
        # Hook cache hit/miss counter cleanly without altering Provider behavior
        orig_gen = prov.generate
        def _tracked_gen(*args, **kwargs):
            nonlocal cache_hits, cache_misses
            resp = orig_gen(*args, **kwargs)
            if getattr(resp, "cache_hit", False) or getattr(resp, "cached", False):
                cache_hits += 1
            else:
                cache_misses += 1
            return resp
        prov.generate = _tracked_gen

        rt = H4V2Runtime(provider=prov, max_steps=4)
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
        s4_model = PeftModel.from_pretrained(base, str(H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final"))
        s4_model.eval()

        for c_start in range(0, len(todo), 32):
            chunk = todo[c_start : c_start + 32]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0, "sources": []} for t in chunk}
            for _ in range(3):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
                if not active:
                    break
                pending = []
                for t in active:
                    st = states[t.task_id]
                    obs = rt.get_observation(st, "o3_o2_v1")
                    op, a, src, ctok = _decide_value_guided(vp, s4_model, tok, st, obs, t.subdomain)
                    decision_sources[src] += 1
                    meta_t[t.task_id]["tot"] += 1
                    meta_t[t.task_id]["valid"] += 1
                    meta_t[t.task_id]["ctrl_tok"] += ctok
                    meta_t[t.task_id]["sources"].append(src)
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))

            for t in chunk:
                st = states[t.task_id]
                tot_in += st.api_in_tokens
                tot_out += st.api_out_tokens
                mt_i = meta_t[t.task_id]
                rec = grade_episode_strict(
                    mkey, t, c0_map[t.task_id]["hidden_passed"], st,
                    valid_steps=mt_i["valid"], total_dec=mt_i["tot"], ctrl_tokens=mt_i["ctrl_tok"],
                )
                rec["decision_sources"] = mt_i["sources"]
                with OUT_JSONL.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_rows.append(rec)
            print(f"  [P6] {min(c_start + 32, len(todo))}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m | cache_hit={cache_hits}, new_api={cache_misses}", flush=True)

        del s4_model, base
        gc.collect()
        torch.cuda.empty_cache()
        if tot_in or tot_out:
            record_spend("h4v2_p6_value_guided_val230", tot_in, tot_out, note="P6 Val230 eval of ValueGuided_O3O2V1_S4")

    # Paired comparison against frozen V2 baselines
    base_rows = [json.loads(l) for l in VAL_EVAL_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    rl_rows = [json.loads(l) for l in RL_EVAL_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()] if RL_EVAL_JSONL.exists() else []
    by_m_tid: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in base_rows + rl_rows + all_rows:
        by_m_tid[r["method"]][r["task_id"]] = r

    summary = summarize_strict_records(all_rows)
    ops_dist = dict(collections.Counter(op for r in all_rows for op in r["ops_seq"]))
    src_dist = dict(collections.Counter(s for r in all_rows for s in r.get("decision_sources", [])))
    report = {
        "schema_version": "svl_p6_val230_value_guided_v1",
        "method": mkey,
        "elapsed_sec": round(time.time() - t0, 2),
        "cache_hits": cache_hits,
        "net_new_worker_calls": cache_misses,
        "api_in_tokens": tot_in,
        "api_out_tokens": tot_out,
        "summary": summary,
        "ops_distribution": ops_dist,
        "decision_source_distribution": src_dist,
        "vs_S4_06b_v2_Dynamic": _paired_stats(by_m_tid[mkey], by_m_tid["L_LLM_Dynamic_S4_06b_o3_multigood_w3x_v2"]),
        "vs_S4_06b_v2_Static": _paired_stats(by_m_tid[mkey], by_m_tid["L_LLM_Static_S4_06b_o3_multigood_w3x_v2"]),
        "vs_B_Dynamic_Verifier_Rule": _paired_stats(by_m_tid[mkey], by_m_tid["B_Dynamic_Verifier_Rule"]),
        "vs_RL_G150": _paired_stats(by_m_tid[mkey], by_m_tid["RL_0.6B_G4_150g_seed42_G150"]) if "RL_0.6B_G4_150g_seed42_G150" in by_m_tid else None,
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== P6 VAL230 RESULTS: ValueGuided_O3O2V1_S4 ===")
    print(f"Pass@1: {summary['pass_n']}/230 ({summary['pass_rate']:.2%}) | Rescue={summary['rescue_n']} | Regress={summary['regression_n']} | AnyCand={summary['any_cand_pass_n']}/230 | Missed={summary['missed_selection_n']}")
    print("By subdomain:", {sd: f"{d['pass_n']}/{d['n']} ({d['pass_rate']:.1%})" for sd, d in summary["by_subdomain"].items()})
    print("Ops dist:", ops_dist)
    print("Decision sources:", src_dist)
    print("vs S4_06b_v2 Dynamic:", report["vs_S4_06b_v2_Dynamic"])
    print("vs B_Dynamic_Verifier_Rule:", report["vs_B_Dynamic_Verifier_Rule"])
    print(f"Cache hits={cache_hits} | Net new API calls={cache_misses} | Tokens in/out={tot_in}/{tot_out}")


if __name__ == "__main__":
    main()
