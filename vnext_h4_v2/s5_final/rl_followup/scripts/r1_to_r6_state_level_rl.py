"""R1-R6: Short-Horizon State-Level Counterfactual RL Follow-up (Isolated under s5_final/rl_followup/).

Strictly uses Train split ONLY for R1 rollouts and R2/R3/R4 training (ZERO Test or Val230 guidance!).
Init & Reference: Frozen S5_B_gen_pref/final (NEVER overwritten!).
Pure pass reward (det_passed of actual selected candidate, NEVER Candidate Oracle).

Pipeline:
  - R1: 54 real Train states (natural + mid states under frozen S5_B) x 2-3 competitive legal actions
        x n=2 independent repeats (distinct sample_offsets 401, 402; +403 on ambiguous margins)
        continued to terminal by frozen S5_B.
  - R2/R3/R4: Train R1_S5_B_pref_cont (Preference cont + Replay) and R2_S5_B_state_rl
              (State-Level Expected-Utility RL + KL(beta=0.02) + SFT Replay) on identical R1 data.
  - R5: Fixed probe diagnostics & global-drift early-stop audit.
  - R6: Frozen Val230 evaluation of R1 and R2 vs frozen S5_B (168/230).
"""
from __future__ import annotations

import collections
import concurrent.futures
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
import torch
import torch.nn.functional as F
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import estimate_cost_rmb, record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import ALL_H4_OPS, H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import H4Task, load_h4_split
from vnext_h4_v2 import MODEL_06B_DIR
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p12_collapse_forensic_probe import build_fixed_probe_states
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, _make_v2_state_from_c0
from vnext_h4_v2.p9_s4_17b_and_p2_stagnation import _paired_stats
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

S5_FINAL = Path(r"d:\dasanshang\proj\vnext_h4_v2\s5_final")
RL_DIR = S5_FINAL / "rl_followup"
CKPT_DIR = RL_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
S5_B_PATH = S5_FINAL / "models" / "S5_B_gen_pref" / "final"
R1_ROLLOUTS_PATH = RL_DIR / "r1_counterfactual_rollouts.jsonl"
R6_EVAL_PATH = RL_DIR / "r6_val230_eval.jsonl"


def _s5b_greedy_action(model: Any, tok: Any, st: H4EpisodeState, rt: H4V2Runtime) -> tuple[str, dict[str, Any]]:
    obs = rt.get_observation(st, "o3_o2_v1")
    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1450).to("cuda")
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
    txt = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    op, a = _parse_json_action(txt)
    if op is None:
        op, a = "Commit", {"cid": select_best_h4_cid(st)}
    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
        a = {"cid": select_best_h4_cid(st)}
    return op, a


def _finish_with_s5b(model: Any, tok: Any, rt: H4V2Runtime, st: H4EpisodeState, base_off: int) -> None:
    """Continue episode from st until terminal using frozen S5_B."""
    while not st.done and st.step_idx < 3:
        op, a = _s5b_greedy_action(model, tok, st, rt)
        rt.step(st, op, a, sample_offset=base_off + st.step_idx * 10)


def run_r1_counterfactual_sampling(model: Any, tok: Any) -> list[dict[str, Any]]:
    """R1: Collect 54 real Train shared-prefix states x 2-3 competitive actions x n=2-3 repeats under frozen S5_B."""
    done_rows: list[dict[str, Any]] = []
    done_sids: set[str] = set()
    if R1_ROLLOUTS_PATH.exists():
        for l in R1_ROLLOUTS_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_rows.append(o)
                done_sids.add(o["state_id"])

    # Strictly Train tasks (fresh unseen Train tasks not in historical 180 or Block A 240 -> 0 leakage!)
    split_m = json.loads((S5_FINAL / "s5_split_manifest.json").read_text(encoding="utf-8"))
    used_420 = set(split_m["train_task_ids"]) | set(split_m["internal_val_task_ids"])
    train_tasks = load_h4_split("train")
    fresh_train = [t for t in train_tasks if t.task_id not in used_420]
    by_sd = collections.defaultdict(list)
    for t in fresh_train:
        by_sd[t.subdomain].append(t)

    # 54 Train tasks: logic_csp(12), math(12), code_gen(12), qa_multihop(6), num_composition(6), code_repair(6)
    quotas = {"logic_csp": 12, "math": 12, "code_gen": 12, "qa_multihop": 6, "num_composition": 6, "code_repair": 6}
    selected: list[tuple[H4Task, str]] = []
    for sd, q in quotas.items():
        for idx, t in enumerate(by_sd[sd][:q]):
            # Half natural initial_c0, half post-1st-S5B-step mid state!
            selected.append((t, "initial_natural" if idx % 2 == 0 else "mid_after_s5b_step1"))

    todo = [(t, mode) for t, mode in selected if f"r1__{t.task_id}__{mode}" not in done_sids]
    print(f"[R1] Shared-prefix counterfactual sampling under frozen S5_B (done={len(done_sids)}, todo={len(todo)})", flush=True)
    if not todo:
        return done_rows

    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=4)
    t0 = time.time()
    tin = tout = 0

    for idx, (task, mode) in enumerate(todo, 1):
        st0, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        tin += st0.api_in_tokens; tout += st0.api_out_tokens

        st_base = copy.deepcopy(st0)
        stage_lbl = "initial_c0"
        if mode == "mid_after_s5b_step1":
            op1, a1 = _s5b_greedy_action(model, tok, st_base, rt)
            if op1 != "Commit":
                rt.step(st_base, op1, a1, sample_offset=200)
                tin += st_base.api_in_tokens; tout += st_base.api_out_tokens
                stage_lbl = f"mid_post_{op1.lower()}"

        obs_base = rt.get_observation(st_base, "o3_o2_v1")
        best_cid_now = select_best_h4_cid(st_base)
        # Enumerate 3 legal competitive actions preserving exact arg semantics!
        comp_actions: list[tuple[str, str, dict[str, Any], str]] = [
            ("Commit", "Commit", {"cid": best_cid_now}, json.dumps({"op": "Commit", "args": {"cid": best_cid_now}})),
            ("Escalate_QTrue_V1", "Escalate", {"quarantine": True, "use_v1": True}, '{"op": "Escalate", "args": {"quarantine": true, "use_v1": true}}'),
        ]
        if stage_lbl == "initial_c0":
            comp_actions.append(("Escalate_V1Repair", "Escalate", {"quarantine": False, "use_v1": True}, '{"op": "Escalate", "args": {"quarantine": false, "use_v1": true}}'))
        else:
            comp_actions.append(("Merge", "Merge", {}, '{"op": "Merge", "args": {}}'))

        # Execute each competitive action x n=2 independent repeats (distinct sample_offsets 401, 402!)
        action_results: dict[str, Any] = {}
        for akey, op, args, cjson in comp_actions:
            passes = []
            for rep_off in (401, 402):
                st_b = copy.deepcopy(st_base)
                st_b.api_in_tokens = st_b.api_out_tokens = 0
                rt.step(st_b, op, args, sample_offset=rep_off)
                if op != "Commit":
                    _finish_with_s5b(model, tok, rt, st_b, base_off=rep_off + 20)
                tin += st_b.api_in_tokens; tout += st_b.api_out_tokens
                rec_g = grade_episode_strict("r1_branch", task, 0, st_b)
                # Pure pass reward of ACTUAL selected candidate (NEVER Candidate Oracle!)
                passes.append(int(rec_g["det_passed"]))
            action_results[akey] = {
                "op": op, "args": args, "canonical_json": cjson,
                "passes": passes, "n_samples": len(passes), "q_hat": round(sum(passes) / len(passes), 4),
            }

        # Optional 3rd repeat (403) on ambiguous states where top-2 differ by exactly 0.5!
        qs = sorted([v["q_hat"] for v in action_results.values()], reverse=True)
        if len(qs) >= 2 and abs(qs[0] - qs[1] - 0.5) < 1e-4:
            for akey, op, args, _ in comp_actions:
                if op == "Commit":
                    continue
                st_b = copy.deepcopy(st_base)
                st_b.api_in_tokens = st_b.api_out_tokens = 0
                rt.step(st_b, op, args, sample_offset=403)
                _finish_with_s5b(model, tok, rt, st_b, base_off=423)
                tin += st_b.api_in_tokens; tout += st_b.api_out_tokens
                rec_g = grade_episode_strict("r1_branch", task, 0, st_b)
                action_results[akey]["passes"].append(int(rec_g["det_passed"]))
                action_results[akey]["n_samples"] = len(action_results[akey]["passes"])
                action_results[akey]["q_hat"] = round(sum(action_results[akey]["passes"]) / len(action_results[akey]["passes"]), 4)

        row = {
            "state_id": f"r1__{task.task_id}__{mode}",
            "task_id": task.task_id,
            "subdomain": task.subdomain,
            "sampling_mode": mode,
            "stage": stage_lbl,
            "step_idx": int(st_base.step_idx),
            "remaining_steps": 4 - int(st_base.step_idx),
            "continuation_policy": "frozen_S5_B_gen_pref",
            "obs_o3_o2_v1": obs_base,
            "action_results": action_results,
        }
        with R1_ROLLOUTS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done_rows.append(row)
        if idx % 10 == 0 or idx == len(todo):
            print(f"  [R1] {idx}/{len(todo)} states ({(time.time()-t0)/60:.1f}m)", flush=True)

    if tin or tout:
        record_spend("s5_rl_r1_counterfactual_rollouts", tin, tout, note="R1 shared-prefix counterfactual rollouts under frozen S5_B")
    return done_rows


def _eval_action_logp(model: Any, tok: Any, prompt_ids: list[int], op: str, full_json: str) -> torch.Tensor:
    """Length-bias-controlled action score: op-prefix sum + 0.5 * mean_logp(full_json)."""
    f_ids = tok.encode(full_json, add_special_tokens=False)
    p_len = len(tok.encode(f'{{"op": "{op}"', add_special_tokens=False))
    inp = torch.tensor([prompt_ids + f_ids], dtype=torch.long, device="cuda")
    out = model(input_ids=inp, use_cache=False)
    lp = F.log_softmax(out.logits[0, len(prompt_ids) - 1 : len(prompt_ids) + len(f_ids) - 1, :].float(), dim=-1)
    tgt = torch.tensor(f_ids, dtype=torch.long, device="cuda")
    tlp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return tlp[:p_len].sum() + 0.5 * tlp.mean()


def _train_r1_or_r2(
    mode: str,
    r1_rows: list[dict[str, Any]],
    sft_replay_rows: list[dict[str, Any]],
    ref_probs_map: dict[str, dict[str, float]],
    tok: Any,
    n_steps: int = 24,
    lr: float = 5e-6,
    kl_coef: float = 0.02,
    replay_w: float = 0.5,
) -> dict[str, Any]:
    """Train R1_S5_B_pref_cont (Preference + Replay) or R2_S5_B_state_rl (State-Level Expected-Utility RL + KL + Replay)."""
    t0 = time.time()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(S5_B_PATH), is_trainable=True)
    model.train()

    # Keep only states with non-trivial empirical Q differentiation (max_q - min_q >= 0.30)
    diff_states = [
        r for r in r1_rows
        if (max(v["q_hat"] for v in r["action_results"].values()) - min(v["q_hat"] for v in r["action_results"].values())) >= 0.30
    ]
    print(f"[{mode}] Training from frozen S5_B | diff_states={len(diff_states)}/{len(r1_rows)}, steps={n_steps}, lr={lr}, kl={kl_coef}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(42)
    rl_losses, kl_vals, sft_losses, gnorms = [], [], [], []
    clipped = 0

    for step in range(1, n_steps + 1):
        opt.zero_grad()
        # 1. State-level optimization batch (4 differentiated states per step -> low-variance batch update!)
        batch_st = [diff_states[rng.randrange(len(diff_states))] for _ in range(min(4, len(diff_states)))] if diff_states else []
        step_rl = 0.0
        step_kl = 0.0
        for st in batch_st:
            p_ids = tok.encode(format_h4_prompt(tok, st["obs_o3_o2_v1"]), add_special_tokens=False)[:1400]
            acts = list(st["action_results"].items())
            scores = torch.stack([_eval_action_logp(model, tok, p_ids, v["op"], v["canonical_json"]) for _, v in acts])
            probs = F.softmax(scores, dim=0)
            qs = torch.tensor([float(v["q_hat"]) for _, v in acts], dtype=torch.float32, device="cuda")
            q_spread = float((qs.max() - qs.min()).item())
            conf_w = min(1.0, q_spread)  # downweight ambiguous margins!

            if mode == "R1_S5_B_pref_cont":
                best_i = int(qs.argmax().item())
                worst_i = int(qs.argmin().item())
                loss_st = -conf_w * F.logsigmoid(0.5 * (scores[best_i] - scores[worst_i]))
            else:
                # State-level expected-utility RL over legal action set + KL vs frozen S5_B reference!
                adv = qs - qs.mean()
                loss_pg = -(conf_w * (probs * adv).sum())
                ref_p_dict = ref_probs_map[st["state_id"]]
                ref_p = torch.tensor([max(1e-6, ref_p_dict[k]) for k, _ in acts], dtype=torch.float32, device="cuda")
                ref_p = ref_p / ref_p.sum()
                kl = (probs * (torch.log(probs.clamp_min(1e-6)) - torch.log(ref_p))).sum()
                loss_st = loss_pg + kl_coef * kl
                step_kl += float(kl.detach().item()) / len(batch_st)

            (loss_st / len(batch_st)).backward()
            step_rl += float(loss_st.detach().item()) / len(batch_st)

        # 2. SFT Replay anchor (2 examples/step)
        step_sft = 0.0
        for _ in range(2):
            ex = sft_replay_rows[rng.randrange(len(sft_replay_rows))]
            p_ids = tok.encode(format_h4_prompt(tok, ex["observation"]), add_special_tokens=False)[:1400]
            t_ids = tok.encode(ex["target_json"], add_special_tokens=False)
            inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits[0, len(p_ids) - 1 : len(p_ids) + len(t_ids) - 1, :].float()
            ls = F.cross_entropy(logits, torch.tensor(t_ids, dtype=torch.long, device="cuda"))
            (replay_w * ls / 2.0).backward()
            step_sft += float(ls.detach().item()) / 2.0

        gn = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item())
        if gn > 1.0:
            clipped += 1
        opt.step()
        rl_losses.append(step_rl); kl_vals.append(step_kl); sft_losses.append(step_sft); gnorms.append(gn)

        if step == n_steps // 2:
            mid_dir = CKPT_DIR / f"{mode}_mid"
            mid_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(mid_dir))

    fin_dir = CKPT_DIR / f"{mode}_final"
    fin_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(fin_dir))

    del opt, model, base
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "mode": mode, "n_diff_states": len(diff_states), "n_steps": n_steps, "lr": lr, "kl_coef": kl_coef if "rl" in mode else 0.0,
        "mean_rl_loss": round(float(np.mean(rl_losses)), 4), "mean_kl": round(float(np.mean(kl_vals)), 5),
        "mean_sft_loss": round(float(np.mean(sft_losses)), 4), "mean_grad_norm": round(float(np.mean(gnorms)), 4),
        "clip_rate": round(clipped / n_steps, 4), "elapsed_min": round((time.time() - t0) / 60, 2),
        "final_ckpt": str(fin_dir),
    }
    print(f"[{mode}] DONE in {res['elapsed_min']}m | rlL={res['mean_rl_loss']} kl={res['mean_kl']} sftL={res['mean_sft_loss']} gn={res['mean_grad_norm']}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(MODEL_06B_DIR), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Step R1: Load frozen S5_B and collect 54 shared-prefix counterfactual states + reference probs
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    s5b = PeftModel.from_pretrained(base, str(S5_B_PATH))
    s5b.eval()
    r1_rows = run_r1_counterfactual_sampling(s5b, tok)

    # Precompute frozen S5_B reference probabilities on each R1 state's competitive actions
    ref_probs_map: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for st in r1_rows:
            p_ids = tok.encode(format_h4_prompt(tok, st["obs_o3_o2_v1"]), add_special_tokens=False)[:1400]
            acts = list(st["action_results"].items())
            scores = torch.stack([_eval_action_logp(s5b, tok, p_ids, v["op"], v["canonical_json"]) for _, v in acts])
            pr = F.softmax(scores, dim=0).cpu().tolist()
            ref_probs_map[st["state_id"]] = {k: float(p) for (k, _), p in zip(acts, pr)}
    del s5b, base; gc.collect(); torch.cuda.empty_cache()

    # Load S5 Train SFT replay pool
    sft_replay = [
        json.loads(l) for l in (S5_FINAL / "s5_generation_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l)["split"] == "train"
    ]

    # Step R2/R3/R4: Train R1 (Preference cont) and R2 (State-Level RL + KL + Replay)
    tr_r1 = _train_r1_or_r2("R1_S5_B_pref_cont", r1_rows, sft_replay, ref_probs_map, tok, n_steps=24, lr=5e-6, kl_coef=0.0, replay_w=0.5)
    tr_r2 = _train_r1_or_r2("R2_S5_B_state_rl", r1_rows, sft_replay, ref_probs_map, tok, n_steps=24, lr=5e-6, kl_coef=0.02, replay_w=0.5)

    # Step R5: Fixed probe diagnostics (orig18 global bias check vs S5_B)
    probes18 = build_fixed_probe_states()
    op_items = [(op, f'{{"op": "{op}"') for op in ALL_H4_OPS]
    base = AutoModelForCausalLM.from_pretrained(str(MODEL_06B_DIR), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    holder = PeftModel.from_pretrained(base, str(S5_B_PATH), adapter_name="R0_S5_B")
    holder.load_adapter(str(CKPT_DIR / "R1_S5_B_pref_cont_final"), adapter_name="R1_pref")
    holder.load_adapter(str(CKPT_DIR / "R2_S5_B_state_rl_final"), adapter_name="R2_rl")

    r5_d = {}
    for aname in ("R0_S5_B", "R1_pref", "R2_rl"):
        holder.set_adapter(aname); holder.eval()
        d_list = []
        for pr in probes18:
            p_ids = tok.encode(format_h4_prompt(tok, pr["obs"]), add_special_tokens=False)[:1400]
            lps = {}
            with torch.no_grad():
                for op in ("Escalate", "Merge"):
                    s_ids = tok.encode(f'{{"op": "{op}"', add_special_tokens=False)
                    inp = torch.tensor([p_ids + s_ids], dtype=torch.long, device="cuda")
                    out = holder(input_ids=inp, use_cache=False)
                    sub = F.log_softmax(out.logits[0, len(p_ids) - 1 : len(p_ids) + len(s_ids) - 1, :].float(), dim=-1)
                    lps[op] = sum(float(sub[j, tid].item()) for j, tid in enumerate(s_ids))
            d_list.append(lps["Escalate"] - lps["Merge"])
        r5_d[aname] = np.array(d_list)

    r5_diag = {}
    for aname in ("R1_pref", "R2_rl"):
        dd = r5_d[aname] - r5_d["R0_S5_B"]
        b = float(dd.mean())
        tot_e = float(np.mean(dd ** 2))
        r5_diag[aname] = {
            "orig18_mean_delta_d_vs_S5_B": round(b, 4),
            "orig18_std_delta_d": round(float(np.std(dd)), 4),
            "orig18_global_const_energy": round(float((b ** 2) / tot_e), 4) if tot_e > 1e-12 else 0.0,
            "early_stop_triggered": abs(b) > 2.0,
        }

    # Step R6: Val230 Evaluation of R1_S5_B_pref_cont and R2_S5_B_state_rl vs frozen S5_B (168/230)
    val_tasks = load_h4_split("val")
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    done_keys: set[tuple[str, str]] = set()
    r6_rows: list[dict[str, Any]] = []
    if R6_EVAL_PATH.exists():
        for l in R6_EVAL_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                r6_rows.append(o)

    for mkey, aname in [("R1_S5_B_pref_cont", "R1_pref"), ("R2_S5_B_state_rl", "R2_rl")]:
        todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
        if not todo: continue
        holder.set_adapter(aname); holder.eval()
        prov = Provider()
        rt = H4V2Runtime(provider=prov, max_steps=4)
        tin = tout = 0
        print(f"[R6] Evaluating {mkey} on Val230 ({len(todo)} tasks)...", flush=True)
        for c_start in range(0, len(todo), 32):
            chunk = todo[c_start : c_start + 32]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}
            for _ in range(3):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
                if not active: break
                pending = []
                for t in active:
                    st = states[t.task_id]
                    obs = rt.get_observation(st, "o3_o2_v1")
                    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                    with torch.no_grad():
                        gen = holder.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                    new_ids = gen[0, enc["input_ids"].shape[1] :]
                    meta_t[t.task_id]["ctrl_tok"] += int(enc["input_ids"].shape[1] + len(new_ids))
                    op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                    meta_t[t.task_id]["tot"] += 1
                    if op is not None: meta_t[t.task_id]["valid"] += 1
                    else: op, a = "Commit", {"cid": select_best_h4_cid(st)}
                    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                        a = {"cid": select_best_h4_cid(st)}
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))
            for t in chunk:
                st = states[t.task_id]
                tin += st.api_in_tokens; tout += st.api_out_tokens
                mt = meta_t[t.task_id]
                rec = grade_episode_strict(mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt["valid"], total_dec=mt["tot"], ctrl_tokens=mt["ctrl_tok"])
                with R6_EVAL_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                r6_rows.append(rec)
                done_keys.add((mkey, t.task_id))
        if tin or tout:
            record_spend(f"s5_rl_r6_{mkey}", tin, tout, note=f"R6 Val230 eval of {mkey}")

    del holder, base; gc.collect(); torch.cuda.empty_cache()

    # Compare R1 & R2 against frozen S5_B on Val230
    s5_val_rows = [json.loads(l) for l in (S5_FINAL / "s5_val230_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    s5b_map = {r["task_id"]: r for r in s5_val_rows if r["method"] == "S5_B_gen_pref_Dynamic"}
    r6_comp = {}
    for mkey in ("R1_S5_B_pref_cont", "R2_S5_B_state_rl"):
        rs = [r for r in r6_rows if r["method"] == mkey]
        if len(rs) < 230: continue
        r6_comp[mkey] = {
            "summary": summarize_strict_records(rs),
            "ops_distribution": dict(collections.Counter(op for r in rs for op in r["ops_seq"])),
            "vs_frozen_S5_B": _paired_stats({r["task_id"]: r for r in rs}, s5b_map),
        }

    out = {
        "schema_version": "s5_rl_followup_r1_to_r6_v1",
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "r1_n_states": len(r1_rows),
        "r1_n_diff_states": tr_r1["n_diff_states"],
        "training": {"R1_S5_B_pref_cont": tr_r1, "R2_S5_B_state_rl": tr_r2},
        "r5_probe_diagnostics": r5_diag,
        "r6_val230_comparison": r6_comp,
    }
    (RL_DIR / "r6_val230_rl_comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Short-Horizon State-Level RL Follow-up Report (R0–R6)

- **Init & Reference**: Frozen `S5_B_gen_pref` (Val230 `168/230`, 73.04%).
- **R1 Counterfactual Rollouts (Train ONLY, 0 Test/Val230)**: `{len(r1_rows)}` shared-prefix states (`{tr_r1['n_diff_states']}` differentiated under multi-step frozen `S5_B` continuation).
- **R5 Probe Diagnostics vs Frozen S5-B**:
```json
{json.dumps(r5_diag, indent=2)}
```
- **R6 Val230 Results vs Frozen S5-B (`168/230`)**:
```json
{json.dumps({k: {"det_frac": v["summary"]["det_frac"], "det_pass_rate": v["summary"]["det_pass_rate"], "missed": v["summary"]["acquired_but_missed_count"], "reg": v["summary"]["regression_frac"], "vs_S5_B": v["vs_frozen_S5_B"], "ops": v["ops_distribution"]} for k, v in r6_comp.items()}, indent=2)}
```
"""
    (RL_DIR / "rl_followup_final_report.md").write_text(md, encoding="utf-8")
    print(f"\n[RL Follow-up R1-R6] COMPLETE in {out['elapsed_min']}m!")


if __name__ == "__main__":
    main()
