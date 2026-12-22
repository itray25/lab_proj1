"""P3 + P4: Contract-Enforced Quality-First RL Multi-Seed Expansion & Group Size Ablation (vnext_h4_v2).
Strictly uses:
  - H4V2Runtime (unified prompt contract)
  - compute_registered_reward("pure_pass_v1", ...) (fail-closed reward registry)
  - grade_episode_strict & summarize_strict_records (fail-closed metrics contract)
  - ZERO Test split access (Train & Val230 ONLY)

Runs:
  - P3 Multi-Seed: G=4, 150 groups (600 rollouts), seed=42 and seed=1024; checkpoints at 36, 75, 120, 150
  - P4 Fixed-600-Rollout Group-Size Ablation: G=8, 75 groups (600 rollouts), seed=42; checkpoints at 36, 75
  - Evaluates all checkpoints on Val230 (step-batched 12-thread API for speed)
"""
from __future__ import annotations

import argparse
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4.p5_train_sft_matrix import format_h4_prompt
from vnext_h4.p6_eval_val_and_select import _parse_json_action
from vnext_h4.runtime_h4 import select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split
from vnext_h4_v2 import (
    CONTRACT_VERSION,
    H4V2_AUDIT_DIR,
    H4V2_DATA_DIR,
    H4V2_EVAL_DIR,
    H4V2_ROOT,
    MODEL_06B_DIR,
    MODEL_17B_DIR,
    assert_frozen_manifest_integrity,
)
from vnext_h4_v2.metrics_contract import summarize_strict_records
from vnext_h4_v2.p8_rebuild_v2_assets import VAL_C0_V2, _make_v2_state_from_c0
from vnext_h4_v2.reward_registry import compute_registered_reward
from vnext_h4_v2.runtime_v2 import H4V2Runtime, grade_episode_strict

H4V2_RL_DIR = H4V2_ROOT / "rl_runs"
H4V2_RL_DIR.mkdir(parents=True, exist_ok=True)


def build_expanded_rl_pool(seed: int = 42, target_size: int = 150) -> list[H4Task]:
    """Build balanced Train RL pool using v2 profiled curriculum + stratified fresh Train tasks
    so 150 groups achieves <= 1.2x repetition per task (preventing 32-task overfitting!)."""
    all_train = load_h4_split("train")
    by_tid = {t.task_id: t for t in all_train}
    curr = json.loads((H4V2_DATA_DIR / "rl_curriculum_v2.json").read_text(encoding="utf-8"))
    strata = curr["strata_task_ids"]

    rng = random.Random(seed)
    anch = list(strata["c0_pass_anchor"])
    resc = list(strata["rescuable_differentiated"])
    hard = list(strata["hard_unrescued"])
    profiled_set = set(anch) | set(resc) | set(hard)

    # Fresh unprofiled Train tasks prioritized on high-orchestration subdomains (math, logic_csp, code_gen, qa_multihop)
    fresh_by_sd = collections.defaultdict(list)
    for t in all_train:
        if t.task_id not in profiled_set:
            fresh_by_sd[t.subdomain].append(t.task_id)
    for sd in fresh_by_sd:
        rng.shuffle(fresh_by_sd[sd])

    rng.shuffle(anch); rng.shuffle(resc); rng.shuffle(hard)
    # Compose 150-task unique sequence:
    # - 30 c0_pass_anchor (20% stopping protection)
    # - all 32 profiled rescuable_differentiated (21.3%)
    # - 15 hard_unrescued (10%)
    # - 73 fresh unprofiled Train tasks balanced across math(25), logic_csp(22), code_gen(14), qa_multihop(12) (48.7%)
    chosen_ids = (
        anch[:30]
        + resc[:]
        + hard[:15]
        + fresh_by_sd["math"][:25]
        + fresh_by_sd["logic_csp"][:22]
        + fresh_by_sd["code_gen"][:14]
        + fresh_by_sd["qa_multihop"][:12]
    )
    rng.shuffle(chosen_ids)
    return [by_tid[tid] for tid in chosen_ids[:target_size]]


def run_rl_experiment(
    run_name: str,
    base_dir: Path,
    sft_ckpt: Path,
    task_pool: list[H4Task],
    *,
    n_groups: int,
    group_size: int,
    save_steps: tuple[int, ...],
    lr: float = 2e-5,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = H4V2_RL_DIR / run_name
    sum_path = out_dir / "rl_summary.json"
    final_ckpt = out_dir / f"step_{n_groups:04d}"
    if (final_ckpt / "adapter_config.json").exists() and sum_path.exists():
        print(f"[P10:{run_name}] Already finished, reusing {sum_path}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rl_train_log.jsonl"
    # Fresh start to guarantee clean optimizer/scheduler/RNG/cursor alignment
    if log_path.exists():
        log_path.unlink()

    t0 = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, str(sft_ckpt), is_trainable=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    # Snapshot initial LoRA weights to compute exact L2 drift from SFT init
    init_lora = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=3)

    tot_in = tot_out = 0
    contrast_groups = zero_adv_groups = all_commit_groups = updated_groups = 0
    c0_fail_direct_commit = c0_fail_total = 0
    consec_esc_trajs = total_trajs = 0
    op_counter = collections.Counter()
    by_sd_contrast = collections.defaultdict(lambda: [0, 0])
    clip_factors, delta_norms, entropies, pass_rates, acq_rates = [], [], [], [], []

    print(f"[P10:{run_name}] base={base_dir.name} init={sft_ckpt.parent.name} G={group_size} groups={n_groups} seed={seed}", flush=True)

    for g_idx in range(1, n_groups + 1):
        task = task_pool[(g_idx - 1) % len(task_pool)]
        st_base, _ = rt.init_episode(task, sample_idx=901, thinking=False)
        tot_in += st_base.api_in_tokens; tot_out += st_base.api_out_tokens
        c0_pass = int(evaluate_hidden_h4(task, st_base.candidates[0].raw_text)["passed"])

        # Step-batched rollouts across all G trajectories in this group!
        states = [copy.deepcopy(st_base) for _ in range(group_size)]
        for s in states:
            s.api_in_tokens = s.api_out_tokens = 0
        step_recs: list[list[dict[str, Any]]] = [[] for _ in range(group_size)]

        model.eval()
        for step_round in range(3):
            active = [ri for ri in range(group_size) if not states[ri].done and states[ri].step_idx < 3]
            if not active:
                break
            pending = []
            for ri in active:
                st = states[ri]
                obs = rt.get_observation(st, "o3_o2_v1")
                enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1400).to("cuda")
                p_len = enc["input_ids"].shape[1]
                temp = 0.85 if st.step_idx == 0 else 0.55
                with torch.no_grad():
                    # Compute step-0 first-token policy entropy as diagnostic
                    out_e = model(**enc, use_cache=False)
                    probs = F.softmax(out_e.logits[0, -1, :].float(), dim=-1)
                    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item())
                    entropies.append(ent)
                    del out_e, probs

                    gen = model.generate(
                        **enc, max_new_tokens=56, do_sample=True, temperature=temp, top_p=0.95,
                        pad_token_id=tok.eos_token_id,
                    )
                new_ids = gen[0, p_len:]
                op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                if op is None:
                    op, a = "Commit", {"cid": select_best_h4_cid(st)}
                if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                    a = {"cid": select_best_h4_cid(st)}
                step_recs[ri].append({"full_ids": gen[0].cpu().tolist(), "p_len": p_len, "op": op})
                op_counter[op] += 1
                pending.append((ri, st, op, a))

            def _exec(item):
                ri, st, op, a = item
                rt.step(st, op, a, sample_offset=300 + seed + ri * 10 + st.step_idx)
                return ri

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(pending))) as ex:
                list(ex.map(_exec, pending))

        # Grade all G trajectories strictly
        trajs = []
        for ri in range(group_size):
            st = states[ri]
            tot_in += st.api_in_tokens; tot_out += st.api_out_tokens
            rec_g = grade_episode_strict(run_name, task, c0_pass, st)
            passed = rec_g["det_passed"]
            rew = compute_registered_reward("pure_pass_v1", final_passed=bool(passed))
            ops = [x["op"] for x in step_recs[ri]]
            total_trajs += 1
            if c0_pass == 0:
                c0_fail_total += 1
                if ops == ["Commit"]:
                    c0_fail_direct_commit += 1
            if sum(1 for o in ops if o == "Escalate") >= 2:
                consec_esc_trajs += 1
            trajs.append({"steps": step_recs[ri], "passed": passed, "any_passed": rec_g["any_cand_passed"], "reward": rew, "ops": ops})

        rews = np.array([t["reward"] for t in trajs], dtype=float)
        passes = [t["passed"] for t in trajs]
        pass_rates.append(float(np.mean(passes)))
        acq_rates.append(float(np.mean([t["any_passed"] for t in trajs])))
        is_contrast = (len(set(passes)) > 1)
        is_all_commit = all(t["ops"] == ["Commit"] for t in trajs)
        contrast_groups += int(is_contrast)
        all_commit_groups += int(is_all_commit)
        by_sd_contrast[task.subdomain][0] += int(is_contrast)
        by_sd_contrast[task.subdomain][1] += 1

        std = float(rews.std())
        if std < 1e-6:
            zero_adv_groups += 1
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"group": g_idx, "task_id": task.task_id, "subdomain": task.subdomain, "passes": passes, "updated": False, "zero_adv": True}) + "\n")
        else:
            advs = (rews - rews.mean()) / (std + 1e-6)
            model.train()
            opt.zero_grad()
            before_p = [p.detach().float().clone() for p in model.parameters() if p.requires_grad]
            n_st_tot = sum(len(t["steps"]) for t in trajs)
            for tr, adv in zip(trajs, advs):
                if abs(float(adv)) < 1e-6:
                    continue
                for sr in tr["steps"]:
                    inp = torch.tensor([sr["full_ids"]], dtype=torch.long, device="cuda")
                    out = model(input_ids=inp, use_cache=False)
                    p_len = sr["p_len"]
                    nll = F.cross_entropy(out.logits[0, p_len - 1 : -1, :].float(), inp[0, p_len:], reduction="mean")
                    (float(adv) * nll / max(1, n_st_tot)).backward()
                    del inp, out, nll
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            clip_f = min(1.0, 1.0 / max(1e-9, gnorm))
            opt.step(); opt.zero_grad()
            after_p = [p.detach().float() for p in model.parameters() if p.requires_grad]
            d_norm = float(torch.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(after_p, before_p))).item())
            del before_p, after_p
            updated_groups += 1
            clip_factors.append(clip_f); delta_norms.append(d_norm)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"group": g_idx, "task_id": task.task_id, "subdomain": task.subdomain, "passes": passes, "updated": True, "contrast": is_contrast, "grad_norm": round(gnorm, 4), "clip_factor": round(clip_f, 4), "param_delta_norm": round(d_norm, 6)}) + "\n")

        if g_idx in save_steps:
            ck = out_dir / f"step_{g_idx:04d}"
            ck.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ck))
            tok.save_pretrained(str(ck))
            print(f"  [P10:{run_name}] Saved {ck.name} | pass={np.mean(pass_rates):.3f} contrast={contrast_groups}/{g_idx} upd={updated_groups} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    # Compute final L2 drift from SFT init
    cur_lora = {k: v.detach().float().cpu() for k, v in model.state_dict().items() if "lora_" in k}
    l2_drift = float(math.sqrt(sum(float(((cur_lora[k] - init_lora[k]) ** 2).sum().item()) for k in init_lora)))

    if tot_in or tot_out:
        record_spend(f"h4v2_p10_{run_name}", tot_in, tot_out, note=f"v2 RL {run_name} pure_pass_v1")

    summary = {
        "run_name": run_name,
        "contract_version": CONTRACT_VERSION,
        "base_model": base_dir.name,
        "sft_init": str(sft_ckpt),
        "reward_id": "pure_pass_v1",
        "seed": seed,
        "n_groups": n_groups,
        "group_size": group_size,
        "total_rollouts": n_groups * group_size,
        "updated_groups": updated_groups,
        "contrast_group_count": contrast_groups,
        "contrast_group_rate": round(contrast_groups / max(1, n_groups), 4),
        "zero_adv_rate": round(zero_adv_groups / max(1, n_groups), 4),
        "all_commit_group_rate": round(all_commit_groups / max(1, n_groups), 4),
        "c0_fail_direct_commit_rate": round(c0_fail_direct_commit / max(1, c0_fail_total), 4),
        "consec_escalate_traj_rate": round(consec_esc_trajs / max(1, total_trajs), 4),
        "rollout_op_distribution": dict(op_counter),
        "mean_rollout_pass": round(float(np.mean(pass_rates)), 4),
        "mean_rollout_cand_acq": round(float(np.mean(acq_rates)), 4),
        "mean_step0_entropy": round(float(np.mean(entropies)), 4) if entropies else 0.0,
        "median_grad_clip_factor": round(float(np.median(clip_factors)), 4) if clip_factors else 1.0,
        "mean_param_delta_norm": round(float(np.mean(delta_norms)), 6) if delta_norms else 0.0,
        "total_l2_drift_from_sft_init": round(l2_drift, 6),
        "contrast_by_subdomain": {k: f"{v[0]}/{v[1]} ({v[0]/max(1,v[1]):.1%})" for k, v in sorted(by_sd_contrast.items())},
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def eval_rl_checkpoints_val230(base_dir: Path, ckpt_specs: list[tuple[str, Path]]) -> dict[str, Any]:
    val_tasks = load_h4_split("val")
    c0_map = {o["task_id"]: o for o in [json.loads(l) for l in VAL_C0_V2.read_text(encoding="utf-8").splitlines() if l.strip()]}
    out_jsonl = H4V2_EVAL_DIR / "val230_rl_eval_v2.jsonl"
    done_keys: set[tuple[str, str]] = set()
    all_rows: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                done_keys.add((o["method"], o["task_id"]))
                all_rows.append(o)

    prov = Provider()
    rt = H4V2Runtime(provider=prov, max_steps=4)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(str(base_dir), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(str(base_dir), quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    base.eval()

    holder = None
    tot_in = tot_out = 0
    t0 = time.time()
    for mkey, ckpt in ckpt_specs:
        if not (ckpt / "adapter_config.json").exists():
            continue
        todo = [t for t in val_tasks if (mkey, t.task_id) not in done_keys]
        if not todo:
            continue
        if holder is None:
            holder = PeftModel.from_pretrained(base, str(ckpt), adapter_name=mkey)
        else:
            holder.load_adapter(str(ckpt), adapter_name=mkey)
        holder.set_adapter(mkey)
        holder.eval()
        print(f"[P10:Val230:{mkey}] todo={len(todo)} (step-batched 12-thread API)...", flush=True)

        for c_start in range(0, len(todo), 24):
            chunk = todo[c_start : c_start + 24]
            states = {t.task_id: _make_v2_state_from_c0(t, c0_map[t.task_id]) for t in chunk}
            meta_t = {t.task_id: {"valid": 0, "tot": 0, "ctrl_tok": 0} for t in chunk}
            for _ in range(3):
                active = [t for t in chunk if not states[t.task_id].done and states[t.task_id].step_idx < 3]
                if not active:
                    break
                pending = []
                for t in active:
                    st = states[t.task_id]
                    obs = rt.get_observation(st, "o3_o2_v1")
                    enc = tok(format_h4_prompt(tok, obs), return_tensors="pt", truncation=True, max_length=1500).to("cuda")
                    with torch.no_grad():
                        gen = holder.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
                    new_ids = gen[0, enc["input_ids"].shape[1]:]
                    meta_t[t.task_id]["ctrl_tok"] += int(enc["input_ids"].shape[1] + len(new_ids))
                    op, a = _parse_json_action(tok.decode(new_ids, skip_special_tokens=True).strip())
                    meta_t[t.task_id]["tot"] += 1
                    if op is not None:
                        meta_t[t.task_id]["valid"] += 1
                    else:
                        op, a = "Commit", {"cid": select_best_h4_cid(st)}
                    if op == "Commit" and a.get("cid") not in {c.cid for c in st.candidates}:
                        a = {"cid": select_best_h4_cid(st)}
                    pending.append((t, st, op, a))
                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    list(ex.map(lambda item: rt.step(item[1], item[2], item[3], sample_offset=200 + item[1].step_idx), pending))
            for t in chunk:
                st = states[t.task_id]
                tot_in += st.api_in_tokens; tot_out += st.api_out_tokens
                mt_i = meta_t[t.task_id]
                rec = grade_episode_strict(mkey, t, c0_map[t.task_id]["hidden_passed"], st, valid_steps=mt_i["valid"], total_dec=mt_i["tot"], ctrl_tokens=mt_i["ctrl_tok"])
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_rows.append(rec)
                done_keys.add((mkey, t.task_id))
        print(f"  [P10:Val230:{mkey}] done elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    del holder, base
    gc.collect()
    torch.cuda.empty_cache()
    if tot_in or tot_out:
        record_spend("h4v2_p10_val230_rl", tot_in, tot_out, note="v2 RL checkpoints Val230 eval")

    by_m = collections.defaultdict(list)
    for r in all_rows:
        by_m[r["method"]].append(r)
    return {m: summarize_strict_records(rs) for m, rs in sorted(by_m.items())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=str, choices=["0.6B", "1.7B"], required=True)
    parser.add_argument("--sft-ckpt", type=str, required=True)
    args = parser.parse_args()

    assert_frozen_manifest_integrity()
    base_dir = MODEL_06B_DIR if args.base == "0.6B" else MODEL_17B_DIR
    sft_ckpt = Path(args.sft_ckpt)

    pool_s42 = build_expanded_rl_pool(seed=42, target_size=150)
    pool_s1024 = build_expanded_rl_pool(seed=1024, target_size=150)
    (H4V2_RL_DIR / "rl_v2_pool_sequences.json").write_text(json.dumps({
        "seed42_150": [t.task_id for t in pool_s42],
        "seed1024_150": [t.task_id for t in pool_s1024],
    }, indent=2), encoding="utf-8")

    # P3: Multi-seed G=4, 150 groups (seed=42 & seed=1024)
    s_g4_42 = run_rl_experiment(f"RL_{args.base}_G4_150g_seed42", base_dir, sft_ckpt, pool_s42, n_groups=150, group_size=4, save_steps=(36, 75, 120, 150), seed=42)
    s_g4_1024 = run_rl_experiment(f"RL_{args.base}_G4_150g_seed1024", base_dir, sft_ckpt, pool_s1024, n_groups=150, group_size=4, save_steps=(36, 75, 120, 150), seed=1024)

    # P4: Fixed-600-Rollout Group Size Ablation: G=8, 75 groups (seed=42, exact same first 75 tasks!)
    s_g8_42 = run_rl_experiment(f"RL_{args.base}_G8_75g_seed42", base_dir, sft_ckpt, pool_s42[:75], n_groups=75, group_size=8, save_steps=(36, 75), seed=42)

    # Evaluate key checkpoints on Val230
    ckpts = [
        (f"RL_{args.base}_G4_s42_g036", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed42/step_0036"),
        (f"RL_{args.base}_G4_s42_g075", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed42/step_0075"),
        (f"RL_{args.base}_G4_s42_g120", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed42/step_0120"),
        (f"RL_{args.base}_G4_s42_g150", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed42/step_0150"),
        (f"RL_{args.base}_G4_s1024_g075", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed1024/step_0075"),
        (f"RL_{args.base}_G4_s1024_g150", H4V2_RL_DIR / f"RL_{args.base}_G4_150g_seed1024/step_0150"),
        (f"RL_{args.base}_G8_s42_g036", H4V2_RL_DIR / f"RL_{args.base}_G8_75g_seed42/step_0036"),
        (f"RL_{args.base}_G8_s42_g075", H4V2_RL_DIR / f"RL_{args.base}_G8_75g_seed42/step_0075"),
    ]
    val_eval = eval_rl_checkpoints_val230(base_dir, ckpts)

    out = {
        "schema_version": "rl_extended_training_summary_v2",
        "base_model": args.base,
        "sft_init": str(sft_ckpt),
        "training_runs": {"G4_150g_seed42": s_g4_42, "G4_150g_seed1024": s_g4_1024, "G8_75g_seed42": s_g8_42},
        "val230_eval": val_eval,
    }
    (H4V2_AUDIT_DIR / "rl_extended_training_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== P10 RL EXTENDED VAL230 SUMMARY ===")
    for m, s in val_eval.items():
        print(f"  {m:30s} | pass={s['det_pass_rate']:.3f} ({s['det_frac']}) acq={s['cand_acquisition_rate']:.3f} reg={s['regression_frac']} tok={s['avg_total_tokens']:6.0f}")


if __name__ == "__main__":
    main()
