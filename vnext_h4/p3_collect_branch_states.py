"""Phase 3: Shared-Prefix Initial & Mid-Episode Branch State Collection (Section 4).
Collects BOTH initial states (step=0) AND genuine mid-episode states (step>=1) across all 6 subdomains:
  - Initial c0 state (compares Commit, Escalate(Q=True), Escalate(Q=False), Escalate(V1+Repair), Fork(k=2), Decompose->Merge)
  - Mid-episode states:
      * Post-V1-Verify / Post-Local-Repair state (Commit vs Escalate(Q=True) vs Escalate(Q=False,V1=True))
      * Post-Fork multi-candidate state (Commit(best) vs Escalate vs Merge)
      * Post-Decompose artifact state (Merge vs Escalate)
      * Post-Escalate state (Commit(best) vs 2nd-round V1 Repair)
Also freezes unified shared c0 for all 230 Val tasks (for Phase 6 fair baseline evaluation).

Outputs under d:/dasanshang/proj/edit_pilot/vnext_h4/branch_states/:
  - train_branch_states.jsonl (shared-prefix multi-action evaluated states, initial + mid-episode)
  - val230_shared_c0.jsonl (frozen Val230 initial states)
"""
from __future__ import annotations

import collections
import concurrent.futures
import copy
import json
import sys
import time
from typing import Any

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.budget import record_spend
from v31.provider import Provider
from vnext_h4 import H4_STATES_DIR
from vnext_h4.runtime_h4 import H4EpisodeState, H4Runtime, select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, load_h4_split

TRAIN_STATES_PATH = H4_STATES_DIR / "train_branch_states.jsonl"
VAL_C0_PATH = H4_STATES_DIR / "val230_shared_c0.jsonl"

# Stratified 180 Train tasks (30 per subdomain x 6 subdomains) -> ~180 initial + ~540 mid-episode = ~720 rich branch states
# Each branch state evaluates 3-6 counterfactual actions under shared prefix -> ~3,000+ action evaluations!
TASKS_PER_SUBDOMAIN = 30


def _eval_terminal(task: H4Task, st: H4EpisodeState) -> dict[str, Any]:
    best_cid = select_best_h4_cid(st)
    best_cand = next(c for c in st.candidates if c.cid == best_cid)
    g = evaluate_hidden_h4(task, best_cand.raw_text)
    return {
        "best_cid": best_cid,
        "passed": int(g["passed"]),
        "partial": float(g["partial"]),
        "status": g["status"],
        "total_tokens": int(st.init_tokens + st.add_tokens),
        "add_tokens": int(st.add_tokens),
        "v1_passed": int(best_cand.v1.passed),
    }


def _collect_one_train_task(task: H4Task, prov: Provider) -> tuple[list[dict[str, Any]], int, int]:
    rt = H4Runtime(provider=prov, max_steps=5)
    st0 = rt.init_episode(task, sample_idx=901)
    obs0_o1 = rt.get_observation(st0, mode="o1")
    obs0_o3 = rt.get_observation(st0, mode="o3_o2_v1")
    c0_eval = _eval_terminal(task, st0)

    records: list[dict[str, Any]] = []
    tot_in = st0.api_in_tokens
    tot_out = st0.api_out_tokens

    def _clone_and_run(base_st: H4EpisodeState, actions: list[tuple[str, dict[str, Any]]], s_off: int) -> tuple[H4EpisodeState, dict[str, Any]]:
        nonlocal tot_in, tot_out
        st = copy.deepcopy(base_st)
        st.api_in_tokens = 0
        st.api_out_tokens = 0
        for op, args in actions:
            rt.step(st, op, args, sample_offset=s_off)
        tot_in += st.api_in_tokens
        tot_out += st.api_out_tokens
        return st, _eval_terminal(task, st)

    # ---- STATE 0: Initial c0 state — 6 counterfactual branches ----
    b_commit = c0_eval
    st_eq_t, b_eq_t = _clone_and_run(st0, [("Escalate", {"quarantine": True, "use_v1": False})], 1)
    st_eq_f, b_eq_f = _clone_and_run(st0, [("Escalate", {"quarantine": False, "use_v1": False})], 2)
    st_v1_rep, b_v1_rep = _clone_and_run(st0, [("Escalate", {"quarantine": False, "use_v1": True, "directive": "Fix all V1 verified issues cleanly."})], 3)
    st_fork, b_fork = _clone_and_run(st0, [("Fork", {"k": 2})], 4)
    st_dec, _ = _clone_and_run(st0, [("Decompose", {})], 5)
    st_dec_mrg, b_dec_mrg = _clone_and_run(st_dec, [("Merge", {})], 6)

    init_actions = {
        "Commit": {"op": "Commit", "args": {"cid": "c0"}, **b_commit},
        "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": False}, **b_eq_t},
        "Escalate_QFalse": {"op": "Escalate", "args": {"quarantine": False, "use_v1": False}, **b_eq_f},
        "Escalate_V1Repair": {"op": "Escalate", "args": {"quarantine": False, "use_v1": True}, **b_v1_rep},
        "Fork_k2": {"op": "Fork", "args": {"k": 2}, **b_fork},
        "Decompose_Merge": {"op": "Decompose", "args": {}, **b_dec_mrg},
    }
    records.append({
        "state_id": f"{task.task_id}__s0_init",
        "task_id": task.task_id,
        "env": task.env,
        "subdomain": task.subdomain,
        "stage": "initial_c0",
        "step_idx": 0,
        "c0_passed": c0_eval["passed"],
        "obs_o1": obs0_o1,
        "obs_o3_o2_v1": obs0_o3,
        "action_outcomes": init_actions,
    })

    # ---- MID-STATE A: Post-Decompose Artifact State (Merge vs Escalate vs Commit) ----
    obs_dec_o1 = rt.get_observation(st_dec, mode="o1")
    obs_dec_o3 = rt.get_observation(st_dec, mode="o3_o2_v1")
    _, b_dec_esc = _clone_and_run(st_dec, [("Escalate", {"quarantine": True, "use_v1": True})], 11)
    records.append({
        "state_id": f"{task.task_id}__s1_post_decompose",
        "task_id": task.task_id,
        "env": task.env,
        "subdomain": task.subdomain,
        "stage": "mid_post_decompose",
        "step_idx": 1,
        "c0_passed": c0_eval["passed"],
        "obs_o1": obs_dec_o1,
        "obs_o3_o2_v1": obs_dec_o3,
        "action_outcomes": {
            "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_dec)}, **_eval_terminal(task, st_dec)},
            "Merge": {"op": "Merge", "args": {}, **b_dec_mrg},
            "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_dec_esc},
        },
    })

    # ---- MID-STATE B: Post-Fork Multi-Candidate State (Commit(best) vs Merge vs Escalate) ----
    obs_fk_o1 = rt.get_observation(st_fork, mode="o1")
    obs_fk_o3 = rt.get_observation(st_fork, mode="o3_o2_v1")
    _, b_fk_mrg = _clone_and_run(st_fork, [("Merge", {})], 12)
    _, b_fk_esc = _clone_and_run(st_fork, [("Escalate", {"quarantine": True, "use_v1": True})], 13)
    records.append({
        "state_id": f"{task.task_id}__s1_post_fork",
        "task_id": task.task_id,
        "env": task.env,
        "subdomain": task.subdomain,
        "stage": "mid_post_fork",
        "step_idx": 1,
        "c0_passed": c0_eval["passed"],
        "obs_o1": obs_fk_o1,
        "obs_o3_o2_v1": obs_fk_o3,
        "action_outcomes": {
            "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_fork)}, **b_fork},
            "Merge": {"op": "Merge", "args": {}, **b_fk_mrg},
            "Escalate_QTrue": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_fk_esc},
        },
    })

    # ---- MID-STATE C: Post-V1-Repair / Post-Escalate State (Stop/Commit vs 2nd-round Clean Regen) ----
    obs_rep_o1 = rt.get_observation(st_v1_rep, mode="o1")
    obs_rep_o3 = rt.get_observation(st_v1_rep, mode="o3_o2_v1")
    _, b_rep_r2 = _clone_and_run(st_v1_rep, [("Escalate", {"quarantine": True, "use_v1": True, "directive": "Previous repair still had issues; re-solve cleanly from scratch."})], 14)
    records.append({
        "state_id": f"{task.task_id}__s1_post_v1repair",
        "task_id": task.task_id,
        "env": task.env,
        "subdomain": task.subdomain,
        "stage": "mid_post_v1repair",
        "step_idx": 1,
        "c0_passed": c0_eval["passed"],
        "obs_o1": obs_rep_o1,
        "obs_o3_o2_v1": obs_rep_o3,
        "action_outcomes": {
            "Commit": {"op": "Commit", "args": {"cid": select_best_h4_cid(st_v1_rep)}, **b_v1_rep},
            "Escalate_CleanRegen": {"op": "Escalate", "args": {"quarantine": True, "use_v1": True}, **b_rep_r2},
        },
    })

    return records, tot_in, tot_out


def _freeze_val230_c0(prov: Provider) -> None:
    done: set[str] = set()
    if VAL_C0_PATH.exists():
        for l in VAL_C0_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(json.loads(l)["task_id"])
    val_tasks = load_h4_split("val")
    todo = [t for t in val_tasks if t.task_id not in done]
    if not todo:
        print(f"[P3] Val230 shared c0 already frozen ({len(done)}/230).", flush=True)
        return

    print(f"[P3] Freezing Val230 shared c0: todo={len(todo)}/230...", flush=True)
    rt = H4Runtime(provider=prov, max_steps=5)
    tot_in = tot_out = 0

    def _run_c0(t: H4Task):
        st = rt.init_episode(t, sample_idx=901)
        c0 = st.candidates[0]
        g = evaluate_hidden_h4(t, c0.raw_text)
        rec = {
            "task_id": t.task_id, "env": t.env, "subdomain": t.subdomain,
            "raw_text": c0.raw_text, "finish_reason": c0.finish_reason,
            "tokens": c0.tokens, "v1": c0.v1.to_dict(), "o3": c0.o3,
            "hidden_passed": int(g["passed"]), "hidden_partial": float(g["partial"]), "hidden_status": g["status"],
        }
        return rec, st.api_in_tokens, st.api_out_tokens

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for rec, ain, aout in ex.map(_run_c0, todo):
            with VAL_C0_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tot_in += ain; tot_out += aout
    if tot_in or tot_out:
        record_spend("h4_p3_val230_c0", tot_in, tot_out, note="Freeze H4 Val230 shared c0")
    print("[P3] Val230 shared c0 frozen.", flush=True)


def main() -> None:
    t0 = time.time()
    prov = Provider()
    _freeze_val230_c0(prov)

    # Select stratified 180 Train tasks (30 per subdomain)
    train_tasks = load_h4_split("train")
    by_sd: dict[str, list[H4Task]] = collections.defaultdict(list)
    for t in train_tasks:
        by_sd[t.subdomain].append(t)
    selected: list[H4Task] = []
    for sd in sorted(by_sd.keys()):
        selected.extend(by_sd[sd][:TASKS_PER_SUBDOMAIN])

    done_tids: set[str] = set()
    if TRAIN_STATES_PATH.exists():
        for l in TRAIN_STATES_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                if o["stage"] == "mid_post_v1repair":
                    done_tids.add(o["task_id"])

    todo = [t for t in selected if t.task_id not in done_tids]
    print(f"[P3] Shared-prefix branch collection: {len(selected)} tasks x 4 states = {len(selected)*4} branch states (done tasks={len(done_tids)}, todo={len(todo)})", flush=True)

    tot_in = tot_out = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_collect_one_train_task, t, prov) for t in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                recs, ain, aout = fut.result()
                with TRAIN_STATES_PATH.open("a", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                tot_in += ain; tot_out += aout
                if i % 20 == 0 or i == len(todo):
                    print(f"  [P3] train tasks {i}/{len(todo)} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
        if tot_in or tot_out:
            record_spend("h4_p3_branch_states_180", tot_in, tot_out, note="H4 Phase3 180 Train tasks shared-prefix initial+mid branch states")

    print(f"[P3] Done in {(time.time()-t0)/60:.2f}m")


if __name__ == "__main__":
    main()
