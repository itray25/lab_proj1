"""VNext H4: Unified 6-Primitive O3+O2+V1 Runtime & Fair Deterministic Selector.
Supports all 6 subdomains + planning_ood with identical action interface:
  Commit, Escalate, Fork, CrossVerify (V1/V2 default; V3 ablation-only), Decompose, Merge.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any

from v31.provider import LLMRequest, Provider
from vnext.runtime_vnext import get_candidate_system_prompt
from vnext_h4.task_loader import H4Task, evaluate_v1_public_h4
from vnext_h4.verifiers import (
    V1VerificationResult,
    build_o3_o2_v1_observation,
    extract_o3_dict,
)

ALL_H4_OPS = ("Commit", "Escalate", "Fork", "CrossVerify", "Decompose", "Merge")


def get_h4_system_prompt(task: H4Task, is_merge: bool = False) -> str:
    if task.subdomain in ("code_gen", "code_repair"):
        return get_candidate_system_prompt("code", is_merge=is_merge)
    if task.subdomain == "math":
        return get_candidate_system_prompt("math", is_merge=is_merge)
    if task.subdomain == "qa_multihop":
        return get_candidate_system_prompt("qa", is_merge=is_merge)
    if task.subdomain == "num_composition":
        return (
            "You are a precise reading comprehension and numerical reasoning expert. "
            "Show concise steps and end with 'Final Answer: <exact number or short span>'."
        )
    if task.subdomain == "logic_csp":
        header = task.extra["spec"]["header"]
        n_h = task.extra["spec"]["n_houses"]
        return (
            "You are an expert logic grid puzzle solver. Solve carefully and output the final grid "
            f'inside a ```json``` block: {{"header": {header}, "rows": [["1", ...], ..., ["{n_h}", ...]]}}.'
        )
    if task.subdomain == "planning_ood":
        return (
            "You are a deterministic Blocksworld planner. Stacks are bottom-to-top. "
            "Output ONLY valid MOVE(X, Y) actions, one per line."
        )
    return "You are a helpful problem solver."


def h4_worker_budget(task: H4Task, mode: str) -> int:
    if task.subdomain in ("code_gen", "code_repair"):
        return 3072 if mode == "deep" else 1536
    if task.subdomain == "math":
        return 3584 if mode == "deep" else 1536
    if task.subdomain in ("qa_multihop", "num_composition"):
        return 2048 if mode == "deep" else 900
    if task.subdomain == "logic_csp":
        return 3584 if mode == "deep" else 1800
    return 2048 if mode == "deep" else 1024


@dataclass
class H4Candidate:
    cid: str
    raw_text: str
    source_op: str
    v1: V1VerificationResult
    o3: dict[str, Any]
    tokens: int
    finish_reason: str = "stop"
    parent_refs: list[str] = field(default_factory=list)


@dataclass
class H4EpisodeState:
    task: H4Task
    max_steps: int = 5
    step_idx: int = 0
    done: bool = False
    committed_cid: str | None = None
    candidates: list[H4Candidate] = field(default_factory=list)
    v2_evidences: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    init_tokens: int = 0
    add_tokens: int = 0
    api_in_tokens: int = 0
    api_out_tokens: int = 0
    ops_history: list[dict[str, Any]] = field(default_factory=list)


def select_best_h4_cid(state: H4EpisodeState) -> str:
    """Fair deterministic V1-based candidate selector shared across ALL baselines and learned controllers."""
    if not state.candidates:
        return "c0"
    # Rank by: V1 passed (1>0), fewest V1 errors, non-truncated, latest candidate index
    best_i = max(
        range(len(state.candidates)),
        key=lambda i: (
            1 if state.candidates[i].v1.passed else 0,
            -int(state.candidates[i].v1.n_errors),
            0 if state.candidates[i].finish_reason == "length" else 1,
            i,
        ),
    )
    return state.candidates[best_i].cid


class H4Runtime:
    def __init__(self, provider: Provider, worker_model: str = "deepseek-flash", max_steps: int = 5):
        self.provider = provider
        self.worker_model = worker_model
        self.max_steps = max_steps

    def _call(
        self,
        state: H4EpisodeState,
        sys_p: str,
        usr_p: str,
        *,
        thinking: bool,
        max_tokens: int,
        temperature: float,
        sample_idx: int,
    ) -> Any:
        resp = self.provider.generate(
            LLMRequest(
                model=self.worker_model,
                system_prompt=sys_p,
                user_prompt=usr_p,
                thinking=thinking,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95,
                sample_idx=sample_idx,
                risk_suffix_enabled=False,
            )
        )
        if not resp.cache_hit:
            state.api_in_tokens += resp.input_tokens
            state.api_out_tokens += resp.completion_tokens
        return resp

    def init_episode(self, task: H4Task, sample_idx: int = 901) -> H4EpisodeState:
        st = H4EpisodeState(task=task, max_steps=self.max_steps)
        sys_p = get_h4_system_prompt(task, is_merge=False)
        resp = self._call(
            st, sys_p, task.prompt_text,
            thinking=False, max_tokens=h4_worker_budget(task, "fast"),
            temperature=0.35, sample_idx=sample_idx,
        )
        v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
        o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
        st.init_tokens = int(resp.total_tokens)
        st.candidates.append(H4Candidate(
            cid="c0", raw_text=resp.text, source_op="InitFast",
            v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
        ))
        return st

    def get_observation(self, st: H4EpisodeState, mode: str = "o3_o2_v1") -> dict[str, Any]:
        cands_brief = [
            {
                "cid": c.cid,
                "source_op": c.source_op,
                "v1_passed": c.v1.passed,
                "v1_n_errors": c.v1.n_errors,
                "finish_reason": c.finish_reason,
                "tokens": c.tokens,
            }
            for c in st.candidates
        ]
        if mode == "o1":
            # Legacy compact O1 view (for S0/S1 ablation only)
            return {
                "schema": "o1_compact_v1",
                "env": st.task.env,
                "subdomain": st.task.subdomain,
                "step": st.step_idx,
                "max_steps": st.max_steps,
                "candidates": cands_brief,
                "n_evidences": len(st.v2_evidences),
                "n_artifacts": len(st.artifacts),
            }
        latest = st.candidates[-1]
        v1_list = [
            {"cid": c.cid, "passed": c.v1.passed, "n_errors": c.v1.n_errors, "summary": c.v1.summary_text[:320]}
            for c in st.candidates[-3:]
        ]
        snip = (latest.raw_text[:320] + " ... " + latest.raw_text[-260:]) if len(latest.raw_text) > 600 else latest.raw_text
        return build_o3_o2_v1_observation(
            env=st.task.env,
            subdomain=st.task.subdomain,
            step_idx=st.step_idx,
            max_steps=st.max_steps,
            candidates=cands_brief,
            v1_results=v1_list,
            v2_evidences=st.v2_evidences[-2:],
            artifacts=[{"aid": a["aid"], "summary": a["text"][:220]} for a in st.artifacts[-2:]],
            latest_o3=latest.o3,
            latest_o2_snippet=snip,
        )

    def step(self, st: H4EpisodeState, op: str, args: dict[str, Any] | None = None, sample_offset: int = 0) -> None:
        if st.done or st.step_idx >= st.max_steps:
            st.done = True
            return
        args = args or {}
        st.step_idx += 1
        st.ops_history.append({"step": st.step_idx, "op": op, "args": args})
        task = st.task
        sys_p = get_h4_system_prompt(task, is_merge=(op == "Merge"))

        if op == "Commit":
            cid = str(args.get("cid", ""))
            valid_cids = {c.cid for c in st.candidates}
            st.committed_cid = cid if cid in valid_cids else select_best_h4_cid(st)
            st.done = True
            return

        if op == "CrossVerify":
            # Default: V1 deterministic check (already computed per candidate) + V2 grounded semantic verification ONLY!
            ref_cid = str(args.get("target_cid", st.candidates[-1].cid))
            cand = next((c for c in st.candidates if c.cid == ref_cid), st.candidates[-1])
            resp = self._call(
                st,
                "You are a strict evidence-grounded verifier (V2). Report ONLY concrete contradictions backed by the problem statement, public paragraphs, or deterministic V1 errors. If uncertain, output 'NO_VERIFIED_CONTRADICTION'. Max 120 words.",
                f"{task.prompt_text[:2800]}\n\n[Candidate {cand.cid}]:\n{cand.raw_text[:2200]}\n\n{cand.v1.summary_text}\n\nList ONLY strictly verifiable issues:",
                thinking=False, max_tokens=220, temperature=0.1, sample_idx=920 + st.step_idx + sample_offset,
            )
            st.add_tokens += int(resp.total_tokens)
            eid = f"e{len(st.v2_evidences)}"
            st.v2_evidences.append({"eid": eid, "target_cid": cand.cid, "tier": "V2_GROUNDED", "v1_summary": cand.v1.summary_text, "text": resp.text[:400]})
            return

        if op == "Decompose":
            resp = self._call(
                st,
                "You are a structured problem decomposer. Extract key constraints, numerical facts, or sub-tasks into concise bullet points (<=220 words).",
                f"{task.prompt_text[:3200]}\n\nDecompose into clear independent sub-steps and verified intermediate facts:",
                thinking=False, max_tokens=360, temperature=0.25, sample_idx=930 + st.step_idx + sample_offset,
            )
            st.add_tokens += int(resp.total_tokens)
            aid = f"a{len(st.artifacts)}"
            st.artifacts.append({"aid": aid, "text": resp.text})
            return

        if op == "Fork":
            k = max(1, min(3, int(args.get("k", 2))))
            angles = ["clean independent derivation", "careful edge-case & constraint check", "alternative algorithmic formulation"]
            for i in range(k):
                resp = self._call(
                    st, sys_p,
                    f"{task.prompt_text}\n\nApproach {i+1} ({angles[i % len(angles)]}): Solve carefully.",
                    thinking=False, max_tokens=h4_worker_budget(task, "fast"),
                    temperature=0.55, sample_idx=940 + st.step_idx * 10 + i + sample_offset,
                )
                st.add_tokens += int(resp.total_tokens)
                v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
                o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
                st.candidates.append(H4Candidate(
                    cid=f"c{len(st.candidates)}", raw_text=resp.text, source_op="Fork",
                    v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
                ))
            return

        if op == "Merge":
            refs = st.candidates[-2:]
            art_txt = st.artifacts[-1]["text"] if st.artifacts else ""
            parts = [task.prompt_text]
            if art_txt:
                parts.append(f"[Structured Decomposition]:\n{art_txt[:1200]}")
            for c in refs:
                parts.append(f"[Candidate {c.cid} | {c.v1.summary_text}]:\n{c.raw_text[:1800]}")
            parts.append("Synthesize the single most accurate complete final solution.")
            resp = self._call(
                st, sys_p, "\n\n".join(parts),
                thinking=False, max_tokens=h4_worker_budget(task, "fast"),
                temperature=0.25, sample_idx=960 + st.step_idx + sample_offset,
            )
            st.add_tokens += int(resp.total_tokens)
            v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
            o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
            st.candidates.append(H4Candidate(
                cid=f"c{len(st.candidates)}", raw_text=resp.text, source_op="Merge",
                v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
            ))
            return

        # Default / Escalate (supports quarantine=True/False + optional V1/V2 verified feedback!)
        quarantine = bool(args.get("quarantine", True))
        use_v1 = bool(args.get("use_v1", False))
        cand = st.candidates[-1]
        parts = [task.prompt_text]
        if not quarantine:
            parts.append(f"[Previous Candidate {cand.cid}]:\n{cand.raw_text[:2500]}")
        if use_v1:
            parts.append(cand.v1.summary_text)
            if st.v2_evidences:
                parts.append(f"[V2 Grounded Evidence]:\n{st.v2_evidences[-1]['text']}")
        directive = str(args.get("directive", "Solve cleanly and verify every constraint and step."))
        parts.append(f"Directive: {directive}")

        resp = self._call(
            st, sys_p, "\n\n".join(parts),
            thinking=True, max_tokens=h4_worker_budget(task, "deep"),
            temperature=0.35, sample_idx=970 + st.step_idx + sample_offset,
        )
        st.add_tokens += int(resp.total_tokens)
        v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
        o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
        st.candidates.append(H4Candidate(
            cid=f"c{len(st.candidates)}", raw_text=resp.text,
            source_op=f"Escalate(Q={quarantine},V1={use_v1})",
            v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
        ))
