"""P1/P6: Single-Source-of-Truth H4 v2 Runtime.
ALL Worker calls go strictly through `prompt_contract.build_worker_request` (fail-closed).
Records every request's content-addressed `request_sha256` for P5 cache-identity auditability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from v31.provider import Provider
from vnext_h4.runtime_h4 import ALL_H4_OPS, H4Candidate, H4EpisodeState, select_best_h4_cid
from vnext_h4.task_loader import H4Task, evaluate_hidden_h4, evaluate_v1_public_h4
from vnext_h4.verifiers import build_o3_o2_v1_observation, extract_o3_dict
from vnext_h4_v2 import CONTRACT_VERSION
from vnext_h4_v2.metrics_contract import build_strict_episode_record
from vnext_h4_v2.prompt_contract import build_worker_request


class H4V2Runtime:
    """Contract-enforced Runtime shared by calibration, branch sampling, SFT, RL, baselines, rules, and eval."""

    def __init__(self, provider: Any, worker_model: str = "deepseek-flash", max_steps: int = 4):
        self.provider = provider
        self.worker_model = worker_model
        self.max_steps = max_steps
        self.contract_version = CONTRACT_VERSION

    def _dispatch(
        self,
        st: H4EpisodeState,
        *,
        op_name: str,
        extra_suffix: str = "",
        thinking: bool = False,
        temperature: float = 0.35,
        sample_idx: int = 901,
        custom_system_prompt: str | None = None,
        max_tokens_override: int | None = None,
    ) -> tuple[Any, str]:
        req, req_hash = build_worker_request(
            st.task,
            op_name=op_name,
            extra_user_suffix=extra_suffix,
            thinking=thinking,
            temperature=temperature,
            sample_idx=sample_idx,
            worker_model=self.worker_model,
            custom_system_prompt=custom_system_prompt,
            max_tokens_override=max_tokens_override,
        )
        resp = self.provider.generate(req)
        if not getattr(resp, "cache_hit", False):
            st.api_in_tokens += int(getattr(resp, "input_tokens", 0))
            st.api_out_tokens += int(getattr(resp, "completion_tokens", 0))
        return resp, req_hash

    def init_episode(self, task: H4Task, sample_idx: int = 901, thinking: bool = False) -> tuple[H4EpisodeState, str]:
        st = H4EpisodeState(task=task, max_steps=self.max_steps)
        op_lbl = "InitDeep" if thinking else "InitFast"
        resp, req_hash = self._dispatch(st, op_name=op_lbl, thinking=thinking, temperature=0.35, sample_idx=sample_idx)
        v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
        o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
        st.init_tokens = int(resp.total_tokens)
        st.candidates.append(H4Candidate(
            cid="c0", raw_text=resp.text, source_op=op_lbl,
            v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
        ))
        return st, req_hash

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
            return {
                "schema": "o1_compact_v2",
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
        if op not in ALL_H4_OPS:
            raise ValueError(f"Illegal op '{op}'; allowed={ALL_H4_OPS}")
        args = args or {}
        st.step_idx += 1
        st.ops_history.append({"step": st.step_idx, "op": op, "args": args})
        task = st.task

        if op == "Commit":
            cid = str(args.get("cid", ""))
            valid_cids = {c.cid for c in st.candidates}
            if cid and cid not in valid_cids:
                raise ValueError(f"Illegal candidate reference cid='{cid}' not in {sorted(valid_cids)}")
            st.committed_cid = cid if cid in valid_cids else select_best_h4_cid(st)
            st.done = True
            return

        if op == "CrossVerify":
            ref_cid = str(args.get("target_cid", st.candidates[-1].cid))
            cand = next((c for c in st.candidates if c.cid == ref_cid), None)
            if cand is None:
                raise ValueError(f"Illegal CrossVerify target_cid='{ref_cid}'")
            resp, _ = self._dispatch(
                st,
                op_name="CrossVerify",
                extra_suffix=f"[Candidate {cand.cid}]:\n{cand.raw_text[:2200]}\n\n{cand.v1.summary_text}\n\nList ONLY strictly verifiable contradictions:",
                thinking=False,
                temperature=0.1,
                sample_idx=920 + st.step_idx + sample_offset,
                custom_system_prompt=(
                    "You are a strict evidence-grounded verifier (V2). Report ONLY concrete contradictions backed by "
                    "the problem statement, public paragraphs, or deterministic V1 errors. If uncertain, output 'NO_VERIFIED_CONTRADICTION'. Max 120 words."
                ),
                max_tokens_override=220,
            )
            st.add_tokens += int(resp.total_tokens)
            eid = f"e{len(st.v2_evidences)}"
            st.v2_evidences.append({"eid": eid, "target_cid": cand.cid, "tier": "V2_GROUNDED", "v1_summary": cand.v1.summary_text, "text": resp.text[:400]})
            return

        if op == "Decompose":
            resp, _ = self._dispatch(
                st,
                op_name="Decompose",
                extra_suffix="Decompose into clear independent sub-steps and verified intermediate facts:",
                thinking=False,
                temperature=0.25,
                sample_idx=930 + st.step_idx + sample_offset,
                custom_system_prompt="You are a structured problem decomposer. Extract key constraints, numerical facts, or sub-tasks into concise bullet points (<=220 words).",
                max_tokens_override=360,
            )
            st.add_tokens += int(resp.total_tokens)
            aid = f"a{len(st.artifacts)}"
            st.artifacts.append({"aid": aid, "text": resp.text})
            return

        if op == "Fork":
            k = max(1, min(3, int(args.get("k", 2))))
            angles = ["clean independent derivation", "careful edge-case & constraint check", "alternative algorithmic formulation"]
            for i in range(k):
                resp, _ = self._dispatch(
                    st,
                    op_name="Fork",
                    extra_suffix=f"Approach {i+1} ({angles[i % len(angles)]}): Solve carefully.",
                    thinking=False,
                    temperature=0.55,
                    sample_idx=940 + st.step_idx * 10 + i + sample_offset,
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
            parts = []
            if art_txt:
                parts.append(f"[Structured Decomposition]:\n{art_txt[:1200]}")
            for c in refs:
                parts.append(f"[Candidate {c.cid} | {c.v1.summary_text}]:\n{c.raw_text[:1800]}")
            parts.append("Synthesize the single most accurate complete final solution.")
            resp, _ = self._dispatch(
                st,
                op_name="Merge",
                extra_suffix="\n\n".join(parts),
                thinking=False,
                temperature=0.25,
                sample_idx=960 + st.step_idx + sample_offset,
            )
            st.add_tokens += int(resp.total_tokens)
            v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
            o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
            st.candidates.append(H4Candidate(
                cid=f"c{len(st.candidates)}", raw_text=resp.text, source_op="Merge",
                v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
            ))
            return

        # Escalate
        quarantine = bool(args.get("quarantine", True))
        use_v1 = bool(args.get("use_v1", False))
        cand = st.candidates[-1]
        parts = []
        if not quarantine:
            parts.append(f"[Previous Candidate {cand.cid}]:\n{cand.raw_text[:2500]}")
        if use_v1:
            parts.append(cand.v1.summary_text)
            if st.v2_evidences:
                parts.append(f"[V2 Grounded Evidence]:\n{st.v2_evidences[-1]['text']}")
        directive = str(args.get("directive", "Solve cleanly and verify every constraint and step."))
        parts.append(f"Directive: {directive}")
        resp, _ = self._dispatch(
            st,
            op_name="Escalate",
            extra_suffix="\n\n".join(parts),
            thinking=True,
            temperature=0.35,
            sample_idx=970 + st.step_idx + sample_offset,
        )
        st.add_tokens += int(resp.total_tokens)
        v1 = evaluate_v1_public_h4(task, resp.text, finish_reason=resp.finish_reason)
        o3 = extract_o3_dict(task.subdomain, resp.text, task.paragraphs)
        st.candidates.append(H4Candidate(
            cid=f"c{len(st.candidates)}", raw_text=resp.text,
            source_op=f"Escalate(Q={quarantine},V1={use_v1})",
            v1=v1, o3=o3, tokens=int(resp.total_tokens), finish_reason=resp.finish_reason,
        ))


def grade_episode_strict(
    method: str,
    task: H4Task,
    c0_passed: int,
    st: H4EpisodeState,
    *,
    valid_steps: int = 1,
    total_dec: int = 1,
    ctrl_tokens: int = 0,
) -> dict[str, Any]:
    """Fail-closed official grading across EVERY candidate in `st.candidates`."""
    cand_grades = {c.cid: evaluate_hidden_h4(task, c.raw_text) for c in st.candidates}
    det_cid = select_best_h4_cid(st)
    ctrl_cid = st.committed_cid if (st.committed_cid and st.committed_cid in cand_grades) else det_cid
    return build_strict_episode_record(
        method=method,
        task_id=task.task_id,
        env=task.env,
        subdomain=task.subdomain,
        c0_passed=c0_passed,
        candidate_grades=cand_grades,
        controller_chosen_cid=ctrl_cid,
        det_selected_cid=det_cid,
        ops_seq=[h["op"] for h in st.ops_history],
        ops_detail=st.ops_history,
        valid_json_rate=valid_steps / max(1, total_dec),
        init_tokens=st.init_tokens,
        add_tokens=st.add_tokens,
        controller_tokens=ctrl_tokens,
    )
