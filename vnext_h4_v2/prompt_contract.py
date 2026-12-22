"""P1: Single-Source-of-Truth Task Adapter, Prompt Builder & Fail-Closed Prompt Contract.
ALL scripts (calibration, branch sampling, SFT, RL, baselines, rules, LLM eval, formal test)
MUST obtain Worker LLMRequests strictly via `build_base_task_prompt` / `build_worker_request`.
Direct use of raw `task.prompt_text` as Worker input is FORBIDDEN.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from v31.dataset import to_public_task
from v31.provider import LLMRequest
from v31.types import RuntimeFlags
from vnext.runtime_vnext import VNextRuntime, get_candidate_system_prompt
from vnext_h4.task_loader import H4Task
from vnext_h4_v2 import CONTRACT_VERSION


class PromptContractViolationError(RuntimeError):
    """Fail-closed exception raised when any subdomain prompt contract or leakage check fails."""


@dataclass(frozen=True)
class ContractedPromptBundle:
    task_id: str
    env: str
    subdomain: str
    system_prompt: str
    user_prompt: str
    prompt_sha256: str
    contract_version: str
    metadata: dict[str, Any]


_VNEXT_FORMATTER = VNextRuntime(provider=None, max_steps=6)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_request_sha256(req: LLMRequest, contract_version: str = CONTRACT_VERSION) -> str:
    """Full content-addressed request hash (P5) covering every generation-affecting field."""
    payload = {
        "contract_version": contract_version,
        "model": req.model,
        "system_prompt": req.system_prompt,
        "user_prompt": req.user_prompt,
        "thinking": bool(req.thinking),
        "max_tokens": int(req.max_tokens),
        "temperature": round(float(req.temperature), 6),
        "top_p": round(float(req.top_p), 6),
        "sample_idx": int(req.sample_idx),
        "risk_suffix_enabled": bool(req.risk_suffix_enabled),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def get_v2_system_prompt(task: H4Task, is_merge: bool = False) -> str:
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
            f'inside a ```json``` block: {{"header": {json.dumps(header)}, "rows": [["1", ...], ..., ["{n_h}", ...]]}}.'
        )
    if task.subdomain == "planning_ood":
        return (
            "You are a deterministic Blocksworld planner. Stacks are bottom-to-top. "
            "Output ONLY valid MOVE(X, Y) actions, one per line."
        )
    raise PromptContractViolationError(f"Unknown subdomain: {task.subdomain}")


def v2_worker_budget(task: H4Task, mode: str) -> int:
    """Explicit generation token budgets (QA Deep upgraded to 3072 in v2; tracked in request hash)."""
    if task.subdomain in ("code_gen", "code_repair"):
        return 3072 if mode == "deep" else 1536
    if task.subdomain == "math":
        return 3584 if mode == "deep" else 1536
    if task.subdomain == "qa_multihop":
        return 3072 if mode == "deep" else 1024
    if task.subdomain == "num_composition":
        return 2048 if mode == "deep" else 900
    if task.subdomain == "logic_csp":
        return 3584 if mode == "deep" else 1800
    return 2048 if mode == "deep" else 1024


def assert_prompt_contract(task: H4Task, system_prompt: str, user_prompt: str) -> dict[str, Any]:
    """Fail-closed semantic & anti-leakage contract validation on the FINAL prompt sent to Worker."""
    sd = task.subdomain
    if not user_prompt or not user_prompt.strip():
        raise PromptContractViolationError(f"[{sd}:{task.task_id}] Empty user_prompt.")

    # Anti-leakage guard: forbidden hidden-label markers must NEVER appear in user_prompt
    for bad_marker in ("supporting_facts", "hidden_tests", "gold_solution", "gold_spans"):
        if bad_marker in user_prompt:
            raise PromptContractViolationError(f"[{sd}:{task.task_id}] Hidden marker '{bad_marker}' leaked into user_prompt!")

    meta: dict[str, Any] = {"user_chars": len(user_prompt), "system_chars": len(system_prompt)}

    if sd == "qa_multihop":
        if not task.paragraphs:
            raise PromptContractViolationError(f"[qa_multihop:{task.task_id}] Task has 0 paragraphs.")
        if "Paragraphs:" not in user_prompt:
            raise PromptContractViolationError(f"[qa_multihop:{task.task_id}] Missing 'Paragraphs:' section (context omission bug!).")
        # Verify EVERY public paragraph is present in user_prompt!
        missing_paras = 0
        for idx, p in enumerate(task.paragraphs):
            tag = f"[{idx}]"
            title = (p.get("title") or "").strip()
            snippet = (p.get("text") or "").strip()[:40]
            if tag not in user_prompt or (title and title not in user_prompt) or (snippet and snippet not in user_prompt):
                missing_paras += 1
        if missing_paras > 0:
            raise PromptContractViolationError(f"[qa_multihop:{task.task_id}] {missing_paras}/{len(task.paragraphs)} paragraphs missing from user_prompt!")
        if "Final Answer:" not in system_prompt and "Final Answer:" not in user_prompt:
            raise PromptContractViolationError(f"[qa_multihop:{task.task_id}] Missing 'Final Answer:' format contract.")
        meta["n_paragraphs_verified"] = len(task.paragraphs)

    elif sd == "code_gen":
        t31 = task.raw_v31_task
        if t31 is None:
            raise PromptContractViolationError(f"[code_gen:{task.task_id}] Missing raw_v31_task.")
        if t31.starter_code and t31.starter_code.strip():
            # Check starter code header line is present
            first_line = next((ln.strip() for ln in t31.starter_code.splitlines() if ln.strip()), "")
            if first_line and first_line not in user_prompt:
                raise PromptContractViolationError(f"[code_gen:{task.task_id}] Starter code missing from user_prompt!")
        if t31.func_name and t31.func_name not in user_prompt:
            raise PromptContractViolationError(f"[code_gen:{task.task_id}] func_name '{t31.func_name}' missing from user_prompt!")
        if "python" not in system_prompt.lower() and "python" not in user_prompt.lower():
            raise PromptContractViolationError(f"[code_gen:{task.task_id}] Missing Python output format contract.")
        meta["has_starter_code"] = bool(t31.starter_code and t31.starter_code.strip())
        meta["func_name"] = t31.func_name

    elif sd == "code_repair":
        if not task.initial_code or task.initial_code.strip()[:40] not in user_prompt:
            raise PromptContractViolationError(f"[code_repair:{task.task_id}] Buggy initial_code missing from user_prompt!")
        if "Problem:" not in user_prompt or "```python" not in user_prompt:
            raise PromptContractViolationError(f"[code_repair:{task.task_id}] Missing problem spec or python code block.")
        if "gold_code" in user_prompt:
            raise PromptContractViolationError(f"[code_repair:{task.task_id}] Gold code marker leaked!")
        meta["buggy_code_chars"] = len(task.initial_code)

    elif sd == "math":
        if "\\boxed" not in user_prompt and "\\boxed" not in system_prompt:
            raise PromptContractViolationError(f"[math:{task.task_id}] Missing \\boxed{{}} answer format contract!")
        if len(user_prompt.strip()) < 20:
            raise PromptContractViolationError(f"[math:{task.task_id}] Abnormally short math prompt.")

    elif sd == "num_composition":
        if "Passage:" not in user_prompt or "Question:" not in user_prompt:
            raise PromptContractViolationError(f"[num_composition:{task.task_id}] Missing Passage/Question.")
        if "Final Answer:" not in user_prompt and "Final Answer:" not in system_prompt:
            raise PromptContractViolationError(f"[num_composition:{task.task_id}] Missing Final Answer format contract.")

    elif sd == "logic_csp":
        spec = task.extra.get("spec", {})
        if "## Clues" not in user_prompt or '"rows"' not in user_prompt:
            raise PromptContractViolationError(f"[logic_csp:{task.task_id}] Missing Clues or JSON grid schema.")
        # Verify all domain values appear in user_prompt
        for dom in spec.get("domains", []):
            for v in dom:
                if v not in user_prompt:
                    raise PromptContractViolationError(f"[logic_csp:{task.task_id}] Domain value '{v}' missing from user_prompt!")
        meta["n_houses"] = spec.get("n_houses")
        meta["n_clues"] = len(spec.get("clues", []))

    return meta


def build_base_task_prompt(task: H4Task, is_merge: bool = False) -> ContractedPromptBundle:
    """Single source of truth for constructing the canonical base prompt for ALL 6 subdomains + planning."""
    sys_p = get_v2_system_prompt(task, is_merge=is_merge)
    if task.subdomain in ("code_gen", "math", "qa_multihop"):
        if task.raw_v31_task is None:
            raise PromptContractViolationError(f"[{task.subdomain}:{task.task_id}] Missing raw_v31_task for VNextRuntime formatter.")
        pub = to_public_task(task.raw_v31_task)
        # Reuses verified VNextRuntime._format_base_prompt directly (no copy-paste divergence!)
        usr_p = _VNEXT_FORMATTER._format_base_prompt(pub, RuntimeFlags(enable_risk_signal=False))
        # Ensure explicit \boxed{} reminder in user prompt for math
        if task.subdomain == "math" and "\\boxed" not in usr_p:
            usr_p = usr_p.rstrip() + "\n\nPut your final exact answer inside \\boxed{...}."
    else:
        usr_p = task.prompt_text

    meta = assert_prompt_contract(task, sys_p, usr_p)
    return ContractedPromptBundle(
        task_id=task.task_id,
        env=task.env,
        subdomain=task.subdomain,
        system_prompt=sys_p,
        user_prompt=usr_p,
        prompt_sha256=_sha256(sys_p + "\n---\n" + usr_p),
        contract_version=CONTRACT_VERSION,
        metadata=meta,
    )


def build_worker_request(
    task: H4Task,
    *,
    op_name: str,
    extra_user_suffix: str = "",
    thinking: bool = False,
    temperature: float = 0.35,
    top_p: float = 0.95,
    sample_idx: int = 901,
    worker_model: str = "deepseek-flash",
    custom_system_prompt: str | None = None,
    max_tokens_override: int | None = None,
) -> tuple[LLMRequest, str]:
    """Construct and validate a complete Worker LLMRequest + its content-addressed request_sha256."""
    base = build_base_task_prompt(task, is_merge=(op_name == "Merge"))
    sys_p = custom_system_prompt or base.system_prompt
    usr_p = base.user_prompt + (f"\n\n{extra_user_suffix}" if extra_user_suffix else "")

    # Re-assert contract on final user_prompt for all candidate-generating ops
    if custom_system_prompt is None:
        assert_prompt_contract(task, sys_p, usr_p)

    max_tok = max_tokens_override or v2_worker_budget(task, "deep" if thinking else "fast")
    req = LLMRequest(
        model=worker_model,
        system_prompt=sys_p,
        user_prompt=usr_p,
        thinking=thinking,
        max_tokens=max_tok,
        temperature=temperature,
        top_p=top_p,
        sample_idx=sample_idx,
        risk_suffix_enabled=False,
    )
    return req, compute_request_sha256(req)
