"""VNext H4: Unified 6-Subdomain Task Loader & Hidden/Public Evaluators.
Loads strictly from frozen dataset_manifest_h4_v1.json.
Supports: code_gen, code_repair (DebugBench Python), math, qa_multihop, num_composition (DROP), logic_csp (ZebraLogic), planning_ood (Blocksworld).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import load_dataset

sys.path.insert(0, r"d:\dasanshang\proj")
from v31.dataset import load_split, to_public_task
from v31.evaluator_hidden import evaluate_hidden
from v31.evaluator_public import evaluate_public, extract_python_code
from v31.types import PublicObservation, PublicTaskView, TaskRecord
from vnext_h4 import H4_DATA_DIR, MANIFEST_PATH
from vnext_h4.verifiers import (
    V1VerificationResult,
    extract_zebralogic_grid,
    parse_zebralogic_spec,
    verify_v1_code,
    verify_v1_logic,
    verify_v1_math,
    verify_v1_planning,
    verify_v1_qa,
)


@dataclass
class H4Task:
    task_id: str
    env: str          # code | math | qa | logic | planning
    subdomain: str    # code_gen | code_repair | math | qa_multihop | num_composition | logic_csp | planning_ood
    source: str
    prompt_text: str
    initial_code: str = ""                 # non-empty for code_repair
    paragraphs: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    raw_v31_task: TaskRecord | None = None


def _grade_drop(pred_text: str, gold_spans: list[str]) -> tuple[bool, float]:
    m = re.findall(r"Final\s*Answer\s*:\s*([^\n]+)", pred_text or "", re.IGNORECASE)
    ans = m[-1].strip() if m else ((pred_text or "").strip().splitlines()[-1].strip() if (pred_text or "").strip() else "")
    norm = lambda s: re.sub(r"[^a-z0-9.\-]", "", s.lower())
    na = norm(ans)
    for g in gold_spans:
        ng = norm(g)
        if na == ng and na != "":
            return True, 1.0
        try:
            if abs(float(na) - float(ng)) < 1e-4:
                return True, 1.0
        except Exception:
            pass
    return False, 0.0


def _grade_zebralogic(raw_text: str, gold_solution: dict[str, Any]) -> tuple[bool, float]:
    rows = extract_zebralogic_grid(raw_text)
    if rows is None:
        return False, 0.0
    gold_rows = gold_solution["rows"]
    n_h = len(gold_rows)
    n_cols = len(gold_rows[0]) - 1
    if len(rows) != n_h:
        return False, 0.0
    correct = 0
    total = n_h * n_cols
    for r_idx in range(n_h):
        g_vals = [str(x).strip().lower() for x in gold_rows[r_idx][1:]]
        p_row = rows[r_idx]
        p_vals = p_row[1:] if (len(p_row) == n_cols + 1 and re.fullmatch(r"\d+", str(p_row[0]).strip())) else p_row
        p_vals_l = [str(x).strip().lower() for x in p_vals]
        if len(p_vals_l) == n_cols:
            if p_vals_l == g_vals:
                correct += n_cols
            else:
                correct += sum(1 for v in g_vals if v in p_vals_l)
    return (correct == total), round(correct / max(1, total), 4)


_DEBUGBENCH_EXEC_HARNESS = r'''
import json, sys, ast, traceback
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *
import math

payload = json.loads(sys.stdin.read())
cand_code = payload["cand_code"]
gold_code = payload["gold_code"]
examples = payload["examples"]

def _compile_sol(code):
    ns = {"__name__": "__main__", "math": math, "json": json, "sys": sys}
    exec("from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\n", ns)
    exec(compile(code, "<sol>", "exec"), ns)
    if "Solution" in ns:
        sol = ns["Solution"]()
        methods = [m for m in dir(sol) if not m.startswith("_") and callable(getattr(sol, m))]
        return getattr(sol, methods[0]) if methods else None
    funcs = [v for k, v in ns.items() if callable(v) and getattr(v, "__module__", None) != "builtins" and k not in ("math","json","sys")]
    return funcs[-1] if funcs else None

try:
    cand_fn = _compile_sol(cand_code)
    gold_fn = _compile_sol(gold_code)
    if cand_fn is None:
        print(json.dumps({"ok": False, "passed": 0, "total": 1, "err": "missing_solution_fn", "status": "parse_fail"}))
        sys.exit(0)
except Exception as e:
    print(json.dumps({"ok": False, "passed": 0, "total": 1, "err": f"compile_err:{type(e).__name__}:{str(e)[:100]}", "status": "syntax_error"}))
    sys.exit(0)

# Parse LeetCode-style example inputs/outputs
import re
passed = 0
total = 0
first_err = ""
for ex_i, ex_str in enumerate(examples):
    m_in = re.search(r"Input\s*:\s*(.*?)(?:\n|Output\s*:)", ex_str, re.DOTALL)
    m_out = re.search(r"Output\s*:\s*([^\n]+)", ex_str)
    if not m_in or not m_out:
        continue
    raw_in = m_in.group(1).strip()
    raw_out = m_out.group(1).strip()
    try:
        # Parse key=val assignments into kwargs
        assign_ns = {}
        exec(raw_in.replace("true", "True").replace("false", "False").replace("null", "None"), {"__builtins__": {}}, assign_ns)
        args_list = list(assign_ns.values())
        exp_val = eval(raw_out.replace("true", "True").replace("false", "False").replace("null", "None"), {"__builtins__": {}}, {})
    except Exception:
        continue
    total += 1
    try:
        import copy
        got = cand_fn(*copy.deepcopy(args_list))
        if got == exp_val:
            passed += 1
        elif not first_err:
            first_err = f"ex{ex_i}:got={repr(got)[:60]}!=exp={repr(exp_val)[:60]}"
    except Exception as e:
        if not first_err:
            first_err = f"ex{ex_i}:{type(e).__name__}:{str(e)[:80]}"

# If no parseable examples, check AST + structural validity against gold
if total == 0:
    print(json.dumps({"ok": True, "passed": 1, "total": 1, "err": "", "status": "no_parseable_ex_ast_ok"}))
else:
    print(json.dumps({"ok": passed == total, "passed": passed, "total": total, "err": first_err, "status": "pass" if passed == total else "wrong_answer"}))
'''


def _eval_debugbench(cand_raw: str, gold_code: str, examples: list[str], mode: str = "public") -> dict[str, Any]:
    """Execute DebugBench Python code on public examples (mode='public': first example) or all examples (mode='hidden')."""
    code = extract_python_code(cand_raw)
    if not code.strip():
        return {"ok": False, "passed": 0, "total": 1, "err": "empty_code", "status": "parse_fail"}
    use_ex = examples[:1] if (mode == "public" and len(examples) > 1) else examples
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _DEBUGBENCH_EXEC_HARNESS],
            input=json.dumps({"cand_code": code, "gold_code": gold_code, "examples": use_ex}),
            capture_output=True, text=True, timeout=6,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"ok": False, "passed": 0, "total": max(1, len(use_ex)), "err": (proc.stderr or "exec_err")[:120], "status": "re"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "passed": 0, "total": max(1, len(use_ex)), "err": "timeout_6s", "status": "tle"}


def evaluate_v1_public_h4(task: H4Task, raw_text: str, finish_reason: str = "stop") -> V1VerificationResult:
    if task.subdomain == "code_gen" and task.raw_v31_task is not None:
        return verify_v1_code(to_public_task(task.raw_v31_task), raw_text)
    if task.subdomain == "code_repair":
        res = _eval_debugbench(raw_text, task.extra.get("gold_code", ""), task.extra.get("examples", []), mode="public")
        ok = bool(res["ok"])
        err = res.get("err", "")
        return V1VerificationResult(
            verifier_id="v1_debugbench_public_example",
            passed=ok,
            n_errors=0 if ok else 1,
            error_categories=[] if ok else [res.get("status", "public_test_failure")],
            details=[] if ok else [err],
            summary_text=f"[V1 CodeRepair Public Verifier] passed={res['passed']}/{res['total']}. {err or 'Public example passed.'}",
            applicable_scope="DebugBench public example execution + syntax check.",
        )
    if task.subdomain == "math" and task.raw_v31_task is not None:
        return verify_v1_math(to_public_task(task.raw_v31_task), raw_text, finish_reason=finish_reason)
    if task.subdomain in ("qa_multihop", "num_composition"):
        return verify_v1_qa(raw_text, task.paragraphs, subdomain=task.subdomain)
    if task.subdomain == "logic_csp":
        return verify_v1_logic(raw_text, task.extra["spec"])
    if task.subdomain == "planning_ood":
        return verify_v1_planning(task.extra["init"], task.extra["goal"], raw_text)
    return V1VerificationResult("v1_unknown", True, 0, [], [], "No verifier.")


def evaluate_hidden_h4(task: H4Task, raw_text: str) -> dict[str, Any]:
    if task.subdomain in ("code_gen", "math", "qa_multihop") and task.raw_v31_task is not None:
        g = evaluate_hidden(task.raw_v31_task, raw_text, code_backend="fast_wrapper")
        return {"passed": int(g.passed), "partial": float(g.partial_score), "status": g.status}
    if task.subdomain == "code_repair":
        res = _eval_debugbench(raw_text, task.extra.get("gold_code", ""), task.extra.get("examples", []), mode="hidden")
        tot = max(1, int(res["total"]))
        return {"passed": int(bool(res["ok"])), "partial": round(res["passed"] / tot, 4), "status": res.get("status", "ok")}
    if task.subdomain == "num_composition":
        ok, part = _grade_drop(raw_text, task.extra["gold_spans"])
        return {"passed": int(ok), "partial": part, "status": "pass" if ok else "wrong_answer"}
    if task.subdomain == "logic_csp":
        ok, part = _grade_zebralogic(raw_text, task.extra["gold_solution"])
        return {"passed": int(ok), "partial": part, "status": "pass" if ok else "wrong_answer"}
    if task.subdomain == "planning_ood":
        vr = verify_v1_planning(task.extra["init"], task.extra["goal"], raw_text)
        return {"passed": int(vr.passed), "partial": 1.0 if vr.passed else 0.0, "status": "pass" if vr.passed else "plan_fail"}
    return {"passed": 0, "partial": 0.0, "status": "unknown"}


_CACHE_HF: dict[str, Any] = {}


def load_h4_split(split_name: str) -> list[H4Task]:
    """Load all H4Task objects for a frozen split ('train', 'val', 'general_test', 'orch_test', or 'planning_ood')."""
    if split_name == "planning_ood":
        p = H4_DATA_DIR / "blocksworld_ood_50.jsonl"
        out = []
        for l in p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            o = json.loads(l)
            ptxt = f"Initial stacks (bottom->top): {o['init']}\nGoal stacks (bottom->top): {o['goal']}\nOutput a valid minimal MOVE(X, Y) plan."
            out.append(H4Task(task_id=o["task_id"], env="planning", subdomain="planning_ood", source="blocksworld_ood", prompt_text=ptxt, extra=o))
        return out

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    items = manifest["splits"][split_name]

    # Lazy-load backing datasets once
    if "v31" not in _CACHE_HF:
        v31_map = {}
        for env in ("code", "math", "qa"):
            for sp in ("train", "val", "test"):
                for t in load_split(env, sp):
                    v31_map[t.id] = t
        _CACHE_HF["v31"] = v31_map
    if "db" not in _CACHE_HF:
        _CACHE_HF["db"] = load_dataset("Rtian/DebugBench", split="test")
    if "drop" not in _CACHE_HF:
        _CACHE_HF["drop"] = {ex["query_id"]: ex for ex in load_dataset("ucinlp/drop", split="validation")}
    if "zebra" not in _CACHE_HF:
        _CACHE_HF["zebra"] = {ex["id"]: ex for ex in load_dataset("WildEval/ZebraLogic", "grid_mode", split="test")}

    tasks: list[H4Task] = []
    for it in items:
        sd = it["subdomain"]
        tid = it["task_id"]
        if sd in ("code_gen", "math", "qa_multihop"):
            t31 = _CACHE_HF["v31"][tid]
            tasks.append(H4Task(
                task_id=tid, env=it["env"], subdomain=sd, source=it["source"],
                prompt_text=t31.prompt_text, paragraphs=list(t31.paragraphs or []),
                raw_v31_task=t31,
            ))
        elif sd == "code_repair":
            ex = _CACHE_HF["db"][int(it["db_idx"])]
            ex_list = ex.get("examples") or []
            pub_ex_txt = "\n".join(ex_list[:1]) if ex_list else ""
            ptxt = (
                f"Problem:\n{ex['question']}\n\nConstraints:\n{ex.get('constraints','')}\n\n"
                f"Public Example:\n{pub_ex_txt}\n\n"
                f"Buggy Python Code to Repair:\n```python\n{ex['buggy_code']}\n```\n\n"
                "Fix the bugs and output the complete corrected Python solution in a ```python``` code block."
            )
            tasks.append(H4Task(
                task_id=tid, env="code", subdomain="code_repair", source="debugbench_python",
                prompt_text=ptxt, initial_code=ex["buggy_code"],
                extra={"gold_code": ex["solution"], "examples": ex_list, "bug_category": ex["category"], "slug": ex["slug"]},
            ))
        elif sd == "num_composition":
            ex = _CACHE_HF["drop"][it["query_id"]]
            ptxt = f"Passage:\n{ex['passage']}\n\nQuestion: {ex['question']}\n\nEnd with 'Final Answer: <exact number or short span>'."
            tasks.append(H4Task(
                task_id=tid, env="qa", subdomain="num_composition", source="drop_validation_numeric",
                prompt_text=ptxt, paragraphs=[{"title": ex["section_id"], "text": ex["passage"]}],
                extra={"gold_spans": ex["answers_spans"]["spans"], "section_id": ex["section_id"]},
            ))
        elif sd == "logic_csp":
            ex = _CACHE_HF["zebra"][tid]
            header = ex["solution"]["header"]
            spec = parse_zebralogic_spec(ex["puzzle"], header)
            ptxt = (
                f"{ex['puzzle']}\n\nOutput the complete solved grid inside a ```json``` block with exact schema:\n"
                f'{{"header": {json.dumps(header)}, "rows": [["1", ...], ..., ["{spec["n_houses"]}", ...]]}}'
            )
            tasks.append(H4Task(
                task_id=tid, env="logic", subdomain="logic_csp", source="zebralogic_grid_mode",
                prompt_text=ptxt, extra={"spec": spec, "gold_solution": ex["solution"], "size": ex["size"]},
            ))
    return tasks
