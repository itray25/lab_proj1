"""Module 2b: Hidden Evaluator (Collector / Trainer terminal reward / Analyzer ONLY).

NEVER imported by Runtime.
- Code: Pinned official LiveCodeBench testing_util.py (WSL2) + fast Windows wrapper
  verified for 100% differential parity (E-01, E-02).
- Math: sympy 1.13.1 symbolic equivalence with strict equiv_ok / wrong_answer / parse_fail split (E-03).
- QA: MuSiQue official normalized EM / F1 (E-04).
- EDIT-Bench: Docker codex-editbench-scale:local (E-05).
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import math
import os
import re
import string
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import sympy
from sympy.parsing.latex import parse_latex
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from v31 import PROJECT_ROOT
from v31.evaluator_public import (
    _FUNC_PUBLIC_HARNESS,
    _stdin_output_match,
    extract_boxed_answer,
    extract_python_code,
    extract_qa_answer,
)
from v31.types import HiddenGrade, TaskRecord

LCB_REPO_DIR = PROJECT_ROOT / "third_party" / "LiveCodeBench"
LCB_PINNED_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
LCB_WSL_EVAL_DIR = "/mnt/d/dasanshang/proj/third_party/LiveCodeBench/lcb_runner/evaluation"

_EVAL_VERSION_CACHE: str | None = None
# Item 4: Serialize WSL2 Code evaluations so every task gets 100% dedicated CPU (eliminates parallel TLE non-determinism)
_LCB_WSL_LOCK = threading.Lock()


def get_evaluator_version() -> str:
    global _EVAL_VERSION_CACHE
    if _EVAL_VERSION_CACHE is None:
        self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
        _EVAL_VERSION_CACHE = f"v31_lcb-{LCB_PINNED_COMMIT[:8]}_sympy-{sympy.__version__}_{self_sha}"
    return _EVAL_VERSION_CACHE


# ==============================================================================
# 1. LiveCodeBench Official Evaluator (WSL2 Linux) & Fast Windows Wrapper
# ==============================================================================

_WSL_LCB_DRIVER = r'''
import json, sys
sys.path.insert(0, "/mnt/d/dasanshang/proj/third_party/LiveCodeBench/lcb_runner/evaluation")
import testing_util

payload = json.loads(sys.stdin.read())
sample = {"input_output": json.dumps({
    "inputs": payload["inputs"],
    "outputs": payload["outputs"],
    "fn_name": payload["fn_name"],
})}
results, meta = testing_util.run_test(
    sample=sample,
    test=payload["code"],
    debug=False,
    timeout=int(payload.get("timeout", 6)),
)
print(json.dumps({"results": results, "metadata": meta}, default=str))
'''


def _tests_to_lcb_io(tests: list[dict[str, Any]], func_name: str, testtype: str) -> dict[str, Any]:
    return {
        "inputs": [str(t.get("input", "")) for t in tests],
        "outputs": [str(t.get("output", "")) for t in tests],
        "fn_name": func_name if (testtype == "functional" and func_name) else None,
    }


def evaluate_code_lcb_official_wsl(
    task: TaskRecord,
    raw_output: str,
    timeout_per_test: int = 6,
) -> HiddenGrade:
    """Execute pinned official LiveCodeBench testing_util.run_test inside WSL2 Ubuntu24."""
    code = extract_python_code(raw_output)
    if not code:
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="parse_fail",
            detail={"backend": "lcb_official_wsl", "reason": "empty_code"},
            evaluator_version=get_evaluator_version(),
        )
    tests = list(task.hidden_tests) if task.hidden_tests else list(task.public_tests)
    io_obj = _tests_to_lcb_io(tests, task.func_name, task.testtype)
    payload = {
        "code": code,
        "inputs": io_obj["inputs"],
        "outputs": io_obj["outputs"],
        "fn_name": io_obj["fn_name"],
        "timeout": timeout_per_test,
    }
    wall_timeout = max(15, timeout_per_test * max(1, len(tests)) + 10)
    try:
        with _LCB_WSL_LOCK:
            proc = subprocess.run(
                ["wsl", "-d", "Ubuntu24", "--", "python3", "-c", _WSL_LCB_DRIVER],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=wall_timeout,
            )
        if proc.returncode != 0 or not proc.stdout.strip():
            return HiddenGrade(
                passed=False,
                partial_score=0.0,
                status="re",
                detail={
                    "backend": "lcb_official_wsl",
                    "rc": proc.returncode,
                    "stderr": (proc.stderr or "")[:300],
                },
                evaluator_version=get_evaluator_version(),
            )
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        results = out.get("results", [])
        n_total = len(tests)
        n_pass = sum(1 for r in results if r is True or r == 1)
        all_pass = (len(results) == n_total) and (n_pass == n_total) and (n_total > 0)
        if all_pass:
            status = "pass"
        elif any(r == -2 for r in results) or "SyntaxError" in str(out.get("metadata", "")):
            status = "syntax_error"
        elif any(r == -3 for r in results):
            status = "tle"
        elif any(r == -4 for r in results):
            try:
                ast.parse(code)
                status = "re"
            except SyntaxError:
                status = "syntax_error"
        else:
            status = "wrong_answer"
        return HiddenGrade(
            passed=all_pass,
            partial_score=(n_pass / n_total) if n_total > 0 else 0.0,
            status=status,
            detail={
                "backend": "lcb_official_wsl",
                "passed_count": n_pass,
                "total_count": n_total,
                "raw_results": results[:50],
                "metadata": out.get("metadata", {}),
            },
            evaluator_version=get_evaluator_version(),
        )
    except subprocess.TimeoutExpired:
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="tle",
            detail={"backend": "lcb_official_wsl", "reason": "wall_timeout"},
            evaluator_version=get_evaluator_version(),
        )


def evaluate_code_fast_wrapper(
    task: TaskRecord,
    raw_output: str,
    timeout_per_test: float = 4.0,
) -> HiddenGrade:
    """Fast local Python wrapper differential-verified against official LCB testing_util.py."""
    code = extract_python_code(raw_output)
    if not code:
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="parse_fail",
            detail={"backend": "fast_wrapper", "reason": "empty_code"},
            evaluator_version=get_evaluator_version(),
        )
    try:
        ast.parse(code)
    except SyntaxError as e:
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="syntax_error",
            detail={"backend": "fast_wrapper", "error": str(e)},
            evaluator_version=get_evaluator_version(),
        )

    tests = list(task.hidden_tests) if task.hidden_tests else list(task.public_tests)
    n_total = len(tests)
    if n_total == 0:
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="wrong_answer",
            detail={"backend": "fast_wrapper", "reason": "no_tests"},
            evaluator_version=get_evaluator_version(),
        )

    if task.testtype == "functional" and task.func_name:
        payload = json.dumps({"code": code, "func_name": task.func_name, "tests": tests})
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _FUNC_PUBLIC_HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=max(10.0, timeout_per_test * n_total),
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                return HiddenGrade(
                    passed=False,
                    partial_score=0.0,
                    status="re",
                    detail={"backend": "fast_wrapper", "stderr": (proc.stderr or "")[:300]},
                    evaluator_version=get_evaluator_version(),
                )
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            n_pass = int(res["passed"])
            all_pass = n_pass == n_total
            err = str(res.get("err", ""))
            status = "pass" if all_pass else ("re" if ("Error" in err or "missing_fn" in err) else "wrong_answer")
            return HiddenGrade(
                passed=all_pass,
                partial_score=n_pass / n_total,
                status=status,
                detail={"backend": "fast_wrapper", "passed_count": n_pass, "total_count": n_total, "err": err},
                evaluator_version=get_evaluator_version(),
            )
        except subprocess.TimeoutExpired:
            return HiddenGrade(
                passed=False,
                partial_score=0.0,
                status="tle",
                detail={"backend": "fast_wrapper", "reason": "timeout"},
                evaluator_version=get_evaluator_version(),
            )

    # stdin fast wrapper
    n_pass = 0
    saw_tle = False
    saw_re = False
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp_path = tf.name
        for t in tests:
            try:
                proc = subprocess.run(
                    [sys.executable, tmp_path],
                    input=str(t.get("input", "")),
                    capture_output=True,
                    text=True,
                    timeout=timeout_per_test,
                )
                if proc.returncode != 0:
                    saw_re = True
                elif _stdin_output_match(proc.stdout, str(t.get("output", ""))):
                    n_pass += 1
            except subprocess.TimeoutExpired:
                saw_tle = True
                break
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    all_pass = n_pass == n_total
    if all_pass:
        status = "pass"
    elif saw_tle:
        status = "tle"
    elif saw_re:
        status = "re"
    else:
        status = "wrong_answer"
    return HiddenGrade(
        passed=all_pass,
        partial_score=n_pass / n_total,
        status=status,
        detail={"backend": "fast_wrapper", "passed_count": n_pass, "total_count": n_total},
        evaluator_version=get_evaluator_version(),
    )


# ==============================================================================
# 2. SymPy 1.13.1 Math Equivalence Evaluator (E-03)
# ==============================================================================

_SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


def _clean_math_expr(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "").replace(",", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.strip().rstrip(".")
    # strip leading zeros on pure integers like 042 -> 42
    if re.fullmatch(r"[+-]?0+\d+", s):
        s = str(int(s))
    return s


def _latex_to_sympy(expr_str: str) -> Any:
    s = _clean_math_expr(expr_str)
    if not s:
        return None
    # Direct numeric fast path
    try:
        return sympy.Rational(s) if re.fullmatch(r"[+-]?\d+/\d+", s) else sympy.nsimplify(s)
    except Exception:
        pass
    # Convert common LaTeX \frac{a}{b} and \sqrt{a} to sympy-friendly syntax first
    py_s = s
    for _ in range(5):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", py_s)
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", new_s)
        if new_s == py_s:
            break
        py_s = new_s
    py_s = py_s.replace("\\pi", "pi").replace("^", "**")
    try:
        return parse_expr(py_s, transformations=_SYMPY_TRANSFORMS)
    except Exception:
        pass
    try:
        return parse_latex(s)
    except Exception:
        return None


def evaluate_math_hidden(task: TaskRecord, raw_output: str) -> HiddenGrade:
    pred, pstat = extract_boxed_answer(raw_output)
    if pstat != "ok":
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="parse_fail",
            detail={"pred": pred, "gold": task.answer},
            evaluator_version=get_evaluator_version(),
        )

    c_pred = _clean_math_expr(pred)
    c_gold = _clean_math_expr(task.answer)
    if c_pred == c_gold:
        return HiddenGrade(
            passed=True,
            partial_score=1.0,
            status="equiv_ok",
            detail={"pred": pred, "gold": task.answer, "method": "exact_clean"},
            evaluator_version=get_evaluator_version(),
        )

    e_pred = _latex_to_sympy(pred)
    e_gold = _latex_to_sympy(task.answer)
    if e_pred is not None and e_gold is not None:
        try:
            diff = sympy.simplify(e_pred - e_gold)
            if diff == 0:
                return HiddenGrade(
                    passed=True,
                    partial_score=1.0,
                    status="equiv_ok",
                    detail={"pred": pred, "gold": task.answer, "method": "sympy_simplify"},
                    evaluator_version=get_evaluator_version(),
                )
        except Exception:
            pass
        try:
            v_pred = complex(e_pred.evalf())
            v_gold = complex(e_gold.evalf())
            if abs(v_pred - v_gold) <= 1e-6 * max(1.0, abs(v_gold)):
                return HiddenGrade(
                    passed=True,
                    partial_score=1.0,
                    status="equiv_ok",
                    detail={"pred": pred, "gold": task.answer, "method": "sympy_evalf"},
                    evaluator_version=get_evaluator_version(),
                )
        except Exception:
            pass

    return HiddenGrade(
        passed=False,
        partial_score=0.0,
        status="wrong_answer",
        detail={"pred": pred, "gold": task.answer},
        evaluator_version=get_evaluator_version(),
    )


# ==============================================================================
# 3. MuSiQue Official EM / F1 Evaluator (E-04)
# ==============================================================================

def _normalize_qa(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _qa_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_qa(pred).split()
    g_toks = _normalize_qa(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    prec = n_same / len(p_toks)
    rec = n_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def evaluate_qa_hidden(task: TaskRecord, raw_output: str) -> HiddenGrade:
    pred, pstat = extract_qa_answer(raw_output)
    if pstat != "ok":
        return HiddenGrade(
            passed=False,
            partial_score=0.0,
            status="parse_fail",
            detail={"pred": pred, "gold": task.answer},
            evaluator_version=get_evaluator_version(),
        )
    golds = [task.answer] + list(task.answer_aliases)
    golds = [g for g in golds if g]
    em = any(_normalize_qa(pred) == _normalize_qa(g) for g in golds)
    best_f1 = max((_qa_f1(pred, g) for g in golds), default=0.0)
    return HiddenGrade(
        passed=em,
        partial_score=1.0 if em else best_f1,
        status="pass" if em else "wrong_answer",
        detail={"pred": pred, "golds": golds, "f1": round(best_f1, 4)},
        evaluator_version=get_evaluator_version(),
    )


# ==============================================================================
# 4. Content-Addressed Grade Identity & Unified Hidden Dispatcher
# ==============================================================================

def compute_grade_identity(
    task: TaskRecord,
    raw_output: str,
    code_backend: str = "lcb_official_wsl",
) -> str:
    """Content-addressed grade identity based on task content, candidate content, and eval config (NOT cid)."""
    if task.env == "code":
        tests = list(task.hidden_tests) if task.hidden_tests else list(task.public_tests)
        spec_obj: Any = {
            "io": _tests_to_lcb_io(tests, task.func_name, task.testtype),
            "backend": code_backend,
        }
    elif task.env == "math":
        spec_obj = {"answer": task.answer, "backend": "sympy"}
    elif task.env == "qa":
        spec_obj = {"answer": task.answer, "aliases": list(task.answer_aliases), "backend": "musique"}
    else:
        spec_obj = {"backend": task.env}

    payload = {
        "task_id": task.id,
        "env": task.env,
        "prompt_sha256": hashlib.sha256(task.prompt_text.encode("utf-8")).hexdigest(),
        "spec_sha256": hashlib.sha256(json.dumps(spec_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "evaluator_version": get_evaluator_version(),
        "raw_output_sha256": hashlib.sha256(raw_output.encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def evaluate_hidden(
    task: TaskRecord,
    raw_output: str,
    code_backend: str = "lcb_official_wsl",
) -> HiddenGrade:
    if task.env == "code":
        if code_backend == "lcb_official_wsl":
            grade = evaluate_code_lcb_official_wsl(task, raw_output)
        else:
            grade = evaluate_code_fast_wrapper(task, raw_output)
    elif task.env == "math":
        grade = evaluate_math_hidden(task, raw_output)
    elif task.env == "qa":
        grade = evaluate_qa_hidden(task, raw_output)
    else:
        raise ValueError(f"Unsupported hidden evaluation env via direct dispatcher: {task.env}")

    grade.detail["grade_identity"] = compute_grade_identity(task, raw_output, code_backend=code_backend)
    grade.detail["raw_output_sha256"] = hashlib.sha256(raw_output.encode("utf-8")).hexdigest()[:16]
    return grade
