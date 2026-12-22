"""Module 2a: Public-only Evaluator (called by Runtime). Physically ZERO hidden access."""
from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

from v31.types import PublicObservation, PublicTaskView

_RISK_RE = re.compile(r"\[Risk\s*:\s*([^\]]+)\]", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_FUNC_PUBLIC_HARNESS = r'''
import json, math, sys
from typing import *
from collections import *
from itertools import *
from functools import *
from heapq import *
from bisect import *

def _approx_eq(a, b, tol=1e-5):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_approx_eq(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_approx_eq(a[k], b[k], tol) for k in a)
    return a == b

def _parse_arg(s):
    try:
        return json.loads(s)
    except Exception:
        return eval(s, {"__builtins__": {}}, {})

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    fn_name = payload["func_name"]
    tests = payload["tests"]
    ns = {"__name__": "__main__", "math": math, "json": json, "sys": sys}
    exec("from typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\n", ns)
    exec(compile(code, "<sol>", "exec"), ns)
    fn = None
    if "Solution" in ns and hasattr(ns["Solution"], fn_name):
        fn = getattr(ns["Solution"](), fn_name)
    elif fn_name in ns:
        fn = ns[fn_name]
    else:
        print(json.dumps({"passed": 0, "total": len(tests), "err": f"missing_fn:{fn_name}"}))
        return
    passed = 0
    first_err = ""
    for i, t in enumerate(tests):
        try:
            raw_in = t["input"].strip()
            args = [_parse_arg(line) for line in raw_in.splitlines() if line.strip()] if raw_in else []
            expected = _parse_arg(t["output"].strip())
            got = fn(*args)
            if _approx_eq(got, expected):
                passed += 1
            elif not first_err:
                first_err = f"case{i}:got={repr(got)[:80]}!=exp={repr(expected)[:80]}"
        except Exception as e:
            if not first_err:
                first_err = f"case{i}:{type(e).__name__}:{str(e)[:80]}"
    print(json.dumps({"passed": passed, "total": len(tests), "err": first_err}))

if __name__ == "__main__":
    main()
'''


def extract_risk_text(raw: str) -> str:
    m = _RISK_RE.search(raw or "")
    return m.group(1).strip()[:120] if m else ""


def extract_python_code(raw: str) -> str:
    if not raw:
        return ""
    blocks = _CODE_FENCE_RE.findall(raw)
    if blocks:
        return blocks[-1].strip()
    return raw.strip()


def extract_boxed_answer(raw: str) -> tuple[str, str]:
    """Return (extracted_answer, parse_status) where parse_status in {'ok', 'parse_fail'}."""
    if not raw:
        return "", "parse_fail"
    idx = raw.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(raw) and depth > 0:
            ch = raw[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            ans = raw[start : i - 1].strip()
            if ans:
                return ans, "ok"
    return "", "parse_fail"


def extract_qa_answer(raw: str) -> tuple[str, str]:
    """Extract final QA answer from Final Answer: / Answer: / last non-empty line."""
    if not raw or not raw.strip():
        return "", "parse_fail"
    text = _RISK_RE.sub("", raw).strip()
    m = re.search(r"(?:Final\s*Answer|Answer)\s*[:：]\s*(.+)", text, re.IGNORECASE)
    if m:
        ans = m.group(1).strip().splitlines()[0].strip().strip(".")
        if ans:
            return ans, "ok"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        return lines[-1][:200], "ok"
    return "", "parse_fail"


def _stdin_output_match(got: str, expected: str, tol: float = 1e-5) -> bool:
    g_lines = [ln.strip() for ln in (got or "").strip().splitlines() if ln.strip()]
    e_lines = [ln.strip() for ln in (expected or "").strip().splitlines() if ln.strip()]
    if g_lines == e_lines:
        return True
    g_toks = " ".join(g_lines).split()
    e_toks = " ".join(e_lines).split()
    if len(g_toks) != len(e_toks):
        return False
    for gt, et in zip(g_toks, e_toks):
        if gt == et:
            continue
        try:
            if math.isclose(float(gt), float(et), rel_tol=tol, abs_tol=tol):
                continue
            return False
        except ValueError:
            return False
    return True


def _run_public_code_tests(pub_task: PublicTaskView, code: str, timeout_s: float = 4.0) -> tuple[int, int, str]:
    tests = list(pub_task.public_tests)
    if not tests:
        return 0, 0, ""
    if pub_task.testtype == "functional" and pub_task.func_name:
        payload = json.dumps({"code": code, "func_name": pub_task.func_name, "tests": tests})
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _FUNC_PUBLIC_HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s * max(1, len(tests)),
            )
            if proc.returncode != 0:
                return 0, len(tests), (proc.stderr or proc.stdout or "runtime_error")[:160]
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            return int(res["passed"]), int(res["total"]), str(res.get("err", ""))
        except subprocess.TimeoutExpired:
            return 0, len(tests), "timeout"
        except Exception as e:
            return 0, len(tests), f"harness_error:{e}"

    # stdin public tests
    passed = 0
    first_err = ""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp_path = tf.name
        for i, t in enumerate(tests):
            try:
                proc = subprocess.run(
                    [sys.executable, tmp_path],
                    input=str(t.get("input", "")),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if proc.returncode != 0:
                    if not first_err:
                        first_err = f"case{i}:rc={proc.returncode}:{(proc.stderr or '')[:80]}"
                elif _stdin_output_match(proc.stdout, str(t.get("output", ""))):
                    passed += 1
                elif not first_err:
                    first_err = f"case{i}:wa"
            except subprocess.TimeoutExpired:
                if not first_err:
                    first_err = f"case{i}:timeout"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return passed, len(tests), first_err


def run_probe_script(script: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Safely execute a short Python verification probe script in an isolated subprocess."""
    try:
        ast.parse(script)
    except SyntaxError as e:
        return {"ok": False, "stdout": "", "stderr": f"SyntaxError:{e}", "timeout": False}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "")[:1000],
            "stderr": (proc.stderr or "")[:500],
            "timeout": False,
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": "timeout", "timeout": True}


def retrieve_paragraphs(pub_task: PublicTaskView, query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Lexical overlap retriever over MuSiQue public paragraphs (zero gold/supporting access)."""
    q_toks = set(re.findall(r"[a-z0-9]+", (query or "").lower()))
    scored = []
    for p in pub_task.paragraphs:
        body = f"{p.get('title', '')} {p.get('text', '')}".lower()
        p_toks = set(re.findall(r"[a-z0-9]+", body))
        overlap = len(q_toks & p_toks)
        scored.append((overlap, int(p["idx"]), p))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [p for _, _, p in scored[:top_k]]


def evaluate_public(pub_task: PublicTaskView, raw_output: str) -> PublicObservation:
    """Evaluate a candidate using strictly public information only."""
    risk = extract_risk_text(raw_output)
    if pub_task.env == "code":
        code = extract_python_code(raw_output)
        if not code:
            return PublicObservation(
                ok=False, ast_valid=False, parse_status="parse_fail", error_summary="empty_code", risk_text=risk
            )
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError as e:
            return PublicObservation(
                ok=False,
                ast_valid=False,
                parse_status="ok",
                extracted_key=code[:120],
                error_summary=f"SyntaxError:{e.msg}",
                risk_text=risk,
            )
        passed, total, err = _run_public_code_tests(pub_task, code)
        rate = (passed / total) if total > 0 else 1.0
        return PublicObservation(
            ok=(passed == total) if total > 0 else ast_ok,
            pub_pass_rate=rate,
            pub_passed=passed,
            pub_total=total,
            ast_valid=True,
            parse_status="ok",
            extracted_key=f"ast_ok|pub={passed}/{total}",
            error_summary=err,
            risk_text=risk,
        )

    if pub_task.env == "math":
        ans, pstat = extract_boxed_answer(raw_output)
        return PublicObservation(
            ok=(pstat == "ok"),
            ast_valid=True,
            parse_status=pstat,
            extracted_key=ans,
            error_summary="" if pstat == "ok" else "missing_boxed",
            risk_text=risk,
        )

    if pub_task.env == "qa":
        ans, pstat = extract_qa_answer(raw_output)
        return PublicObservation(
            ok=(pstat == "ok"),
            ast_valid=True,
            parse_status=pstat,
            extracted_key=ans,
            error_summary="" if pstat == "ok" else "empty_answer",
            risk_text=risk,
        )

    # editbench: public static/AST check only; hidden test suite physically isolated in Docker
    code = extract_python_code(raw_output)
    try:
        ast.parse(code)
        ast_ok = bool(code.strip())
        err = "" if ast_ok else "empty_code"
    except SyntaxError as e:
        ast_ok = False
        err = f"SyntaxError:{e.msg}"
    return PublicObservation(
        ok=ast_ok,
        ast_valid=ast_ok,
        parse_status="ok" if code else "parse_fail",
        extracted_key="ast_ok" if ast_ok else "ast_fail",
        error_summary=err,
        risk_text=risk,
    )
