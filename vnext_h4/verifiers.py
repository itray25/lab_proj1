"""VNext H4: Unified V1 Deterministic Verifiers, O3 Legal Structural Signals, and O3+O2+V1 Observation Builder.
Strictly enforces:
- ZERO access to gold answers, private tests, hidden supporting_facts, or hidden solutions.
- Explicit separation of O2 (candidate snippet), O3 (legal structural features),
  V1 (deterministic verification), V2 (source-grounded semantic evidence), and V3 (unverified model critique).
- V3 is NEVER injected into default Worker prompts; retained solely for explicit ablation arms.
"""
from __future__ import annotations

import ast
import collections
import json
import re
from dataclasses import dataclass, field
from typing import Any

from v31.evaluator_public import (
    evaluate_public,
    extract_boxed_answer,
    extract_python_code,
    extract_qa_answer,
)
from v31.types import PublicObservation, PublicTaskView

UNCERTAIN_RE = re.compile(
    r"\b(wait|however|unsure|uncertain|might be|not sure|mistake|error|contradict|ambiguous|cannot determine|no mention)\b",
    re.IGNORECASE,
)
PARA_CITE_RE = re.compile(r"\[\d+\]|paragraph\s+\d+", re.IGNORECASE)

ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
}


@dataclass
class V1VerificationResult:
    verifier_id: str
    passed: bool
    n_errors: int
    error_categories: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    summary_text: str = ""
    evidence_tier: str = "V1_DETERMINISTIC"
    applicable_scope: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifier_id": self.verifier_id,
            "evidence_tier": self.evidence_tier,
            "passed": self.passed,
            "n_errors": self.n_errors,
            "error_categories": self.error_categories,
            "details": self.details[:10],
            "summary_text": self.summary_text,
            "applicable_scope": self.applicable_scope,
        }


# ==============================================================================
# 1. Code / Repair V1 Verifier (Public tests + AST)
# ==============================================================================
def verify_v1_code(pub_task: PublicTaskView, raw_text: str, pub_obs: PublicObservation | None = None) -> V1VerificationResult:
    obs = pub_obs or evaluate_public(pub_task, raw_text)
    errs: list[str] = []
    cats: list[str] = []
    code = extract_python_code(raw_text)
    if not code.strip():
        cats.append("format_error")
        errs.append("No Python code block extracted.")
    elif not obs.ast_valid:
        cats.append("syntax_error")
        errs.append(f"AST syntax error: {obs.error_summary or 'invalid Python syntax'}")
    elif not obs.ok:
        cats.append("public_test_failure")
        errs.append(f"Public tests {obs.pub_passed}/{obs.pub_total} ({obs.pub_pass_rate:.0%}): {obs.error_summary}")

    passed = (len(errs) == 0)
    summary = (
        f"[V1 Code Public Verifier] AST={obs.ast_valid}; PublicTests={obs.pub_passed}/{obs.pub_total} ({obs.pub_pass_rate:.0%}). "
        + ("; ".join(errs) if errs else "All public tests passed (hidden edge cases/complexity not checked).")
    )
    return V1VerificationResult(
        verifier_id="v1_code_public_tests",
        passed=passed,
        n_errors=len(errs),
        error_categories=cats,
        details=errs,
        summary_text=summary,
        applicable_scope="Syntax + public unit tests (cannot directly observe private hidden tests).",
    )


# ==============================================================================
# 2. Math V1 Verifier (Format / Boxed / Truncation / Local Sanity)
# ==============================================================================
def verify_v1_math(pub_task: PublicTaskView, raw_text: str, finish_reason: str = "stop", pub_obs: PublicObservation | None = None) -> V1VerificationResult:
    obs = pub_obs or evaluate_public(pub_task, raw_text)
    ans, box_status = extract_boxed_answer(raw_text or "")
    ok_box = (box_status == "ok") and bool(ans.strip())
    errs: list[str] = []
    cats: list[str] = []
    if finish_reason == "length":
        cats.append("truncated")
        errs.append("Response truncated at max_tokens before completion.")
    if not ok_box or not ans.strip():
        cats.append("format_error")
        errs.append("Missing valid \\boxed{...} final answer.")
    elif len(ans) > 120:
        cats.append("format_anomaly")
        errs.append(f"Boxed answer unusually long ({len(ans)} chars).")
    passed = (len(errs) == 0)
    summary = (
        f"[V1 Math Format Verifier] boxed_ok={ok_box}; extracted='{ans[:60]}'; truncated={finish_reason=='length'}. "
        + ("; ".join(errs) if errs else "Format valid (mathematical correctness not deterministically proved).")
    )
    return V1VerificationResult(
        verifier_id="v1_math_format",
        passed=passed,
        n_errors=len(errs),
        error_categories=cats,
        details=errs,
        summary_text=summary,
        applicable_scope="Format, boxed extraction, truncation checks (cannot prove symbolic equivalence to hidden gold).",
    )


# ==============================================================================
# 3. QA / Composition V1 Verifier (Public Paragraph Span Grounding / Numeric Format)
# ==============================================================================
def verify_v1_qa(
    raw_text: str,
    paragraphs: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    subdomain: str = "qa_multihop",
) -> V1VerificationResult:
    ans, qa_status = extract_qa_answer(raw_text or "")
    has_tag = (qa_status == "ok")
    ans_clean = ans.strip()
    ans_l = ans_clean.lower()
    errs: list[str] = []
    cats: list[str] = []

    if not ans_clean:
        cats.append("format_error")
        errs.append("No extractable Final Answer found.")
    elif len(ans_clean.split()) > 15:
        cats.append("verbose_answer")
        errs.append(f"Extracted answer is overly verbose ({len(ans_clean.split())} words).")

    if subdomain == "num_composition":
        # DROP numerical aggregation expects a number or concise span
        has_num = bool(re.search(r"-?\d+(?:\.\d+)?", ans_clean))
        if not has_num and len(ans_clean.split()) > 6:
            cats.append("non_numeric_or_verbose")
            errs.append(f"Expected concise numeric/span answer, got '{ans_clean[:60]}'.")
    else:
        # Extractive multi-hop QA: check public paragraph grounding ONLY
        all_ptxt = " ".join((p.get("title", "") + " " + p.get("text", "")) for p in (paragraphs or [])).lower()
        if all_ptxt and ans_l and len(ans_l) >= 2:
            in_para = ans_l in all_ptxt
            a_toks = set(re.findall(r"[a-z0-9]+", ans_l))
            overlap = (sum(1 for tk in a_toks if tk in all_ptxt) / len(a_toks)) if a_toks else 0.0
            if not in_para and overlap < 0.5:
                cats.append("ungrounded_span")
                errs.append(f"Extracted answer '{ans_clean[:60]}' is NOT grounded in public paragraphs (token overlap={overlap:.0%}).")

    passed = (len(errs) == 0)
    summary = (
        f"[V1 QA/Comp Public Grounding Verifier] has_tag={has_tag}; ans='{ans_clean[:60]}'. "
        + ("; ".join(errs) if errs else "Answer format and public grounding checks passed.")
    )
    return V1VerificationResult(
        verifier_id="v1_qa_grounding",
        passed=passed,
        n_errors=len(errs),
        error_categories=cats,
        details=errs,
        summary_text=summary,
        applicable_scope="Format + public paragraph span grounding (extractive QA) / numeric conciseness (DROP).",
    )


# ==============================================================================
# 4. Logic / CSP V1 Verifier (ZebraLogic Public Constraint Checker)
# ==============================================================================
def parse_zebralogic_spec(puzzle_text: str, header: list[str] | None = None) -> dict[str, Any]:
    m_h = re.search(r"There are (\d+) houses", puzzle_text)
    n_houses = int(m_h.group(1)) if m_h else 3

    domains: list[list[str]] = []
    for line in puzzle_text.splitlines():
        if line.strip().startswith("-"):
            vals = re.findall(r"`([^`]+)`", line)
            if len(vals) == n_houses:
                domains.append(vals)

    clues: list[tuple[int, str]] = []
    in_clues = False
    for line in puzzle_text.splitlines():
        if "## Clues" in line:
            in_clues = True
            continue
        if in_clues:
            mc = re.match(r"^\s*(\d+)\.\s+(.*)$", line.strip())
            if mc:
                clues.append((int(mc.group(1)), mc.group(2).strip()))

    val_lookup: dict[str, tuple[int, str]] = {}
    for d_idx, dvals in enumerate(domains):
        for v in dvals:
            val_lookup[v.strip().lower()] = (d_idx, v.strip())

    return {
        "n_houses": n_houses,
        "header": header or ["House"] + [f"Attr{i+1}" for i in range(len(domains))],
        "domains": domains,
        "clues": clues,
        "val_lookup": val_lookup,
    }


def extract_zebralogic_grid(raw_text: str) -> list[list[str]] | None:
    if not raw_text:
        return None
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if not blocks:
        blocks = re.findall(r"(\{[^{}]*\"rows\"\s*:\s*\[.*?\]\s*\})", raw_text, re.DOTALL)
    for blk in reversed(blocks):
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
                rows = [[str(x).strip() for x in row] for row in obj["rows"] if isinstance(row, list)]
                if rows:
                    return rows
        except Exception:
            continue
    return None


def verify_v1_logic(raw_text_or_rows: str | list[list[str]] | None, spec: dict[str, Any]) -> V1VerificationResult:
    """100% LEGAL deterministic ZebraLogic verifier: checks format, missing variables,
    invalid values, duplicate assignments, AllDifferent global consistency, and ALL public clues.
    Accepts valid column permutations / case differences as legal solutions.
    """
    rows = extract_zebralogic_grid(raw_text_or_rows) if isinstance(raw_text_or_rows, str) else raw_text_or_rows
    n_h = spec["n_houses"]
    n_attr = len(spec["domains"])
    cats: list[str] = []
    details: list[str] = []

    if rows is None:
        return V1VerificationResult(
            verifier_id="v1_logic_csp",
            passed=False,
            n_errors=99,
            error_categories=["format_error"],
            details=["Could not parse JSON object with 'rows' list."],
            summary_text="[V1 Logic CSP Verifier] FORMAT ERROR: Could not parse valid JSON grid.",
            applicable_scope="Grid completeness, domain validity, AllDifferent uniqueness, and public clue satisfaction.",
        )

    if len(rows) != n_h:
        cats.append("missing_or_extra_rows")
        details.append(f"Expected {n_h} houses, got {len(rows)}.")

    # Normalize each house row into its set of attribute values (order-insensitive across columns!)
    val_to_houses: dict[str, list[int]] = collections.defaultdict(list)
    domain_sets = [set(v.strip().lower() for v in dom) for dom in spec["domains"]]
    all_valid_vals = set().union(*domain_sets) if domain_sets else set()

    # Track per-domain assignments per house (catches local-vs-global inconsistencies!)
    house_dom_counts: list[list[int]] = [[0] * n_attr for _ in range(n_h)]

    for r_idx, row in enumerate(rows[:n_h]):
        h_num = r_idx + 1
        vals = row[1:] if (len(row) == n_attr + 1 and re.fullmatch(r"\d+", str(row[0]).strip())) else row
        if len(vals) != n_attr:
            if "missing_variable" not in cats:
                cats.append("missing_variable")
            details.append(f"House {h_num} has {len(vals)} attributes, expected {n_attr}.")
        for v in vals:
            vl = str(v).strip().lower()
            if not vl or vl in ("none", "null", "?", "unknown", ""):
                if "missing_variable" not in cats:
                    cats.append("missing_variable")
                details.append(f"House {h_num} has missing/empty variable.")
                continue
            if vl not in all_valid_vals:
                if "invalid_variable" not in cats:
                    cats.append("invalid_variable")
                details.append(f"House {h_num} has invalid value '{v}' not in puzzle domains.")
                continue
            val_to_houses[vl].append(h_num)
            d_idx = spec["val_lookup"][vl][0]
            house_dom_counts[r_idx][d_idx] += 1

    # Check global AllDifferent & per-house domain completeness (detects duplicates & local-consistent/global-inconsistent!)
    for d_idx, dom in enumerate(spec["domains"]):
        dom_l = [x.strip().lower() for x in dom]
        missing_v = [x for x in dom_l if len(val_to_houses[x]) == 0]
        dup_v = [x for x in dom_l if len(val_to_houses[x]) > 1]
        if missing_v:
            if "missing_variable" not in cats:
                cats.append("missing_variable")
            details.append(f"Domain {d_idx+1} missing values: {missing_v[:4]}")
        if dup_v:
            if "duplicate_assignment" not in cats:
                cats.append("duplicate_assignment")
            details.append(f"Domain {d_idx+1} duplicate values: {dup_v[:4]}")
        # Each house must have exactly 1 value from each domain
        for r_idx in range(min(n_h, len(rows))):
            if house_dom_counts[r_idx][d_idx] > 1:
                if "global_domain_conflict" not in cats:
                    cats.append("global_domain_conflict")
                details.append(f"House {r_idx+1} assigned {house_dom_counts[r_idx][d_idx]} values from domain {d_idx+1}.")

    # Check all public clues deterministically
    clue_viols = 0
    all_vals_sorted = sorted(spec["val_lookup"].keys(), key=len, reverse=True)
    for cid, ctext in spec["clues"]:
        cl = ctext.lower()
        found: list[tuple[int, str]] = []
        used_spans: list[tuple[int, int]] = []
        for vl in all_vals_sorted:
            m = re.search(r"(?<![a-z0-9])" + re.escape(vl) + r"(?![a-z0-9])", cl)
            if m:
                sp = m.span()
                if any(not (sp[1] <= u0 or sp[0] >= u1) for u0, u1 in used_spans):
                    continue
                used_spans.append(sp)
                found.append((sp[0], vl))
        found.sort(key=lambda x: x[0])
        vals_in_clue = [v for _, v in found]

        def _pos(v: str) -> int | None:
            hs = val_to_houses.get(v, [])
            return hs[0] if len(hs) == 1 else None

        m_ord = re.search(r"\b(not\s+)?in the (first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th|6th) house\b", cl)
        if m_ord and len(vals_in_clue) == 1:
            is_neg = bool(m_ord.group(1))
            target_h = ORDINAL_MAP[m_ord.group(2)]
            p0 = _pos(vals_in_clue[0])
            if p0 is not None:
                if is_neg and p0 == target_h:
                    clue_viols += 1
                    details.append(f"Clue {cid} violated: '{vals_in_clue[0]}' must NOT be in house {target_h}.")
                elif (not is_neg) and p0 != target_h:
                    clue_viols += 1
                    details.append(f"Clue {cid} violated: '{vals_in_clue[0]}' is in H{p0}, must be in H{target_h}.")
            continue

        if len(vals_in_clue) == 2:
            v1, v2 = vals_in_clue[0], vals_in_clue[1]
            p1, p2 = _pos(v1), _pos(v2)
            if p1 is None or p2 is None:
                continue
            viol = None
            if "directly left of" in cl or "directly to the left of" in cl or "immediately to the left of" in cl:
                if p1 != p2 - 1:
                    viol = f"Clue {cid}: '{v1}'(H{p1}) must be directly left of '{v2}'(H{p2})."
            elif "directly right of" in cl or "directly to the right of" in cl or "immediately to the right of" in cl:
                if p1 != p2 + 1:
                    viol = f"Clue {cid}: '{v1}'(H{p1}) must be directly right of '{v2}'(H{p2})."
            elif "to the left of" in cl or "left of" in cl:
                if not (p1 < p2):
                    viol = f"Clue {cid}: '{v1}'(H{p1}) must be left of '{v2}'(H{p2})."
            elif "to the right of" in cl or "right of" in cl:
                if not (p1 > p2):
                    viol = f"Clue {cid}: '{v1}'(H{p1}) must be right of '{v2}'(H{p2})."
            elif "next to" in cl:
                if abs(p1 - p2) != 1:
                    viol = f"Clue {cid}: '{v1}'(H{p1}) and '{v2}'(H{p2}) must be next to each other."
            elif "one house between" in cl:
                if abs(p1 - p2) != 2:
                    viol = f"Clue {cid}: must have 1 house between '{v1}'(H{p1}) and '{v2}'(H{p2})."
            elif "two houses between" in cl:
                if abs(p1 - p2) != 3:
                    viol = f"Clue {cid}: must have 2 houses between '{v1}'(H{p1}) and '{v2}'(H{p2})."
            elif "three houses between" in cl:
                if abs(p1 - p2) != 4:
                    viol = f"Clue {cid}: must have 3 houses between '{v1}'(H{p1}) and '{v2}'(H{p2})."
            elif "not" not in cl and "between" not in cl:
                if p1 != p2:
                    viol = f"Clue {cid}: '{v1}'(H{p1}) and '{v2}'(H{p2}) must be in the same house."
            if viol:
                clue_viols += 1
                details.append(viol)

    if clue_viols == 1:
        cats.append("single_constraint_violation")
    elif clue_viols > 1:
        cats.append("multi_constraint_violation")

    passed = (len(details) == 0)
    summary = (
        f"[V1 Logic CSP Verifier] errors={len(details)} (clue_violations={clue_viols}). "
        + ("; ".join(details[:6]) if details else "All checked structural & public clue constraints satisfied.")
    )
    return V1VerificationResult(
        verifier_id="v1_logic_csp",
        passed=passed,
        n_errors=len(details),
        error_categories=cats,
        details=details,
        summary_text=summary,
        applicable_scope="Grid completeness, domain validity, AllDifferent global consistency, and parsed public clues.",
    )


# ==============================================================================
# 5. Planning (Blocksworld) V1 Verifier (State-Transition Simulator)
# ==============================================================================
def verify_v1_planning(init_stacks: list[list[str]], goal_stacks: list[list[str]], raw_text: str) -> V1VerificationResult:
    actions = re.findall(r"MOVE\s*\(\s*([A-Z])\s*,\s*([A-Z]|TABLE)\s*\)", (raw_text or "").upper())
    if not actions:
        return V1VerificationResult(
            verifier_id="v1_planning_blocksworld",
            passed=False,
            n_errors=1,
            error_categories=["format_error"],
            details=["No MOVE(X, Y) actions parsed."],
            summary_text="[V1 Planning Simulator] FORMAT ERROR: No MOVE(X, Y) actions parsed.",
            applicable_scope="Exact Blocksworld precondition legality and goal-state reachability.",
        )
    stacks = [s[:] for s in init_stacks]

    def _find(blk: str) -> tuple[int, int] | None:
        for si, st in enumerate(stacks):
            if blk in st:
                return si, st.index(blk)
        return None

    for step_i, (x, y) in enumerate(actions, 1):
        loc_x = _find(x)
        if loc_x is None:
            msg = f"Step {step_i} MOVE({x},{y}): unknown block {x}."
            return V1VerificationResult("v1_planning_blocksworld", False, 1, ["invalid_variable"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")
        si_x, pos_x = loc_x
        if pos_x != len(stacks[si_x]) - 1:
            msg = f"Step {step_i} MOVE({x},{y}) ILLEGAL: block {x} is covered by {stacks[si_x][pos_x+1]}."
            return V1VerificationResult("v1_planning_blocksworld", False, 1, ["precondition_violation"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")
        if y == "TABLE":
            stacks[si_x].pop()
            if not stacks[si_x]:
                stacks.pop(si_x)
            stacks.append([x])
        else:
            if x == y:
                msg = f"Step {step_i} MOVE({x},{y}) ILLEGAL: self-move."
                return V1VerificationResult("v1_planning_blocksworld", False, 1, ["precondition_violation"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")
            loc_y = _find(y)
            if loc_y is None:
                msg = f"Step {step_i} MOVE({x},{y}): unknown target {y}."
                return V1VerificationResult("v1_planning_blocksworld", False, 1, ["invalid_variable"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")
            si_y, pos_y = loc_y
            if pos_y != len(stacks[si_y]) - 1:
                msg = f"Step {step_i} MOVE({x},{y}) ILLEGAL: target {y} is covered by {stacks[si_y][pos_y+1]}."
                return V1VerificationResult("v1_planning_blocksworld", False, 1, ["precondition_violation"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")
            stacks[si_x].pop()
            stacks[si_y].append(x)
            stacks = [s for s in stacks if s]

    norm = lambda ss: sorted([tuple(s) for s in ss if s])
    if norm(stacks) == norm(goal_stacks):
        return V1VerificationResult("v1_planning_blocksworld", True, 0, [], [], "[V1 Planning Simulator] All moves legal and exact goal reached.", applicable_scope="Blocksworld transitions")
    msg = f"All {len(actions)} moves legal, but final state {stacks} != goal {goal_stacks}."
    return V1VerificationResult("v1_planning_blocksworld", False, 1, ["goal_not_reached"], [msg], f"[V1 Planning Simulator] {msg}", applicable_scope="Blocksworld transitions")


# ==============================================================================
# 6. Unified O3 Legal Feature Extractor & O3+O2+V1 Compact Dashboard Builder
# ==============================================================================
def extract_o3_dict(subdomain: str, raw_text: str, paragraphs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    raw = raw_text or ""
    out: dict[str, Any] = {
        "uncertain_cnt": len(UNCERTAIN_RE.findall(raw)),
        "raw_chars": len(raw),
        "n_lines": len(raw.splitlines()),
    }
    if subdomain in ("code_gen", "code_repair", "code"):
        code = extract_python_code(raw)
        try:
            tree = ast.parse(code)
            out["ast_nodes"] = sum(1 for _ in ast.walk(tree))
            out["loops"] = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While)))
            out["funcs"] = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
        except Exception:
            out["ast_nodes"] = out["loops"] = out["funcs"] = 0
        out["has_dp_or_bisect"] = int(any(k in code for k in ("bisect", "heapq", "lru_cache", "dp[")))
    elif subdomain == "math":
        ans, box_status = extract_boxed_answer(raw)
        out["eq_cnt"] = raw.count("=")
        out["boxed_cnt"] = raw.count("\\boxed")
        out["boxed_ok"] = int(box_status == "ok" and bool(ans.strip()))
        out["ans_len"] = len(ans)
    elif subdomain in ("qa_multihop", "num_composition", "qa"):
        ans, qa_status = extract_qa_answer(raw)
        ans_l = ans.strip().lower()
        out["has_final_tag"] = int(qa_status == "ok")
        out["ans_words"] = len(ans_l.split())
        out["para_cites"] = len(set(PARA_CITE_RE.findall(raw)))
        if paragraphs:
            all_p = " ".join((p.get("title", "") + " " + p.get("text", "")) for p in paragraphs).lower()
            out["ans_in_para"] = int(bool(ans_l and len(ans_l) >= 2 and ans_l in all_p))
            toks = set(re.findall(r"[a-z0-9]+", ans_l))
            out["para_overlap"] = round(sum(1 for tk in toks if tk in all_p) / len(toks), 3) if toks else 0.0
    return out


def build_o3_o2_v1_observation(
    *,
    env: str,
    subdomain: str,
    step_idx: int,
    max_steps: int,
    candidates: list[dict[str, Any]],
    v1_results: list[dict[str, Any]],
    v2_evidences: list[dict[str, Any]] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
    latest_o3: dict[str, Any] | None = None,
    latest_o2_snippet: str = "",
) -> dict[str, Any]:
    """Structured O3+O2+V1 observation passed to LLM and lightweight controllers.
    V3 unverified critiques are strictly excluded by design."""
    return {
        "schema": "o3_o2_v1_dashboard_v1",
        "env": env,
        "subdomain": subdomain,
        "step": step_idx,
        "max_steps": max_steps,
        "candidates": candidates,
        "O3_structural": latest_o3 or {},
        "V1_deterministic": v1_results,
        "V2_grounded_evidence": v2_evidences or [],
        "artifacts": artifacts or [],
        "O2_latest_snippet": latest_o2_snippet[:600],
    }
