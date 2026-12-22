"""Module 1: Read-only Dataset loader, public sanitizer, and anti-leakage integrity verifier."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from v31 import PROJECT_ROOT
from v31.types import EnvName, PublicTaskView, SplitName, TaskRecord

DATA_CLEAN_DIR = PROJECT_ROOT / "data" / "v3_clean"
PROBE_DIR = PROJECT_ROOT / "edit_pilot" / "v3_probe"
EDITBENCH_SPLITS_PATH = PROJECT_ROOT / "edit_pilot" / "v2" / "splits.json"
FORBIDDEN_QA_FIELDS = ("is_supporting", "question_decomposition", "answer_paragraph_idx")


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_split(
    env: EnvName,
    split: SplitName,
    data_dir: Path = DATA_CLEAN_DIR,
) -> list[TaskRecord]:
    """Load frozen v3_clean split or EDIT-Bench 47-task transfer set."""
    if env == "editbench":
        if split != "test":
            return []
        splits_obj = json.loads(EDITBENCH_SPLITS_PATH.read_text(encoding="utf-8"))
        test_ids = [int(x) for x in splits_obj["held_out_test_ids"]]
        return [
            TaskRecord(
                id=f"editbench_{tid}",
                env="editbench",
                split="test",
                source="editbench_v2_frozen_holdout",
                prompt_text=f"EDIT-Bench task {tid}",
                extra={"editbench_id": tid, "dataset_sha256": splits_obj.get("dataset_sha256", "")},
            )
            for tid in test_ids
        ]

    path = data_dir / f"{env}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")

    records: list[TaskRecord] = []
    for row in _parse_jsonl(path):
        if env == "code":
            records.append(
                TaskRecord(
                    id=str(row["id"]),
                    env="code",
                    split=split,
                    source=str(row.get("source", "livecodebench")),
                    prompt_text=str(row["prompt"]),
                    public_tests=list(row.get("public_tests", [])),
                    hidden_tests=list(row.get("hidden_tests", [])),
                    starter_code=str(row.get("starter_code", "")),
                    func_name=str(row.get("func_name", "")),
                    testtype=str(row.get("testtype", "stdin")),
                    difficulty=row.get("difficulty"),
                )
            )
        elif env == "math":
            records.append(
                TaskRecord(
                    id=str(row["id"]),
                    env="math",
                    split=split,
                    source=str(row.get("source", "omni-math")),
                    prompt_text=str(row["problem"]),
                    difficulty=row.get("difficulty"),
                    domain=str(row.get("domain", "")),
                    answer=str(row["answer"]),
                )
            )
        elif env == "qa":
            paras = [
                {"idx": p["idx"], "title": p["title"], "text": p["text"]}
                for p in row.get("paragraphs", [])
            ]
            records.append(
                TaskRecord(
                    id=str(row["id"]),
                    env="qa",
                    split=split,
                    source=str(row.get("source", "musique_4hop")),
                    prompt_text=str(row["question"]),
                    answer=str(row["answer"]),
                    answer_aliases=list(row.get("answer_aliases", [])),
                    paragraphs=paras,
                )
            )
    return records


def to_public_task(task: TaskRecord) -> PublicTaskView:
    """Strip ALL hidden fields before handing a task to Runtime."""
    return PublicTaskView(
        id=task.id,
        env=task.env,
        split=task.split,
        source=task.source,
        prompt_text=task.prompt_text,
        public_tests=tuple(dict(t) for t in task.public_tests),
        starter_code=task.starter_code,
        func_name=task.func_name,
        testtype=task.testtype,
        paragraphs=tuple(
            {"idx": p["idx"], "title": p["title"], "text": p["text"]}
            for p in task.paragraphs
        ),
    )


@dataclass
class IntegrityReport:
    passed: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _load_probe_ids_and_texts(probe_path: Path) -> tuple[set[str], set[str]]:
    if not probe_path.exists():
        return set(), set()
    data = json.loads(probe_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("tasks", data.get("items", []))
    else:
        items = data
    ids: set[str] = set()
    texts: set[str] = set()
    for it in items:
        if isinstance(it, dict):
            for k in ("id", "question_id", "task_id"):
                if it.get(k) is not None:
                    ids.add(str(it[k]))
            for k in ("prompt", "question_content", "problem", "question"):
                if it.get(k):
                    texts.add(_norm_text(str(it[k])))
    return ids, texts


def verify_split_integrity(
    data_dir: Path = DATA_CLEAN_DIR,
    probe_dir: Path = PROBE_DIR,
    editbench_splits_path: Path = EDITBENCH_SPLITS_PATH,
) -> IntegrityReport:
    """Run D-01..D-05 integrity checks on v3_clean and EDIT-Bench transfer holdout."""
    report = IntegrityReport(passed=True)
    probe_map = {
        "code": [probe_dir / "probe_lcb.json"],
        "math": [probe_dir / "probe_omni-math.json", probe_dir / "probe_aime.json"],
        "qa": [probe_dir / "probe_musique_4hop.json"],
    }

    # D-01 & D-02
    for env in ("code", "math", "qa"):
        splits_recs = {sp: load_split(env, sp, data_dir=data_dir) for sp in ("train", "val", "test")}
        id_sets = {sp: {r.id for r in recs} for sp, recs in splits_recs.items()}
        txt_sets = {sp: {_norm_text(r.prompt_text) for r in recs} for sp, recs in splits_recs.items()}

        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            id_ov = id_sets[a] & id_sets[b]
            txt_ov = txt_sets[a] & txt_sets[b]
            ok = (len(id_ov) == 0) and (len(txt_ov) == 0)
            report.checks[f"D-01:{env}:{a}_vs_{b}"] = {
                "ok": ok,
                "id_overlap": len(id_ov),
                "text_overlap": len(txt_ov),
            }
            if not ok:
                report.passed = False
                report.errors.append(f"D-01 overlap in {env} {a}/{b}: id={len(id_ov)}, txt={len(txt_ov)}")

        # Probe overlap
        p_ids: set[str] = set()
        p_txts: set[str] = set()
        for pp in probe_map[env]:
            ids_i, txts_i = _load_probe_ids_and_texts(pp)
            p_ids |= ids_i
            p_txts |= txts_i
        for sp in ("train", "val", "test"):
            id_ov = id_sets[sp] & p_ids
            txt_ov = txt_sets[sp] & p_txts
            ok = (len(id_ov) == 0) and (len(txt_ov) == 0)
            report.checks[f"D-02:{env}:{sp}_vs_probes"] = {
                "ok": ok,
                "id_overlap": len(id_ov),
                "text_overlap": len(txt_ov),
                "probe_count": len(p_ids) or len(p_txts),
            }
            if not ok:
                report.passed = False
                report.errors.append(f"D-02 probe overlap in {env} {sp}: id={len(id_ov)}, txt={len(txt_ov)}")

    # D-03: MuSiQue zero annotation leakage
    qa_leaks = 0
    for sp in ("train", "val", "test"):
        for row in _parse_jsonl(data_dir / f"qa_{sp}.jsonl"):
            for fk in FORBIDDEN_QA_FIELDS:
                if fk in row:
                    qa_leaks += 1
            for p in row.get("paragraphs", []):
                for fk in FORBIDDEN_QA_FIELDS:
                    if fk in p:
                        qa_leaks += 1
    report.checks["D-03:qa_zero_annotation_leakage"] = {"ok": qa_leaks == 0, "leaks": qa_leaks}
    if qa_leaks > 0:
        report.passed = False
        report.errors.append(f"D-03 found {qa_leaks} forbidden QA annotation fields")

    # D-04: LiveCodeBench per-task exact official hidden test parity & no ListNode/TreeNode (v3.1.1)
    code_all = []
    for sp in ("train", "val", "test"):
        code_all.extend(load_split("code", sp, data_dir=data_dir))
    avg_hidden = sum(len(r.hidden_tests) for r in code_all) / max(1, len(code_all))
    max_hidden = max((len(r.hidden_tests) for r in code_all), default=0)
    has_custom_node = sum(
        1
        for r in code_all
        if ("ListNode" in r.starter_code or "TreeNode" in r.starter_code)
    )

    # Per-task exact count AND content hash comparison against cached official HF livecodebench/code_generation_lite
    import base64
    import hashlib
    import pickle
    import zlib

    def _canon_tests_sha(tests_list: list[dict[str, Any]]) -> str:
        norm = [
            {"input": str(t.get("input", "")), "output": str(t.get("output", ""))}
            for t in tests_list
        ]
        return hashlib.sha256(json.dumps(norm, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    hf_lcb_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--livecodebench--code_generation_lite"
    official_counts: dict[str, int] = {}
    official_hashes: dict[str, str] = {}
    if hf_lcb_root.exists():
        for jf in sorted(hf_lcb_root.rglob("test*.jsonl")):
            with jf.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    qid = str(row.get("question_id", ""))
                    if not qid:
                        continue
                    raw_priv = row.get("private_test_cases", "")
                    try:
                        parsed = json.loads(raw_priv)
                    except Exception:
                        parsed = json.loads(
                            pickle.loads(zlib.decompress(base64.b64decode(raw_priv.encode("utf-8"))))
                        )
                    official_counts[qid] = len(parsed)
                    official_hashes[qid] = _canon_tests_sha(parsed)

    missing_in_official = 0
    mismatched_tasks = 0
    content_mismatches = 0
    for r in code_all:
        raw_qid = r.id.removeprefix("lcb_")
        if raw_qid not in official_counts:
            missing_in_official += 1
        else:
            if len(r.hidden_tests) != official_counts[raw_qid]:
                mismatched_tasks += 1
            if _canon_tests_sha(r.hidden_tests) != official_hashes[raw_qid]:
                content_mismatches += 1

    d04_ok = (
        (avg_hidden > 20.0)
        and (max_hidden > 15)
        and (has_custom_node == 0)
        and (len(official_counts) > 0)
        and (missing_in_official == 0)
        and (mismatched_tasks == 0)
        and (content_mismatches == 0)
    )
    report.checks["D-04:lcb_full_hidden_tests"] = {
        "ok": d04_ok,
        "count": len(code_all),
        "avg_hidden_tests": round(avg_hidden, 2),
        "max_hidden_tests": max_hidden,
        "custom_node_count": has_custom_node,
        "official_catalog_size": len(official_counts),
        "missing_in_official": missing_in_official,
        "per_task_hidden_count_mismatches": mismatched_tasks,
        "per_task_hidden_content_mismatches": content_mismatches,
    }
    if not d04_ok:
        report.passed = False
        report.errors.append(
            f"D-04 failed: avg={avg_hidden:.2f}, max={max_hidden}, custom_node={has_custom_node}, "
            f"missing={missing_in_official}, count_mismatches={mismatched_tasks}, content_mismatches={content_mismatches}"
        )

    # D-05: EDIT-Bench 47-task frozen holdout & zero overlap with V2 train_ids
    splits_obj = json.loads(editbench_splits_path.read_text(encoding="utf-8"))
    eb_train = set(splits_obj.get("train_ids", []))
    eb_test = set(splits_obj.get("held_out_test_ids", []))
    eb_ov = eb_train & eb_test
    d05_ok = (len(eb_test) == 47) and (len(eb_ov) == 0)
    report.checks["D-05:editbench_47_holdout"] = {
        "ok": d05_ok,
        "test_count": len(eb_test),
        "train_test_overlap": len(eb_ov),
    }
    if not d05_ok:
        report.passed = False
        report.errors.append(f"D-05 failed: test_count={len(eb_test)}, overlap={len(eb_ov)}")

    return report
