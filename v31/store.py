"""Module 5: Append-Only Immutable Trajectory Store & Versioned Grade Store."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from v31 import PROJECT_ROOT
from v31.types import EpisodeState, HiddenGrade

DEFAULT_STORE_DIR = PROJECT_ROOT / "edit_pilot" / "v3_clean" / "store"


class TrajectoryStore:
    """Append-only immutable storage for raw episodes and versioned offline grades."""

    def __init__(self, store_dir: Path = DEFAULT_STORE_DIR):
        self.store_dir = Path(store_dir)
        self.episodes_dir = self.store_dir / "episodes"
        self.grades_dir = self.store_dir / "grades"
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.grades_dir.mkdir(parents=True, exist_ok=True)

    def save_episode(
        self,
        run_id: str,
        episode_id: str,
        protocol_sha256: str,
        state: EpisodeState,
        step_records: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        run_dir = self.episodes_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / f"{episode_id}.json"
        if out_path.exists():
            raise FileExistsError(f"Immutable episode already exists: {out_path}")

        record = {
            "schema_version": "v3.1.episode.v1",
            "saved_at": time.time(),
            "run_id": run_id,
            "episode_id": episode_id,
            "protocol_sha256": protocol_sha256,
            "task_id": state.task.id,
            "env": state.task.env,
            "split": state.task.split,
            "flags": state.flags.to_dict(),
            "cost_preference": state.cost_pref.to_dict(),
            "committed_cid": state.committed_cid,
            "steps_taken": state.step_idx,
            "invalid_count": state.invalid_count,
            "tokens": {
                "init": state.init_tokens,
                "add": state.add_tokens,
                "controller": state.controller_tokens,
                "retry": state.retry_tokens,
                "total": state.init_tokens + state.add_tokens + state.controller_tokens,
            },
            "candidates": [
                {
                    "cid": c.cid,
                    "source_op": c.source_op,
                    "parent_refs": c.parent_refs,
                    "raw_text": c.raw_text,
                    "extracted_key": c.extracted_key,
                    "finish_reason": c.finish_reason,
                    "tokens": c.tokens,
                    "thinking": c.thinking,
                    "pub_obs": {
                        "ok": c.pub_obs.ok,
                        "pub_pass_rate": c.pub_obs.pub_pass_rate,
                        "pub_passed": c.pub_obs.pub_passed,
                        "pub_total": c.pub_obs.pub_total,
                        "ast_valid": c.pub_obs.ast_valid,
                        "parse_status": c.pub_obs.parse_status,
                        "risk_text": c.pub_obs.risk_text,
                        "probe_verified": c.pub_obs.probe_verified,
                    },
                }
                for c in state.candidates
            ],
            "artifacts": [
                {
                    "aid": a.aid,
                    "title": a.title,
                    "content": a.content,
                    "source_op": a.source_op,
                    "parent_refs": a.parent_refs,
                    "tokens": a.tokens,
                }
                for a in state.artifacts
            ],
            "evidences": [
                {
                    "eid": e.eid,
                    "type": e.type,
                    "source_refs": e.source_refs,
                    "scope": e.scope,
                    "observation": e.observation,
                    "verification_status": e.verification_status,
                    "spec_status": e.spec_status,
                    "tokens": e.tokens,
                }
                for e in state.evidences
            ],
            "steps": step_records,
            "metadata": metadata or {},
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path

    def load_episode(self, path: Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def save_grade(
        self,
        eval_version: str,
        run_id: str,
        episode_id: str,
        final_grade: HiddenGrade,
        candidate_grades: dict[str, HiddenGrade],
    ) -> Path:
        gdir = self.grades_dir / eval_version / run_id
        gdir.mkdir(parents=True, exist_ok=True)
        out_path = gdir / f"{episode_id}.json"
        payload = {
            "eval_version": eval_version,
            "run_id": run_id,
            "episode_id": episode_id,
            "final_grade": {
                "passed": final_grade.passed,
                "partial_score": final_grade.partial_score,
                "status": final_grade.status,
                "detail": final_grade.detail,
            },
            "candidate_grades": {
                cid: {
                    "passed": g.passed,
                    "partial_score": g.partial_score,
                    "status": g.status,
                    "detail": g.detail,
                }
                for cid, g in candidate_grades.items()
            },
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_path
