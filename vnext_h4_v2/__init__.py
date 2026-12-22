"""VNext H4 v2: Fail-Closed, Contract-Enforced Experiment Infrastructure.
Strictly isolated from frozen v3_clean, vnext, vnext_quality, and vnext_h4 (v1).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
H4V1_ROOT = PROJECT_ROOT / "edit_pilot" / "vnext_h4"
H4V2_ROOT = PROJECT_ROOT / "edit_pilot" / "vnext_h4_v2"

H4V2_AUDIT_DIR = H4V2_ROOT / "audits"
H4V2_FIXTURE_DIR = H4V2_ROOT / "fixtures"
H4V2_STATES_DIR = H4V2_ROOT / "branch_states"
H4V2_DATA_DIR = H4V2_ROOT / "data"
H4V2_SFT_DIR = H4V2_ROOT / "sft_runs"
H4V2_EVAL_DIR = H4V2_ROOT / "eval_runs"

for _d in (H4V2_ROOT, H4V2_AUDIT_DIR, H4V2_FIXTURE_DIR, H4V2_STATES_DIR, H4V2_DATA_DIR, H4V2_SFT_DIR, H4V2_EVAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Read-only reference to the frozen H4 v1 split manifest (NEVER modified)
FROZEN_MANIFEST_PATH = H4V1_ROOT / "data" / "dataset_manifest_h4_v1.json"
EXPECTED_MANIFEST_SHA256_PREFIX = "f8aa5e39eb84e9cb"

MODEL_06B_DIR = PROJECT_ROOT / "models" / "Qwen3-0.6B"
MODEL_17B_DIR = PROJECT_ROOT / "models" / "Qwen3-1.7B"
MODEL_4B_DIR = PROJECT_ROOT / "models" / "Qwen3-4B"

CONTRACT_VERSION = "h4_v2_unified_contract_2026_12_08"


def assert_frozen_manifest_integrity() -> dict:
    """Fail-closed check that the frozen dataset manifest hash is untouched."""
    obj = json.loads(FROZEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    declared = obj.get("manifest_sha256", "")
    body = {k: v for k, v in obj.items() if k != "manifest_sha256"}
    recomputed = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    if declared != recomputed or not declared.startswith(EXPECTED_MANIFEST_SHA256_PREFIX):
        raise RuntimeError(
            f"MANIFEST INTEGRITY FAILURE: declared={declared[:16]} recomputed={recomputed[:16]} expected={EXPECTED_MANIFEST_SHA256_PREFIX}"
        )
    return obj
