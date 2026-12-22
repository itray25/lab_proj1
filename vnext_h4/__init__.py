"""VNext H4: Quality-First Dynamic Computation Orchestration Package.
Isolated from frozen v3_clean, v31, and vnext pre-pivot artifacts.
"""
from pathlib import Path

PROJECT_ROOT = Path(r"d:\dasanshang\proj")
H4_ROOT = PROJECT_ROOT / "edit_pilot" / "vnext_h4"
H4_DATA_DIR = H4_ROOT / "data"
H4_AUDIT_DIR = H4_ROOT / "audits"
H4_STATES_DIR = H4_ROOT / "branch_states"
H4_SFT_DIR = H4_ROOT / "sft_runs"
H4_RL_DIR = H4_ROOT / "rl_runs"
H4_EVAL_DIR = H4_ROOT / "eval_runs"

for _d in (H4_ROOT, H4_DATA_DIR, H4_AUDIT_DIR, H4_STATES_DIR, H4_SFT_DIR, H4_RL_DIR, H4_EVAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_06B_DIR = PROJECT_ROOT / "models" / "Qwen3-0.6B"
MODEL_17B_DIR = PROJECT_ROOT / "models" / "Qwen3-1.7B"
MODEL_4B_DIR = PROJECT_ROOT / "models" / "Qwen3-4B"

MANIFEST_PATH = H4_DATA_DIR / "dataset_manifest_h4_v1.json"
