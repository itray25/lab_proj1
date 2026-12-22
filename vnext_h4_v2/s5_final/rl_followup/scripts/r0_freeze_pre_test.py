"""R0 Pre-Test Freeze: Hash and freeze ALL formal test manifests, model checkpoints,
and the complete RL follow-up configuration strictly BEFORE any formal Test split is accessed.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, r"d:\dasanshang\proj")
from vnext_h4 import H4_DATA_DIR, MANIFEST_PATH
from vnext_h4_v2 import CONTRACT_VERSION, H4V2_SFT_DIR

S5_FINAL = Path(r"d:\dasanshang\proj\vnext_h4_v2\s5_final")
RL_DIR = S5_FINAL / "rl_followup"
RL_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    s5b_w = S5_FINAL / "models" / "S5_B_gen_pref" / "final" / "adapter_model.safetensors"
    s4_w = H4V2_SFT_DIR / "S4_06b_o3_multigood_w3x_v2" / "final" / "adapter_model.safetensors"
    vg_w = S5_FINAL / "models" / "vg_s5_expanded.pkl"
    bw_p = H4_DATA_DIR / "blocksworld_ood_50.jsonl"

    cfg = {
        "schema_version": "s5_r0_pre_test_freeze_v1",
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "formal_test_touched_yet": False,
        "contract_version": CONTRACT_VERSION,
        "frozen_asset_hashes": {
            "dataset_manifest_h4_v1.json": _sha256(MANIFEST_PATH),
            "blocksworld_ood_50.jsonl": _sha256(bw_p),
            "S5_B_gen_pref_adapter": _sha256(s5b_w),
            "S4_06b_v2_adapter": _sha256(s4_w),
            "VG_S5_expanded_pkl": _sha256(vg_w),
        },
        "formal_test_frozen_roster": [
            "B_Fast",
            "B_Escalate_QTrue",
            "B_Fixed_Verify_Repair",
            "B_Dynamic_Verifier_Rule",
            "S4_06b_v2_Static",
            "S4_06b_v2_Dynamic",
            "VG_S5_expanded_Dynamic",
            "S5_B_gen_pref_Static",
            "S5_B_gen_pref_Dynamic",
        ],
        "formal_test_split_order": ["general_test", "orch_test", "planning_ood", "legacy_test90"],
        "rl_followup_frozen_config": {
            "dir": str(RL_DIR),
            "init_and_reference_checkpoint": str(S5_FINAL / "models" / "S5_B_gen_pref" / "final"),
            "data_source_strictly_train_only": True,
            "zero_test_or_val230_guidance": True,
            "r1_sampling": {
                "target_states": 54,
                "competitive_actions_per_state": "2-3",
                "continuation_policy": "frozen_S5_B_until_terminal",
                "independent_repeats_per_action": 2,
                "optional_3rd_repeat_on_ambiguous_margin": True,
                "distinct_sample_offsets": [401, 402, 403],
                "reward": "pure_pass_v1_actual_selected_candidate_only",
            },
            "r2_r3_r4_matrix": {
                "R0": "frozen_S5_B",
                "R1": "S5_B_pref_cont_on_R1_data_plus_replay",
                "R2": "S5_B_state_level_expected_utility_RL_plus_KL_plus_replay",
                "lr": 5e-6,
                "grad_clip": 1.0,
                "kl_coef_init": 0.02,
                "replay_weight": 0.5,
                "n_opt_steps": 24,
                "batch_states_per_step": 4,
            },
            "r5_early_stop_rule": "Stop and flag collapse if orig18 global bias |b| > 2.0 AND unseen within-domain rank drops below S5_B - 0.10 or valid JSON < 95%.",
            "r6_eval_split": "val230_shared_c0_v2",
        },
    }
    out_p = RL_DIR / "r0_frozen_config.json"
    out_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("[R0] Frozen pre-Test config & hashes saved to", out_p)


if __name__ == "__main__":
    main()
