# Short-Horizon State-Level RL Follow-up Report (R0–R6)

- **Init & Reference**: Frozen `S5_B_gen_pref` (Val230 `168/230`, 73.04%).
- **R1 Counterfactual Rollouts (Train ONLY, 0 Test/Val230)**: `54` shared-prefix states (`3` differentiated under multi-step frozen `S5_B` continuation).
- **R5 Probe Diagnostics vs Frozen S5-B**:
```json
{
  "R1_pref": {
    "orig18_mean_delta_d_vs_S5_B": 0.7866,
    "orig18_std_delta_d": 0.385,
    "orig18_global_const_energy": 0.8067,
    "early_stop_triggered": false
  },
  "R2_rl": {
    "orig18_mean_delta_d_vs_S5_B": 2.1072,
    "orig18_std_delta_d": 0.3299,
    "orig18_global_const_energy": 0.9761,
    "early_stop_triggered": true
  }
}
```
- **R6 Val230 Results vs Frozen S5-B (`168/230`)**:
```json
{
  "R1_S5_B_pref_cont": {
    "det_frac": "165/230",
    "det_pass_rate": 0.7174,
    "missed": 0,
    "reg": "0/142",
    "vs_S5_B": {
      "n": 230,
      "wins": 1,
      "ties": 225,
      "losses": 4,
      "net_diff_pp": -1.3,
      "ci95_pp": [
        -3.04,
        0.43
      ],
      "mcnemar_exact_two_sided_p": 0.375
    },
    "ops": {
      "Commit": 192,
      "Merge": 31,
      "Escalate": 115
    }
  },
  "R2_S5_B_state_rl": {
    "det_frac": "162/230",
    "det_pass_rate": 0.7043,
    "missed": 0,
    "reg": "0/142",
    "vs_S5_B": {
      "n": 230,
      "wins": 1,
      "ties": 222,
      "losses": 7,
      "net_diff_pp": -2.61,
      "ci95_pp": [
        -4.78,
        -0.43
      ],
      "mcnemar_exact_two_sided_p": 0.0703
    },
    "ops": {
      "Commit": 186,
      "Merge": 14,
      "Escalate": 142
    }
  }
}
```
