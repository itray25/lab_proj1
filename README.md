# Beyond the Model: Weak-to-Strong Dynamic Compute Orchestration via Information Flow

> **Core Research Question**: Given a **frozen** strong executor (Worker), can a lightweight **0.6B controller** (`Qwen3-0.6B`) learn to dynamically organize information visibility and reasoning primitives using only public execution state and imperfect programmatic verifiers?

This repository contains the core orchestration runtime, 6-subdomain benchmark & verifier harness, shared-prefix counterfactual data construction, state-conditioned preference supervision (`S5-B`), hybrid value-guided baseline (`VG-S5`), online RL diagnostic experiments, and audited evaluation summaries/figures.

---

## 1. System Overview

Under a frozen Worker $P_\theta(y \mid x)$, different reasoning topologies and information visibility views can be constructed without modifying $\theta$:

$$x_i = I_i(q,\ \text{previous findings},\ \text{evidence}), \qquad y_i \sim P_\theta(y \mid x_i)$$

- **Small Controller (`Qwen3-0.6B`)**: Reads only the public state summary `O3+O2+V1` (candidate summaries, action history, public verifier V1 feedback, remaining steps; **never** hidden tests or ground-truth answers) and emits a JSON action choosing among **6 compute primitives**:
  - `Fork` — independent parallel attempts
  - `Decompose` — problem decomposition written to the shared Artifact Pool
  - `CrossVerify` — diagnostic verification evidence written to the Evidence Pool
  - `Merge` — synthesis of existing candidates and artifacts/evidence
  - `Escalate` — deep-thinking retry with controllable `quarantine` (isolate vs. retain previous draft) and `use_v1` (attach public verification feedback)
  - `Commit` — select candidate and stop early
- **Runtime (`vnext_h4_v2/runtime_v2.py`)**: Enforces action legality, `max_steps=4`, information view construction, and unified deterministic candidate selection (`select_best_h4_cid`).
- **Frozen Worker (`v31/provider.py`)**: Called via DeepSeek API (`thinking=False` / `thinking=True` mapped to `deepseek-chat` / `deepseek-reasoner`, logical name `deepseek-flash` in cache keys), with content-addressed `SHA-256` request caching.

---

## 2. Key Audited Results

### 2.1 Zero-Overlap Formal Test Summary (`n = 520`)

Evaluated across four strictly non-overlapping test splits: **General Test (230)**, **Orchestration Test (150)**, **Planning OOD — Blocksworld (50)**, and **Legacy Clean (90)** (full audited JSON in [`results/formal_test_audited_430_and_520_summary.json`](results/formal_test_audited_430_and_520_summary.json)).

| Method | Formal Pooled (520) | First 3 Splits (430) | Excl. OOD (470) | Planning OOD (50) | Avg Add Worker Calls | Avg Add Worker Tokens | Missed / Reg | vs S4 Dyn (520) | vs Rule (520) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `B_Fast` (Initial $c_0$ only) | 232/520 (44.62%) | 201/430 (46.74%) | 231/470 (49.15%) | 1/50 (2.0%) | 0.00 | 0 | 0 / 0 | 0W/34L (`p<0.0001`) | 0W/51L (`p<0.0001`) |
| `B_Fixed_Verify_Repair` | 271/520 (52.12%) | 236/430 (54.88%) | 263/470 (55.96%) | 8/50 (16.0%) | 1.00 | 3,038 | 2 / 2 | 26W/21L (`p=0.560`) | 7W/19L (`p=0.029`) |
| `B_Escalate_QTrue` | 278/520 (53.46%) | 242/430 (56.28%) | 261/470 (55.53%) | 17/50 (34.0%) | 1.00 | 2,631 | 8 / 8 | 39W/27L (`p=0.175`) | 20W/25L (`p=0.552`) |
| `S4_06b_v2 Dynamic` | 266/520 (51.15%) | 229/430 (53.26%) | 264/470 (56.17%) | 2/50 (4.0%) | 0.98 | 1,927 | 0 / 0 | — | 15W/32L (`p=0.0186`) |
| `S5_B_gen_pref Static` | 277/520 (53.27%) | 240/430 (55.81%) | 266/470 (56.60%) | 11/50 (22.0%) | 0.42 | 1,041 | 0 / 0 | 19W/8L (`p=0.0522`) | 14W/20L (`p=0.392`) |
| `B_Dynamic_Verifier_Rule` | 283/520 (54.42%) | 247/430 (57.44%) | 270/470 (57.45%) | 13/50 (26.0%) | 0.76 | 2,830 | 0 / 0 | 32W/15L (`p=0.0186`) | — |
| `VG_S5_expanded Dynamic` | 295/520 (56.73%) | 259/430 (60.23%) | **280/470 (59.57%)** | 15/50 (30.0%) | 1.05 | 2,788 | **0 / 0** | 38W/9L (`p<0.0001`) | 18W/6L (`p=0.0227`) |
| **`S5_B_gen_pref Dynamic`** | **297/520 (57.12%)** | **259/430 (60.23%)** | 276/470 (58.72%) | **21/50 (42.0%)** | **0.93** | **2,645** | **0 / 0** | **33W/2L (`p<0.0001`)** | **23W/9L (`p=0.0201`)** |

*Notes on metrics & scope*:
- `Avg Add Worker Tokens` counts successful non-$c_0$ Worker calls' `total_tokens` (excluding shared $c_0$ `1,478.3` tokens and local 0.6B Controller inference `928.7` tokens for `S5-B Dynamic`).
- `S5-B` vs `B_Escalate_QTrue`: at roughly matched additional Worker tokens (`2,645` vs `2,631`, `+0.53%`) and slightly fewer Worker calls (`0.93` vs `1.00`), `S5-B` solves `+19` more tasks (`297` vs `278`).
- Task distribution caveat: 8 of the 14 net wins of `S5-B` over `B_Dynamic_Verifier_Rule` come from Planning OOD (`21` vs `13`); excluding OOD, `VG-S5` (`280/470`) slightly edges out `S5-B` (`276/470`) and Rule (`270/470`).

![Formal Test Overview](figures/fig1_formal_test_520_overview.png)
![Compute-Accuracy Tradeoff](figures/fig2_compute_accuracy_pareto_520.png)

### 2.2 Frozen Val230 Ablation & Negative Online RL Findings

Retraining from pretrained `Qwen3-0.6B` weights on the expanded 420-task counterfactual dataset (`360` train + `60` internal val, `seed=42`):
- **Training-objective ablation**: `S5-A` (SFT only) `160/230` → **`S5-B` (`+L_pref`) `168/230`** (`+8` over `S5-A`); `S5-C` (`+Value Head`) `164/230` (`+4` over `S5-A`); `S5-D` (joint) `165/230` (interaction `-7`).
- **Execution-mode ablation**: `S5-B Dynamic` (`168/230`) vs `S5-B Static` (`160/230`) = **`8W / 0L` (`p = 0.0078`)**.
- **Negative online RL results**: Both first-round group-relative policy gradient (`RL_G150`, only `23/150` contrasting groups) and second-round state-level RL from `S5-B` (`3/54` contrasting states) degraded to `162/230` with `97.6%–99.9%` global action bias energy (`Merge → Escalate` collapse).

![Val230 Ablation and RL](figures/fig3_s5_ablation_and_rl_val230.png)
![Subdomains and OOD](figures/fig4_general_test_subdomains_and_ood.png)

---

## 3. Repository Structure

```text
.
├── v31/                                 # DeepSeek API provider, SHA-256 cache, dataset & evaluators
├── vnext_h4/                            # 6-subdomain task loader, public V1 verifiers, 6-primitive base runtime
├── vnext_h4_v2/
│   ├── runtime_v2.py                    # Contract-enforced H4V2Runtime
│   ├── prompt_contract.py               # Public O3+O2+V1 state formatting & worker request builder
│   ├── reward_registry.py               # Fail-closed reward registry (pure_pass_v1)
│   ├── metrics_contract.py              # Strict grading & paired McNemar statistics
│   ├── p10_rl_multiseed_and_g_ablation.py  # First-round online group-relative policy gradient
│   ├── p12_collapse_forensic_probe.py   # Global bias energy & collapse diagnostics
│   ├── state_value_learning/scripts/    # Historical asset audit, offline preference & P6 scripts
│   ├── s5_unified_scale/scripts/        # Block A/B/C counterfactual data expansion scripts
│   └── s5_final/
│       ├── scripts/                     # F0–F6 S5 training (from base), VG-S5, integrity check, T1 formal tests
│       ├── rl_followup/scripts/         # R0–R6 short-horizon state-level RL follow-up
│       └── final_audit/                 # Forensic audit & chart generation scripts
├── results/                             # Frozen audited JSON summaries & research reports
├── figures/                             # 300-DPI evaluation & ablation figures
├── requirements.txt
└── .env.example
```

---

## 4. Quick Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env to set DEEPSEEK_API_KEY=...
```

> **Note on excluded assets**: To keep this repository lightweight and free of secrets or redistributed datasets, `.env`, API response caches (`provider_cache/`), pretrained `Qwen3-0.6B` / LoRA `.safetensors` weights, and raw `.jsonl` episode logs are excluded via `.gitignore`. All core audited summaries and figures are included under `results/` and `figures/`.

---

## 5. Benchmarks & Key References

- **Models**: Qwen3 (`Qwen3-0.6B`, arXiv:2505.09388); DeepSeek API (`deepseek-chat` / `deepseek-reasoner`).
- **Benchmarks**: LiveCodeBench (arXiv:2403.07974), DebugBench (ACL 2024 Findings, arXiv:2401.04621), Omni-MATH (ICLR 2025, arXiv:2410.07985), MuSiQue (TACL 2022), DROP (NAACL 2019), ZebraLogic (ICML 2025, arXiv:2502.01100), PlanBench / Blocksworld (NeurIPS 2023, arXiv:2206.10498).
- **Related Methods**: LoRA (ICLR 2022), QLoRA (NeurIPS 2023), DPO (NeurIPS 2023), RLOO (ACL 2024), Test-Time Compute Scaling (ICLR 2025, arXiv:2408.03314), ToolOrchestra (arXiv:2511.21689), SCoRe (ICLR 2025, arXiv:2409.12917).
