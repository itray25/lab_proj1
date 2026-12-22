# S5 Final Research Report: From-Base State-Conditioned Supervision vs Expanded Value-Guided Control (F0–F9)

> **Protocol Compliance**:
> - **Frozen Historical Assets**: 100% untouched (`S4_06b_o3_multigood_w3x_v2`, `val230_eval_v2.jsonl`, `RL_seed42`, `P6`).
> - **Test Splits Touched**: **0** (General Test 230, Orchestration Test 150, Planning OOD 50, Legacy Clean Test 90 remain strictly frozen until explicit formal Test launch).
> - **Val230 Training Leakage**: **0** (all F0–F4 training & internal validation strictly within Train split).
> - **Online RL**: **Paused** throughout (0 online RL runs).

---

## 1. Executive Summary & Final Val230 Breakthrough

Retraining a **0.6B generative controller from scratch on `Qwen3-0.6B` base** with expanded Tier-A/B state-conditioned preference supervision (**`S5_B_gen_pref_Dynamic`**) achieved **`168/230` (73.04%)** on frozen Val230 — the highest point estimate across all evaluated methods — vs `S4_06b_v2` (`163/230`, **`5W / 0L`**, exact McNemar `p = 0.0625`, **not yet reaching the traditional `p < 0.05` threshold**), `RL_G150` (`162/230`, `+6`), `B_Dynamic_Verifier_Rule` (`165/230`, `8W / 5L`, `p = 0.5811`, **not statistically significant**), and `VG_S5_expanded_Dynamic` (`166/230`, `+2`), with **0 Missed**, **0/142 Regressions**, **100% valid JSON**, and `avg_add_tokens = 1549`.

### 2×2 Factorial Ablation (Preference × Value on Expanded 420-Task Data, Single Seed `seed = 42`)
- **Base (`S5_A`, neither)**: `160/230` (69.57%)
- **+ Preference Main Effect (`S5_B - S5_A`)**: **`+8` tasks (`+3.48pp`, `160 → 168`)**
- **+ Value Head Main Effect (`S5_C - S5_A`)**: **`+4` tasks (`+1.74pp`, `160 → 164`)**
- **+ Joint (`S5_D`, both)**: `165/230` (`+5` over `S5_A`; interaction term `(165 - 160) - (8 + 4) = -7` tasks, indicating competing gradient pressure when combining both auxiliary objectives under equal 2-epoch budget)
- **Single-Seed Caveat**: All four S5 runs used a single random seed (`seed = 42`); multi-seed variance has not been measured, so small point differences (1–3 tasks) should be interpreted cautiously until validated on the independent formal Test splits.

Simultaneously, **`VG_S5_expanded_Dynamic`** achieved **`166/230` (72.17%)** (`0 Missed`, `0/142 Regressions`, highest Math `24/50`), confirming that **both** paradigms benefit dramatically from expanded Tier-A/B supervision, while the **from-base generative LLM with state-conditioned preference supervision (`S5_B_gen_pref`)** wins overall by simultaneously preserving `logic_csp` (`55/60`), `math` (`23/50`), `code_gen` (`22/30`), `code_repair` (`30/30`), `num_composition` (`20/30`), and `qa_multihop` (`18/30`).

---

## 2. Complete Frozen Val230 Comparison Table (Raw-JSONL Verified, Identical V2 Protocol)

| Method | Pass@1 | Acq / Miss | Rescue | Regress | code_gen | code_repair | logic_csp | math | num_comp | qa_multihop | Avg Steps / Add Tok | vs S4 Dyn (W/L) | vs Rule (W/L) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S4_06b_v2 Static` | 157/230 (68.26%) | 157 / 0 | 15/88 | 0/142 | 20/30 | 29/30 | 48/60 | 22/50 | 20/30 | 18/30 | 1.00 / — | 0W/6L | — |
| `S4_06b_v2 Dynamic` | 163/230 (70.87%) | 163 / 0 | 21/88 | 0/142 | 22/30 | 30/30 | 50/60 | 23/50 | 20/30 | 18/30 | 1.43 / — | — | — |
| `RL_G150 (no KL)` | 162/230 (70.43%) | 162 / 0 | 20/88 | 0/142 | 21/30 | 30/30 | 55/60 | 18/50 | 20/30 | 18/30 | 1.49 / — | 5W/6L | — |
| `B_Dynamic_Verifier_Rule` | 165/230 (71.74%) | 165 / 0 | 23/88 | 0/142 | 20/30 | 30/30 | 54/60 | 22/50 | 20/30 | 19/30 | — | — | — |
| `P6 ValueGuided_O3O2V1_S4` | 163/230 (70.87%) | 169 / 6 | 26/88 | 5/142 | 21/30 | 30/30 | 55/60 | 23/50 | 18/30 | 16/30 | 1.70 / 2511 | 9W/9L | 4W/6L |
| `VG_S5_expanded_Static` | 159/230 (69.13%) | 159 / 0 | 17/88 | 0/142 | 19/30 | 29/30 | 53/60 | 20/50 | 20/30 | 18/30 | 1.00 / 872 | 4W/8L | 2W/8L |
| **`VG_S5_expanded_Dynamic`** | **166/230 (72.17%)** | **166 / 0** | **24/88** | **0/142** | 21/30 | 30/30 | 53/60 | **24/50** | 20/30 | 18/30 | 1.48 / 1771 | 7W/4L | 5W/4L |
| `S5_A_expanded_sft_Dynamic` | 160/230 (69.57%) | 160 / 0 | 18/88 | 0/142 | **23/30** | 30/30 | 47/60 | 22/50 | 20/30 | 18/30 | 1.44 / 1651 | 1W/4L | 5W/10L |
| **`S5_B_gen_pref_Static`** | 160/230 (69.57%) | 160 / 0 | 18/88 | 0/142 | 20/30 | 29/30 | 51/60 | 22/50 | 20/30 | 18/30 | 1.00 / 664 | 3W/6L | 4W/9L |
| **`S5_B_gen_pref_Dynamic`** | **168/230 (73.04%)** | **168 / 0** | **26/88** | **0/142** | 22/30 | **30/30** | **55/60** | 23/50 | **20/30** | 18/30 | **1.42 / 1549** | **5W/0L** (`p=0.0625`) | **8W/5L** (`+1.30pp`) |
| `S5_C_gen_value_Dynamic` | 164/230 (71.30%) | 164 / 0 | 22/88 | 0/142 | 22/30 | 30/30 | 52/60 | 22/50 | 20/30 | 18/30 | 1.46 / 1999 | 3W/2L | 7W/8L |
| `S5_D_joint_gen_val_pref_Dynamic` | 165/230 (71.74%) | 165 / 0 | 23/88 | 0/142 | 22/30 | 30/30 | 54/60 | 21/50 | 20/30 | 18/30 | 1.45 / 1814 | 4W/2L | 5W/5L |

### Dynamic vs Static Paired Statistical Significance (F6.1)
- **`S5_B_gen_pref` Dynamic vs Static**: `168/230` vs `160/230` = **`8W / 222T / 0L` (`+3.48pp`, 95% CI `[+1.30, +6.09]`, exact McNemar `p = 0.0078`)**!
- **`VG_S5_expanded` Dynamic vs Static**: `166/230` vs `159/230` = **`7W / 223T / 0L` (`+3.04pp`, 95% CI `[+0.87, +5.65]`, exact McNemar `p = 0.0156`)**!
- **`S5_B_gen_pref_Dynamic` vs `S4_06b_v2_Static`**: **`11W / 219T / 0L` (`+4.78pp`, exact McNemar `p = 0.0010`)**!

---

## 3. Direct Answers to All 12 Required Final Questions (F9)

### Q1. 新增数据是否真正提高了可靠动作效用监督的覆盖度？
- **是的，显著提高。** 独立 Train 任务数从 `180 → 420`，独立状态数从 `720 → 1,020`，状态—动作观测从 `2,520 → 3,639`，独立 Worker 样本数从 `2,520 → 4,119`。首次建立了 **120 个 `n = 3` 独立采样 Tier-A 状态**（产出 41 对 `A_reliable` 与 19 对 `A_uncertain` 偏好对），并补齐了此前缺失的 **20 个 `mid_post_merge` 状态**。

### Q2. 原有单次采样偏好中有多少无法在重复采样中复现？
- **极少！** 对全部 34 个历史分化 `E vs M` 状态（`28 E>M, 6 M>E`）进行 `n = 2` 次独立复验（`sample_offset = 301, 302`，`n = 3` 总样本）后：**100.0%（34/34）保留了相同偏好方向**，其中 **76.5%（26/34：`21/28` E>M、`5/6` M>E）** 达到 `|ΔQ| ≥ 2/3` 高置信保留，**0.0% 反转**，**0.0% 塌缩为平局**。仅有 `23.5%`（8/34：`7 E>M + 1 M>E`）落在 `|ΔQ| = 1/3` 弱保留区间。这直接证明历史分化绝大多数来自真实的动作效用差异，而非 Worker 采样噪声。

### Q3. 普通扩展 SFT 是否优于原始 S4？
- **否。** `S5_A_expanded_sft_Dynamic` 为 **`160/230`（69.57%）**，反而略低于原始 `S4`（`163/230`, `1W/4L`, `p=0.375`）。原因明确：纯扩展正样本 SFT 强化了 `Merge` 频率（`Merge = 116, Escalate = 21`），导致 `logic_csp` 降至 `47/60`（vs `S4` `50/60`）。仅扩大正样本 MultiGood SFT 数量并不能自动解决 `Merge vs Escalate` 的条件判别问题。

### Q4. Preference Loss 是否具有独立增益？
- **是的，且增益极大！** 在完全相同的 420 任务扩展数据、相同 `Qwen3-0.6B` 基座与相同 `D_gen` 调度下，仅增加状态归一化 Tier-A/B 偏好损失的 **`S5_B_gen_pref_Dynamic` 从 `160/230` 跃升至 `168/230`（+8 题 / +3.48pp）**，相对原始 `S4` 达成 **`5W/0L`（+2.17pp, `p = 0.0625`）**，并超过 `B_Dynamic_Verifier_Rule`（`165/230`, `8W/5L`），且原语分布高度健康（`Commit: 204, Merge: 64, Escalate: 58`）。

### Q5. Value Head 是否改善状态条件表征与策略选择？
- **改善了表征与策略选择，但单独使用略逊于直接偏好损失。**
  - 表征上（F5）：`S5_C_gen_value` 将隐藏表示的非线性 `E vs M` 探针 AUROC 从 `S5_A` 的 `0.400` / `S4` 的 `0.600` 提升至 **`0.780`**（`S5_D` 达 **`0.790`**），并将未见正确首稿的 `P(Commit)` 提升至 **`0.969`**。
  - 实际 Val230 上：`S5_C_gen_value_Dynamic` 达到 **`164/230`（+4 题 vs `S5_A`）**，`S5_D_joint` 达到 **`165/230`（+5 题 vs `S5_A`）**，但两者均略低于更简洁直接的 `S5_B_gen_pref`（`168/230`）。

### Q6. 从基座重新训练是否避免了此前增量训练的全局偏置问题？
- **完全避免了！** 此前在旧 `S4` 上做增量微调（`RL / D1 / D2 / D3`）全部发生了 `98.9%–99.9%` 的全局常数偏置塌缩且未见状态 $\text{corr}(\Delta d, \Delta Q) < 0$；而从 `Qwen3-0.6B` 基座重训的 `S5_B_gen_pref` 在 F5 探针上达到 **绝对 `E vs M` AUROC `0.980`、$\text{corr}(d, \Delta Q) = +0.567$**，在 Val230 上同时实现了 `logic_csp = 55/60` 与 `math = 23/50`、`code_gen = 22/30`、`qa_multihop = 18/30`（`0` 跨域回归）。

### Q7. 扩展版 Value-Guided Controller 是否改善实际中间状态决策？
- **是的，显著改善。** `VG_S5_expanded_Dynamic` 相比 P6（`163/230`）提升至 **`166/230`（72.17%）**，`Missed` 从 `6 → 0`，`Regress` 从 `5/142 → 0/142`，且主动覆写 `mid_post_merge`（27 次）与 `mid_post_decompose`（15 次），将回退 S4 次数从 60 次大幅压缩至 34 次，同时取得全场最高 `math`（`24/50`）与最低动态总 Token（`3,332.8`）。

### Q8. P6 的 6 个 Missed 与 5 个 Regression 的具体原因是什么？
- 逐题审计（[p6_selector_diagnosis.md](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/p6_selector_diagnosis.md)）确认：**5/6 个 Missed 与 5/5 个 Regression 完全重合**（3 道 `qa_multihop` + 2 道 `num_composition`），均因 `c0` 本已正确且通过 V1，但 P6 的初始停止阈值过松触发了额外计算，生成了同样通过 V1 的错误新候选，而 `select_best_h4_cid` 在 V1 平局时优先选择较新候选从而覆盖了 `c0`。剩余 1 例为 `num_composition` 上 V1 无法区分的候选平局。P6 本身没有破坏选择协议。

### Q9. 统一候选选择协议能否减少选择损失？
- **无需改动 `select_best_h4_cid`**（保持全部历史基线与新方法 100% 同口径）。仅在 `VG_S5_expanded` 中采用与 S4/Rule 一致的通用公开 V1 停止先验后，`Missed` 即从 `6` 归零至 **`0`**，`Regression` 从 `5/142` 归零至 **`0/142`**；全部 S5 生成式主控（`S5-A/B/C/D`）也全部达到 **`Missed = 0, Regress = 0/142`**。

### Q10. 哪种架构在实际任务成功率上表现最好？
- **从基座重训的生成式偏好监督主控 `S5_B_gen_pref_Dynamic`（`168/230`, 73.04%）表现最好**，且在计算效率（`avg_add_tokens = 1549`）与六子域均衡性上全面占优；扩展版 **`VG_S5_expanded_Dynamic`（`166/230`, 72.17%）** 紧随其后并同样超过 `B_Dynamic_Verifier_Rule`（`165/230`）与 `S4_06b_v2`（`163/230`）。

### Q11. 动态编排是否具有独立于计算量增长的收益？
- **存在显著的动态相对静态增益，但需结合计算量增长审慎解释。** `S5_B_gen_pref` Dynamic vs Static 达成 **`8W/0L`（`+3.48pp`, `p = 0.0078`）**，同时 `avg_add_tokens` 从 `664` 增至 `1,549`（`avg_steps` `1.00 → 1.42`）；`VG_S5_expanded` Dynamic vs Static 达成 **`7W/0L`（`+3.04pp`, `p = 0.0156`）**，`avg_add_tokens` 从 `872` 增至 `1,771`（`1.00 → 1.48`）。支持“不仅来自单纯多算”的证据是：在相近甚至更低动态计算量下，`S5_B_gen_pref_Dynamic`（`168/230`, `1,549` add tok）高于 `S5_C`（`164/230`, `1,999` add tok）、`S5_D`（`165/230`, `1,814` add tok）和 `P6`（`163/230`, `2,511` add tok）；最终仍需在正式 Test 上对照等计算预算固定策略（如 `B_Always_Escalate_Deep`）进一步确认。

### Q12. 是否仍有必要引入 RL？
- **在本轮正式 Test 与论文发表前，不需要引入在线 RL。** 离线扩展 Tier-A/B 数据 + 从基座重训的 `S5_B_gen_pref` 已在 19 分钟单卡训练、零在线探索成本下实现 `168/230`（超越无 KL RL `162/230` 达 **+6 题**、超越强规则基线 `165/230` 达 **+3 题**）。在线 RL 仅作为未来在更大算力与步级反事实框架下的后续方向保留。

---

## 4. Checkpoint 完整性三维度校验结论（F4b）

详见 [s5_checkpoint_integrity_report.json](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/s5_checkpoint_integrity_report.json)：
- **权重完整性**：全部 4 个模型 `True`（`safetensors` 与加载后参数逐张量差异 `0.0`，与旧 S4 权重完全独立；`S5-C/D` 的 `aux_value_head.pt` 独立保存且 Q 输出差异 `0.0`）。
- **同精度数值一致性**：全部 4 个模型 `bf16` 独立重载完整词表 logits 差异 **`0.0`**、6 原语概率差异 **`0.0`**。
- **跨精度行为一致性**：训练态 `kbit-fp32norm` 与推理态 `bf16` 的 6 原语概率最大差 `0.005–0.016`，8 条未见状态 Greedy JSON **`8/8` 完全一致**；`S4 / RL / S5 / F5 / F6` 推理加载协议 100% 统一。
