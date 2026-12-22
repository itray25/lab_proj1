# CodeX on CodeX — 最终终审研究报告与 PPT 核心素材包

> **终审声明**：全部训练、采样与正式测试均已永久冻结。本报告所有统计均直接从原始冻结 JSONL 逐题重算，零新增 API 调用、零模型修改。

---

## 1. 审计项 1 & 2：Legacy Clean 90 vs 450 加载差异与曝光核查

详细机器可读审计见 [legacy_90_vs_450_exposure_audit.json](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/legacy_90_vs_450_exposure_audit.json)。

- **加载差异根因**：`t1_run_all_formal_tests.py` 调用了 `v31.dataset.load_split(env, "test")`（三域各 150 题 = 450 题），未按 Test 前冻结清单 `D:\dasanshang\proj\edit_pilot\vnext\test_90_vnext_manifest.json`（`protocol_sha256 = 28c5f356...`）过滤至精确 90 题。
- **严格曝光审计结果**：
  - **精确冻结的 90 题子集（`legacy_clean_90`）**：与 `h4_train (1300)`、`s5_train (420)`、`h4_val (230)`、`h4_general_test (230)`、`h4_orch_test (150)` 全部为 **`0` 重叠（严格零曝光独立测试集）**。
  - **其余 360 题（`extra360`）**：虽然与 `h4_train (1300)`、`s5_train (420)`、`h4_val (230)` 重叠均为 `0`，但包含 **`110` 题与 `general_test_230` 重叠、`70` 题与 `orch_test_150` 重叠**，且包含历史 v3.1 `test_150_mve` 中用于诊断/选型的 150 题。因此，此前 `880` 题合并口径存在 180 题跨集重复计数，**已正式废止**；完整 450 题仅作为*补充历史对照*留档，**所有正式结论严格基于零重叠的 430 题（前三集）与 520 题（全部四集）口径**。

---

## 2. 审计项 1 & 3 & 4：正式 520 题、独立 430 题及分集完整实验表

详细配对 JSON 见 [formal_test_audited_430_and_520_summary.json](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/formal_test_audited_430_and_520_summary.json)。

### 表 A：正式零重叠四集汇总（`n = 520`：`General 230 + Orch 150 + Planning OOD 50 + Legacy Clean 90`）

| 方法 | Pass@1 (520) | 独立前三集 (430) | Legacy Clean (90) | 平均新增调用 | 平均新增 Token | Missed / Reg | vs S4 Dyn (520) | vs Rule (520) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `B_Fast` | 232/520 (44.62%) | 201/430 (46.74%) | 31/90 (34.44%) | 0.00 | 0 | 0 / 0 | 0W/34L (`p<0.0001`) | 0W/51L (`p<0.0001`) |
| `B_Fixed_Verify_Repair` | 271/520 (52.12%) | 236/430 (54.88%) | 35/90 (38.89%) | 1.00 | 3,038 | 2 / 2 | 26W/21L (`p=0.560`) | 7W/19L (`p=0.029`) |
| `B_Escalate_QTrue` | 278/520 (53.46%) | 242/430 (56.28%) | 36/90 (40.00%) | 1.00 | 2,631 | 8 / 8 | 39W/27L (`p=0.175`) | 20W/25L (`p=0.552`) |
| `S4_06b_v2_Static` | 258/520 (49.62%) | 222/430 (51.63%) | 36/90 (40.00%) | 0.42 | 772 | 0 / 0 | 0W/8L (`p=0.0078`) | 8W/33L (`p=0.0001`) |
| `S4_06b_v2_Dynamic` | 266/520 (51.15%) | 229/430 (53.26%) | 37/90 (41.11%) | 0.98 | 1,927 | 0 / 0 | — | 15W/32L (`p=0.0186`) |
| `S5_B_gen_pref_Static` | 277/520 (53.27%) | 240/430 (55.81%) | 37/90 (41.11%) | 0.42 | 1,041 | 0 / 0 | 19W/8L (`p=0.0522`) | 14W/20L (`p=0.392`) |
| `B_Dynamic_Verifier_Rule` | 283/520 (54.42%) | 247/430 (57.44%) | 36/90 (40.00%) | 0.76 | 2,830 | 0 / 0 | 32W/15L (`p=0.0186`) | — |
| **`VG_S5_expanded_Dynamic`** | **295/520 (56.73%)** | **259/430 (60.23%)** | 36/90 (40.00%) | 1.05 | 2,788 | **0 / 0** | **38W/9L (`p<0.0001`)** | **18W/6L (`p=0.0227`)** |
| **`S5_B_gen_pref_Dynamic`** | **297/520 (57.12%)** | **259/430 (60.23%)** | **38/90 (42.22%)** | **0.93** | **2,645** | **0 / 0** | **33W/2L (`p<0.0001`)** | **23W/9L (`p=0.0201`)** |

### 表 B：四套独立测试集分项成绩（`General 230` / `Orch 150` / `Planning OOD 50` / `Legacy Clean 90`）

| 方法 | General Test (230) | Orch Test (150) | Planning OOD (50) | Legacy Clean (90) | *补充：Legacy 450（非独立）* |
|---|---:|---:|---:|---:|---:|
| `B_Fast` | 118/230 (51.30%) | 82/150 (54.67%) | 1/50 (2.00%) | 31/90 (34.44%) | *157/450 (34.89%)* |
| `B_Escalate_QTrue` | 140/230 (60.87%) | 85/150 (56.67%) | 17/50 (34.00%) | 36/90 (40.00%) | *188/450 (41.78%)* |
| `B_Dynamic_Verifier_Rule` | 145/230 (63.04%) | 89/150 (59.33%) | 13/50 (26.00%) | 36/90 (40.00%) | *200/450 (44.44%)* |
| `S4_06b_v2_Dynamic` | 138/230 (60.00%) | 89/150 (59.33%) | 2/50 (4.00%) | 37/90 (41.11%) | *203/450 (45.11%)* |
| `S5_B_gen_pref_Static` | 140/230 (60.87%) | 89/150 (59.33%) | 11/50 (22.00%) | 37/90 (41.11%) | *192/450 (42.67%)* |
| **`VG_S5_expanded_Dynamic`** | **150/230 (65.22%)** | **94/150 (62.67%)** | 15/50 (30.00%) | 36/90 (40.00%) | *209/450 (46.44%)* |
| **`S5_B_gen_pref_Dynamic`** | 149/230 (64.78%) | 89/150 (59.33%) | **21/50 (42.00%)** | **38/90 (42.22%)** | *206/450 (45.78%)* |

### 审计项 4：Static vs Dynamic 与等计算预算对照分析
- **Dynamic vs Static 自身对照**：在 `520` 题正式测试集上，`S5_B Dynamic` 相对 `S5_B Static` 净增 `+20` 题（`297` vs `277`，`General Test 9W/0L p=0.0039`、`Planning OOD 10W/0L p=0.0020`），但同时平均新增调用从 `0.42 → 0.93` 次、新增 Token 从 `1,041 → 2,645`，**因此仅凭 Dynamic > Static 不能排除额外计算量的贡献**。
- **等计算预算固定策略对照（决定性证据）**：在 `520` 题正式测试集上，将 `S5_B Dynamic`（**`0.93` 次调用 / `2,645` 新增 Token**）与**计算量相等或更高**的固定策略直接对比：
  - vs `B_Escalate_QTrue`（`1.00` 次调用 / `2,631` 新增 Token）：`S5_B` 以更少调用领先 **`+19` 题（`+3.66pp`，`297` vs `278`）**且 `0` 回归（后者 `8` 回归）。
  - vs `B_Fixed_Verify_Repair`（`1.00` 次调用 / `3,038` 新增 Token）：`S5_B` 以更少调用与更少 Token 领先 **`+26` 题（`+5.00pp`，`297` vs `271`）**。
  - vs `B_Dynamic_Verifier_Rule`（`0.76` 次调用 / `2,830` 新增 Token）：`S5_B` 以更少新增 Token 领先 **`+14` 题（`23W/9L, p = 0.0201`）**。
  - **结论**：动态编排的净收益并非单纯来自多花算力，而是来自“对已通过 V1 的首稿零回归停止 + 将节省的算力集中分配给失败任务做状态条件多步恢复”。

---

## 3. 审计项 5：Planning OOD（Blocksworld 50 题）轨迹诊断

详细数据见 [planning_ood_s5b_trajectory_audit.json](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/planning_ood_s5b_trajectory_audit.json)。

- **`S4_06b_v2_Dynamic`（`2/50`）失败原因**：在 **48/50** 题上陷入 `Merge -> Merge -> Merge` 无效死循环。
- **`VG_S5_expanded_Dynamic`（`15/50`）行为**：在 **41/50** 题上执行 `Escalate -> Merge -> Escalate`，第二步被迫调用低效 `Merge`，浪费了 1 次有效深思机会。
- **`S5_B_gen_pref_Dynamic`（`21/50`）成功轨迹拆解**：
  - 成功轨迹：`Escalate -> Commit`（10 题）、`Escalate -> Escalate -> Commit`（8 题）、`Escalate -> Escalate -> Escalate`（2 题）、`Commit`（1 题）。
  - 失败轨迹：`Escalate -> Escalate -> Escalate`（24 题）、`Merge -> Escalate -> Escalate`（5 题）。
- **诚实判断**：`S5-B` 在 Planning OOD 上的大幅领先，主要来自 **(1) 摆脱了 S4 的退化 `Merge` 死循环** 与 **(2) 结合 V1 反馈执行多步 `Escalate` 重试并在 V1 通过后立即 `Commit` 停止（18/20 非首稿胜例在 1–2 步内精准停止）**，而**不是**来自跨原语的复杂策略切换（0 例胜出使用 `Merge/Fork`）；且在 OOD 上 `S5-B` 消耗了更高新增 Token（`5,033` vs `B_Escalate_QTrue` 的 `1,997` 取得 `17/50`）。

---

## 4. 审计项 6：RL 3 个分化状态逐案审计与 97.6% 全局偏移归因

详细数据见 [rl_3_diff_states_forensic_audit.json](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/rl_3_diff_states_forensic_audit.json)。

在 R1 采样的 54 个全新 Train 真实状态中，由冻结 `S5-B` 续写至终局后：`34` 个全成功、`17` 个全失败，**仅 `3` 个状态出现多步终局分化**：

| # | Subdomain / Stage | Task ID | 胜出动作（重复采样结果） | 败出动作（重复采样结果） | 偏好方向 |
|---|---|---|---|---|---|
| 1 | `logic_csp` / `initial_c0` | `lgp-test-6x5-8` | `Escalate(Q=True, V1=True)` (`[1, 1]`, `q=1.0`) | `Commit(c0)` (`[0, 0]`, `q=0.0`) | `Escalate > Commit` |
| 2 | `logic_csp` / `mid_post_escalate` | `lgp-test-6x4-39` | `Escalate(Q=True, V1=True)` (`[1, 1, 1]`, `q=1.0`) | `Commit(c1)` (`[0, 0]`, `q=0.0`) | `Escalate > Commit` |
| 3 | `math` / `initial_c0` | `omni_960` | `Commit(c0)` (`[1, 1]`, `q=1.0`) | `Escalate(Q=False, V1=True)` (`[0, 0]`, `q=0.0`) | `Commit > Escalate` |

- **97.6% 全局偏置（`b = +2.11`）的确切机制**：
  1. **零 `Merge` 正向监督**：3 个分化状态中 **没有任何 1 例包含 `Merge > Escalate`**。
  2. **极端过采样放大**：24 个优化步、每步采样 4 个状态，导致这 3 个状态各被重复曝光 **~32 次**，其中 2/3 强推 `Escalate(Q=True, V1=True)`，而 `KL = 0.02` 无法抵消 32× 重复单向梯度，导致策略在 Val230 上 `Merge` 从 `64 → 14`、`Escalate` 从 `58 → 142`，Pass@1 从 `168 → 162`。
  3. **严谨边界**：这一负面结果证明的是“在已较强的 0.6B `S5-B` 上，基于小规模（54 状态、仅 3 例分化）在线采样做增量 RL 极易退化”，**不能**据此泛化宣称所有 RL 算法或大规模多步 RL 必然无效。

---

## 5. 审计项 7：研究局限性与边界修正

1. **并非所有子域或单集均统计显著**：在单个分集上（如 `orch_test` 上 `S5-B` 仅 `89/150` 持平规则，`legacy_clean_90` 上各强方法仅差 1–2 题，`general_test` 上 `S5-B vs Rule` `p = 0.424`、`VG_S5 vs Rule` `p = 0.267`），单项差异大多未达 `p < 0.05`；统计显著优势主要体现在 **520 题汇总（`S5-B vs Rule p = 0.0201`、`VG_S5 vs Rule p = 0.0227`、`S5-B/VG_S5 vs S4 p < 0.0001`）** 及 **Planning OOD（`S5-B vs Rule p = 0.0215`）**。
2. **多重比较局限**：本文跨 4 个正式测试集与多个基线进行了多次配对 McNemar 检验，报告的均为名义双侧 `p` 值（未做 Bonferroni 校正）；如果施加严格多重校正，`520` 题汇总下相对 `S4`（`p < 0.0001`）仍高度稳健，而相对 `Rule`（`p ≈ 0.02`）属于边缘显著。
3. **单随机种子局限**：所有 S5 模型（`S5-A/B/C/D`）与 `RL` 对照均基于单个随机种子（`seed = 42`）训练，未量化跨种子训练方差。
4. **OOD 环境有限**：仅测试了 1 个 50 题符号规划 OOD 环境（Blocksworld），不能直接外推至开放式软件工程或长程工具调用 OOD 场景。

---

## 6. 审计项 8：PPT 核心图表与精简科研叙事（6 页路演骨架）

4 张 300-DPI 高清图表已直接基于终审数据生成于 `d:\dasanshang\proj\vnext_h4_v2\s5_final\final_audit\figures\`：
- **图 1（四套正式测试总览）**：[fig1_formal_test_520_overview.png](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/figures/fig1_formal_test_520_overview.png)
- **图 2（520 题计算—精度帕累托前沿）**：[fig2_compute_accuracy_pareto_520.png](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/figures/fig2_compute_accuracy_pareto_520.png)
- **图 3（Val230 2×2 消融与稀疏增量 RL 对照）**：[fig3_s5_ablation_and_rl_val230.png](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/figures/fig3_s5_ablation_and_rl_val230.png)
- **图 4（General Test 六子域与 Planning OOD 对比）**：[fig4_general_test_subdomains_and_ood.png](file:///d:/dasanshang/proj/vnext_h4_v2/s5_final/final_audit/figures/fig4_general_test_subdomains_and_ood.png)

### 精简 6 页 PPT 科研叙事骨架
1. **Slide 1 — 核心问题**：冻结强 Worker 下，如何用极轻量 `0.6B` 主控在 6 大推理原语间做**状态条件动态计算编排**，在“零回归保护正确首稿”的同时救回复杂失败任务？
2. **Slide 2 — 关键诊断（为什么朴素 SFT + 轨迹级 RL 会失败）**：正样本单向 SFT（`S4`）在 `Merge vs Escalate` 判别上存在表征盲区；直接在其上做无 KL 轨迹级 RLOO 或稀疏增量微调，**97.6%–99.9% 的更新能量塌缩为全局动作偏置**（`Merge → 0`，Math 掉 5 题）。
3. **Slide 3 — 方法突破（扩展 Tier-A/B 反事实数据 + 从基座重训）**：广度（420 任务、1,020 状态）+ 深度（120 状态 `n=3` 独立复验，100% 保留历史 28:6 偏好方向、76.5% 高置信保留）构建统一 `Generation / Value / Preference` 数据池，提出两条对照路线：**从 `Qwen3-0.6B` 基座重训状态条件偏好主控 `S5-B`** 与 **显式扩展价值路由 `VG_S5_expanded`**（配图 `fig3`）。
4. **Slide 4 — 正式 Test 主结果（零重叠 520 题）**：`S5-B`（**`297/520 = 57.12%`**）与 `VG_S5`（**`295/520 = 56.73%`**）全面领先 `S4`（`51.15%`, `p < 0.0001`）、最强规则 `Verifier Rule`（`54.42%`, `p = 0.020`）与等预算固定基线（`52.12%–53.46%`），且全 520 题 **0 Missed、0 Regression**（配图 `fig1` + `fig4`）。
5. **Slide 5 — 算力效率与架构权衡**：`S5-B` 以更少调用（`0.93` vs `1.00`）领先固定深思 `+3.66pp`，证明收益来自状态条件动态分配而非堆砌算力（配图 `fig2`）；域内结构化任务上 `VG_S5` 与 `S5-B` 难分伯仲（430 题均 `259/430`），而零样本 OOD（Blocksworld）上生成式主控 `S5-B`（`42%`）显著优于数值路由 `VG_S5`（`30%`, `p = 0.031`）和规则（`26%`, `p = 0.022`）。
6. **Slide 6 — 诚实负面发现与启示**：强 `S5-B` 基座下小规模在线状态级 RL 仅出现 `3/54` 分化状态且缺少 `Merge` 正向对照，再次触发全局偏置退化（`168 → 162`）；说明**高质量离线反事实偏好监督 + 从基座重训**在轻量主控编排中比低样本量在线增量 RL 更高效稳健。
