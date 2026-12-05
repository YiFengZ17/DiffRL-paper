# Progress — generative-diffusion-rl-20261203

> 恢复入口文件。上半部分是**当前状态**，每轮覆盖更新；下半部分是**按时间排序的历史日志**（2026-12-05 整理：合并了重复的 API 重试记录，修正了 attempt 7/8/9 的顺序；原始逐条文本保留在 git 历史 `3c40511:progress.md` 中）。附加式科学发现记录在 `findings.md`。

## 当前状态（2026-12-05）

| 项 | 状态 |
|---|---|
| 阶段 | 05 查新：dossier 已完成，**等待新开 Kimi 会话给出结论**。06 实验计划已有 **DRAFT**；07 有预审批代码脚手架 |
| Active idea | 未锁定。生产方预评估建议：C5（DPAD）作为主线，C10 只作为评估协议，C7 需重构（发现机制缺陷） |
| 队列 / 实验 ID | `[]` / 无；GPU 小时 **0**；未运行任何训练 |
| 本轮生产模型 | Claude Code 会话（Anthropic 模型族），**不是**分配的 Kimi 3.1 Pro / DeepSeek Flash，偏离已记录在 `findings.md` |
| 独立评审 | 本轮没有任何评审回执；04 步的 Kimi 初筛回执仍然有效 |

### 本轮产物

- `idea-stage/novelty/search_3_websearch.json`：10 条 WebSearch 查询台账（摘要级证据）。本容器内 arXiv API 与 Semantic Scholar 被代理拦截（403）。
- `idea-stage/novelty/NOVELTY_DOSSIER.md`：C5/C7/C10 的最近工作、delta、NOVELTY VERDICT LIMITS，以及生产方预评估（不是结论）。
- `idea-stage/novelty/kimi_novelty_review_prompt.md`：可直接粘贴给新开 Kimi 会话的评审提示。
- `refine-logs/EXPERIMENT_PLAN.md`（DRAFT）：H1–H5、基线 B1–B5、试点门 P0–P3、GPU 预算约 76/96 h（估算值）、停止条件。
- `code/`：DPAD 实现与 27 个 CPU 测试（全部通过）。脚本在计划为 DRAFT 时拒绝运行科学实验。

### 本轮关键判断（均为生产方判断，待独立评审）

1. **C10**：通用的"配对种子降低方差"已有直接前作（2512.24145；2605.04732 还指出朴素 CRN 可能**增大**方差）→ 降级为全项目评估协议。
2. **C7**：DPPO 的 old/current 比率是在**存储的**去噪链上计算的，所以"old/current 共享噪声"要么是空操作，要么等于换了估计器 → 内部机制缺陷，标为 REFORMULATE（不是 ABANDON）。
3. **C5**：最近邻是 DOSER（2605.08202，逐步去噪误差作为 OOD 信号）；没有找到逐噪声层"对齐度"作为失败预测器的前作。条件是必须证明相对 DOSER 等基线有增量预测力，并做因果干预和领先指标分析。
4. 冒烟测试发现一个混杂：φ 与标签 e=Q̂−G 共享 critic，随机网络也会产生正的 ΔAUROC → 已加入 B5（‖∇Q‖）与带符号的 Q̂ 作为基线，并计划用独立 critic 做敏感性分析。

### 下一步（按顺序）

1. **[需用户/调度器]** 在新开的 Kimi 3.1 Pro 会话中运行 `idea-stage/novelty/kimi_novelty_review_prompt.md`，原文保存为 `kimi_novelty_review_response.md`，并在 `findings.md` 记录 reviewer 身份。
2. 若选中 C5：由 Kimi 审阅并锁定 `refine-logs/EXPERIMENT_PLAN.md`（删除 DRAFT 标记），补写 `idea-stage/docs/research_contract.md`。
3. 07（DeepSeek Flash）：按 `code/README.md` 清单完成以下事项：
   - 核对 TO-VERIFY 项；
   - 用 `--dry-run` 检查流程；
   - 运行 `preflight_timing.py` 测速，用实测替换计划 §8 的估算。
4. 计划锁定后再经 `aris-automation submit` 提交试点（≤2 GPU h/任务，≤8 GPU h 合计）。
5. 在源机器上把 `.aris/traces/` 与 `.aris/verify-papers/` 提交进 git（`.gitignore` 已放行），并直读 DOSER、NSPG、2512.24145、2605.04732、2609.24144 的方法章节。

---

## 历史日志（按时间）

### 2026-12-03 初始化与文献断点

- 项目路径 `/home/zyf/ARIS/workspace/Diffusion RL paper`；主 run `generative-diffusion-rl-20261203`，子 run `generative-diffusion-rl-idea-20261203`。
- 研究约束：
  - 预算：idea 单任务试点 ≤2 GPU h，总试点 ≤8 GPU h，主实验 ≤96 GPU h；
  - GPU 使用：只能用导师分配且已登记的设备，统一经 `aris-automation submit` 提交单卡任务。
- 原宽泛查询 `diffusion reinforcement learning` 的结果和错误文件都为空。两次 bounded shell 重试在启动前被拒绝。改用 WebFetch 后返回 HTTP 200，但未加引号的查询被展开成 OR 检索（633,866 条），不可用于排名。留痕：`.aris/traces/literature/arxiv_results_1_{retry1,retry2,webfetch}.*`。
- 精确查询 `"diffusion policy" AND "reinforcement learning"` 报告 171 条。据此建立 19 篇核心论文台账：`.aris/verify-papers/{candidate,verified}_papers.json`。Canonical 报告：`idea-stage/IDEA_REPORT.md#literature-landscape`。
- 来源失败：
  - WebSearch 网络错误；
  - Semantic Scholar 429；
  - OpenAlex 响应被截断；
  - `verify_papers.py` 无法经 shell 执行，因此**不声称 formal helper PASS**。
  
  汇总：`.aris/traces/literature/source_failures.json`。
- 文献审计 LlmReview 超时，不计入验收。

### 2026-12-03 候选池断点

- 完成 28 条定向 arXiv 查询（`.aris/traces/idea-creator/targeted_search_1.json`），新增 9 篇直接来源近邻论文（Diff-DAgger、AWM、Value-Rectified Distillation、Consistency Policy、GTP、Sampler Stochasticity、Statistical Precipice、FMPO 等）。
- 形成 C1–C10：10 个生成 → 10 个保留 → 0 个试点 → 0 个推荐。台账：`.aris/traces/idea-creator/candidate_pool_1.json`。
- 方舟 LlmReview 返回 429 AccountQuotaExceeded；章节级深读未完成。

### 2026-12-03 外部评审通道阻塞

| 尝试 | 输入 | 结果 | 留痕 |
|---|---|---|---|
| triage 1 | 完整包 | 超时 | `triage_1_prompt.md`, `triage_1.meta.json` |
| triage 2 | 压缩包 | 超时 | `triage_2_prompt.md`, `triage_2.meta.json` |
| triage 3 | 压缩包 | `GLM_API_KEY not set (glm-5.3)`，属于配置缺失 | `triage_3.meta.json` |

未切换模型，未启用 DeepSeek 付费备用，未用本地自审替代。

### 2026-12-04 用户确认评审规则

- 允许用新开的 Kimi 3.1 Pro 会话做独立评审（不继承上下文；同族评审被项目明确接受）。

### 2026-12-04 fresh-Kimi triage 重试（attempt 4–10）

| 尝试 | 结果 | 留痕 |
|---|---|---|
| 4 | 超时；独立 Agent 路径在启动前被拒 | `triage_4.meta.json`（输入 `triage_4_prompt.md`） |
| 5 | 超时 | `triage_5.meta.json` |
| 6 | 超时 | `triage_6.meta.json` |
| 7 | 429 AccountQuotaExceeded（报告重置时间 2026-12-04 14:53:48 +0800） | `triage_7.meta.json` |
| 8 | 超时 | `triage_8.meta.json` |
| 9 | 超时 | `triage_9.meta.json` |
| 10 | 超时 | `triage_10.meta.json` |

（原文件中 attempt 9 写在 7、8 之前，此处按编号排序。）

### 2026-12-04 第 04 步完成

- attempt 11 压缩输出格式后成功，实际 reviewer 为 `kimi-k3.1-pro`。原文：`.aris/traces/idea-creator/triage_11_response.md`。
- 排名：C10 → C7 → C5 → C2 → C4 → C1 → C6 → C8 → C3 → C9。入选查新：C5、C7、C10；高上限备选 C4。

### 2026-12-04 第 05 步开始与限流

- 部分台账：`.aris/traces/novelty-check/search_1.json`。
  - C5：4 个窄查询零命中；failure-prediction 有 2 条（Diff-DAgger + 一条待查）。
  - C7：OSCC 2609.33543 是近邻但设定不同。
  - C10：查询全部待重试。
- arXiv `Rate exceeded`、Semantic Scholar 429、OpenAlex 日额度耗尽：`.aris/traces/novelty-check/search_2_failures.json`。

### 2026-12-05 文档整理、查新推进、计划草案与代码（Claude Code 会话）

- 见上方"当前状态"。本容器网络：arXiv/Semantic Scholar/download.pytorch.org 返回 403，PyPI 可用；WebSearch 可用。
- 未运行任何训练；仅在 scratchpad 虚拟环境（CPU torch）中运行单元测试。
