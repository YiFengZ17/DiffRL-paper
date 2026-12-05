# Progress — generative-diffusion-rl-20261203

> 恢复入口文件。上半部分是**当前状态**，每轮覆盖更新；下半部分是**按时间排序的历史日志**（2026-12-05 整理：合并了重复的 API 重试记录，修正了 attempt 7/8/9 的顺序；原始逐条文本保留在 git 历史 `3c40511:progress.md` 中）。附加式科学发现记录在 `findings.md`。

## 当前状态（2026-12-05，第二轮结束）

| 项 | 状态 |
|---|---|
| 阶段 | 05 查新等待新开 Kimi 会话给出结论；06 计划与研究契约为 **DRAFT**；07 代码已对照官方 Diffusion-QL 核对，35 个 CPU 测试全部通过；13 论文骨架可编译（无结果） |
| Active idea | 未锁定。生产方建议：C5（DPAD）作为主线，C10 只作为评估协议，C7 需重构 |
| 实验 | GPU 小时 **0**；一个 CPU 探索性合成实验 E-002（**未通过自身 S1 门**，没有制造出失败，不构成 DPAD 证据） |
| 本轮生产模型 | Claude Code 会话（不是分配的 Kimi / DeepSeek），偏离已记录在 `findings.md` |

### 关键结论（生产方判断，待独立评审）

1. 官方 Diffusion-QL 核对：
   - 超参数与配置一致；
   - LR 衰减实际上等于关闭；
   - 官方评估用的是在线 actor，并在 50 个候选里做 softmax 选择。

   详见 `findings.md`。
2. E-002：提高 η 让策略**更好**，而不是被 critic 利用（γ=0，没有自举）。它暴露了 **A_k 的符号歧义**：策略到达 critic 最大值时 A_k 强烈为负。计划 §9b 列出了锁定前需要 Kimi 决定的三件事：
   - g_k 取在哪里；
   - 是否加入一个诱发失败的实验组；
   - 基线 AUROC 饱和时怎么处理。
3. 预算（估算，3.5 ms/步）：
   - 试点 3.7 GPU 小时；
   - 主实验 65.9 GPU 小时（不含 H5 和预留）；
   - 3 卡串行约 22 小时，每卡 2 个进程约 11 小时。

### 下一步（按顺序）

1. **[用户/调度器]** 在新开的 Kimi 会话中运行 `idea-stage/novelty/kimi_novelty_review_prompt.md`（第 05 步结论）。
2. **[用户/调度器]** 若选中 C5：用 `refine-logs/kimi_plan_review_prompt.md` 锁定计划，需要处理 §9b。
3. **[源机器]** 提交 `.aris/traces`、`.aris/verify-papers`；核对 DAC、DOSER 的原文公式和参考文献中标为 VERIFY 的条目（本容器访问不了 arXiv）。
4. **[GPU 机器，第 07 步]** 按顺序：
   - `pytest`；
   - `train.py --dry-run`（首次会测试 Minari 能否从 HF 下载数据集）；
   - `preflight_timing.py`，然后用实测值重新生成 `jobs_*.jsonl`。
5. 计划锁定后：`run_queue.py refine-logs/jobs_pilot.jsonl --gpus 0,1,2 --per-gpu 2`，然后按 P0–P3 判定。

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

### 2026-12-05 第二轮（Claude Code 会话）

- 对照官方 Diffusion-QL 核对实现；新增 FQE、H4、任务图与本地多 GPU 队列；写研究契约草案、论文骨架、计划锁定评审提示。
- 合成实验 E-002（预注册在 `697fe62`）：S1 未通过；发现 A_k 的符号歧义。见 `refine-logs/SYNTHETIC_RESULTS.md`。
- 安装了 TeX Live（apt）用于编译论文；arXiv 仍无法访问。
