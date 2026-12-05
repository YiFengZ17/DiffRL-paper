# Progress — generative-diffusion-rl-20261203

## 当前状态（2026-12-03）

- 项目：`/home/zyf/ARIS/workspace/Diffusion RL paper`
- 主 run：`generative-diffusion-rl-20261203`；子 run：`generative-diffusion-rl-idea-20261203`
- 当前阶段：恢复 `idea-discovery / research-lit`；两个状态文件中的 `running` 是上一交互进程退出留下的未完成状态，不重置阶段。
- 已核实：原查询为 `diffusion reinforcement learning`，见 `.aris/traces/literature/arxiv_query_1.txt`；`arxiv_results_1.json` 与 `arxiv_results_1.err` 均为空，不能视为检索成功或失败诊断。
- 本地论文库：`papers/`、`literature/` 及配置目录中未发现 PDF；本轮以外部检索补齐。
- 队列快照：`[]`；已处理实验 ID：无。未提交、未启动任何训练或后台实验进程。
- 研究约束：idea 单任务试点 ≤2 GPU h、总试点 ≤8 GPU h、主实验 ≤96 GPU h；GPU 只能使用导师分配且已登记设备，并统一经 `aris-automation submit` 提交单卡任务。

## 本轮计划

1. 用有限超时重试原 arXiv 查询，分别保存标准输出、标准错误与来源/命令元数据，保留原空文件。
2. 扩展近期文献检索并执行确定性论文核验，形成可追溯文献景观。
3. 从文献空白生成候选方法，查新、可检验性审查与跨模型族独立评审；未通过验收不得进入实验阶段。
4. 将阶段结论、证据路径、失败及下一断点写回本文件、`findings.md` 与 `MANIFEST.md`。

## 本轮完成（2026-12-03 文献断点）

1. **恢复原查询并保留失败证据**
   - 两次 45 秒 bounded `arxiv_fetch.py` shell 调用均在启动前被权限提示拒绝，未产生进程或请求；见 `.aris/traces/literature/arxiv_results_1_retry{1,2}.{meta.json,err}`。
   - 改用 WebFetch 访问同一 arXiv API，HTTP 200。发现原未加引号查询被展开为 `all:diffusion OR all:reinforcement OR all:learning`，共报告 633,866 条宽泛结果，不能作为有效 Diffusion RL 排名。已保存 9 条分页记录和第 10 条网络失败，见 `.aris/traces/literature/arxiv_results_1_webfetch.json`；原空文件未覆盖。
2. **近期文献与直接竞争工作**
   - 精确查询 `all:"diffusion policy" AND all:"reinforcement learning"` 报告 171 条；按相关性与提交日期采样至 2026-12-03。
   - 建立 19 篇核心/近期论文台账，包括 Diffusion-QL、Diffuser、Decision Diffuser、Diffusion Policy、DPPO、RSM、D3P、CausalGDP、BAC-PE、DPDP、CHORD 及 2026 flow-matching RL 综述。
   - 候选清单：`.aris/verify-papers/candidate_papers.json`；直接 arXiv 核验与方法证据：`.aris/verify-papers/verified_papers.json`。
   - Canonical 报告：`idea-stage/IDEA_REPORT.md#literature-landscape`。仅承认摘要/首页级方法信号，未把文献数字写成本项目结果。
3. **来源失败与审计边界**
   - WebSearch 网络错误；Semantic Scholar HTTP 429；部分 AlphaXiv overview 404 后由 full-markdown 200 回退；OpenAlex 截断响应未用于论文主张。
   - 汇总：`.aris/traces/literature/source_failures.json`。
   - `verify_papers.py` 已解析但无法经 shell 执行，因此只有直接 arXiv 来源核验，**不声称 formal helper PASS**。
   - 一次独立文献审计 LlmReview 因原方舟 API `operation timed out` 失败；没有评审回复，不计入任何验收，也不进入 Phase 4。
4. **实验状态**
   - 队列快照仍为 `[]`；已处理实验 ID：无；提交实验 ID：无；GPU 小时消耗：0。
   - 未直接启动训练、后台进程或队列任务，未使用任何 GPU。

## 当前判断（非验收结论）

- 仅提升策略表达力、一般 OOD 悲观正则、通用在线微调加速、一般自适应去噪、简单 policy–planner 堆叠均已有直接竞争工作，不能作为未加区分的新颖性主张。
- 待查新假设：逐噪声层价值引导可靠性、区分过估计与过度悲观的支持诊断、跨生成模型家族的等预算评估、非平稳 critic 下去噪链重放的剩余失效。
- 以上均不是“已确认空白”；必须近距离全文阅读和 2025–2026 定向查新。

## 下一轮明确入口

1. 先读 `progress.md`、`idea-stage/IDEA_REPORT.md`、`.aris/verify-papers/verified_papers.json` 和 `.aris/traces/literature/source_failures.json`，不要重做原宽泛查询。
2. 继续 `research-lit` 收尾：优先深读 CHORD、D3P、BAC-PE、DTQL、Q-ensembles、RSM、latent-noise bridging、DPDP 的方法与实验部分；若 shell 仍不可用，保留 formal helper 未运行状态。
3. 随后进入 `idea-creator`：生成 8–12 个问题锚定候选，逐项列出最近竞争工作、可证伪假设、CPU 预检和 ≤2 GPU h 单任务试点设计；未通过查新与跨模型族评审前不得提交 GPU 作业。
4. 独立评审通道恢复后需重新请求；本轮超时不能复用为评审证据。

## 本轮计划（第二次恢复）

1. 不重跑已恢复的宽泛查询；围绕四个待查新假设补充 2025–2026 定向 arXiv 检索。
2. 尝试章节级公开论文读取；HTML 锚点仅能返回首页预览，前台 Python REPL 的 20 秒文本请求也在启动前被权限提示拒绝，故不得声称已完成全文/章节深读。
3. 在现有证据边界内生成 8–12 个候选并机械去重，外部模型仅作发散生成；所有候选保留至跨模型 triage，不能由执行模型凭偏好淘汰。
4. 对候选添加最近工作、so-what、实现开销和 ≤2 GPU h MVE；在跨模型 novelty/review 阳性回执前不提交试点。

## 本轮完成（候选池与查新准备断点）

1. **近距离检索扩展**
   - 完成 28 条候选导向 arXiv 查询；逐条记录查询、命中数、首条结果及误检说明，见 `.aris/traces/idea-creator/targeted_search_1.json`。
   - 新增 9 篇直接来源核验近邻论文：Diff-DAgger、AWM、Value-Rectified Distillation、Consistency Policy、Generative Trajectory Policies、Sampler Stochasticity、Statistical Precipice、Flow Matching Policy Optimization 等。连同上轮共 28 条直接来源论文记录；均为 ID/标题与摘要级证据，不声称章节级阅读。
   - 零命中仅保留为查询信号，未解释为“无人做过”；StepAudio 等词法误检已明确排除。
2. **候选生成与机械门**
   - 形成 C1–C10 共 10 个候选，覆盖噪声校准、去噪分歧、逐步重放、相对优势、路径诊断、等 NFE 比较、共同随机数、悲观方向、consistency 蒸馏和配对评估。
   - 10 generated → 10 retained for external triage → 0 piloted → 0 recommended。机械去重删除 0，主观淘汰 0，客观资源门淘汰 0；编号不是排名。
   - 每项均含方法、可证伪假设、最近工作、so-what、风险、实现开销和预设阳性/阴性/无效 MVE 判据；完整台账为 `.aris/traces/idea-creator/candidate_pool_1.json`，canonical 摘要为 `idea-stage/IDEA_REPORT.md#ranked-ideas`。
   - 所有阈值均为计划，不是实验结果；试点需重新经实现计时预检，且必须经授权单卡队列。
3. **阻塞与未满足验收**
   - 原方舟 LlmReview 返回 429 `AccountQuotaExceeded`，报告重置时间为 2026-12-03 18:43:41 +0800；无 reviewer_model、无回复、无 triage/novelty/review 回执。未启用 DeepSeek 付费备用。
   - 前台 Python REPL 的 20 秒公开文本请求被权限提示拒绝；HTML 锚点仍只有首页预览。因此最近工作的方法/实验章节深读未完成，formal helper/run-state PASS 仍不存在。
4. **实验状态**
   - 队列快照 `[]`；已处理实验 ID：无；提交实验 ID：无；GPU 小时消耗：0。
   - 未直接启动训练、后台进程或队列任务。

## 下一轮明确入口（外部 triage）

1. 读取 `.aris/traces/idea-creator/candidate_pool_1.json` 和 `targeted_search_1.json`，将完整 10 项 annotated pool 交给原方舟跨模型 reviewer，要求逐项 strongest-for/objection/failure/so-what 并仅分配 2–3 个后续查新名额；不得把本地 C1–C10 顺序当 reviewer 排名。
2. 若配额尚未重置，保留 unranked 状态，不反复调用付费接口、不启用 DeepSeek；可继续公开来源检索，但不得自行宣布选题。
3. 仅对 reviewer 选出的 2–3 项运行 `/novelty-check`，补充方法别名、相邻 flow/consistency 工作和方法级对照，记录实际 reviewer identity 与 verdict。
4. 在跨模型 triage、novelty 和 research-review 阳性回执以及 formal run-state 证据齐备前，不提交 GPU 试点，不生成研究契约或 FINAL_PROPOSAL。

## 当前阻塞（外部评审通道，2026-12-03）

- 恢复后按台账先后提交完整版与压缩版两次跨模型 triage，均在原方舟 chat-completions 端点 `operation timed out`；两次均没有 `reviewer_model` 或正文，不能记为独立评审。
- 此前 429 配额错误所报告的重置时间之后，压缩请求仍超时；当前无法通过既有授权接口完成 candidate triage。未切换模型、未启用 DeepSeek 付费备用、未以本地自审替代独立验收。
- 完整提示与错误留痕：`.aris/traces/idea-creator/triage_1_prompt.md`、`triage_1.meta.json`、`triage_2_prompt.md`、`triage_2.meta.json`。
- 因 triage 未返回，10 个候选仍全部 unranked，未选择 2–3 个深入查新对象；继续本地选题或提交试点会违反验收约束。
- 队列为 `[]`；已处理/已提交实验 ID 均为空；GPU 小时为 0。

### 解除条件与恢复后第一步

1. 恢复原方舟评审服务的可用性（无需改项目权限或全局配置），从 `triage_1_prompt.md` 或压缩版重新发起一次跨模型 triage；响应必须包含实际 `reviewer_model` 和完整 10 项评价。
2. 只有返回有效排序及 `SELECTED`/`HIGH_UPSIDE` 后，才对选出的 2–3 项执行 `/novelty-check`；保留原始回复、实际模型和 verdict。
3. 若执行权限恢复，再补跑 `verify_papers.py`、`run_state.py` 和公开论文章节读取；这些仍是无 PASS 的未满足条件。
4. 在上述独立验收完成前，保持无 active idea、无 GPU 作业。此阻塞不涉及需要排队的真实实验结果。

## 最新阻塞诊断（reviewer 配置，2026-12-03）

- 按恢复规则再次重试 `triage_2_prompt.md` 后，失败原因由此前超时变为：`GLM_API_KEY not set (needed for model 'glm-5.3')`。未收到任何评审正文；`reviewer_model` 不能记为有效回执。
- 这不是已确认恢复的临时 429/超时，而是当前 reviewer 凭据/配置缺失。任务禁止本项目改变全局配置或权限，因此需要用户/管理员在项目外恢复原方舟/授权 reviewer 配置。
- 可重试输入仍为 `.aris/traces/idea-creator/triage_2_prompt.md`；错误元数据为 `.aris/traces/idea-creator/triage_3.meta.json`。未读取或披露密钥，未启用 DeepSeek，未改用本地自审。
- 配置恢复后，从同一提示重试完整 10 项 triage，必须返回实际 reviewer identity 与 `SELECTED`/`HIGH_UPSIDE`，之后才可对 2–3 项运行 `/novelty-check`。
- 队列为 `[]`；已处理/已提交实验 ID 均为空；GPU 小时为 0。

## 用户确认的评审规则（2026-12-04）

- 本项目允许用新开的 Kimi 3.1 Pro 会话做独立评审，不继承执行会话上下文。记录实际模型和会话分离方式，按新的项目规则验收。
- 新会话初筛尚无完整回执。见 `.aris/traces/idea-creator/triage_4.meta.json`。恢复后用新会话继续第 04 步，临时服务错误按 ARIS_RETRY_API 协议处理。

## 待调度器重试（2026-12-04，fresh Kimi triage）

- 按用户确认的新规则，尝试以全新 Kimi 3.1 Pro 会话完成第 04 步。独立 Agent 路径在启动前被权限提示拒绝，未产生子会话；随后使用仅携带评审包、无历史消息的 `LlmReview(model="kimi-k3.1-pro")` 新调用。
- 本次 LlmReview 在原方舟端点再次 `operation timed out`，没有实际 `reviewer_model` 或评审正文。该失败不是 triage 回执，候选仍未排序。
- **可重试输入**：`.aris/traces/idea-creator/triage_4_prompt.md`；本次错误：`.aris/traces/idea-creator/triage_5.meta.json`。
- 调度器应在新的 Kimi 3.1 Pro reviewer 会话重试同一输入，只有返回完整 10 项评价、`SELECTED` 和 `HIGH_UPSIDE` 后才能继续第 05 步查新。
- 未启用 DeepSeek，未本地自审替代评审；队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0。

## API 重试记录（2026-12-04，attempt 6）

- 使用相同 `triage_4_prompt.md` 和新的无历史 `LlmReview(model="kimi-k3.1-pro")` 调用再次重试，仍在原方舟端点 `operation timed out`，无 reviewer identity/正文。
- 可重试输入不变：`.aris/traces/idea-creator/triage_4_prompt.md`；本次记录：`.aris/traces/idea-creator/triage_6.meta.json`。
- 第 04 步仍未完成；10 个候选保持 unranked。调度器应在另一 fresh Kimi reviewer 会话重试，不得由执行会话本地代替。
- 队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0；未启用 DeepSeek。

## API 重试记录（2026-12-04，attempt 9）

- fresh、无历史的 `LlmReview(model="kimi-k3.1-pro")` 再次提交同一评审包，仍在原方舟端点 `operation timed out`，无 reviewer 正文。
- 可重试输入：`.aris/traces/idea-creator/triage_4_prompt.md`；本次记录：`.aris/traces/idea-creator/triage_9.meta.json`。
- 调度器应在另一 fresh Kimi reviewer 会话继续重试；第 04 步未完成，候选保持 unranked，不本地替代评审。
- 队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0；未启用 DeepSeek。

## API 重试记录（2026-12-04，attempt 7）

- 再次以 fresh、无历史消息的 `LlmReview(model="kimi-k3.1-pro")` 提交同一评审包，本次返回 HTTP 429 `AccountQuotaExceeded`，报告重置时间为 **2026-12-04 14:53:48 +0800**；无 reviewer 正文。
- 可重试输入：`.aris/traces/idea-creator/triage_4_prompt.md`；错误记录：`.aris/traces/idea-creator/triage_7.meta.json`。
- 调度器应在报告重置时间后，以另一 fresh Kimi reviewer 会话重试同一输入；不立即重复调用、不启用 DeepSeek、不本地替代评审。
- 第 04 步仍未完成，候选保持 unranked；队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0。

## API 重试记录（2026-12-04，attempt 8）

- 再次以 fresh、无历史的 `LlmReview(model="kimi-k3.1-pro")` 提交 `triage_4_prompt.md`，仍在原方舟端点 `operation timed out`，无 reviewer 正文。
- 可重试输入：`.aris/traces/idea-creator/triage_4_prompt.md`；本次记录：`.aris/traces/idea-creator/triage_8.meta.json`。
- 调度器继续在另一 fresh Kimi reviewer 会话重试；第 04 步未完成，候选保持 unranked，不本地替代评审。
- 队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0；未启用 DeepSeek。

## API 重试记录（2026-12-04，attempt 10）

- fresh、无历史的 `LlmReview(model="kimi-k3.1-pro")` 再次提交同一评审包，仍在原方舟端点 `operation timed out`，无 reviewer 正文。
- 可重试输入：`.aris/traces/idea-creator/triage_4_prompt.md`；本次记录：`.aris/traces/idea-creator/triage_10.meta.json`。
- 第 04 步未完成，候选保持 unranked；调度器继续在另一 fresh Kimi reviewer 会话重试，不本地替代评审。
- 队列为 `[]`，已处理/已提交实验 ID 均为空，GPU 小时为 0；未启用 DeepSeek。

## 第 04 步完成与第 05 步断点（2026-12-04）

1. **有效独立 triage 回执**
   - 通过压缩输出格式后，fresh `LlmReview(model="kimi-k3.1-pro")` 成功返回，实际 reviewer 为 `kimi-k3.1-pro`。会话仅含评审包，无执行历史；同族评审由 2026-12-04 项目规则明确接受。
   - 原始回复：`.aris/traces/idea-creator/triage_11_response.md`；元数据：`triage_11.meta.json`。
   - 排名：C10 → C7 → C5 → C2 → C4 → C1 → C6 → C8 → C3 → C9。入选第 05 步查新：**C5、C7、C10**；高上限备选 C4，不自动晋升。
   - 此回执只证明 substantive independent triage，不是 novelty/research-review/pilot acceptance。
2. **查新已开始但尚未 verdict**
   - 部分台账：`.aris/traces/novelty-check/search_1.json`。
   - C5 完成 5 个查询，4 个窄查询零命中，failure-prediction 有 2 条且首条为 Diff-DAgger；第二条待查。
   - C7 完成 3 个查询，CRN+policy-gradient 有 3 条，已直接读取 OSCC 2609.33543 摘要；其为不完美信息反事实耦合近邻，但未见扩散 PPO old/current 去噪噪声配对。CRN+PPO、paired-noise+diffusion-policy 零命中。
   - C10 的新查询均待重试；WebSearch 三个定向查询全部网络失败。
   - 并行请求后 arXiv 返回 `Rate exceeded`，相关别名保留待顺序低速重试；零命中和限流均不构成 novelty verdict。
3. **实验状态**
   - 队列 `[]`；已处理/已提交实验 ID 均为空；GPU 小时 0。未启动训练或后台进程。

### 下一轮明确入口

- 从 `search_1.json` 的 `failed_or_pending_queries` 顺序低速续查，补齐每个入选项至少 3 个公式/别名与最近 6 个月工作；保留误检和来源。
- 然后构建含 NOVELTY VERDICT LIMITS 的 dossier，在新的 Kimi 3.1 Pro 会话获取逐项 verdict 与实际 reviewer identity。
- 在 novelty 和 research-review 验收前，不提交 GPU、不生成研究契约或 FINAL_PROPOSAL。

## 第 05 步来源限流待重试（2026-12-04）

- 恢复后尝试 C5 第二条 failure-prediction 结果，arXiv 先发生网络错误；随后 C7 antithetic 查询返回 `Rate exceeded`。
- 为不连续冲击 arXiv，改用 Semantic Scholar 查询 `common random numbers diffusion policy`，仍返回 HTTP 429；再用 OpenAlex 同查询，返回共享免费日预算耗尽（midnight UTC 重置）。
- 本轮没有新增可用论文、命中数或查新结论。失败与可重试输入保存于 `.aris/traces/novelty-check/search_2_failures.json`；主待查清单仍为 `search_1.json` 的 `failed_or_pending_queries`。
- 调度器应在冷却后经原公开接口顺序低速恢复第 05 步；不得把限流解释为新颖性，不改变全局配置或请求密钥。
- 队列为 `[]`；已处理/已提交实验 ID 均为空；GPU 小时为 0；未启用 DeepSeek。
