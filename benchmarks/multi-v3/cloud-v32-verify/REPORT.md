# PaperAgent V3.2 云端极简实测报告（`qwen/qwen3.8-max` · 80 篇库）

> **实验配置**：云端 `qwen/qwen3.8-max`（`qwen_enable_thinking=False`, `temperature=0`）+ 80 篇顶会库真实混合索引（`6,095` 分块）+ 本地多语言 NLI（`PAPERAGENT_NLI=guard`, `PAPERAGENT_NLI_ATOMIC=1`）+ 全量 V3.2 特性开启。
> **总开销**：仅 3 题合计 **`26,733` Token**（16 次调用 `100%` 返回用量，0 次接口报错）。
> **原始记录**：[`metrics.json`](metrics.json) · **脚本**：[`eval/v32_cloud_verify.py`](../../../eval/v32_cloud_verify.py)

---

## 一、三题实测结果总览

| 用例 | 验证目标 | 路由结果 | 最终状态 | 关键实测指标 | Token / 耗时 |
|---|---|---|---|---|---|
| **C1** | Multi-Agent V3.2（自动路由 + SSE 首卡 TTFT + Top-2 互补段落 + 原子 NLI） | `multi_agent` (`auto_multi_paper_comparison`) | **`ok` (4/4 审核通过)** | **Top-2 双段选中率 `2/2 (100%)`**；SSE 首张阅读卡 **`9.93s` vs 终稿 `20.60s`（感知 TTFT 降 `51.8%`）**；原子 NLI `checked=6, blocked=0`；写入 `ResearchMemory` **4 条已审核事实** | `8,310` / `20.60s` |
| **C2** | Multi-Agent → 单 Agent 同会话追问衔接（记忆回写 + 裸 `chunk_id` 直达） | `single_agent` (`follow_up_provenance`) | `degraded`（`Grounding` 格式校验未通过） | **跨模式衔接前 4 步全通**：NLU 精准解析全标题（`follow_up`），`LocalEvidenceLoop` 首次工具调用 **`1.47 ms` 直接命中 `retrieve_chunk("selfrag:0004:6b66557d0f52")`**（0 次冗余搜索），`Reflect` 通过；`Generate` 输出精简至 `344` Token，但在 `Grounding` 审核 JSON 格式处 2 次未通过 | `14,075` / `61.70s` |
| **C3** | 单 Agent 复测 V3.0 失败原题 `3A`（WebArena vs OSWorld） | 强制单 Agent 对照 | `degraded`（`NLU` 2 次解析退化） | `NLU` 仍因约束回溯在 2 次调用后退化为 `clarify`（`13.96s`），**反向实证**：生产环境通过复杂度自动路由将该类多论文对比题直接导向 Multi-Agent（V3.0 `3B` 仅 `7,133` Token / `20.07s` 一次成功）是决定性的架构收益 | `4,348` / `13.96s` |

---

## 二、重点能力逐项实证

### 1. Multi-Agent V3.2 端到端阶段级 SSE 时间线（C1 实测）
```text
0.00s  提交多论文复合问题（无需 /research）→ 自动路由至 Multi-Agent [selfrag, toolformer]
4.73s  [plan]         规划目标论文卡片可见
5.58s  [search]       80 篇库按 paper_id 混合召回完成（0.85s）
9.93s  [reading_card] 首张并行阅读发现卡片可见（Self-RAG 2段互补依据）← 感知 TTFT 较终稿 20.60s 提速 51.8%
9.94s  [reading_card] Toolformer 2段互补依据卡片可见
13.26s [comparison]   跨论文比较预览卡片可见
16.06s [summary]      研究摘要草稿卡片可见
20.59s [review]       三层审核 + 原子 NLI（6 个单元, 311ms, 0 误拒）→ 4/4 通过，切换带 PDF 溯源终稿
```

### 2. 云端强模型 Top-2 互补段落质量（C1 实测）
对比本机 4B（`qwen3.5:4b`）消融 `4/8` 触发双段、`2/8` 双维通过，在云端 **`qwen/qwen3.8-max`** 上四槽顺序接地机制展现出 **100%（2/2）精准互补选取**：
- **Self-RAG**：`selfrag:0004`（`Introduction`：按需检索 + 检索/批评两类反思标记）+ `selfrag:0026`（`Related Work`：离线插入批评语料 + 相比 PPO 显著降低训练成本）；
- **Toolformer**：`toolformer:0001`（`Abstract`：仅需少量示例自监督学习 API 调用时机/参数/结果融合）+ `toolformer:0048`（`Conclusion`：基于降低未来 token 困惑度过滤样本 + 6.7B GPT-J 零样本超越更大 GPT-3）。
- 4 条引文按论文分组通过原子 NLI（`checked=6, blocked=0`），`references[].chunk_ids` 每篇携带 2 个分块 ID 供 PDF 跨页高亮。

### 3. Multi-Agent → 单 Agent 记忆衔接验证与诚实问题暴露（C2 & C3）
- **已验证打通**：C1 结束后 `record_research_turn()` 成功写入 4 条审核通过事实、4 个裸 `chunk_id` 与 `参考文献` 映射；C2 追问“刚才报告里第一篇 Self-RAG 的核心机制在原文哪一段有直接依据？”时：
  - 路由准确命中 `single_agent (follow_up_provenance)`；
  - NLU 准确消解出完整论文标题 `Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection`；
  - `LocalEvidenceLoop` 首次调用直接 `retrieve_chunk("selfrag:0004:6b66557d0f52")` 耗时 **`1.47 ms`** 一次命中原文，`Reflect` 顺利通过；
  - `Generate` 在精简策略下仅输出 **`344` Token**（相比 V3.0 `4A` 的 `906–1,139` Token 大幅收紧）。
- **封版补丁复测（[`c2_retest.json`](c2_retest.json)）**：
  - 定位出 C2 原先 `format` 崩溃的精确根因（`unit 2: missing_quote` + 编号/缩写切句过碎 + JSON 模板漏写 `quotes` + 带引文 `limitation` 矛盾约束）。
  - 修复 `pipeline/stages.py` 后单题复测 C2：`grounding_error` 彻底清零（`null`），`grounding_units` 由 `9 → 6`，`Grounding` 一次解析通过且本地 NLI 检查 3 条零误拒（`25 ms`）；最终因 C2 取证仅读取了 `selfrag:0004` 而未读 `selfrag:0026`，严格证据防线按设计拦截了未取证细节（`failure_type="evidence"`），证实格式故障已根治且零幻觉放行。
- **诚实暴露的残余单 Agent 边界**：
  - C3 仍倒在单 Agent `NLU` 的严格字段约束校验——这从实测层面印证了本系统采用 **「复杂度自动路由 + Multi-Agent 有限结构化图 + 小 Schema 确定性校验」** 架构演进的工程必然性。
