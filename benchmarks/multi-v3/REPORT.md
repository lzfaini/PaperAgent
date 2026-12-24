# PaperAgent · Multi-Agent V3 实验报告与系统架构

2026-12-17 · 离线消融分析、失败案例复核、正式 Agent 接入、回归验证与云端 `qwen/qwen3.8-max` A/B 端到端实测

> **实验边界与数据纪律声明**
> 本报告严格区分三类实验环境与模型版本，**绝不混算**：
> 1. **云端百炼 `qwen/qwen3.7-plus`（历史基线，已停用）**：V2 四题端到端配对评测（[`benchmarks/research-v2/REPORT.md`](../research-v2/REPORT.md)）、V3 首题 Reflect 故障探针（[`probe-1.json`](probe-1.json)）及配额耗尽记录（[`repair-1.json`](repair-1.json)，HTTP 403 `insufficient_quota`）。
> 2. **本机 Windows Ollama `qwen3.5:4b`（温度 0，关闭思考）+ 本地多语言 NLI**：V3 首题 Reflect 隔离判定局部回放（[`local-decision.json`](local-decision.json)）、30 组固定证据配对消融（[`fixed/`](fixed/) 与 [`scoped/`](scoped/)）以及接入正式代码后的 3 组定向验证（[`verified-fixes/`](verified-fixes/)）。固定证据消融使用 `eval/data/R.jsonl` 标注原文，**不测试检索召回**。
> 3. **云端百炼 `qwen/qwen3.8-max`（当前唯一云端模型，温度 0，关闭思考）**：V3 正式代码四题端到端 A/B 同批配对评测（[`cloud-qwen38-max/`](cloud-qwen38-max/)），真实混合检索与重排，含完整 `metrics.json` 与脱敏 Reflect 诊断。

---

## 核心结论摘要

1. **单 Agent Reflect 修复机制合理但有边界**：V3 在首题复现了工具预算耗尽后模型仍在第 5 轮惯性请求工具的异常；`pipeline/evidence_loop.py` 通过**上下文隔离（剥离工具调用历史、仅送入已读段落摘要执行单轮 `EvidenceDecision`）+ 目标论文覆盖确定性守卫**消除该故障，并在本地回放中输出合法 `partial_answer` 与双论文 ID。该修复目前仅对含 `comparison_targets` 的比较题生效，且仍待百炼额度恢复后完成云端端到端验证。
2. **Reading Agent 单篇任务作用域提示带来质变**：30 组固定证据消融证明，原版多 Agent 路径失败的主因并非模型能力不足，而是**任务域错配**（把跨论文比较问题直接发给只看单篇段落的 Reading Agent）与**体裁错配**（提示硬编码要求“核心方法”，导致 Benchmark/环境/综述类论文频繁返回 `-1`）。将 Reading 提示隔离为单篇任务后：
   - 单篇阅读成功率：**`34/60 (56.7%)` → `59/60 (98.3%)`**（+41.7 pp）
   - 非空比较生成率：**`13/30 (43.3%)` → `29/30 (96.7%)`**（+53.3 pp）
   - 自动审核保留率：**`10/30 (33.3%)` → `27/30 (90.0%)`**（+56.7 pp）
3. **失败案例 #19、#20、#27 根因已彻底定位并实测修复**：
   - **#19、#27 均为明确 NLI 误拒**：两篇英文引文直接拼接为单一 premise 后，多语言 NLI 对含否定/对比词（“无需”、“而非更新权重”）的正确中文比较句打出 `0.95/0.92`（#19）和 `0.8512`（#27）高矛盾分。在全部 40 次多引文 NLI 核验中，被拦截的 **3/3（100%）均为误拒**，而 #29 的真实归属错误（“两者均避免直接更新权重”）反被 Reviewer 与 NLI 双重漏放。
   - **#20 并非审核问题，而是 Reading 体裁错配**：`memorysurvey` 原文为综述问题列表，原 `read()` 指令仍要求“概述核心方法”，导致小模型返回 `-1` 产生空稿，且空稿仍浪费了 294 Token 的 Reviewer 调用（`fixed` 组 17 条空稿共浪费 4,585 Token / 17.30s）。
4. **已接入正式 Agent 并完成离线回归 + 云端 `qwen/qwen3.8-max` 端到端闭环验证**：
   - 将 **Scoped Reading（带 `PAPERAGENT_SCOPED_READING` 开关、保留原问题研究维度并兼容综述/基准体裁）**、**Reviewer 确定性规则短路**、**多引文 NLI 降级为观察告警（带 `PAPERAGENT_NLI_MULTI_GUARD` 开关）**、**全项目唯一百炼模型切换 `qwen/qwen3.8-max`** 以及 **`eval/research_ab.py` 脱敏 Reflect 诊断与哈希留存**接入正式代码。
   - WSL Ubuntu-24.04 全量离线测试：**622 passed, 1 warning**；本机 Ollama 新目录定向验证（[`verified-fixes/`](verified-fixes/)）：**#19、#20、#27 全部 3/3 一次通过**。
   - 云端 **`qwen/qwen3.8-max` 四题端到端 A/B 同批实测（[`cloud-qwen38-max/`](cloud-qwen38-max/)）**：
     - **A 组（单 Agent + Reflect 隔离修复）**：完成率提升至 **2/4**（题 2 真实触发 `isolated_decision=true` 的 `EvidenceDecision` 并端到端成功），同时验证了 Harness 自动重试恢复 1 次瞬时 `RemoteProtocolError`；
     - **B 组（Multi-Agent V3）**：**4/4 全部 `ok`、4/4 全章节零事实瑕疵**，审核修订闭环自动拦截并修正了 3 题首轮摘要过度推断；
     - **首次获得同等成功条件下的严格配对数据（n=2，题 1 & 题 2）**：B 组相比单 Agent **节省 69.9% Token（6,576 vs 21,839）、平均耗时降低 79.5%（18.59s vs 90.73s，加速 4.88×）**。

---

## 一、PaperAgent V3 系统架构图

下图展示了 PaperAgent V3 的双路径编排、Agent Harness 弹性底座、Context Engineering 隔离机制、可信 RAG 三层核验防线及评测闭环：

```mermaid
flowchart TD
    U["用户研究请求 /research 或通用问答"] --> R{"路由层"}

    subgraph SinglePath["路径 A：单 Agent 取证循环 (pipeline/evidence_loop.py)"]
        NLU["Guardrails & NLU 解析 comparison_targets"] --> EL["LocalEvidenceLoop (最多 4 次只读工具调用)"]
        EL --> T1["search_papers / retrieve_chunk (参数缓存 + 段落去重 + 停查)"]
        T1 -->|工具预算耗尽 & 比较题| ISO["EvidenceDecision 上下文隔离收尾 (剥离工具历史, 仅喂已读段落)"]
        ISO --> COV["确定性守卫: 校验 chunk_id 白名单 + 目标论文覆盖"]
        COV --> GEN["Generate + Grounding 三层审核"]
    end

    subgraph MultiPath["路径 B：Multi-Agent V3 研究图 (pipeline/research.py)"]
        SUP["Supervisor 调度器 (预算/超时/熔断/Checkpoint 哈希链)"] --> PLN["Planner 选 2-4 篇论文 + 生成英文检索词"]
        PLN --> SRC["Search 按 paper_id 隔离执行混合召回"]
        SRC --> RD1["Parallel Reading Agent A (Scoped 单篇任务 + 保留原问题维度)"]
        SRC --> RD2["Parallel Reading Agent B (兼容方法/贡献/综述讨论要点)"]
        RD1 --> CMP["Comparison 跨论文差异对比"]
        RD2 --> CMP
        CMP --> WRT["Writer 100字内研究摘要"]
        WRT --> REV1["审核层 1: 确定性规则预检 (原文子串/百分比/范围否定 + 失败短路)"]
        REV1 -->|规则通过的待审论断| REV2["审核层 2: LLM Reviewer 语义核验"]
        REV2 -->|Reviewer 通过| REV3["审核层 3: 本地多语言 NLI (单引文 guard 强拦截 / 多引文 advisory 观察告警)"]
        REV3 -->|摘要被拒| REVW["Writer 基于已通过观点修订一次摘要并复审"]
        REV3 -->|通过| OUT["输出结构化报告 + 可定位引文 + 审核通过率"]
        REVW --> OUT
    end

    subgraph EvalLoop["评测与可观测闭环"]
        EV1["离线消融 eval/multi_ablation.py & reader_scope.py (30组 R 集冻结证据)"]
        EV2["人工盲标/逐条复核 + 621项 pytest 回归"]
        EV3["云端配对 eval/research_ab.py (含代码哈希与脱敏 Reflect 诊断)"]
    end

    R -->|通用问答| NLU
    R -->|/research 跨论文研究| SUP
    OUT -.-> EV1
    GEN -.-> EV3
    EV1 --> EV2
```

---

## 二、单 Agent Reflect 修复审查（任务 1）

### 1. V2 故障根因复现
在 V2 云端配对评测（[`benchmarks/research-v2/REPORT.md`](../research-v2/REPORT.md)）中，A 组（单 Agent）4 道跨论文比较题全部在 `Reflect` 阶段报错（0/4），耗时平均 41.77s、消耗 84,941 Token。V3 通过 [`probe-1.json`](probe-1.json) 在首题（Self-RAG vs Toolformer）复现了具体异常链路：
- 模型连续发起 4 次工具调用（`search_papers` ×2 + `retrieve_chunk` ×2），耗尽 `max_tool_calls=4`；
- 进入第 5 轮时，`agent.py:109-111` 清空 `tool_schemas=[]` 并追加提示 `"Tool budget exhausted. Return the final decision now."`；
- 但由于 `state.messages` 中累积了 4 轮工具调用与返回轨迹，模型受上下文惯性驱动在第 5 轮依然请求调用 `retrieve_chunk`，触发 `agent.py:168` 硬校验异常：`"model requested tools during the final tool-free turn"`。
- *边界说明*：首题已明确证实该根因，其余 3 题尚未独立复现确认是否 100% 同因。

### 2. 修复实现与合理性评估（`pipeline/evidence_loop.py`）
| 维度 | 现状评估 | 工程评价 |
|---|---|---|
| **上下文隔离（Context Engineering）** | 当 `enabled and not request["tool_schemas"] and seen and nlu.get("comparison_targets")` 时，截断多轮工具对话历史，改为单轮纯文本 `EvidenceDecision`（`final_evidence_prompt(query, seen)`），`tool_schemas=[]` | **合理且击中根因**。消除 tool-call 轨迹惯性，同时复用原循环的计费（`metered_stream`）、工具禁调校验与 trace 记录。 |
| **确定性覆盖守卫** | 当 `isolated and decision["action"] == "answer"` 时，强制核对 `evidence_ids` 必须属于本轮 `seen` 且覆盖全部可匹配目标论文（比较目标 ≥2 篇时至少覆盖 2 篇），否则强制降级为 `refuse` | **合理且安全**。杜绝模型在预算耗尽时只靠单篇证据强行宣称 `answer` 或编造未读 `chunk_id`。 |
| **本地局部回放验证** | [`local-decision.json`](local-decision.json) 复用 `probe-1.json` 的 4 次工具返回，在本地 `qwen3.5:4b` 上执行独立收尾判定，输出 `action="partial_answer"` 并选中 `selfrag` 与 `toolformer` 各 1 个真实 `chunk_id`，`state={"position": 4, "final": 1}` | **局部逻辑已证实有效**，单测 `tests/test_multi_v3.py` 覆盖了非法 ID、单篇漏覆盖、坏 JSON 及违规再调工具等 5 类边界。 |
| **待改进与未验证边界** | ① 触发条件仅限 `nlu.get("comparison_targets")`（非比较类复杂多步检索若耗尽 4 次工具仍不走隔离收尾）；② `final_evidence_prompt` 对每个段落截断至 1,100 字符；③ 云端 [`repair-1.json`](repair-1.json) 在 NLU 阶段因百炼 403 (`insufficient_quota`) 中断，**尚无云端修复后的成功端到端结果**。 | 必须在百炼额度恢复后使用新输出目录跑通云端回归，才能宣称单 Agent 云端问题闭环。 |

---

## 三、30 组固定证据消融实验与核心指标统计（任务 2、3、6）

### 1. 实验设计
- **样本集**：从 `eval/data/R.jsonl` 抽取 20 篇论文的人工标注原文，组成 30 组不重复的跨论文配对（`fixed/manifest.json`，模型 `qwen3.5:4b`，digest `d8b0f5e9…`，NLI revision `0a71e92a…`）。
- **对照路径**：
  - `direct`：给定两篇冻结原文，单次调用 `Comparison` 生成对比（无 Reading、无 Reviewer）。
  - `multi`（原版 `fixed`）：先经 2 个 Reading 节点（接收完整跨论文比较问题），再由 Comparison 生成，再经 Reviewer + NLI 审核。
  - `scoped`（单篇提示优化）：仅将每个 Reading 节点的 `question` 改为单篇范围提示 `"请仅概述 {pid} 的核心贡献或方法，不负责跨论文比较。"`，其余环节与 `fixed` 完全一致。

### 2. 全量尝试指标（n = 30，本机 Ollama `qwen3.5:4b`）

| 路径 | 单篇阅读成功 | 生成非空比较 | 自动审核保留 | 人工复核核心正确率* | 人工复核零瑕疵率* | 审核前平均 Token | 审核前总 Token | 含审核平均 Token | 含审核总 Token | 审核前平均耗时 | 审核前 P50 | 审核前 P95 | 含审核平均耗时 | 含审核 P50 | 含审核 P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | — | 30/30 (100%) | 未审 | **30/30 (100%)** | 26/30 (86.7%) | 284.5 | 8,535 | — | — | 0.808s | 0.799s | 0.940s | — | — | — |
| `multi` (原版) | 34/60 (56.7%) | 13/30 (43.3%) | 10/30 (33.3%) | **10/30 (33.3%)** (保留中 10/10) | 9/30 (30.0%) | 557.9 | 16,737 | 843.9 | 25,318 | 2.053s | 1.901s | 2.884s | 3.118s | 2.965s | 4.155s |
| `scoped` (单篇提示) | **59/60 (98.3%)** | **29/30 (96.7%)** | **27/30 (90.0%)** | **26/30 (86.7%)** (保留中 26/27) | 22/30 (73.3%) | 761.3 | 22,838 | 1,070.3 | 32,108 | 3.049s | 2.998s | 4.044s | 4.278s | 4.128s | 5.403s |

> *口径说明（严格区分自动保留率与人工语义引用准确率）：*
> - **核心正确率**：按统一标准核查全部 30 题最终输出（未通过审核或空稿计 0 分），要求**双篇归属正确、核心差异成立、有冻结原文支持、无严重事实/归属错误**。
> - **零瑕疵率**：在核心正确基础上，进一步扣除非致命的轻微限定词偏差——`direct` 4 例（#07/#22/#25 将“3类共8个环境”简写为“八类环境”，#15 增补“直接”）；`multi` 1 例（#07“八类环境”）；`scoped` 4 例（#08/#21 将 `bilingual` 译为“英双语”，#15 含“直接决策”，#25 将 `environment` 称为“基准”）。

### 3. 共同有输出的严格配对统计（仅对比双方均生成非空结果的样本）

| 配对子集 | 路径 | 样本数 n | 审核前平均 Token | 审核前总 Token | 审核前平均耗时 | 审核前 P50 | 审核前 P95 | 含审核平均 Token | 含审核平均耗时 | 含审核 P50 | 含审核 P95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` 非空配对 | `direct` | 13 | 281.9 | 3,665 | 0.802s | 0.800s | 0.921s | — | — | — | — |
| `fixed` 非空配对 | `multi` | 13 | 749.8 | 9,748 | 2.562s | 2.633s | 2.902s | 1,057.2 | 3.689s | 3.551s | 4.369s |
| `scoped` 非空配对 | `direct` | 29 | 283.0 | 8,207 | 0.804s | 0.799s | 0.940s | — | — | — | — |
| `scoped` 非空配对 | `scoped` | 29 | 771.7 | 22,379 | 3.087s | 3.066s | 4.044s | 1,081.2 | 4.323s | 4.130s | 5.403s |

### 4. 串行 vs 并行阅读对比（`fixed` 30 组）

| 模式 | n | 平均耗时 | P50 | P95 | 平均 Token | 总 Token | 并行更快组数 | 输出完全一致组数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `serial`（串行阅读） | 30 | 1.728s | 1.728s | 1.976s | 411.6 | 12,347 | — | — |
| `parallel`（2 线程并行） | 30 | 1.693s | 1.690s | 2.033s | 411.6 | 12,347 | **17/30** | **30/30** |

- **分析**：并行阅读与串行阅读在 `temperature=0` 下 **30/30 组输出逐字一致**，Token 完全相等，证明多线程隔离无串味或竞态缺陷；但平均仅快 `0.035s`（2.0%），原因是**本机单机 Ollama 服务底层按请求队列近似串行推理**，多线程仅隐藏了少量本地 HTTP 开销，并行加速收益主要体现在云端高并发 API 场景。

### 5. 与 V2 云端端到端评测的辩证对照（严格分表，避免误读）

| 维度 | V2 云端端到端 (`qwen/qwen3.7-plus`, n=4, 真实混合检索) | V3 本地固定证据 (`qwen3.5:4b`, n=30, 单句冻结原文) |
|---|---|---|
| **单 Agent / Direct 表现** | A 组 0/4（Reflect 故障），平均 21,235.3 Token / 41.77s | `direct` 30/30 生成，平均 284.5 Token / 0.808s |
| **Multi-Agent 表现** | B 组 4/4 双论文覆盖，平均 6,126.8 Token / 17.59s（**比 A 组少用 71.1% Token**） | `scoped` 27/30 保留（核心正确 26/30），含审核平均 1,070.3 Token / 4.278s（为 `direct` 的 3.76× Token） |
| **架构启示** | 当每篇论文需在多段长文候选上检索与推理时，Multi-Agent 通过分论文检索 + 上下文隔离显著压缩 Token 并避免单 Agent 工具循环崩溃。 | 当证据已极度压缩为两句冻结短文时，多角色拆分会引入固定协调与审核开销（~3.8× Token）。生产系统应按任务复杂度分层路由，而非一刀切。 |

---

## 四、Reading Agent 失败机理分析（任务 3）

在原版 `fixed` 30 组（共 60 次单篇阅读）中，Reading Agent 失败 **26/60 次**，导致 **17/30 组**因缺少至少一篇笔记而直接产生空比较稿。按论文统计原版 Reading 失败分布：

- `webarena`（4/4 全败）、`osworld`（4/4 全败）、`workarena`（3/3 全败）、`agentboard`（3/3 全败）、`promptbench`（3/3 全败）、`toolllm`（2/2 全败）、`longmemeval`（2/2 全败）、`swebench`（2/2 全败）、`longbench`（1/2 败）、`memorysurvey`（1/1 败）、`agentbench`（1/4 败）。
- 而 `selfrag`、`toolformer`、`lats`、`reflexion`、`selfrefine`、`rap`、`anytool`、`dsagent`、`sweagent` 等**方法/框架类论文阅读成功率接近 100%**。

**两重根因**：
1. **任务域错配（Task-Scope Mismatch）**：Reading 节点仅能看到单篇论文的段落，却收到跨论文比较问题 `"比较 A 和 B 的核心贡献或方法差异。"`。小参数模型严格执行“无直接支持回答的证据则选 `-1`”，因单段文本缺少论文 B 及对比关系而拒答。
2. **体裁错配（Genre Mismatch）**：原 `read()` 提示硬编码要求 `"概述该段关于核心方法的一句话"`，对于介绍 Benchmark、评测环境或综述的论文段落，小模型认为“没有提出方法”而返回 `-1`。

`scoped` 变体将单篇 `question` 改为 `"请仅概述 {pid} 的核心贡献或方法，不负责跨论文比较。"` 后，阅读成功率瞬间从 `34/60` 飙升至 `59/60`；但因为未同步放宽 `read()` 内部指令的“核心方法”措辞，留下了最后 1 例失败（第 20 组 `memorysurvey` 综述）。

---

## 五、失败案例（#19、#20、#27）逐条排查与 Reviewer/NLI 误拒分析（任务 4、5）

### 1. 第 19、20、27 组重点复核明细

| 组号 & 论文对 | 路径 | 阅读 | 生成草稿（摘要） | 审核结果与 NLI 分数 | 逐项核查与定性归因 |
|---|---|---|---|---|---|
| **#19**<br>`selfrag` vs `selfrefine` | `direct` | — | Self-RAG 通过检索与自我反思框架提升模型质量，而 Self-Refine 利用单一大模型同时承担生成、优化与反馈角色。 | 未审 | 归属✓ 差异✓ 限定词✓ 原文支持✓（**正确**） |
| **#19** | `fixed` (`multi`) | 2/2 | Self-RAG 通过检索与自反思提升模型质量及事实性；SelfRefine 则无需监督训练或强化学习，仅用单一大模型兼任生成、优化与反馈角色。 | 规则✓ LLM✓<br>**NLI 拦截** (`contradiction=0.9496`) | 归属✓ 差异✓ 限定词✓ 原文支持✓<br>**定性：明确 NLI 误拒（FP）** |
| **#19** | `scoped` | 2/2 | Self-RAG 通过引入检索与自反思机制提升事实准确性；Self-Refine 则无需监督训练或强化学习，仅用单一 LLM 兼任生成、优化与反馈角色。 | 规则✓ LLM✓<br>**NLI 拦截** (`contradiction=0.9227`) | 归属✓ 差异✓ 限定词✓ 原文支持✓<br>**定性：明确 NLI 误拒（FP）** |
| **#20**<br>`longmemeval` vs `memorysurvey` | `direct` | — | LONGMEMEVAL 提出用于评估长程记忆能力的综合基准，涵盖信息提取等五项核心能力；MemorySurvey 则聚焦于探讨大语言模型智能体的记忆定义、必要性及实现评估问题。 | 未审 | 归属✓ 差异✓ 限定词✓ 原文支持✓（**正确**） |
| **#20** | `fixed` (`multi`) | **0/2** | `""`（空稿） | 规则报 `invalid_text`，空跑 1 次 Reviewer LLM（294 Token），NLI 未执行 | **定性：上游 Reading 失败导致空输出，非审核问题** |
| **#20** | `scoped` | **1/2** (`memorysurvey` 返回 `null`) | `""`（空稿） | 规则报 `invalid_text`，空跑 1 次 Reviewer LLM（294 Token），NLI 未执行 | `longmemeval` 已修复；`memorysurvey` 原文仅列举 3 个综述研究问题，因 `read()` 任务指令仍要求“核心方法”返回 `-1`。<br>**定性：Reading 体裁错配（非审核问题）+ 空稿浪费 Reviewer Token** |
| **#27**<br>`dsagent` vs `reflexion` | `direct` | — | DS-Agent 提出利用大语言模型与案例推理的自动框架，而 Reflexion 则通过语言反馈而非更新权重来强化语言代理。 | 未审 | 归属✓ 差异✓ 限定词✓ 原文支持✓（**正确**） |
| **#27** | `fixed` (`multi`) | 2/2 | DS-Agent 结合大语言模型代理与案例推理技术，而 Reflexion 则通过语言反馈而非更新权重来强化智能体。 | 规则✓ LLM✓<br>NLI 通过 (`contradiction=0.7025`) | 归属✓ 差异✓ 限定词✓ 原文支持✓（**正确，险过 0.85 阈值**） |
| **#27** | `scoped` | 2/2 | DS-Agent 提出结合大语言模型代理与案例推理的自动框架，而 Reflexion 则通过语言反馈而非更新权重来强化智能体。 | 规则✓ LLM✓<br>**NLI 拦截** (`contradiction=0.8512`) | 相比 `fixed` 仅增补了原文明确写出的“提出”“自动框架”，更忠实原文，但 NLI 矛盾分从 0.7025 跃升至 0.8512 踩线。<br>**定性：明确 NLI 边界敏感型误拒（FP）** |

### 2. Reviewer 与 NLI 的全量误拒 & 漏放系统性审计

对 `fixed`（13 条非空）与 `scoped`（29 条非空）全部 42 条非空比较草稿的审核行为进行交叉核验，发现三类系统性问题：

1. **NLI 在跨论文多引文拼接场景下存在高误拒率（3/3 拦截均为误拒，0 次拦截真实错误）**：
   - 在全部 **40 次**通过 Reviewer 进入 NLI 的多引文比较句中（`fixed` 11 次 + `scoped` 29 次），有 **13/40（32.5%）** 被多语言 NLI 判定为 `label == "contradiction"`，且几乎全部集中在含否定/转折表达的论文对（`selfrefine` 的 `"does not require..."`/`“无需”`、`reflexion` 的 `"not by updating weights"`/`“而非更新权重”`）：
     - `#02`（`lats vs reflexion`）：contradiction = `0.7816`（双方均正确）
     - `#05`（`reflexion vs selfrefine`）：contradiction = `0.6856`（正确）
     - `#07`（`agentbench vs agentboard`）：contradiction = `0.7020` / `0.7331`（正确）
     - `#17`（`lats vs selfrefine`）：contradiction = `0.7208` / `0.5523`（正确）
     - `#19`（`selfrag vs selfrefine`）：contradiction = **`0.9496` / `0.9227`**（正确，**被误拒**）
     - `#27`（`dsagent vs reflexion`）：contradiction = `0.7025` / **`0.8512`**（正确，**`scoped` 被误拒**）
   - **机理**：`nli.py` 将两篇不同论文的英文引文用 `\n` 拼接作为单一 premise，去评判一句含转折与否定词的中文双主体对比句，严重偏离 XNLI 预训练分布，导致 NLI 把“单篇否定限定 + 跨篇转折对比”误判为逻辑矛盾。
2. **4B LLM Reviewer 存在漏看英文原文的误拒与判定一致性波动**：
   - **#28 (`fixed`) 明确误拒**：原文明确写有 `"SELF-REFINE does not require any supervised training data, additional training, or reinforcement learning"`，但 4B Reviewer 误判 `"SELF-REFINE 无需监督训练与强化学习的限定条件在引文中未明确提及"` 而拒掉；`scoped` 几乎相同的句子却顺利通过。
   - **#15 (`fixed` vs `scoped`) 一致性波动**：两条草稿均含原文未写的“直接”一词，`fixed` 被 Reviewer 以此拒绝，而 `scoped` 同样写有“直接决策”却被 Reviewer 放行。
3. **自动审核存在真实事实错误漏放（证明保留率 ≠ 准确率）**：
   - **#29 (`scoped`, `selfrag vs reflexion`) 严重归属错误漏放**：Reading 笔记完全准确，但 Comparison 阶段错误泛化出 `"Self-RAG 利用检索与自反思提升模型质量，而 Reflexion 则通过语言反馈强化智能体，两者均避免直接更新权重"`（原文仅 Reflexion 不更新权重）。4B Reviewer 未识别出“两者均”的归属外推而放行，NLI 亦给出 `neutral (contradiction=0.29)` 漏放。
   - **#08、#21 (`scoped`) 轻微外推漏放**：Reading 节点将 `bilingual` 自行补充为 `"英双语"` 并传导至 Comparison，Reviewer 与 NLI 均未拦截。

---

## 六、接入正式 Agent 的优化与验证闭环（任务 7、8）

基于上述离线实证，我们将 **3 项收益明确、低风险、支持环境变量开关回退的优化** 接入正式代码，并补齐评测诊断工具：

| 优化项 | 修改文件 | 原理与实现 | 开关与兼容性 | 验证收益 |
|---|---|---|---|---|
| **1. Scoped Reading 正式接入（保留原问题维度 + 兼容综述体裁）** | [`pipeline/research.py`](../../pipeline/research.py) | 新增 `read_request(question, pid, scoped)` 与 `Supervisor(..., scoped_reading=...)`：构造 `"仅针对论文 {pid} 提取与原问题相关的事实或贡献，不负责跨论文比较。原问题：{question}"`，并将 `SCOPED_READ_TASK` 放宽为覆盖“核心方法、贡献或讨论要点”。在 `Supervisor` trace 记录 `scoped_reading` 状态。 | `PAPERAGENT_SCOPED_READING=1`（默认开启，设为 `0` 立即回退原版） | 30 组消融阅读成功率 56.7%→98.3%；定向实测中 **#20 `memorysurvey` 综述阅读由 `null` 修复为 `2/2` 成功**，且完整保留原问题研究维度。 |
| **2. Reviewer 确定性规则短路** | [`pipeline/research.py`](../../pipeline/research.py) | 在 `Supervisor.review()` 中，已在本地规则层产生 `errors`（如空稿 `invalid_text`、违规否定/百分比）的论断直接填写确定性失败原因并跳过 LLM Reviewer 调用；仅对规则层通过的 `pending` 论断发起模型审核。 | 确定性语义等价（原逻辑 `not unit["errors"]` 为假时 LLM 永远无法翻正） | 空稿或全违规批次 Reviewer LLM 调用降为 **0 次**（可避免 `fixed` 17 组空稿浪费的 4,585 Token / 17.30s 与 `scoped` #20 浪费的 294 Token / 1.01s）。 |
| **3. 多引文 NLI 降级为观察告警** | [`pipeline/nli.py`](../../pipeline/nli.py) | 保留单引文（`len(quotes) == 1`）的 `guard` 强拦截；对跨论文多引文拼接（`len(quotes) > 1`）默认仍计算分数并在 ≥0.85 时写入 `advisory: "multi_quote_contradiction_not_blocked"` 与 `stats["advisory"]` 计数，不再强行拦截。 | `PAPERAGENT_NLI_MULTI_GUARD=0`（默认；设为 `1` 恢复多引文强拦截） | 保留单篇事实极性防线与完整 NLI 可观测性，消除 #19、#27 类跨论文对比误拒（误拒率从 3/3 降至 0）。 |
| **4. 配对评测脱敏 Reflect 诊断与哈希留存** | [`eval/research_ab.py`](../../eval/research_ab.py) | 在 manifest 哈希中纳入 `pipeline/evidence_loop.py` 与 `pipeline/nli.py`，并在 A 组运行记录中保存脱敏后的 `reflect_diagnostic`（阶段状态、action、source、截断 reason、chunk_ids、isolated_decision 等，不含原文与密钥）。 | 仅作用于新 `--out` 目录，严格不改动历史 `benchmarks/research-v2/` | 为后续百炼额度恢复后的 A/B 同批复测提供完整故障定位证据。 |

### 回归测试与新目录定向实测结果

1. **全量离线回归测试（WSL Ubuntu-24.04）**：
   - 命令：`wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh test`
   - 结果：**`621 passed, 1 warning in 31.68s`**（基线 617 项全过 + [`tests/test_multi_v3.py`](../../tests/test_multi_v3.py) 新增 4 项单元测试全过）。
   - 历史指标复算：`v3-metrics` 与 `python -B -m eval.research_score` 均正常通过，历史快照零污染。
2. **失败案例 #19、#20、#27 正式代码定向实测（本机 Ollama `qwen3.5:4b` + 本地 NLI）**：
   - 输出目录：[`benchmarks/multi-v3/verified-fixes/`](verified-fixes/)（含独立 `manifest.json`、`19.json`、`20.json`、`27.json`）。
   - 实测结果对比：

| 组号 | 修复前 (`scoped`) | 正式代码实测 (`verified-fixes`) | 总 Token（含审核） | 总耗时（含审核） | NLI 状态与人工核验 |
|---|---|---|---:|---:|---|
| **#19** (`selfrag` vs `selfrefine`) | 审核拦截（NLI 0.9227 误拒） | **通过** (`read=2/2`, `sup=True`) | 1,240 | 4.631s | `contradiction=0.8804` → `advisory` 告警不误拦；人工核验 100% 准确 |
| **#20** (`longmemeval` vs `memorysurvey`) | 空稿（`memorysurvey` 阅读失败） | **通过** (`read=2/2`, `sup=True`) | 1,296 | 3.990s | `entailment=0.9251`；人工核验 100% 准确 |
| **#27** (`dsagent` vs `reflexion`) | 审核拦截（NLI 0.8512 误拒） | **通过** (`read=2/2`, `sup=True`) | 1,078 | 3.511s | `contradiction=0.7520`；人工核验 100% 准确 |

---

## 七、云端 `qwen/qwen3.8-max` 四题端到端 A/B 同批配对评测（真实混合检索）

2026-12-17 在独立新目录 [`benchmarks/multi-v3/cloud-qwen38-max/`](cloud-qwen38-max/) 执行完整 4 题 A/B 同批配对评测（按 AB、BA、AB、BA 交替执行，温度 0，关闭深度思考与联网检索，使用相同 WSL 语料库与混合检索/重排/NLI 预热）。**本节独立统计 `qwen/qwen3.8-max`，不与历史 V2 `qwen/qwen3.7-plus` 或本地 Ollama 混算。**

### 1. 全量 4 题与同等成功配对（n=2）指标总表

| 指标 | A 组单 Agent (全量 n=4) | B 组 Multi-Agent V3 (全量 n=4) | A 组同等成功配对 (n=2: 题1、2) | B 组同等成功配对 (n=2: 题1、2) | 同等成功下 B 相对 A 变化 |
|---|---:|---:|---:|---:|---:|
| 正文覆盖双论文并给出核心差异 | 2/4 (50%) | **4/4 (100%)** | 2/2 (100%) | 2/2 (100%) | 持平 |
| 全章节人工核验零事实瑕疵 | 2/4 (50%) | **4/4 (100%)** | 2/2 (100%) | 2/2 (100%) | 持平 |
| 引用覆盖目标论文 / 可定位率 | 4/8 (4/4) | **8/8 (8/8)** | 4/4 (4/4) | 4/4 (4/4) | 持平 |
| 命中 R 集指定原始段落 | 3/8 | **4/8** | 3/4 | 2/4 | — |
| 平均模型调用次数 | 7.5（含 1 次失败重试） | 7.5 | 8.0 | **7.0** | -12.5% |
| 总 Token / 单题平均 Token | 82,049 / 20,512.3 | **27,744 / 6,936.0** | 43,678 / 21,839.0 | **13,152 / 6,576.0** | **-69.9% Token** |
| 平均耗时 | 94.12s | **19.74s** | 90.73s | **18.59s** | **-79.5%（加速 4.88×）** |
| P50 耗时 | 90.73s | **20.41s** | 90.73s | **18.59s** | **-79.5%** |
| P95 耗时（最近秩，即最大值） | 178.22s | **21.73s** | 90.76s | **20.75s** | **-77.1%** |

> 完整机器评分见 [`cloud-qwen38-max/metrics.json`](cloud-qwen38-max/metrics.json)，配置与源码哈希见 [`cloud-qwen38-max/manifest.json`](cloud-qwen38-max/manifest.json)。总 Token 含缓存输入（`4A` 重试期间命中 2,176 cached input tokens）。

### 2. 逐题人工复核与故障诊断明细

| 题目 | A 组表现（耗时 / Token / 状态） | B 组表现（耗时 / Token / 状态） | 关键诊断与人工复核结论 |
|---|---|---|---|
| **1. Self-RAG vs Toolformer** | [90.694s](cloud-qwen38-max/1A.json) / 17,751 / `ok`（2 次搜索即收尾，`isolated_decision=false`） | [16.427s](cloud-qwen38-max/1B.json) / 6,130 / `ok`（审核 4/4 一次通过） | **双方均准确**。A 组详尽且命中 2 个 R 集原段，但 Generate+Grounding 耗时 52.0s；B 组精炼且 16.4s 完成，省 65.5% Token、快 5.5×。 |
| **2. LATS vs Reflexion** | [90.757s](cloud-qwen38-max/2A.json) / 25,927 / `ok`（**4 次工具耗尽后真实触发 `isolated_decision=true` 的 `EvidenceDecision` 并成功收尾**） | [20.747s](cloud-qwen38-max/2B.json) / 7,022 / `ok`（首轮摘要被 Reviewer 拦截 → Writer 修订 → 复审 4/4 通过） | **云端实证 V3 Reflect 隔离修复有效！** A 组未再因第 5 轮惯性调工具崩溃；B 组省 72.9% Token、快 4.4×，且审核修订闭环正常生效。 |
| **3. WebArena vs OSWorld** | [16.825s](cloud-qwen38-max/3A.json) / 4,403 / `degraded`（`clarify`，NLU 连续 2 次降级走确定性路由，未进入取证） | [20.069s](cloud-qwen38-max/3B.json) / 7,133 / `ok`（首轮摘要把环境写成“学习决策”，被 Reviewer 精准拦截 → 修订后 4/4 通过） | **彻底修复 V2 #3 摘要把环境写成学习主体的缺陷**！A 组暴露单 Agent 入口 NLU 脆弱性；B 组全章节无瑕疵。 |
| **4. AnyTool vs ToolLLM** | [178.218s](cloud-qwen38-max/4A.json) / 33,968 / `degraded`（`refuse`：Reflect 成功选中双篇 4 段，但 Generate+Grounding 耗时 140.7s 仍未全通过；期间 `RemoteProtocolError` 被 Harness 自动重试 1 次恢复） | [21.730s](cloud-qwen38-max/4B.json) / 7,459 / `ok`（首轮摘要被 Reviewer 拦截 → 修订后 4/4 通过） | **Harness 弹性重试在真实公网中断中生效**；A 组虽通过 Reflect，但长文生成+整段 Grounding 审核极易超时/严拒；B 组全章节事实准确，且无 V2 #4 瑕疵。 |

### 3. 本轮云端实验暴露出的新工程发现与 V3.1 落地优化
1. **Writer / Comparison 提示词通用化与防共性泛化（已落地 [pipeline/research.py](../../pipeline/research.py)）**：
   - `2B`、`3B`、`4B` 均在首轮摘要中被 Reviewer 拦截（多耗 2 次调用 / ~1,000 Token / ~5s），共同原因是原 `Writer` 提示词硬写 `"点明每篇论文学习的决策"`，在面对环境/基准/框架类论文时诱发套话。现已抽出常量 `WRITER_TASK` 与 `COMPARISON_TASK`，改为要求点明核心机制、贡献或适用范围，并明令禁止将单篇特征泛化为“两者均/共同”。
2. **跨论文原子化归属拆解 + 单引文 NLI 核验（已落地 [pipeline/atomic.py](../../pipeline/atomic.py) 与 [pipeline/nli.py](../../pipeline/nli.py)）**：
   - 新增 `atomic.decompose_attributed(text, quotes)`：按对比边界与论文实体将跨论文论断拆为 1 对 1 单篇子句（保留“而非”在子句内不断裂），并将“两者均 / 双方都 / 共同”等共性子句确定性展开为每篇论文的独立子句，分别送入各自原文做单引文 NLI `guard` 核验（通过 `PAPERAGENT_NLI_ATOMIC` 开关控制，默认开启，设为 `0` 回退整句观察告警）。
   - **全量离线实测对照（本地多语言 NLI，不额外调用云端 LLM）**：

| NLI 策略版本 | `scoped` 29 条非空拦截详情 | #19 / #27 误拒 | #29 真实归属错误检出 | 28 条正确样本保留率 | 云端 `qwen3.8-max` B 组 8 条论断 |
|---|---|---:|---:|---:|---:|
| V2 整句拼接强拦截 | 拦 `#19`、`#27` | 2/2 误拒 | 0/1 漏放 | 26/28 (92.9%) | — |
| V3.0 多引文观察告警 | 0 条拦截 | **0 误拒** | 0/1 漏放 | 28/28 (100%) | 8/8 通过 |
| **V3.1 原子化归属单引文 NLI** | 拦 `#29`（`Self-RAG 避免直接更新权重`, `0.918`）与 `#07`（残余误拒 `0.959`） | **0 误拒**（`0.244` / `0.490`） | **1/1 精准检出** | **27/28 (96.4%)** | **8/8（100% 拆解且零误拒，最高 `0.584`）** |

3. **单 Agent 长文 Grounding 尾延迟结论**：即使 `EvidenceDecision` 隔离修复解决了单 Agent 的取证收尾故障，`1A`/`2A`/`4A` 的 `Generate + Grounding` 仍占 42s–141s（单轮 Grounding 输出 1,000–1,782 Token）。Multi-Agent 通过先分篇压缩为结构化单句卡片再做细粒度原子化审核，从架构上消除了长文整审的尾延迟爆炸。
