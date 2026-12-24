# PaperAgent V3.2 · AI Agent 产品需求文档（PRD）

| 文档属性 | 内容 |
|---|---|
| **产品名称** | PaperAgent · 可信跨论文科研多智能体工作台 |
| **文档版本** | V3.2（160 篇规模化正式封版） |
| **更新日期** | 2026-12-21 |
| **产品形态** | 本地私有化单用户 Linear × Claude 极简风 Web 工作台（`127.0.0.1:8012`）+ CLI 终端 |
| **模型架构** | 云端主推理 `qwen/qwen3.8-max` + 本机验证 `qwen3.5:4b` + 本地专用小模型（BGE-M3 / Reranker / XNLI） |
| **语料与门禁基线** | **160 篇** LLM / RAG / Agent / CV 顶会论文库（`12,834` 块含 `1,486` 表格块 / `1,617` 张表）· **13 条 Prompt SHA-256 哈希锁** · **6 级离线 CI 门禁（`674 passed`）** |

---

## 一、业务价值与用户价值

### 1.1 为什么一定要用大模型？（不可替代性、效果与成本论证）

科研论文阅读与跨论文横向分析属于**高知识密度、非结构化、强推理且零容错**场景。传统技术路线与纯大模型各有致命短板：

| 技术方案 | 核心局限 | 本产品为什么必须采用「大模型 + 确定性工程 + 专用小模型」 |
|---|---|---|
| **传统检索 / 规则 / 关键词系统** | 只能返回原始英文片段，无法理解中文跨语言语义提问（如“训练成本比 RLHF 低多少”），更无法自动提炼 2–4 篇论文的核心机制差异与适用条件 | **大模型的不可替代性**：① 跨语言深度语义理解与科研术语对齐；② 跨段落信息综合（把 Introduction 方法与 Experiments/Table 指标融合为一句话结论）；③ 跨论文结构化对比与抽象归纳 |
| **纯大模型（长上下文直塞 PDF）** | ① 160 篇 PDF 远超单次上下文窗口且费用极高；② 易出现**归属错配与幻觉**（如将单篇的“无需更新权重”泛化为“两篇均如此”）；③ 无法做字符级 PDF 原文回溯高亮 | **工程与小模型协同的价值**：① BGE-M3 + BM25 混合召回把 160 篇（`12,834` 块）压缩到每篇 Top-5 候选（Hit@1 `32/32`, P95 `469.8 ms`），将单次输入压低至千级 Token；② 确定性规则 + 本地 XNLI 把核验成本下沉至零 API 费用；③ Multi-Agent 作用域隔离使云端同等成功任务相比单 Agent **省 69.9% Token、快 4.88×** |

**核心结论**：大模型在这里承担**不可替代的语义理解、跨段提炼与横向对比推理**；而确定性检索、规则预检、原子化本地 NLI 与有限图编排则负责**把效果做到可信（零幻觉放行）、把成本和延迟压到可用区间**。

### 1.2 竞品分析与差异化定位

| 维度 | 通用大模型 + 传 PDF（ChatGPT / Kimi 等） | NotebookLM | Elicit / Consensus | **PaperAgent V3.2（本产品）** |
|---|---|---|---|---|
| **数据隐私与本地化** | 需上传云端，单次附件受限 | 强依赖云端 Google 生态 | 依赖平台公开文献库 | **本地私有论文库（SQLite + FAISS）**，原始 PDF 与笔记完全留在本地 |
| **跨论文对比架构** | 单上下文直塞，易串台/泛化 | 支持多源问答，偏通用综述 | 擅长文献表格抽取，少深度追问 | **自动路由 + Multi-Agent 有限研究图**，单篇作用域隔离 + Top-2 互补段落汇聚 |
| **幻觉控制与可信防线** | 依赖模型自觉，无独立复核 | 引用段落定位，无外部 NLI 拦截 | 侧重摘要提取，无多防线阻断 | **三层可信防线**（确定性子串/数字/否定预检 + LLM Reviewer + 跨论文原子化 NLI 强拦截） |
| **学术表格解析** | 依赖黑盒解析 | 黑盒处理 | 结构化字段抽取 | **PyMuPDF + LaTeX `booktabs` 自动拆行转 Markdown + 重复表头防断表切块** |
| **溯源与科研工作流** | 难以回到 PDF 精确位置 | 侧栏跳转摘录 | 外部跳转原文 | **PDF 字符级跨页高亮 + 表格行高亮 + 划线批注存笔记 + 跨模式多轮追问** |
| **成本与工程可控性** | 黑盒计费、不可定制 | 不可自托管 | 订阅制 | **增量向量索引（189.6× 提速 / 4.21s 原子发布）+ 哈希链断点续跑（`-53%` 故障调用）+ Prompt 哈希锁 + 6 级离线 CI 门禁与内置评测看板** |

**差异化定位**：面向**注重事实可核验性、私有顶会库管理、低延迟流式研究与可控 API 成本**的 AI 研发人员与硕博研究者，提供“**自动分流对比 → 三层审核兜底 → 原始 PDF 字符级溯源 → 多轮深挖追问**”的端到端科研工作台。

### 1.3 产品目标（量化北极星与分阶段基线）

| 目标维度 | 核心指标 | V3.2 目标阈值 | 当前实测达成（严格口径） |
|---|---|---|---|
| **可信准确（北极星）** | 跨论文审核通过率与零幻觉放行 | 审核通过率 `≥ 95%`，归属外推/伪数字 `0` 放行 | 云端 V3.0 B 组 `4/4` 全零瑕疵；V3.2 C1 `4/4` 通过、原子 NLI `0` 误拒；`#29` 归属外推精准拦截（`0.918`） |
| **交互体验** | 跨论文研究首张有效发现卡片 TTFT | `< 12s`（较阻塞终稿降 `≥ 40%`） | 云端 `qwen/qwen3.8-max` 实测首卡 **`9.93s`** vs 终稿 `20.60s`（**`-51.8%`**） |
| **规模化检索** | 160 篇四领域混合召回 Hit@1 & 开放主题覆盖 | Hit@1 `≥ 95%`，P95 `< 500 ms` | **160 篇库 32 题 Hit@1 `32/32 (100%)`**，P95 **`469.8 ms`**，45 题消歧 **`45/45 (100%)`**，开放主题宽召回目标族覆盖 **`70.5% → 89.6%`** |
| **成本与效率** | 跨论文对比相对单 Agent Token / 耗时降幅 | Token 降 `≥ 50%`，提速 `≥ 3×` | 云端同等成功配对 (n=2)：Token **`-69.9%`**，耗时 **`-79.5%`（4.88×）** |
| **工程维护成本** | 增量入库索引重建耗时 & 离线 CI 回归 | 单篇增量 `< 15s`，CI 100% 离线通过 | 40→41 篇增量 **`9.49s`（189.6×）**；80→160 篇 100% 复用原 80 篇 `6,288` 向量、原子发布 **`4.21s`**；6 级 CI **`674 passed`**（13 条 Prompt 零漂移） |

---

## 二、详细功能与非功能需求

### 2.1 功能需求清单（按优先级分层）

| 优先级 | 模块 | 核心需求描述 | 边界与异常兜底 |
|---|---|---|---|
| **P0** | **文档入库与表格解析** | 支持 PDF / Markdown / TXT 拖入上传；PDF 自动识别表格（含 LaTeX `booktabs` 无内横线合并行拉链拆行）转 Markdown，超大表按行切分并重复表头；FAISS 增量重建复用未变分块向量 | 单文件上限 50 MB；扫描版无文字 PDF 明确提示先 OCR；单篇表解析异常自动降级普通文本提取不中断入库 |
| **P0** | **复杂度感知自动路由与宽召回目录** | 无需手动输入 `/research`，自动识别问题中的 2–4 篇本地论文并做最长区间覆盖消歧（区分 `SAM/SAM 2/Grounded SAM`、`FlashAttention 1/2/3`、`DeepSeek-V2/V3/R1`、`Qwen2/2.5/2-VL` 等）；超过 40 篇目录时通过 `select_planner_catalog` + `HybridSearcher.candidates(limit=120)` 按论文配额（每篇至多 2 块）宽召回至多 32 篇不同论文并强制锁定 `named` | 支持 `/research` 强制触发与 `PAPERAGENT_AUTO_ROUTE=0` 开关关闭；160 篇开放主题候选论文覆盖从 `14.2` 篇提升至 `29.2` 篇（`+105.6%`） |
| **P0** | **Multi-Agent V3.2 跨论文研究** | 执行 `Planner → Search → 并行 Scoped Top-2 Reading → Comparison → Writer → 三层审核`；每篇论文支持按需选取 1–2 个互补段落（方法 + 实验/超参数/局限） | 任一必要论文检索或阅读无直接证据时，明确返回 `clarify` 拒绝对空证据硬编；摘要未通过时最多受限修订 1 次 |
| **P0** | **三层可信 RAG 审核防线** | 防线 1 确定性校验（连续子串、精确百分比、范围否定/基线词）失败即短路；防线 2 LLM Reviewer 逐条核验；防线 3 跨论文按 `paper_id` 分组原子拆解 + 共性展开 + 本地 XNLI 拦截 | 本地 NLI 推理异常或超 512 Token 时安全降级保留前两层防线，绝不崩溃阻断服务；未通过论断强制隐去为“证据审核未通过，已省略该结论” |
| **P0** | **阶段级 SSE 流式渲染** | 通过 `/api/jobs/{job_id}/events` 快照式 SSE 推送 `route/plan/search/reading_card/comparison/summary/review` 阶段卡片，前端展示 5 步流水线与逐篇发现卡，终稿到达后平滑切换带引用按钮正文 | 浏览器刷新或断线重连直接拉取最新完整快照，不丢失、不重复；实时渲染严格禁用 `innerHTML` 防 XSS |
| **P0** | **单 Agent 精读与跨模式记忆衔接** | 单篇深问与对前序研究报告的追问走 `LocalEvidenceLoop`（上限 4 次只读工具 + 预算耗尽全覆盖 `EvidenceDecision` 隔离收尾）；Multi-Agent 结束时通过 `record_research_turn()` 仅回写审核通过事实、裸 `chunk_id` 与参考文献列表到 `ResearchMemory` | 未通过 Reviewer/NLI 的草稿严禁写入 `ResearchMemory`；`Grounding` 兼容编号列表/缩写切句与带引文 `limitation` |
| **P1** | **PDF 溯源阅读器、多选对比与导出** | 点击回答中 `[1] [2]` 打开右侧原始 PDF，自动定位并高亮引用段落或 Markdown 表格对应行；论文库支持四领域实时筛选与勾选 2–4 篇「一键发起多智能体对比」；报告支持一键复制/导出 Markdown 与 BibTeX | 原始 PDF 缺失时自动回退外部来源链接；单次多选上限 4 篇防上下文溢出 |
| **P1** | **故障韧性、个人档案与内置评测看板** | 请求重试、熔断器、SQLite 哈希链 Checkpoint 断点恢复；跨会话个人研究档案；Web 侧栏内置只读「评测看板」（`GET /api/benchmarks`）实时展示云端/本地分口径指标、80→160 篇扩展对比、6 级 CI 门禁与 13 条 Prompt 哈希锁状态 | 联网模式默认关闭；评测看板零云端 API 消耗且严禁暴露 Prompt 原文或本地密钥 |

### 2.2 非功能需求（NFR）
- **安全与隐私**：严禁日志/界面打印 `.env` 密钥；百炼云端硬锁 `qwen/qwen3.8-max`；全站强制 `TrustedHostMiddleware`、`X-PaperAgent` CSRF 校验、CSP 响应头与 `Cache-Control: no-store`。
- **可观测与成本透明**：每轮输出阶段耗时 Trace、真实调用级 Token 明细（强制断言 `reported_calls + failed_calls == call_count`）与会话上下文估算。

---

## 三、业务流程图（用户视角 · 业务落地全链路）

```mermaid
flowchart TD
    A["1. 准备本地论文库: 拖入 PDF / Markdown / TXT"] --> B["2. 表格结构化提取 + 增量向量索引 (FAISS 复用)"]
    B --> C{"3. 用户在问答空间提问"}

    C -->|"基础概念 如 RAG 是什么"| D["直接生成通识解释 (零检索/零假引用)"]
    C -->|"单篇精读 / 追问刚才报告细节"| E["单 Agent 精读与溯源模式"]
    C -->|"点名 2-4 篇对比 或 /research"| F["自动进入 Multi-Agent 跨论文研究模式"]

    F --> F1["4.8s 看到目标论文规划卡 + 5 步进度条"]
    F1 --> F2["~9.9s 抢先弹出首张论文双段发现卡与原文摘录"]
    F2 --> F3["依次预览跨论文比较与摘要草稿 (标注待审核)"]
    F3 --> F4["三层审核 + 原子 NLI 核验完成 -> 切换正式终稿"]

    E --> E1["毫秒级直达前序裸 chunk_id 或混合检索取证"]
    E1 --> E2["流式输出精简带引回答 + Grounding 核验"]

    F4 --> G["5. 点击 [1][2] 跳回右侧原始 PDF 跨页/表行高亮"]
    E2 --> G
    D --> H["结束本轮或继续多轮对话"]
    G --> G1["划线批注 / 存笔记 / 导出 Markdown"]
    G --> G2["紧接追问具体实验细节 (自动携带 ResearchMemory)"]
    G2 --> C
```

**用户视角业务闭环说明**：
1. **入库准备**：用户拖入 PDF 后系统自动做 `booktabs` 表格转 Markdown 与增量向量化，论文状态变为“已加入检索”。
2. **无感分流**：用户像日常科研讨论一样直接提问，无需记忆 `/research` 指令；系统自动区分通识概念、单篇精读、多篇对比与报告追问。
3. **渐进式获取价值**：跨论文研究无需干等 20 秒，约第 5 秒看到规划目标，第 10 秒即可阅读首篇论文的核心机制与实验摘录，审核完成后一键切换带溯源终稿。
4. **验证与沉淀**：点击任意引用角标即在右侧原始 PDF 中高亮核对，可一键存笔记或直接就某篇细节发起下一轮追问。

---

## 四、系统流程图（Agent Workflow 架构流）

```mermaid
flowchart TD
    IN["HTTP POST /api/sessions/{id}/messages"] --> JOB["Workspace 单 Worker 队列 + LiveJob SSE 快照"]
    JOB --> RT{"Complexity Router (pipeline/router.py)"}

    subgraph SingleWF["Workflow A: Single-Agent 取证与生成 (pipeline/orchestrator.py)"]
        S1["Guardrails (规则+语义域判定)"] --> S2["NLU (容错溯源重写 + 实体/约束提取)"]
        S2 --> S3["LocalEvidenceLoop (上限 4 次只读工具: search_papers / retrieve_chunk)"]
        S3 -->|"参数缓存 · 段落去重 · 双探针停查"| S4{"工具预算耗尽?"}
        S4 -->|"否: 自主输出判定"| S6["Reflect 证据决策"]
        S4 -->|"是: 单篇+比较全覆盖"| S5["EvidenceDecision 上下文隔离收尾 (剥离工具历史)"]
        S5 --> S6
        S6 --> S7["ContextBudget 预算投影 + 精简 Generate"]
        S7 --> S8["Grounding 三层审核 (切句保护 + 精确引文 + NLI) + 最多 1 次修复"]
        S8 --> S9["MemoryStage 更新 ResearchMemory"]
    end

    subgraph MultiWF["Workflow B: Multi-Agent V3.2 研究图 (pipeline/research.py)"]
        M0["Supervisor 底座 (预算/熔断/SQLite 哈希链 Checkpoint)"] --> M1["宽召回按论文限额去重 select_planner_catalog (若>40篇: limit=120 · 每篇限2块 · 锁定 named)"]
        M1 --> M2["Planner: 选 2-4 篇论文 + 英文检索词 (SSE: plan)"]
        M2 --> M3["Search: 按 paper_id 隔离 Hybrid 召回 Top-5 (SSE: search)"]
        M3 --> M4A["ThreadPool Worker 1: Scoped Top-2 Reading A (四槽顺序接地)"]
        M3 --> M4B["ThreadPool Worker 2: Scoped Top-2 Reading B (四槽顺序接地)"]
        M4A -->|"as_completed 抢先 SSE: reading_card"| M5["Comparison: 跨论文差异对比 禁单篇泛化 (SSE: comparison)"]
        M4B -->|"as_completed 抢先 SSE: reading_card"| M5
        M5 --> M6["Writer: 100字内研究摘要 (SSE: summary)"]
        M6 --> M7["防线 1: trusted.verify + scope_errors (失败直接短路 0 LLM)"]
        M7 -->|"通过"| M8["防线 2: LLM Reviewer 逐条核验"]
        M8 -->|"通过"| M9["防线 3: 按 paper_id 分组原子拆解 + 共性展开 + 本地 XNLI"]
        M9 -->|"摘要未通过且有已通过论断"| M10["Writer 受限修订 1 次 -> Reviewer 复审"]
        M9 -->|"全部完成 (SSE: review)"| M11["组装终稿报告 + 多 chunk_ids 引用映射"]
        M10 --> M11
        M11 --> M12["record_research_turn(): 仅回写通过论断 + 裸 chunk_id + 参考文献至 ResearchMemory"]
    end

    RT -->|"single_agent / follow_up_provenance"| S1
    RT -->|"multi_agent (auto / /research)"| M0
    M12 -.->|"跨模式状态持久化 (SQLite sessions)"| S2
    S9 --> SAVE["落盘 jobs + job_traces + SSE complete"]
    M12 --> SAVE
```

---

## 五、模型选型策略（从小参数模型起步验证的梯度路线）

本项目严格遵循 **「专用小模型兜底确定性子任务 → 本地小参数 LLM 低成本高频验证架构 → 云端强模型验收上线」** 的工程选型方法论：

### 5.1 全链路分层模型矩阵

| 任务层 | 选用模型 | 运行位置 | 选型理由与实测表现 |
|---|---|---|---|
| **语义向量检索** | `BAAI/bge-m3` + BM25（Jieba） | 本地 CPU | 支持中英跨语言检索与长文段落，零 API 成本；**160 篇库（`12,834` 块）32 题四领域 Hit@1 `32/32 (100%)`**，MRR@5 `1.0000`，P95 `469.8 ms` |
| **精排模型** | `BAAI/bge-reranker-v2-m3` | 本地 CPU | 单 Agent 精读模式可选二阶段重排，提高 Top-K 相关段排序质量 |
| **事实矛盾判别（防线 3）** | 本地多语言 XNLI (`0a71e92a...`) | 本地 CPU | 相比再调一次云端 LLM 做二次审核，**0 API 费用、延迟 `25–311 ms`**；结合原子化拆解实现云端 `0` 误拒并检出 `#29` 归属外推（`0.918`） |
| **架构与 Prompt 离线验证模型** | **Ollama `qwen3.5:4b`** (`think=False, temp=0`) | 本地零成本 | **小参数起步验证的核心载体**：高频迭代 30 组固定证据消融与 8 组 Top-2 消融；小模型对 Prompt 歧义与 Schema 顺序极度敏感，能提前暴露强模型掩盖的结构性缺陷（如跨论文作用域错配、先指针后事实盲区） |
| **生产主推理模型** | **百炼 `qwen/qwen3.8-max`** (`enable_thinking=False, temp=0`) | 云端（代码级独占锁） | 停用 `qwen/qwen3.7-plus` 统一收敛至 `qwen3.8-max`：关闭默认长思考显著降低单阶段延迟，配合 Multi-Agent 小 Schema 实现 4/4 全零瑕疵、Top-2 选段 `2/2 (100%)`、单次报告仅 `6.5k–8.3k` Token |

### 5.2 为什么“从小参数模型开始验证”带来巨大工程收益？
1. **低成本放大 Context Engineering 问题**：在 `qwen3.5:4b` 上，原版跨论文 Prompt 阅读成功率直接跌到 `56.7%`，逼迫我们精准定位出“任务域错配 + 体裁错配”，改造 `Scoped Reading` 后 4B 模型直接跃升至 **`98.3%`**。
2. **提前暴露 JSON Schema 生成顺序缺陷**：在 `qwen3.5:4b` 上测试 Top-2 互补段落时，初版 `index → secondary_index → finding` 出现 **`0/8` 触发双段**，由此催生出「结构化 `id+section` 段落 + 四槽先事实后编号 `finding → index → secondary_finding → secondary_index`」设计——不仅把 4B 触发率拉升到 `4/8`，迁移到云端 `qwen/qwen3.8-max` 后更直接达成 **`2/2 (100%)` 精准跨节选段**。
3. **未来混合大小模型路由预留**：架构层面已实现 `Supervisor(model=...)` 节点级解耦，后续可将 `Planner` / 简单单段提取下沉至本地 7B/14B 模型，仅将 `Comparison` 与 `Reviewer` 留在云端强模型，进一步压缩 30%–40% 推理成本。

---

## 六、Prompt 文档化管理与版本治理（已工程落地）

### 6.1 Prompt-as-Code 注册表（13 条生产受控 Prompt）

项目已通过 **[`pipeline/prompt_registry.py`](../pipeline/prompt_registry.py)**、锁文件 **[`prompts/registry.json`](../prompts/registry.json)**（清单指纹 `9f75c1db`）与 **[`prompts/CHANGELOG.md`](../prompts/CHANGELOG.md)** 落地代码级 Prompt 治理，涵盖 Multi-Agent（9 条）与 Single-Agent（4 条）全部核心节点，并自动通过 `TurnTrace.bind_prompt()` 在每轮 Trace 与前端「查看回答过程」中记录无泄漏的 `prompt_id@version#short_hash` 快照：

| Prompt ID | 版本 | 所属阶段 | 绑定评测集 | 核心约束与演进记录 |
|---|---|---|---|---|
| `multi.planner` | `v3.0` | Planner | `eval/scale_80.py` | 规划 2–4 篇最相关不同论文及简短英文检索词 |
| `multi.reading.scoped_single` | `v3.1` | Reading | `eval/reader_scope.py` | 单篇作用域 + 兼容方法/贡献/讨论要点（4B 成功率 `56.7% → 98.3%`） |
| `multi.reading.scoped_multi_passage` | `v3.2` | Reading | `eval/multi_passage_ab.py` | 四槽先事实后编号（`finding → index → secondary_finding → secondary_index`），4B 触发 `0/8→4/8`、云端 `2/2 (100%)` |
| `multi.reading.legacy_single` / `legacy_multi_passage` | `v3.0` / `v3.2` | Reading | `eval/reader_scope.py` / `multi_passage_ab.py` | 保留旧版非 scoped 消融基线，确保历史实验可复现 |
| `multi.comparison` | `v3.1` | Comparison | `eval/multi_ablation.py` | 禁将单篇限定条件泛化为“两者均/共同”，遏制 `#29` 归属外推 |
| `multi.writer.summary` / `multi.writer.revise` | `v3.2` | Writer | `eval/v32_cloud_verify.py` | ≤100 字非外推摘要；首轮审核失败时基于已通过论断受限压缩（≤80 字） |
| `multi.reviewer` | `v3.1` | Reviewer | `eval/multi_ablation.py` | 先写 30 字依据或缺口再判布尔，前置确定性规则短路（违规稿 0 LLM 调用） |
| `single.evidence_loop.system` | `v3.2` | Reflect | `eval/reflect_replay.py` | 只读工具 4 次预算 + 追问优先 `retrieve_chunk(chunk_id, context=0)` |
| `single.evidence_loop.final_isolated` | `v3.2` | Reflect | `eval/reflect_replay.py` | 预算耗尽全覆盖上下文隔离终判，彻底消除工具调用惯性崩溃 |
| `single.generate.grounded` | `v3.2` | Generate | `eval/v32_cloud_verify.py` | 逐段自包含引用与溯源追问边界约束 |
| `single.grounding.audit` | `v3.2` | Grounding | `eval/v32_cloud_verify.py` | 配合 strict JSON `quotes` 模板与切句保护，消除 C2 格式崩溃 |

### 6.2 Prompt 版本管理与 CI 防漂移门禁（已接入 `.\CI.cmd` 第 3 关）

每次修改任意注册 Prompt，均受 **CI 第 3 关 `prompt_registry_integrity`** 强制拦截，必须走完以下 **4 步闭环**：
1. **递增版本与刷新锁文件**：在 `pipeline/prompt_registry.py` 修改正文并递增 `vX.Y` 后，执行 `python -m pipeline.prompt_registry --write --verify` 更新 `prompts/registry.json` 的 SHA-256 哈希锁并在 `prompts/CHANGELOG.md` 记录变更动因；若仅改 1 个字符而未更新锁文件或日志，`.\CI.cmd` 立即报错并提示需重跑对应的 `eval_suite`；
2. **Trace 级版本可观测（零原文泄漏）**：每次运行时由 `TurnTrace.bind_prompt()` 落盘 `prompt_id@version#short_hash`，Web 前端「查看回答过程」与「评测看板」仅展示版本指纹与校验状态，严禁暴露 Prompt 原文；
3. **离线回归 + 本地小模型消融验证**：必跑 `.\CI.cmd`（**6 级门禁 + 674 项 pytest**）；涉及 Reading / Comparison / Writer / Reviewer 变更须先在本机 `qwen3.5:4b` 消融集（30 组或 8 组）验证正向指标不退化、NLI 误拒不上升；
4. **云端抽样验收与快照存档**：重大升级后执行 2–4 题 `qwen/qwen3.8-max` 云端复测，生成独立目录快照（绝不覆盖历史快照）。

---

## 七、微调规划与数据集建设（SFT / DPO）

### 7.1 当前定位：为什么 V3.2 坚持“先 Context Engineering，后微调”？
- **诚实基线**：V3.2 当前**未训练任何自定义模型权重**。通过作用域隔离、四槽顺序接地、确定性规则短路与原子 NLI，在不花一分钱 GPU 训练成本的前提下，已在 `qwen/qwen3.8-max` 上达成 `4/4` 零瑕疵与 Top-2 `2/2 (100%)`。
- **微调的真正触发点（来自真实消融数据）**：在本地 `qwen3.5:4b` 8 组 Top-2 消融中，4B 模型已能 50% 触发双段，但在 5 段候选里仍出现相邻 chunk 编号混淆（如 `selfrag:0054` vs `0055`），导致 4B 双维过审率停留在 `2/8 (25%)`。当业务需要**完全脱离云端 API、用私有化 4B/7B 小模型替代 `qwen3.8-max`** 时，即进入微调阶段。

### 7.2 微调数据集构建方案（基于项目现有数据资产即可直接生产）

| 数据集子集 | 任务目标 | 数据来源与构造方式 | 样本格式（JSONL） | 计划规模 |
|---|---|---|---|---|
| **Set-A：Reading 四槽接地 SFT** | 消除小模型 Top-2 编号混淆，提升跨段互补抽取精度 | 用 `qwen/qwen3.8-max`（Teacher）在 80 篇库（`6,288` 块含 `629` 表格块）自动生成单维/双维查询轨迹，仅保留**通过 `trusted.verify` + `Reviewer` + 本地 XNLI 三重审核**的轨迹 | `messages`: `[system(P-READ-TOP2), user({question, paper, passages:[{id,section,text}]}), assistant({finding, index, secondary_finding, secondary_index})]`（含 30% 单段 `secondary_index=-1` 负例与 10% 无证据 `index=-1` 拒答例） | 3,000–5,000 条 |
| **Set-B：Reviewer & Grounding 审校 SFT** | 强化小模型严格 JSON 格式与逐条细粒度判据 | 收集历史 `job_traces` + 人工合成错误样本（篡改百分比、偷换比较基线、删除限定条件、夸大单篇归属），生成“30字精准定位缺口 + `supported: false`”示范 | `messages`: `[system(P-REVIEW), user({claim_i:{text, quotes}}), assistant({claim_i:{reason, supported}})]` | 2,000–3,000 条 |
| **Set-C：防归属外推 DPO 偏好对** | 根治“两者均/共同”跨论文幻觉外推 | 基于 `#29` 类真实 Badcase 批量构造对比样本：`chosen` = 严格区分两篇各自条件的对比句，`rejected` = 将单篇特征泛化为“两者均”的越界句 | `{prompt, chosen, rejected}` | 1,000–1,500 对 |

### 7.3 数据质量治理与防泄漏规范
1. **严格按 `paper_id` 切分（Paper-Disjoint Split）**：160 篇论文按 `120 篇训练 / 20 篇验证 / 20 篇盲测` 隔离切分，严禁同一篇论文的不同分块同时出现在训练集和测试集，杜绝背题虚高。
2. **自动化三层去噪清洗**：所有 Teacher 蒸馏样本必须过 `trusted.verify()`（精确子串/百分比）+ `scope_errors()` + 本地 XNLI（`contradiction < 0.3`）过滤，淘汰所有带幻觉的合成标签。
3. **训练方案与验收门槛**：采用 LoRA / QLoRA（`r=16, alpha=32`）在 `Qwen3-4B` / `Qwen2.5-7B` 上做 SFT + DPO；验收门槛设为在 10 篇盲测论文的严格跨段 Top-2 测试集上，双维过审率从基线 `25%` 提升至 **`≥ 80%`**，且 NLI 误拒率 `< 2%`、零格式崩溃。

---

## 八、评测集体系（构建、标准、执行流程与长期维护）

### 8.1 分层评测集构建（6 层金字塔，全部已落地）

| 评测层级 | 评测集名称与路径 | 样本规模与构成 | 核心考察能力 |
|---|---|---|---|
| **L1 单元与不变量层** | `tests/` + `scripts/ci_gate.py` | **674 项 pytest** + **6 级门禁**（含 13 条 Prompt SHA-256 锁、`reflect_replay`、XSS/CSP、160 篇 45 题消歧、百炼模型锁） | 核心组件契约、Prompt 防漂移、安全红线、历史 Bug 永不回归 |
| **L2 检索与路由层** | `benchmarks/PaperAgent-R100.html` + `eval/scale_80.py` + `eval/scale_160.py` | R100 50 题 + 80 篇基线 + **160 篇库 45 题跨家族消歧 + 32 题四领域检索（LLM/RAG/Agent/CV 各 8 题）+ 12 题开放主题多样性 + 16 题命名实体保留** | 跨语言召回、家族姐妹论文消歧、开放主题宽召回多样性、P95 延迟扩展性 |
| **L3 单模块消融层（本地 4B）** | `eval/multi_ablation.py` + `eval/reader_scope.py` + `eval/multi_passage_ab.py` | **30 组固定证据配对** + **8 组严格跨段多维复合题**（7 组严格跨段 + 1 组单段对照） | 剥离检索噪声，纯测 Context Engineering 作用域隔离、四槽 Top-2 选段与原子 NLI |
| **L4 故障韧性层** | `eval/fault_injection.py` | Web Worker 注入 `RemoteProtocolError` ×2 | 重试、熔断与 SQLite 哈希链 Checkpoint 恢复收益 |
| **L5 云端端到端 A/B 层** | `eval/research_ab.py` + `eval/v32_cloud_verify.py` | V3.0 **4 题配对 A/B** + V3.2 **3 题综合验收 + C2 复测**（`qwen/qwen3.8-max`） | 真实混合检索端到端完成率、Token/延迟、SSE TTFT、Top-2 强模型选段率、跨模式追问衔接 |
| **L6 人工盲核层** | `benchmarks/multi-v3/REPORT.md` | 对全部生成报告逐条对照原文摘录核验 | 捕捉自动化指标漏掉的细微语义偏移、归属外推（如 `#29`）与综述体裁适配问题 |

### 8.2 四维量化评测标准

1. **检索与路由质量**：`Hit@1`、`Hit@5`、`nDCG@5`、姐妹实体精确匹配率（Exact Set Match）、路由准确率、截断保留率、检索 P50/P95 延迟。
2. **事实可信与幻觉防御**：审核通过率、引用绑定准确率、NLI 误拒率（FP）、归属外推/伪百分比检出率（Recall）、人工盲核事实瑕疵数（目标为 `0`）。
3. **任务完成与交互体验**：端到端任务完成率、多维复合题双维覆盖且过审率、SSE 首张阅读卡延迟（TTFT）与总耗时 P50/P95。
4. **成本与工程稳定性**：平均/峰值输入输出 Token、故障注入调用降幅、增量索引向量复用率与加速比、计费审计恒等式（`reported_calls + failed_calls == call_count`）。

### 8.3 标准化评测执行流程（Evaluation Pipeline）

```mermaid
flowchart LR
    C["代码 / Prompt / 解析器变更"] --> G1["Step 1: 一键离线 CI 门禁 .\CI.cmd (40s, 0 费用)"]
    G1 -->|"FAIL: 阻断合并"| FIX["定位修复"]
    G1 -->|"PASS (674 pytest + Prompt 锁 + 不变量)"| G2{"是否改动 Prompt / 检索 / 编排?"}
    G2 -->|"否"| DONE["允许合并发布"]
    G2 -->|"是"| G3["Step 2: 本地 4B 固定证据消融 + 160 篇离线检索复核 (0 费用)"]
    G3 -->|"指标退化"| FIX
    G3 -->|"指标持平或提升"| G4["Step 3: 云端 qwen3.8-max 极简 2-4 题配对复测 (绑定源码 SHA256)"]
    G4 --> G5["Step 4: 人工逐条核对原文摘录 + 归档独立 benchmarks/ 快照"]
    G5 --> DONE
```

### 8.4 评测集长期维护机制
1. **Badcase 驱动持续沉淀（Flywheel）**：凡是在真实使用、云端复测、规模化压测或人工盲核中暴露的每一个真实失败（如 V2 单 Agent 第 5 轮惯性调工具、`#19/#27` 跨论文 NLI 误拒、`#29` 共性归属外推、`SAM`/`SAM 2` 姐妹论文碰撞、C2 `unit 2: missing_quote`、LaTeX `booktabs` 合并行、**160 篇 `HybridSearcher.candidates()` 20 块硬截断**），必须第一时间抽象为**最小离线复现单测**写入 `tests/` 并补充进对应评测集，确保同类问题永不复发。
2. **历史快照只增不改（Immutable Snapshots）**：严禁覆盖既有 `benchmarks/` 历史数据；每次新实验写入独立子目录并强制记录模型版本/digest、NLI revision 与源码 SHA256，保证跨版本指标可横向追溯。
3. **随库扩容同步演进**：每当论文库新增一个细分方向或每扩容 40 篇论文，按比例增补对应领域单篇检索题、姐妹消歧题、跨段复合题与表格定量问答样本，同步校准目录截断与检索 P95 阈值。
