# PaperAgent · 可信跨论文科研多智能体工作台（V3.2）

> **面向本地科研论文库的可信多智能体问答、跨论文深度研究与 PDF 字符级溯源系统**（支持 Web 工作台与 CLI）。
> **核心工程能力**：`Agent Harness` · `Multi-Agent 有限研究图` · `Context Engineering` · `可信 RAG（三层防线 + 原子 NLI）` · `Prompt-as-Code 哈希锁` · `160 篇顶会规模化增量索引` · `6 级离线 CI 门禁`

- **离线工程门禁**：**674 项离线 pytest 回归 + 6 级一键离线 CI 门禁（`.\CI.cmd` / GitHub Actions）全通过**（含 13 条生产 Prompt SHA-256 防漂移锁 & 160 篇 45 题消歧门禁）
- **云端 A/B 实测（`qwen/qwen3.8-max`）**：同等成功配对下 Multi-Agent 相比单 Agent **节省 69.9% Token、提速 4.88×（耗时 `-79.5%`）**；V3.2 实测 **Top-2 互补选段 `2/2 (100%)`、SSE 首卡感知 TTFT `-51.8%`（`9.93s` vs `20.60s`）、原子 NLI 零误拒**
- **160 篇顶会规模化闭环（`12,834` 片段）**：姐妹论文消歧与自动路由 **`45/45 (100%)`**；四领域混合召回 Hit@1 **`32/32 (100%)`** / MRR@5 **`1.0000`** / P95 **`469.8 ms`**；开放主题 Planner 宽召回配额让候选覆盖翻倍（**`14.2 → 29.2` 篇 `+105.6%`**，目标族召回 **`70.5% → 89.6%`**）；PDF 表格解析 **157/160 篇提取 `1,617` 张 Markdown 表**，增量重建 100% 复用既有向量（原子发布 `4.21s`）
- **面试官一页式总览与 PRD**：[**`ARCHITECTURE_AND_EVAL.md`**](ARCHITECTURE_AND_EVAL.md) · [**`docs/RESUME_PROJECT_CARD.md`**](docs/RESUME_PROJECT_CARD.md) · [**`docs/PRD_V3.2.md`**](docs/PRD_V3.2.md) · [**`benchmarks/scale-160/REPORT.md`**](benchmarks/scale-160/REPORT.md)

---

## 界面实机一览（Linear × Claude 极简现代风）

| 80 篇顶会论文库 + 右侧 PDF 原文溯源分栏 | 内置评测闭环与 Prompt 治理看板（零 API 消耗） |
|---|---|
| ![PaperAgent 论文库与 PDF 溯源分栏](docs/images/ui-workbench-v32.png) | ![PaperAgent 内置评测与 Prompt 治理看板](docs/images/ui-eval-dashboard.png) |

---

## 一、系统全局架构（V3.2）

```mermaid
flowchart TD
    U["用户入口: Web 工作台 (127.0.0.1:8012) / CLI"] --> R{"复杂度感知自动路由 (pipeline/router.py)"}

    subgraph SinglePath["路径 A：单 Agent 取证循环 (pipeline/evidence_loop.py)"]
        NLU["Guardrails + 容错溯源 NLU"] --> EL["LocalEvidenceLoop (上限 4 次只读工具)"]
        EL --> T1["search_papers / retrieve_chunk (缓存 · 去重 · 停查)"]
        T1 -->|预算耗尽 全覆盖| ISO["EvidenceDecision 上下文隔离收尾 (剥离工具历史)"]
        ISO --> GEN["精简高密度 Generate + Grounding 三层审核 + Memory"]
    end

    subgraph MultiPath["路径 B：Multi-Agent V3.2 研究图 (pipeline/research.py)"]
        SUP["Supervisor (预算/熔断/SQLite 哈希链 Checkpoint)"] --> PLN["Planner 选 2-4 篇论文 + 英文检索词"]
        PLN --> SRC["Search 按 paper_id 隔离混合召回 (Dense + BM25)"]
        SRC --> RD1["Scoped Top-2 Reading A (四槽顺序接地 · 1-2 互补段)"]
        SRC --> RD2["Scoped Top-2 Reading B (as_completed 抢先 SSE 推送)"]
        RD1 --> CMP["Comparison 跨论文差异对比 (禁单篇特征泛化)"]
        RD2 --> CMP
        CMP --> WRT["Writer 100字内通用摘要"]
        WRT --> REV1["防线 1: 确定性规则预检短路 (精确子串/百分比/范围否定)"]
        REV1 --> REV2["防线 2: LLM Reviewer 逐条语义核验"]
        REV2 --> REV3["防线 3: 按论文分组原子拆解 + 1-to-1 单引文 NLI"]
        REV3 -->|通过| OUT["SSE 阶段预览 → 终稿报告 · PDF 跨页高亮 · 回写 ResearchMemory"]
    end

    subgraph IndexAndCI["数据解析 · Prompt 锁 · 6 级离线 CI 门禁"]
        PDF["PDF 表格转 Markdown (LaTeX booktabs 自动拆行 · 重复表头防断表)"]
        IDX["FAISS 还原 + SHA256 增量索引 (189.6× 提速)"]
        CI["scripts/ci_gate.py: 密钥/模型锁 · 零 innerHTML/CSP · Prompt SHA-256 锁 · 不变量 · 快照 · 673 pytest"]
    end

    R -->|单篇深问 / 联网 / 追问溯源| NLU
    R -->|自动识别 2-4 篇对比 或 /research| SUP
    OUT -.->|裸 chunk_id + 已审核事实 + 参考文献| NLU
    PDF --> IDX
```

---

## 二、核心工程亮点

1. **Multi-Agent V3.2 有限研究图与阶段级流式体验**
   - **单篇作用域隔离（Scoped Reading）**：将 30 组本机 `qwen3.5:4b` 固定证据消融的阅读成功率从 **`56.7%` 提至 `98.3%`**；
   - **Top-2 互补段落四槽顺序接地（`finding → index → secondary_finding → secondary_index`）**：自动汇聚单篇论文「方法 + 实验/超参数/局限」双段互补依据，云端 `qwen/qwen3.8-max` 实测 `2/2 (100%)` 精准跨节选段，PDF 阅读器自动跨页高亮；
   - **阶段级 SSE 增量渲染（零 `innerHTML` 防 XSS）**：`as_completed` 抢先推送逐篇发现卡片、比较预览与摘要草稿，云端实测首卡时间从 `20.60s` 降至 **`9.93s`（`-51.8%`）**；
   - **跨模式多轮记忆衔接（`record_research_turn()`）**：仅将 Reviewer+NLI 审核通过的论断、裸 `chunk_id` 与参考文献映射回写 `ResearchMemory`，追问时单 Agent **`1.47 ms`** 直达 `retrieve_chunk` 原文。
2. **可信 RAG 三层审核防线（零幻觉放行 + 零误拒）**
   - **防线 1**：确定性规则预检短路（原文连续子串校验、百分比精确核对、范围否定词守卫），违规草稿 0 LLM 审核开销；
   - **防线 2**：LLM `Reviewer` 逐条对照原引文语义核验，摘要未通过时基于已通过论断受限修订一次；
   - **防线 3**：跨论文按 `paper_id` 分组原子化拆解 + “两者均/共同”确定性共性展开 + 本地多语言 NLI 强拦截——消除跨论文多引文拼接误拒（`#19`/`#27` 降至 `0`），同时精准检出归属外推（`#29` `0.918`）。
3. **80 篇顶会规模化检索、姐妹论文消歧与 189.6× 增量索引**
   - **字符区间最长覆盖消歧（`pipeline/router.py`）**：彻底解决 `SAM` vs `SAM 2`、`FlashAttention` vs `FlashAttention-2`、`LLaVA` vs `LLaVA-1.5`、`WebArena` vs `Visual WebArena` 误拖入问题，30 题消歧与路由均 **`30/30 (100%)`**；
   - **PDF 表格结构化转 Markdown（`corpus/pdf_text.py` + `retrieval/chunking.py`）**：自动识别并拉链拆行 LaTeX `booktabs` 无内横线学术表格，超大表按行切分并重复表头，兼容 PDF 阅读器行级高亮定位；全库 80 篇刷新已落地（**78/80 篇检出 `771` 个 Markdown 表格，生成 `629` 个结构化表格分块 / 总计 `6,288` 块**，FAISS 增量复用 **`3,365` 段向量 `53.5%`**，刷新后 24 题跨领域 Hit@1 保持 **`24/24`**）；
   - **FAISS 向量复用增量索引（`retrieval/dense_index.py`）**：基于块文本 SHA256 从旧索引直接还原未变更向量，40→41 篇重建由 `1,799.2s` 压降至 **`9.49s`（189.6× 加速）**。
4. **Agent Harness 韧性、Prompt-as-Code 治理与 6 级离线 CI 门禁**
   - 工具预算上限、参数缓存、段落去重、熔断器、SQLite 哈希链 Checkpoint（故障注入调用减少 **53%**）及预算耗尽上下文隔离收尾（`EvidenceDecision` 全覆盖单篇与比较题）；
   - **Prompt 版本注册表（`pipeline/prompt_registry.py` + `prompts/registry.json` + `prompts/CHANGELOG.md`）**：集中管控全链路 13 条核心 Prompt，自动向 `TurnTrace` 与前端「查看回答过程」写入 `prompt_id@version#short_hash`（永不暴露原文）；
   - **Web 内置评测看板（`GET /api/benchmarks`）**：侧栏一键查看实时加载的云端/本地分口径评测数据、80 篇规模化进度条、6 阶段 CI 门禁与 13 条 Prompt 哈希锁状态；
   - `.\CI.cmd` / `.github/workflows/ci.yml` 零云端成本一键验证：密钥与停用模型扫描、前端零 `innerHTML`/CSP 守卫、Prompt SHA-256 防漂移锁、Agent 不变量回放、评测快照完整性及 **673 项离线 pytest 回归**。

---

## 三、分口径核心评测数据总表

> 以下指标全部来自真实可复现实验并严格区分模型、语料规模与测试条件，原始 JSON 与报告均保存在 [`benchmarks/`](benchmarks/)。

| 能力维度 | 实验环境与样本 | 基线 | 优化后 | 原始报告 |
|---|---|---|---|---|
| **云端端到端 A/B（V3.0）** | `qwen/qwen3.8-max`, 4 题真实混合检索 | 单 Agent A 组 (`2/4` 成功) | Multi-Agent B 组 (`4/4` 零瑕疵) | 同等成功配对 (n=2)：Token **`-69.9%`** (`21,839→6,576`)，耗时 **`-79.5%`** (`90.73s→18.59s`, 快 **4.88×**) · [metrics.json](benchmarks/multi-v3/cloud-qwen38-max/metrics.json) |
| **云端 V3.2 综合实测** | `qwen/qwen3.8-max`, 80 篇库 3 题 (`26,733` Token) | V3.0 单段阻塞等待 | V3.2 自动路由 + SSE + Top-2 + 记忆衔接 | Top-2 选段 **`2/2 (100%)`**、SSE 首卡 **`9.93s` vs `20.60s` (`-51.8%`)**、原子 NLI **0 误拒**、追问 **`1.47 ms`** 直达裸 `chunk_id` · [REPORT.md](benchmarks/multi-v3/cloud-v32-verify/REPORT.md) |
| **30 组固定证据消融** | 本机 Ollama `qwen3.5:4b` | 跨论文单段提示 | Scoped Reading 作用域隔离 | 阅读成功率 **`56.7% → 98.3%`** (`34/60→59/60`)，保留率 **`10/30 → 27/30`** · [REPORT.md](benchmarks/multi-v3/REPORT.md) |
| **Top-2 多维互补消融** | 本机 Ollama `qwen3.5:4b`, 80 篇库 8 题 | 单段 Reading (`0/8`) | 四槽顺序接地 Top-2 | 双段触发 **`0/8 → 4/8`**，双维通过三层审核 **`0/8 → 2/8`**，NLI 误拒 **0** · [REPORT.md](benchmarks/multi-v3/multi-passage/REPORT.md) |
| **80 篇规模化评测** | 80 篇顶会库 (`6,095` 块, LLM+Agent+CV) | 旧词袋匹配 / 未锁 `named` | 区间覆盖消歧 + 混合检索 | 姐妹论文消歧 **`18/30→30/30`**、路由 **`30/30`**、跨领域 Hit@1 **`24/24`** (P95 `288.6 ms`)、截断保留 **`12/12`** · [REPORT.md](benchmarks/scale-80/REPORT.md) |
| **80 篇表库全量刷新** | 80 篇现库 PDF 重抽 + FAISS 增量重索引 | 旧版压平纯文本 (`6,095` 块) | `booktabs` 拆行 + 防断表切块 (`6,288` 块) | **78/80 篇检出 `771` 个表格 (`629` 表格块)**、0 报错、增量复用 **`3,365` 向量 (`53.5%`)**、24 题 Hit@1 保持 **`24/24`** · [table_refresh_metrics.json](benchmarks/scale-80/table_refresh_metrics.json) |
| **160 篇顶会规模化压测** | 160 篇顶会库 (`12,834` 块, LLM+RAG+Agent+CV) | 20 块硬截断 (`14.2` 篇) / 旧词袋匹配 | 宽召回 + 按论文配额 (`select_planner_catalog`) | 45 题消歧/路由 **`45/45 (100%)`**、32 题四领域 Hit@1 **`32/32 (100%)`** (P95 `469.8 ms`)、开放主题候选 **`14.2→29.2` 篇** (目标族召回 **`70.5%→89.6%`**)、**`157/160` 篇共 `1,617` 张表** · [REPORT.md](benchmarks/scale-160/REPORT.md) |
| **增量向量索引** | 40→41 篇真实顶会库 (CPU BGE-M3) | 全量重算 (`1,799.2s`) | FAISS 还原 + SHA256 复用 | 重建耗时 **`9.49s`（提速 189.6×）**，复用 `3,296/3,296` 段向量 |
| **故障注入与韧性** | Web Worker 注入 `RemoteProtocolError` ×2 | 从头重跑 (`15` 次调用) | 重试 + 熔断 + 哈希链 Checkpoint | 调用 **`15 → 7` (`-53%`)**，检索 **`3 → 1`**，断点命中 **5 次** · [REPORT.md](benchmarks/stability/REPORT.md) |

---

## 四、快速启动与一键验证

### 1. 启动本地 Web 工作台（默认 `qwen/qwen3.8-max`，端口 `8012`）

**Windows（推荐，已配置 WSL `Ubuntu-24.04` 环境）**：
```powershell
.\Run.cmd
```
打开浏览器访问 [`http://127.0.0.1:8012/`](http://127.0.0.1:8012/)。首次使用或通用 Linux/macOS 环境详见 [START_HERE.md](START_HERE.md)。

**推荐体验问题**：
- **自动路由多论文研究（体验 5 步流水线 + 逐篇双段卡片实时渲染）**：
  `比较 Self-RAG 和 Toolformer 在核心机制、训练方式与实验特点上的差异`
- **紧接跨模式追问（体验 Multi-Agent → 单 Agent 记忆衔接 + 原文高亮）**：
  `刚才报告里第一篇 Self-RAG 的核心机制在原文哪一段有直接依据？`
- **交互式 PDF 溯源与笔记**：点击回答中的 `[1]`、`[2]` 即可在右侧打开原始 PDF 并高亮对应段落或表格行，支持划线批注、存笔记与导出 Markdown。

### 2. 一键运行 6 级离线 CI 质量门禁（零云端额度）

```powershell
# 运行完整 6 级门禁（安全扫描 + CSP/XSS + Prompt 锁 + Agent 不变量 + 评测快照 + 673 项 pytest）
.\CI.cmd

# 或在 WSL/Linux 中直接运行
bash scripts/antigravity.sh ci

# 仅运行 673 项离线 pytest 单元测试
.\Test.cmd

# 校验或刷新 Prompt 注册表哈希锁
python -m pipeline.prompt_registry --verify
```

---

## 五、项目文档与核心目录导航

| 路径 | 说明 |
|---|---|
| [`ARCHITECTURE_AND_EVAL.md`](ARCHITECTURE_AND_EVAL.md) | 面向面试官的一页式架构图、全量评测表与 3 个排障 STAR 案例 |
| [`docs/PRD_V3.2.md`](docs/PRD_V3.2.md) & [`docs/RESUME_PROJECT_CARD.md`](docs/RESUME_PROJECT_CARD.md) | 8 章节 AI 产品需求文档（业务价值/选型/Prompt/微调/评测闭环）与一页式简历项目卡片 |
| [`START_HERE.md`](START_HERE.md) | 环境准备、密钥配置与常用启动命令（历史实验脚本已归档至 [`scripts/legacy/`](scripts/legacy/)） |
| [`pipeline/`](pipeline/) | Multi-Agent 编排 (`research.py`)、自动路由 (`router.py`)、单 Agent 取证循环 (`evidence_loop.py`)、Prompt 注册表 (`prompt_registry.py`)、三层审核与原子 NLI (`trusted.py`/`atomic.py`/`nli.py`)、弹性底座 (`resilience.py`)、记忆系统 (`memory.py`) |
| [`prompts/`](prompts/) | Prompt-as-Code 哈希锁清单 ([`registry.json`](prompts/registry.json)) 与版本变更日志 ([`CHANGELOG.md`](prompts/CHANGELOG.md)) |
| [`corpus/`](corpus/) & [`retrieval/`](retrieval/) | PDF 表格转 Markdown (`pdf_text.py`)、防断表切块 (`chunking.py`)、FAISS 增量向量索引 (`dense_index.py`)、混合检索与重排 |
| [`web/`](web/) | FastAPI 单用户工作台 API (`app.py`)、内置评测看板加载器 (`benchmarks.py`)、快照式 SSE (`streaming.py`)、Linear × Claude 零 `innerHTML` 前端 (`static/`)、PDF 阅读器与高亮定位 (`library.py`) |
| [`scripts/ci_gate.py`](scripts/ci_gate.py) & [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | 6 级离线 CI 质量门禁脚本与 GitHub Actions 自动流水线 |
| [`benchmarks/`](benchmarks/) | 全部历史与 V3.2 实测报告及原始 JSON 快照（`cloud-qwen38-max`、`cloud-v32-verify`、`scale-80`、`multi-passage`、`stability`） |
