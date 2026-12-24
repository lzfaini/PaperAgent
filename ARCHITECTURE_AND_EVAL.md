# PaperAgent · AI Agent 工程总览与评测证据卡（面向面试官）

> **项目定位**：面向 **160 篇顶会科研论文库（`12,834` 分块 / `1,617` 张表格）** 的可信多智能体问答与跨论文研究系统（Linear × Claude 风格 Web 工作台 + CLI）。
> **核心工程标签**：`Agent Harness` · `Multi-Agent 编排` · `Context Engineering` · `可信 RAG（三层防线 + 原子化 NLI）` · `Prompt-as-Code 哈希锁` · `评测驱动迭代（EDD）`
> **工程质量基线**：**674 项离线自动化测试 + 6 级一键离线 CI 门禁（`.\CI.cmd` / GitHub Actions）全通过** · Web 内置实时「评测看板」（`GET /api/benchmarks`）· 全部实验指标严格区分云端模型与本地消融，零虚构数据。

---

## 一、系统全局架构（V3.2 · 160 篇规模化版）

```mermaid
flowchart TD
    U["用户入口: Linear×Claude Web 工作台 (8012) / CLI"] --> R{"复杂度感知自动路由 (pipeline/router.py)\n160 篇 45 题姐妹论文消歧 100%"}

    subgraph SinglePath["路径 A：单 Agent 取证循环 (pipeline/evidence_loop.py)"]
        NLU["Guardrails + 容错溯源 NLU"] --> EL["LocalEvidenceLoop (上限 4 次只读工具)"]
        EL --> T1["search_papers / retrieve_chunk (参数缓存 · 段落去重 · 停查)"]
        T1 -->|预算耗尽 单篇+比较全覆盖| ISO["EvidenceDecision 上下文隔离收尾 (剥离工具历史, 仅喂已读段落)"]
        ISO --> COV["确定性守卫: chunk_id 白名单 + 目标论文覆盖校验"]
        COV --> GEN["Generate + Grounding 三层审核 + Memory"]
    end

    subgraph MultiPath["路径 B：Multi-Agent V3.2 研究图 (pipeline/research.py)"]
        SUP["Supervisor 调度底座 (预算/超时/熔断/SQLite 哈希链 Checkpoint)"] --> CAT["宽召回按论文限额去重 select_planner_catalog (上限 32 篇 · 锁定 named)"]
        CAT --> PLN["Planner 选 2-4 篇论文 + 英文检索词"]
        PLN --> SRC["Search 按 paper_id 隔离混合召回 (Dense + BM25)"]
        SRC --> RD1["Scoped Top-2 Reading A (四槽顺序接地 · 1-2 互补段)"]
        SRC --> RD2["Scoped Top-2 Reading B (as_completed 抢先 SSE 推送)"]
        RD1 --> CMP["Comparison 跨论文差异对比 (禁单篇特征泛化)"]
        RD2 --> CMP
        CMP --> WRT["Writer 100字内通用研究摘要"]
        WRT --> REV1["防线 1: 确定性规则预检 (原文子串/百分比/范围否定 + 失败短路)"]
        REV1 -->|规则通过| REV2["防线 2: LLM Reviewer 逐条语义核验"]
        REV2 -->|Reviewer 通过| REV3["防线 3: 跨论文按 paper_id 分组原子拆解 + 1-to-1 单引文 NLI"]
        REV3 -->|摘要未通过| REVW["Writer 基于通过论断修订一次并复审"]
        REV3 -->|通过| OUT["阶段级 SSE 预览 → 终稿报告 · PDF 跨页/表行高亮 · MD/BibTeX 导出 · 回写 ResearchMemory"]
        REVW --> OUT
    end

    subgraph GovAndEval["Prompt 治理 · 评测闭环 · 6 级离线 CI 门禁"]
        PR["Prompt-as-Code 注册表 (13条 SHA-256 哈希锁 · TurnTrace 无泄漏版本快照)"]
        E1["R100 · 故障注入回放 · 30组/8组本地消融 · 80→160篇规模化压测"]
        E2["Web 内置实时评测看板 (/api/benchmarks) · 6 级一键离线 CI (674 pytest)"]
    end

    R -->|单篇问答 / 联网 / 追问溯源| NLU
    R -->|自动识别 2-4 篇对比 或 /research| SUP
    OUT -.->|裸 chunk_id + 已审核事实| NLU
    PR -.-> SUP
    PR -.-> EL
    PR --> E2
    E1 --> E2
```

---

## 二、核心能力与严格分口径实验总表

> **数据口径纪律**：以下实验来自不同模型、语料规模与测试条件，严格分栏呈现，不跨环境混算。

| 能力维度 | 实验集与环境 | 对照基线 | 优化后结果 | 实证收益与原始记录 |
|---|---|---|---|---|
| **混合检索** | R100 验证集 (50 题, 固定译文) | 默认混合权重 | 候选权重 | 命中率均 `78%`，`nDCG@5` **`0.5686 → 0.6361`**（[`PaperAgent-R100.html`](benchmarks/PaperAgent-R100.html)） |
| **增量向量索引** | 40→41 篇单篇增量 & 80→160 篇扩容 (WSL CPU BGE-M3) | 全量重算 (`1,799.2s`) | FAISS 还原 + SHA256 断点续传增量复用 | 单篇增量 **`1,799.2s → 9.49s`（提速 189.6×）**；80→160 篇 100% 复用原 80 篇 `6,288` 向量，原子发布仅 **`4.21s`**（[`scale-160/ingestion_metrics.json`](benchmarks/scale-160/ingestion_metrics.json)） |
| **80 篇规模化基线** | 80 篇顶会库 (`6,288` 块含 `629` 表块, LLM+Agent+CV) | 旧词袋匹配 (`18/30`) / 未锁 `named` (`11/12`) | 区间覆盖消歧 + `booktabs` 表格解析 | 消歧/路由 **`30/30 (100%)`**、24 题 Hit@1 **`24/24 (100%)`**（P95 `288.6 ms`）、`78/80` 篇检出 `771` 表（[`scale-80/REPORT.md`](benchmarks/scale-80/REPORT.md)） |
| **160 篇规模化压测** | **160 篇顶会库** (`12,834` 块含 `1,486` 表块, LLM+RAG+Agent+CV) | 20 块硬截断 (`14.2` 篇) / 旧词袋匹配 (`29/45`) | 宽召回 `limit` + 按论文配额去重 + 8 核并行表解析 | 45 题消歧/路由 **`45/45 (100%)`**；32 题四领域 Hit@1 **`32/32 (100%)`**（MRR `1.0000`, P50 `366.2 ms`, P95 `469.8 ms`）；开放主题候选 **`14.2 → 29.2` 篇（`+105.6%`）**、目标族召回 **`70.5% → 89.6%`**；`157/160` 篇共 **`1,617` 张表**（[`scale-160/REPORT.md`](benchmarks/scale-160/REPORT.md)） |
| **取证 Harness** | 4 题 8 轮真实问答 (`qwen3.7-plus` 历史基线) | 无 Harness | 预检索+去重+缓存+停查 | 总 Token **`68,351 → 55,321` (-19.1%)**，带引回答 **`2/4 → 4/4`**（[`PaperAgent-Harness-AB.html`](benchmarks/PaperAgent-Harness-AB.html)） |
| **故障韧性** | Web Worker 注入 `RemoteProtocolError` ×2 | 从头重跑 | 重试 + 熔断 + 哈希链 Checkpoint | Grounding 中断 2 次：调用 **`15 → 7` (-53%)**，检索 **`3 → 1`**，断点命中 **5 次**（[`stability/REPORT.md`](benchmarks/stability/REPORT.md)） |
| **Context Engineering** | V3 30 组固定证据 + 8 组多维互补消融 (本机 `qwen3.5:4b`) | 原版跨论文单段提示 (`0/8` 双段) | Scoped Reading + 四槽顺序接地 Top-2 互补段落 | 30 组阅读成功率 **`56.7% → 98.3%`**；8 组多维题双段触发 **`0/8 → 4/8`**、双维过审 **`0/8 → 2/8`**、NLI 误拒 **0**（[`multi-v3/REPORT.md`](benchmarks/multi-v3/REPORT.md) · [`multi-passage/REPORT.md`](benchmarks/multi-v3/multi-passage/REPORT.md)） |
| **可信 RAG (V3.1 原子 NLI)** | V3 `scoped` 29 非空 + 云端 B 组 8 论断 (本地 NLI) | V2 整句拼接 NLI | 原子化归属拆解 + 共性展开单引文 NLI | `#19`/`#27` 误拒 **`2 → 0`**（`0.923→0.244`, `0.851→0.490`），`#29` 归属外推 **`0/1 → 1/1` 检出 (`0.918`)**，云端 B 组 **8/8 零误拒** |
| **V3.2 云端综合验收** | 80 篇库 3 题实测 (**`qwen/qwen3.8-max`**, `26,733` Token) | V3.0 单段阻塞等待 (`20.6s` 无首卡) | V3.2 自动路由 + SSE 分阶段 + Top-2 + 记忆衔接 | C1 Multi-Agent：**Top-2 选段 `2/2 (100%)`**、**SSE 首卡 `9.93s` vs 终稿 `20.60s`（TTFT `-51.8%`）**、**4/4 审核通过（原子 NLI 0 误拒）**、写入 `4` 条记忆；C2 追问 **`0.8~1.5 ms` 直达裸 `chunk_id`**（[`cloud-v32-verify/REPORT.md`](benchmarks/multi-v3/cloud-v32-verify/REPORT.md)） |
| **端到端云端 A/B** | V3.0 四题真实混合检索 (**`qwen/qwen3.8-max`**) | A 组单 Agent (含 Reflect 修复) | B 组 Multi-Agent V3 | 全量完成率 **`2/4 → 4/4` (全章节零瑕疵)**；**同等成功配对 (n=2)**：Token **`21,839 → 6,576` (-69.9%)**，平均耗时 **`90.73s → 18.59s` (-79.5%, 快 4.88×)**（[`cloud-qwen38-max/metrics.json`](benchmarks/multi-v3/cloud-qwen38-max/metrics.json)） |

---

## 三、面试高含金量技术深挖（4 个真实排障 STAR 案例）

### 案例 1：Agent Harness —— 单 Agent 工具预算耗尽后第 5 轮惯性调工具崩溃
- **现象**：V2 云端评测中，单 Agent A 组 4/4 在 `Reflect` 阶段报错（0/4）。
- **定位**：通过 `probe-1.json` 抓取事件流，发现 4 次工具预算耗尽后虽然第 5 轮已传入 `tool_schemas=[]`，但多轮 tool-call 上下文惯性仍诱导模型再次请求 `retrieve_chunk`，触发硬校验异常。
- **解法（Context Isolation）**：在 `pipeline/evidence_loop.py` 中，当工具预算耗尽时彻底剥离多轮工具对话历史，改为单轮纯文本 `EvidenceDecision`（仅喂问题与已读段落摘要），叠加 `chunk_id` 白名单与目标论文覆盖确定性守卫。
- **验证**：本地回放 `local-decision.json` 与云端 `qwen/qwen3.8-max` [2A.json](benchmarks/multi-v3/cloud-qwen38-max/2A.json) 均真实触发 `isolated_decision=true` 并端到端成功输出双引回答。

### 案例 2：Context Engineering —— 同样模型与原文，为何 Multi-Agent 失败率高达 56.7%？
- **现象**：30 组固定证据消融中，原版 Multi-Agent 阅读仅成功 `34/60`，失败高度集中在 `webarena`、`osworld`、`workarena`、`promptbench`、`memorysurvey` 等 Benchmark/环境/综述论文。
- **定位**：定位出**任务域错配**（把跨论文比较问题直接喂给只看单篇的 Reading Agent）与**体裁错配**（提示硬编码要求“核心方法”，综述/环境段落被判无证据返回 `-1`）；同时发现空稿仍空跑 Reviewer 浪费 4,585 Token。
- **解法**：正式接入 `PAPERAGENT_SCOPED_READING` 开关，构造“单篇作用域 + 保留原问题研究维度 + 兼容方法/贡献/讨论要点”的 `read_request()`，并在 `Supervisor.review()` 加入确定性规则预检短路（空稿/违规稿 0 LLM 调用）。
- **验证**：阅读成功率从 `56.7%` 提至 `98.3%`，定向实测 #20 综述论文由 `null` 修复为 `2/2` 通过（NLI `entailment=0.925`）。

### 案例 3：可信 RAG —— NLI “同时存在误拒与漏放”的根因拆解与原子化修复
- **现象**：30 组离线消融中，多语言 NLI 拦截的 `3/3`（`#19`、`#27`）全部是事实正确的误拒（100% FP）；而 `#29`（“Self-RAG 和 Reflexion **两者均避免直接更新权重**”）这一严重归属错误却被 LLM Reviewer 和 NLI 双重漏放。
- **定位**：两篇无关英文引文直接拼接为单一 premise 去校验含“无需/而非”否定对比的中文复合句，严重偏离 XNLI 分布导致误拒；同时整句中 Reflexion 的正确否定掩盖了 Self-RAG 的归属外推。
- **解法**：在 `pipeline/atomic.py` 实现 `decompose_attributed()`：按对比边界与论文实体拆分为 1-to-1 单篇子句（保持“而非”不断裂），并将“两者均/共同”确定性展开为每篇论文的独立子句，接入 `pipeline/nli.py`（`PAPERAGENT_NLI_ATOMIC` 开关）执行单引文强拦截。
- **验证**：`#19`/`#27` 矛盾分从 `0.923`/`0.851` 降至 `0.244`/`0.490` 零误拒；`#29` 展开为 `Self-RAG 避免直接更新权重` 后打出 `0.918` 精准拦截；云端 B 组 8 条论断 100% 拆解且零误拒。

### 案例 4：规模化检索 —— 160 篇压测揪出 `HybridSearcher.candidates()` 20 块静默硬截断
- **现象**：扩至 160 篇（`12,834` 块）后运行 Suite 3（12 题不点名论文的开放主题对比），即便 `select_planner_catalog` 已向检索引擎请求 `top_k=120`，Planner 候选集均值仍被卡死在 `10.6` 篇，目标论文族召回率仅 `65.3%`。
- **定位**：排查 [retrieval/hybrid_search.py](retrieval/hybrid_search.py) 发现 `candidates()` 将稠密/稀疏双路召回和返回截断全部写死为 `dense_top_k=20 / sparse_top_k=20 / rerank_top_n=20`，所有大于 20 的宽召回调用在融合层被静默丢弃。
- **解法**：为 `candidates()` 新增按需放宽参数 `limit`（仅当 `top_k > rerank_top_n` 时同步放宽双路召回池，常规 Top-5 问答与旧单测零变动），叠加 [pipeline/research.py](pipeline/research.py) 的每篇论文 2 块配额去重（`select_planner_catalog(max_papers=32, per_paper_cap=2, search_k=120)`）。
- **验证**：重跑 `eval/scale_160.py` 后，开放主题候选论文覆盖从 **`14.2 篇` 翻倍至 `29.2 篇`（`+105.6%`）**，目标论文族召回率从 **`70.5%` 跃升至 `89.6%`（`+19.1 pp`）**，同时 160 篇四领域检索 Hit@1 保持 **`32/32 (100%)`**。

---

## 四、简历项目经历参考话术（可直接复用）

> **PaperAgent · 可信跨论文科研多智能体系统（核心开发 / 架构优化）**
> - **Multi-Agent 编排与 Context Engineering**：设计 `Supervisor → 宽召回配额目录 → Planner → 分论文混合检索 → Parallel Scoped Top-2 Reading → Comparison → Writer → 三层审核修订` 有限研究图；通过单篇任务作用域隔离将 30 组消融阅读成功率由 **56.7% 提升至 98.3%**，引入四槽顺序接地支持单篇 Top-2 互补段落汇聚与 PDF 多页高亮，通过 `record_research_turn()` 将审核通过结论与裸 `chunk_id` 回写 `ResearchMemory` 打通跨模式追问；云端 `qwen/qwen3.8-max` 同等成功 A/B 相比单 Agent 节省 **69.9% Token**、提速 **4.88×**，阶段级 SSE 抢先渲染使感知 TTFT 降低 **51.8%**（`20.60s → 9.93s`）。
> - **Agent Harness 弹性、Prompt 治理与 6 级 CI 门禁**：实现只读工具预算限制、参数缓存、段落去重、熔断器、SQLite 哈希链 Checkpoint（故障注入调用 **`-53%`**）与上下文隔离收尾（`EvidenceDecision`）；落地 **Prompt-as-Code 注册表**（13 条生产 Prompt 集中版本化 + SHA-256 哈希锁 + `TurnTrace` 无泄漏版本快照）；沉淀 **6 级一键离线 CI 门禁**（密钥/模型锁、XSS/CSP、Prompt 防漂移锁、Agent 不变量与 160 篇 45/45 消歧回放、评测快照校验、**674 项离线 pytest 回归**）及 Linear × Claude 风格 Web 内置实时评测看板。
> - **可信 RAG 三层防线与 160 篇规模化检索闭环**：构建「确定性规则预检短路 → LLM Reviewer → 按论文分组原子拆解 + 单引文 NLI」审核流水线（消除跨论文 NLI 误拒并精准拦截 `#29` 归属外推）；实现 PyMuPDF `booktabs` 表格转 Markdown、8 核并行解析与断点续传 FAISS 增量索引（**157/160 篇检出 `1,617` 张表格 / `12,834` 块**，原子发布 `4.21s`，单篇增量提速 **189.6×**）；压测定位并修复 `candidates()` 20 块硬截断隐患，使开放主题候选论文覆盖 **`14.2 → 29.2` 篇**、目标族召回 **`70.5% → 89.6%`**，160 篇四领域混合检索 Hit@1 **`32/32 (100%)`**（P95 **`469.8 ms`**）。

---

## 五、快速体验与复现入口

- **启动 Web 工作台（默认 `qwen/qwen3.8-max`，端口 `8012`）**：`.\Run.cmd` → 打开 `http://127.0.0.1:8012/`（左侧可直接切入 **160 篇论文库多选对比** 与 **实时评测看板**）
- **示例跨论文研究指令**：`/research 比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？`
- **一键运行 6 级离线 CI 质量门禁（含 674 项回归与 Prompt 锁）**：`.\CI.cmd`（或 `bash scripts/antigravity.sh ci`；仅跑单元测试可用 `.\Test.cmd`；校验 Prompt 锁可用 `python -m pipeline.prompt_registry --verify`）
- **完整实验报告**：[`benchmarks/scale-160/REPORT.md`](benchmarks/scale-160/REPORT.md) · [`benchmarks/multi-v3/cloud-v32-verify/REPORT.md`](benchmarks/multi-v3/cloud-v32-verify/REPORT.md) · [`benchmarks/multi-v3/REPORT.md`](benchmarks/multi-v3/REPORT.md) · [`benchmarks/scale-80/REPORT.md`](benchmarks/scale-80/REPORT.md)
