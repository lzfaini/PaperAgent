# PaperAgent · 80 篇跨领域论文库规模化离线评测报告

2026-12-18 · 80 篇顶刊/顶会文献（LLM + Agent + CV/多模态）· `6,095` 段分块 · 离线零云端消耗

> **评测脚本与机器数据**：[`eval/scale_80.py`](../../eval/scale_80.py) · [`benchmarks/scale-80/metrics.json`](metrics.json)
> **评测边界**：全部指标来自本机 WSL 实时 80 篇工作台索引（FAISS `IndexFlatIP` 6,095×1024 + BM25 + BGE-Reranker-Base），零云端 LLM 调用，不影响历史 20 篇基准目录。

---

## 一、Suite 1：80 篇库同名姐妹论文消歧与复杂度自动路由（30 题）

当论文库从 20 篇扩至 80 篇后，引入了多组极易冲突的同名/版本姐妹论文（`SAM` vs `SAM 2`、`FlashAttention` vs `FlashAttention-2`、`LLaVA` vs `LLaVA-1.5`、`WebArena` vs `Visual WebArena`、以及带希腊字母的 `τ-bench`）。

### 消歧算法升级原理（[`pipeline/router.py`](../../pipeline/router.py) & [`retrieval/scoped_budget.py`](../../retrieval/scoped_budget.py)）
- **旧版词袋匹配缺陷**：无序收集 1–4 gram 词元并对长标题做原始子串查找，导致 `"SAM 2"` 同时命中 `sam` 和 `sam2`、`"Improved Baselines with Visual Instruction Tuning"` 同时命中 `llava` 和 `llava15`、`"FlashAttention-2 相比第一代有哪些改进？"` 甚至因误命中 2 篇论文叠加“相比”而把**单篇问题误路由至 Multi-Agent**。
- **新版字符区间最长匹配覆盖（Span Subsumption）**：保留每个候选命中的原始字符区间 `(start, end, paper_id)`，若较长区间严格覆盖另一篇论文的较短区间（`s2 <= s1 and e1 <= e2 and (e2 - s2) > (e1 - s1)`），自动剔除被覆盖的子命中；同时在保留偏移映射的前提下归一化常见希腊字母（如 `τ → tau`）。**零论文硬编码**，天然保留真实共现（如 `"比较 SAM 和 SAM 2"` 两个区间互不覆盖，均完整保留）。

| 指标（n = 30） | 旧版词袋匹配（Before） | 新版区间覆盖消歧（After） | 提升幅度 |
|---|---:|---:|---:|
| 目标论文实体精确识别率 | 18/30 (60.0%) | **30/30 (100.0%)** | **+40.0 pp** |
| 单/多 Agent 自动路由准确率 | 28/30 (93.3%) | **30/30 (100.0%)** | **+6.7 pp** |
| 姐妹论文误拖入（污染 Reading 节点） | 10 例 | **0 例** | **-100%** |

---

## 二、Suite 2：80 篇跨领域真实混合检索实测（24 题：LLM 8 + Agent 8 + CV 8）

在 80 篇库（`6,095` 段分块）上，对新增及核心顶会文献执行 24 题真实中英混合检索（涵盖 `LoRA`、`DPO`、`SimPO`、`DeepSeek-R1`、`FlashAttention-2`、`vLLM`、`AWQ`、`Mamba`、`ReAct`、`HippoRAG`、`CodeAct`、`tau-bench`、`GAIA`、`MetaGPT`、`VisualWebArena`、`SeeClick`、`MAE`、`SAM`、`SAM 2`、`DiT`、`DINOv2`、`3D Gaussian Splatting`、`LLaVA-1.5`、`SD3`）：

| 检索模式 | 总 Hit@1 | 总 Hit@5 | 总 MRR@5 | LLM (8题) | Agent (8题) | CV (8题) | 平均耗时 | P50 耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid`（Dense + BM25，Multi-Agent 使用） | **24/24 (100%)** | **24/24 (100%)** | **1.0000** | 8/8 | 8/8 | 8/8 | **261.3 ms** | **228.7 ms** | **288.6 ms** |
| `hybrid_rerank`（叠加 CPU BGE-Reranker） | **24/24 (100%)** | **24/24 (100%)** | **1.0000** | 8/8 | 8/8 | 8/8 | 5,713.1 ms | 5,461.3 ms | 7,623.4 ms |

**架构洞察**：在 80 篇 / 6,095 分块规模下，纯混合召回 `hybrid` 已经取得 `24/24` 论文级 Top-1 命中且 P95 仅 **`288.6 ms`**；而 CPU 交叉编码器重排会把 P95 推高至 `7.62s`（慢 `21.9×`）。Multi-Agent `Supervisor.search()` 按目标 `paper_id` 过滤后直接走 `hybrid` 跳过重排，是 80 篇规模下保持低延迟的关键设计。

---

## 三、Suite 3：`Supervisor` >40 篇目录截断目标论文保留率（12 组对比题）

当本地库超过 40 篇时，`pipeline/research.py` 会把送入 Planner 的目录裁剪至 ≤40 篇。实测 12 组跨领域 2–3 篇对比题：

| 策略（n = 12） | 目标论文完整保留率 | 丢篇案例 |
|---|---:|---|
| 仅靠 `hybrid` Top-40 截断（不锁定 `named`） | 11/12 (91.7%) | `"比较 CodeAct、ReAct 和 Reflexion 的智能体决策差异"`（3 篇对比被其他 Agent 论文挤出 Top-40） |
| **区间覆盖消歧 `named` 置顶锁定 + Top-40 补齐** | **12/12 (100.0%)** | **无丢篇** |
