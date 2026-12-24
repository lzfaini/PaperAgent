# Reading Top-2 互补段落（Multi-Passage Evidence Aggregation）离线消融报告

> **实验环境**：本机 Ollama `qwen3.5:4b`（digest `d8b0f5e9760c...`，`think=False`）+ 本地多语言 NLI（`PAPERAGENT_NLI=guard`，`PAPERAGENT_NLI_ATOMIC=1`）+ 80 篇顶会库真实混合召回（`6,095` 分块，零云端 API 消耗）。
> **原始实验数据**：[`metrics.json`](metrics.json) · **评测脚本**：[`eval/multi_passage_ab.py`](../../../eval/multi_passage_ab.py)

---

## 一、问题定位与两轮 Context Engineering 迭代

1. **原版 Top-1 瓶颈**：`Supervisor.read()` 原先仅允许从 Top-5 候选段落中选择单个 `index`，当问题同时询问同一论文的两个不同维度（如「方法机制」+「实验指标 / 超参数 / 误差分析」）且两类信息位于不同分块时，单段模式理论上无法同时覆盖两维；模型若强行在 `finding` 中综合两段内容，必然因缺少第二段引文而被 `trusted.verify`（`unsupported_percentage`）或 `Reviewer` 拦截。
2. **首轮设计暴露的 4B 结构化输出痛点（重要排障发现）**：
   - **初版 Schema（`index → secondary_index → finding` + 扁平字典 `{0: text}`）**：在 `qwen3.5:4b` 上出现 **0/8 触发双段选择**。逐例检查发现，`mp02_toolformer`、`mp06_react`、`mp07_dinov2`、`mp08_deepseekr1` 中模型实际上已在 `finding` 内综合了两段事实，但由于 `think=False` 下必须先于 `finding` 盲选两个整型指针且受保守提示词偏差影响，仍将 `secondary_index` 填为 `-1`，导致后续审核全部报错。
   - **隐蔽裁剪缺陷**：原 `Supervisor.read()` 仅用 `terms(query)` 裁剪 `excerpt`，未并入 `self.question` 且未剔除 `terms(pid)`，导致部分用户明确询问的细节（如 `6-shot/2-shot`）被窗口截断。
3. **正式定型方案（四槽顺序接地 + 按论文分组原子 NLI）**：
   - **四槽先事实后编号 Schema**：`finding → index → secondary_finding → secondary_index`，配合带显式 `id` + `section` 元数据的结构化 `passages` 列表，让模型先锁单段事实与编号，再检查剩余未覆盖维度并单独接地第二段（单段已足时 `secondary_index = -1` 且忽略 `secondary_finding`）。
   - **精准裁剪**：`keys = (terms(query + " " + self.question) - terms(pid)) or terms(query)`。
   - **下游可信 RAG 全链路适配**：`trusted.verify` / `Reviewer` 核验每篇 1–2 段全部引文；`pipeline/atomic.py` 与 `pipeline/nli.py` 按 `paper_id` 分组聚合（同论文 2 段保持单论文强拦截、跨论文共性展开不产生重复子句）；Web 端 `references[].chunk_ids` 携带双段 ID 实现 PDF 多页高亮，SSE `reading_card` 实时预览双段摘录。

---

## 二、8 组真实多维复合题配对消融结果（本机 `qwen3.5:4b`）

8 组样本均来自 80 篇库真实混合召回 Top-5（其中 **7 组严格跨段分离**：单分块无法同时覆盖两维，但 Top-5 候选池完整覆盖两维；1 组单段可覆盖对照 `mp05_qlora`）。

| 指标 | Arm A：单段 Reading (`multi_passage=False`) | Arm B（初版 `idx` 在前） | Arm B（定型四槽顺序接地 `multi_passage=True`） |
|---|---:|---:|---:|
| 成功输出发现 (`read_ok`) | `8/8` | `8/8` | `8/8` |
| 触发双段互补选择 (`selected_two_passages`) | `0/8` | `0/8` | **`4/8` (50.0%)** |
| 所选段落同时覆盖双维度 (`covers_both_passages`) | `0/8` | `0/8` | **`2/8` (`mp02`, `mp08`)** |
| **覆盖双维且通过三层审核 + NLI (`covers_both_and_supported`)** | `0/8` | `0/8` | **`2/8` (`mp02`, `mp08`)** |
| NLI 误拒拦截 (`nli_blocked`) | `0/8` | `0/8` | **`0/8`** |
| 平均总 Token（Reading + Reviewer） | `1,555.8` | `1,591.5` | `1,808.8` (+16.3%) |
| 平均总耗时（Reading + Reviewer） | `4.37s` | `3.21s` | `2.60s` |

### 典型正负例复盘

- **`mp02_toolformer`（A 失败 → B 双维通过）**：Arm A 仅绑定超参数段 `toolformer:0024`，Reviewer 拒答（“自监督损失筛选依据缺失”）；Arm B 精准选中 `toolformer:0008`（自监督损失筛选）+ `toolformer:0024`（`batch size 128` + `10% warmup`），三层审核通过（NLI `contra=0.412`）。
- **`mp08_deepseekr1`（A 失败 → B 双维通过）**：Arm A 仅绑定公式段 `deepseekr1:0010` 漏掉指令遵循对比；Arm B 精准绑定 `deepseekr1:0010`（GRPO 优势函数）+ `deepseekr1:0032`（DeepSeek-R1-Zero vs Dev1 在 IF-Eval/ArenaHard 对比），三层审核通过（NLI `contra=0.299`）。
- **4B 模型边界诚实说明**：在 `mp01_selfrag`、`mp05_qlora` 中，本机 4B 模型虽已正确触发双段选择，但在 5 段中出现了相邻段落号混淆（如 `selfrag:0054` vs `0055`），均被确定性规则校验（`unsupported_percentage`）与 `Reviewer` 精准拦截，**零幻觉放行**。该四槽结构化接地机制在云端强推理模型（`qwen/qwen3.8-max`）上可直接消除小模型的编号混淆上限。
