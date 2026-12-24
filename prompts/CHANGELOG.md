# PaperAgent Prompt Registry Changelog

所有生产级 Prompt 均受 `pipeline/prompt_registry.py`、`prompts/registry.json` 与 CI 第 6 关（`prompt_registry_integrity`）共同管控。

**变更治理规范（Prompt-as-Code）**：
1. 修改任意注册 Prompt 正文前，必须同步递增其语义版本号（`vX.Y`）。
2. 运行对应 `eval_suite` 完成离线/云端回归对比，确认无引用准确率或幻觉率回退。
3. 更新 `prompts/registry.json` 哈希锁并在本文档记录变更原因、评测基线与收益，通过 `.\CI.cmd` 全部 6 关门禁后方可合入。

---

## v3.2（2026-12 · Multi-Agent Top-2 互补段落 + 单 Agent 尾部收口）

| Prompt ID | 版本 | 所属阶段 | 绑定评测集 | 变更说明与实测收益 |
| --- | --- | --- | --- | --- |
| `multi.reading.scoped_multi_passage` | `v3.2` | Reading | `eval/multi_passage_ab.py` | 升级为四槽位顺序定位（`finding → index → secondary_finding → secondary_index`），结构化输入 `[{id, section, text}]`；本地 `qwen3.5:4b` 8 题消融双段触发率 `0/8 → 4/8`、跨维度验证通过 `0/8 → 2/8`、NLI 误拒 `0`；云端 `qwen3.8-max` Top-2 触发 `2/2 (100%)`。 |
| `multi.reading.legacy_multi_passage` | `v3.2` | Reading | `eval/multi_passage_ab.py` | 保留非 scoped 对照组的双段互补提取模板，供消融实验复现。 |
| `multi.writer.summary` | `v3.2` | Writer | `eval/v32_cloud_verify.py` | 强化“不将单篇特征泛化为两者均/共同、不推断原文未提及效果”的约束，消除跨论文摘要过度泛化导致的 NLI 拒答。 |
| `multi.writer.revise` | `v3.2` | Writer | `eval/multi_ablation.py` | 首轮 Reviewer 未通过时仅压缩已通过观点为 ≤80 字中文摘要，禁止引入新事实。 |
| `single.evidence_loop.system` | `v3.2` | Reflect | `eval/reflect_replay.py` | 明确追问优先 `retrieve_chunk(chunk_id, context=0)` 与 4 次工具预算上限，单句充分时立即返回 JSON 终判。 |
| `single.evidence_loop.final_isolated` | `v3.2` | Reflect | `eval/reflect_replay.py` | 推广至全部耗尽预算场景的上下文隔离终判，彻底消除工具调用惯性崩溃（`Reflect replay` 100% 通过）。 |
| `single.generate.grounded` | `v3.2` | Generate | `eval/v32_cloud_verify.py` | 明确每段自包含引用与溯源追问边界，避免无端扩展未问指标与跨段混引。 |
| `single.grounding.audit` | `v3.2` | Grounding | `eval/v32_cloud_verify.py` | 配合 strict JSON `quotes` 模板与 `non_factual` 引用提升策略，消除 C2 追问 Grounding 格式失败。 |

---

## v3.1（2026-12 · 单篇范围约束与原子归属优化）

| Prompt ID | 版本 | 所属阶段 | 绑定评测集 | 变更说明与实测收益 |
| --- | --- | --- | --- | --- |
| `multi.reading.scoped_single` | `v3.1` | Reading | `eval/reader_scope.py` | 限定 Reading Agent 只覆盖当前论文核心方法/贡献，不强求输出跨论文比较结论，解决第 19/20/27 组漏检问题。 |
| `multi.comparison` | `v3.1` | Comparison | `eval/multi_ablation.py` | 约束点名比较具体差异、不推断优劣、不把单篇限定条件错误泛化为“共同特征”。 |
| `multi.reviewer` | `v3.1` | Reviewer | `eval/multi_ablation.py` | 先用 30 字说明依据或缺口再给出布尔判定，降低无依据放行与模糊拒答。 |

---

## v3.0（2026-12 · Multi-Agent V3 初始基线）

| Prompt ID | 版本 | 所属阶段 | 绑定评测集 | 变更说明 |
| --- | --- | --- | --- | --- |
| `multi.planner` | `v3.0` | Planner | `eval/scale_80.py` | 从候选目录规划 2–4 篇相关论文并生成简短英文检索词。 |
| `multi.reading.legacy_single` | `v3.0` | Reading | `eval/reader_scope.py` | 初始单段核心方法阅读基线（保留供 `eval/reader_scope.py` 消融对比）。 |
