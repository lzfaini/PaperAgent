# PaperAgent · Antigravity 开发入口

**继续 Multi-Agent V3 实验请先读 [HANDOFF_V3.md](docs/archive/HANDOFF_V3.md)。** 两批本地消融均已完成。百炼额度恢复前可离线分析和运行测试。

## V2 跨论文研究

运行 `./Run.cmd`，已启动的旧进程需重启。在 8012 的聊天框输入下方完整问题。网页和命令行研究默认使用百炼 `qwen/qwen3.8-max`（已停用 `qwen/qwen3.7-plus`），会将问题、论文标题、入选片段和中间结果发送到百炼并消耗额度。联网开关仅控制检索来源。离线调试可先启动 Windows Ollama 并确认有 qwen3.5:4b，再在项目 PowerShell 运行以下命令。此设置仅影响研究模式。

```powershell
wsl.exe -d Ubuntu-24.04 -u paperagent -- env PAPERAGENT_RESEARCH_MODEL=ollama bash scripts/antigravity.sh research
wsl.exe -d Ubuntu-24.04 -u paperagent -- env PAPERAGENT_RESEARCH_MODEL=ollama bash scripts/antigravity.sh
```

第一行执行单次示例，第二行启动网页。普通问答仍使用百炼。研究摘要被拒会用通过的观点修订一次，重新审核失败时省略。不会因云端失败而自动换模型。

### 配对评测

结果在 `benchmarks/research-v2/`。复用同一目录会跳过已保存的轮次。用新目录付费重跑时执行下方命令，追加 `--first` 仅跑第一对。

```powershell
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh research-ab --paid --out benchmarks/research-v2-repeat
```

### 示例问题

> /research 比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？

普通问答沿用原有配置。研究命令独立处理当前问题，仅检索本地库，忽略联网开关，不使用历史偏好，请明确给出目标和论文名。展开回答过程可见各阶段耗时，点击编号查看文献卡片。通过聊天记录保存报告，后续对话只带入摘要、对比和发现。

在 PowerShell 运行 `./Run-Research.cmd` 可独立复现实验，或用 `./Run-Research.cmd "比较 Reflexion 和 LATS 如何利用反馈"`。命令行读取 WSL 的原论文库，网页使用工作台索引。报告与包含原文、审查理由和用量的本地记录见 `benchmarks/research/<时间>/`。分享前检查论文内容和问题。

```mermaid
flowchart TD
    S[Supervisor 调度与预算] --> P[Planner 选择论文、生成英文检索词]
    P --> H[Search 按论文执行稠密与 BM25 混合召回]
    H --> A[Reading 论文 A]
    H --> B[Reading 论文 B 等]
    A --> C[Comparison 比较]
    B --> C
    C --> W[Writer 摘要]
    W --> R[Reviewer 原文校验、模型审核、NLI 矛盾检测]
    R --> D[保留通过的结论与原文摘录]
```

单次选择 2 至 4 篇论文，每篇最多 5 个候选段落，保留 1 条证据。最多 2 个阅读线程，Ollama 可能排队执行。Supervisor 和 Search 是程序节点，其他角色共用同一个模型。显式论文识别依赖库内 ID 或完整英文标题，核对规划结果后再采信。少于两篇可用材料时停止比较。

审核通过数以单篇发现、比较、摘要为单位。NLI 只拦截高置信矛盾，超长输入或模型不可用时跳过该层。通过数不代表人工标注的引用准确率。研究流程按阶段复用 Harness 重试和检查点，阅读批次整体保存。网页默认本地模式下可在同一会话一小时内重发原问题恢复，命令行不持久化断点。

在 Windows 的 Antigravity 打开包含本文的整个目录。这里是独立源码副本，基于 DaoshanGui/PaperAgent 的 2d1b5dd，包含本机二次开发。保留上游 README 供参考。本机按本文启动。

## 本机开发

在项目根目录的 PowerShell 运行 `./Run.cmd`，浏览器打开 http://127.0.0.1:8012/ 。检查 http://127.0.0.1:8012/api/status ，应看到 20 篇、ready 和 qwen/qwen3.8-max。首次加载需要一点时间。修改 Python 后按 Ctrl+C 停止再重启。另开终端运行 `./Test.cmd` 做离线回归。若缺少测试分块，脚本从原语料目录复制一份到 Git 忽略的 corpus/chunks.jsonl。

- scripts/antigravity.sh 通过 PYTHONPATH 加载此目录源码，使用 Ubuntu-24.04 的 paperagent 用户和 ~/PaperAgent/.venvs/paperagent 环境。旧版 8001 的启动器仍指向原代码。
- 复用 ~/PaperAgent 下的 .env、corpus 和 .cache/models，请保留原目录。新会话、上传文件及工作台索引放在 ~/antigravity-runtime/.paperagent。原工作台会话不会出现在新界面。
- 网页开启 Harness 和本机 Langfuse，百炼关闭深度思考。推理会发送问题和相关证据到百炼并计费。Langfuse 沿用本机 3000 的项目，未启动时先暂存观测。不要打印、提交或向聊天发送凭据。
- ZIP 是源码和实验快照，不含 Git 历史、密钥、私人会话、PDF、模型权重和虚拟环境。换电脑需按 README 准备 Ubuntu、Python 和语料，重建索引，并按本机情况调整启动器路径。百炼读取 DASHSCOPE_API_KEY，北京地域。benchmarks/runtime-versions.txt 记录原机环境。

## 代码和证据

从 web/app.py 的 chat 进入 pipeline/orchestrator.py，再看 pipeline/evidence_loop.py 的预检索、按段落 ID 去重、检索参数缓存和停查。retrieval/hybrid_search.py 处理召回与重排，pipeline/stages.py 管理生成与依据审查，pipeline/observability.py 导出脱敏观测。

1. 打开 benchmarks/PaperAgent-R100.html 查看 100 题检索实验。50 题验证集采用固定英文译文与原始标注。默认和候选权重均命中 78%，nDCG@5 从 0.5686 升至 0.6361，未替换默认权重。
2. 打开 benchmarks/PaperAgent-Harness-AB.html 查看 4 题、8 轮真实问答。Token 总量从 68,351 降至 55,321，带引回答由 2 增到 4，耗时从 149.76 秒增至 173.49 秒。严格段落支持率为 2/2 和 6/7。样本很小，不能推断整体性能。
3. benchmarks/harness-v4 保存逐题结果与复核标签。不要把这些结果或旧标签当作新实验的评分。eval/harness_ab.py --paid 会调用付费模型，新实验需使用独立 --output 目录。

## 给 Antigravity 的首条任务

请先读 START_HERE.md 和 benchmarks/harness-v4/R-022-after.json，定位 Self-RAG 回答中归一化范围被扩大的原因。沿着检索、生成、引用校验追踪，先补一个不调用云端的回归测试，再给出最小改动方案。保留现有实验快照与原始项目，先运行 Test.cmd，分别汇报测试、风险及尚未验证的结论。
