# PaperAgent · Multi-Agent V3 交接

2026-12-16。请在本机 Windows 的 PaperAgent-Antigravity 目录继续，保留未提交改动、实验数据与 WSL 运行库。旧 zip 和同级 PaperAgent 缺少当前实验文件。工作区不是干净的上游版本，重新 clone 或仅查看 git diff 会遗漏新增脚本与数据。

## 先做什么

1. 阅读本文、START_HERE.md、benchmarks/research-v2/REPORT.md 和 benchmarks/multi-v3/metrics.json。两批本地实验均已完成，先核对现有记录，无需重新推理。
2. 逐条复核 benchmarks/multi-v3/scoped/19.json、20.json、27.json 和 fixed 下同名样本。19、27 有草稿但被 NLI 拦截，检查是否误判。20 有阅读结果缺失、没有草稿，不应归因到审核。对照 cards、parallel.result、multi.result、review.result.claims。按单篇归属、核心差异、限定词、原文支持逐项记录。给 direct、multi 和 scoped 采用同一标准，区分空输出、审核误拒和事实错误。
3. 先撰写 benchmarks/multi-v3/REPORT.md。说明成本、覆盖率、审核前后、串并行差异及失败样本。按全部尝试和共同有输出的配对分别统计。判断是否值得将单篇任务提示接入真实 Supervisor，若实施，保留原始问题的研究维度，增加回归和开关，用新目录验证。当前 scoped 仅为评测变体，未改线上 Reading。
4. 百炼额度恢复前保持离线。恢复后取得用户对付费运行的确认，再按下方说明补齐端到端验证。禁止打印、提交或复制密钥。不要自动将本地结果归入百炼对照。

## 当前事实

- V2 的 4 题 A 组都在 Reflect 报错。V3 在首题复现了工具耗尽后模型仍要求第五次调用的异常，见 probe-1.json。其他三题的根因未独立证实。
- pipeline/evidence_loop.py 已为开启 evidence_harness 的比较任务增加独立收尾判定，移除工具历史，仅输入已读证据，检查证据编号和目标论文覆盖。仍限制 4 次工具调用。测试见 tests/test_multi_v3.py。
- local-decision.json 复用首题已记录的四次工具结果，用本地 Qwen3.5:4B 实测最后一次判定，得到 partial_answer 和两篇论文 ID。这是局部回放。repair-1.json 是百炼修复后在 NLU 收到 403 的失败记录，最小请求确认 insufficient_quota。尚无百炼修复后成功的端到端结果。
- 617 项离线测试通过，1 条依赖弃用警告。上次未重启用户的 Web 服务。

## 本地固定证据消融

数据目录为 benchmarks/multi-v3。fixed 和 scoped 各有 01 至 30 共 30 条。20 篇论文交叉配对，使用 eval/data/R.jsonl 的标注原文，未测试检索召回。实验使用本机 Ollama qwen3.5:4b，固定配置见 fixed/manifest.json。fixed 的 direct 为给定原文的一次比较调用，不等同原单 Agent 全链路。multi 先并行分读再比较，scoped 只调整每个阅读节点接收的问题。单次运行，非独立样本。

| 路径 | 生成非空比较 | 审核保留 | 审核前平均 Token | 审核前平均秒 |
|---|---:|---:|---:|---:|
| direct | 30/30 | 未审 | 284.5 | 0.808 |
| multi | 13/30 | 10/30 | 557.9 | 2.053 |
| scoped | 29/30 | 27/30 | 761.3 | 3.049 |

阅读成功数从 34/60 到 59/60。原版串行阅读平均 1.728 秒，并行 1.693 秒，17/30 组并行更快，30 组阅读结果一致。包含审核的 multi 与 scoped 平均分别为 843.9、1070.3 Token。空稿也执行了审核。生成率、自动保留率都不能当引用准确率。当前证据很短，直接比较成本最低。

## 在项目根目录 PowerShell 操作

本机 Ubuntu-24.04 中的 paperagent 用户已有 ~/PaperAgent/.venvs/paperagent、模型、语料和私有配置。启动脚本从当前工作区加载源码。先跑以下离线命令，汇总会重建 metrics.json。

```powershell
.\Test.cmd
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh v3-metrics
```

主要脚本为 eval/multi_ablation.py、eval/reader_scope.py、eval/multi_metrics.py、eval/reflect_replay.py、eval/multi_v3.py。脚本子命令 ablate 和 reader-scope 使用 Windows Ollama 并跳过已有编号，会预热模型。replay-reflect 会覆盖 local-decision.json。变更设置前先设计独立输出目录，不能复用旧文件冒充重跑。原始实验不需再跑。

待百炼恢复后，以下命令会产生费用。check 只验证可用性。rerun 重跑四道 V2 原题的 A 组，跳过已存在的 rerun 文件，核对失败记录后再决定是否另开批次。若要同批 A/B，直接选择最后一行新目录运行即可，不必重复跑 A 组。保留旧的 research-v2 和 repair-1.json。检查每轮调用错误、阶段状态与引用，失败样本不得算完成。

```powershell
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh v3 --paid --name check
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh v3 --paid --name rerun
wsl.exe -d Ubuntu-24.04 -u paperagent -- bash scripts/antigravity.sh research-ab --paid --out benchmarks/multi-v3/cloud-paired
```

配对运行前建议把 pipeline/evidence_loop.py 的哈希及脱敏后的 Reflect 诊断加入 eval/research_ab.py 的新实验记录，当前旧脚本仅保存阶段状态。Web 和 Run-Research.cmd 默认请求百炼。
