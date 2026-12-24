# PaperAgent 第一期实验

实际运行目录为 Ubuntu-24.04 的 /home/paperagent/PaperAgent，使用 paperagent 账户。Windows 工作区保留源码副本，模型、项目密钥、会话和评测缓存仅在 Ubuntu 中。工作区的 Start-PaperAgent-Bailian.cmd 开启观测，网页端口 8001。PaperAgent-Eval.cmd 运行本地检索并生成可筛选的 HTML 报告。

## 复现实验

在工作区 PowerShell 中进入 Ubuntu 项目。

```powershell
wsl.exe -d Ubuntu-24.04 -u paperagent --cd /home/paperagent/PaperAgent
```

以下命令在 Ubuntu 运行。两个检索实验都不会调用千问，不读取个人论文库。修改评测文件、语料或索引后给两个命令指定相同的新 --output 路径，并将该路径传给报告的 --base。

```bash
source .venvs/paperagent/bin/activate
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m eval.validate_datasets
python -m eval.local_baseline sparse
python -m eval.local_baseline full --publish
python -m eval.phase_report
```

默认缓存位于 eval/results/bilingual。每题独立落盘，输入指纹不同时拒绝混用。相同输入会复用已有结果和原始计时。再次加 --publish 会生成新评测记录。要重新测时请使用新的输出目录。

## 如何解读

- R100 使用项目原有合成题与标注段落。按 paper_split 的种子 20261117 分论文，两组各 50 题。仓库原有开发曾使用过这些样本，不能当成全新的外部测试集。
- eval/r100_en.json 是此次根据原始问题翻译的固定英文查询。BGE-M3 用原问题，BM25 和交叉编码器使用英文译文，另设原问题 BM25 对照。不是线上 NLU 或千问改写结果。
- Hit@5 看是否命中原标注，Recall@5 看原标注召回比例，nDCG@5 用二值相关性衡量目标证据是否靠前。与原作者使用裁判对候选池重新标注的 Recall@5 不可直接比较。
- 两路各取 20 段，RRF 的 k 为 5。候选去重后用 BGE-Reranker 打分。扫描初排权重 0、0.25、0.5、0.75、1，权重 0.5 是线上默认。按开发集 Recall@5 选优，同分看 nDCG@5，先写 selection.json 再算验证集。未自动改线上权重。
- 计时包含首次加载、召回、重排和多个权重的计算，不含模型问答。不同机器和并发条件下不宜直接比较。
- 真实问答另用 python -m scripts.verify_rag，需先启动百炼工作台。会创建一次会话，发送公开 SWE-bench 问题与检索上下文到百炼并产生 API 费用。该命令不会批量执行 100 轮问答。

## Langfuse

只向本机 127.0.0.1 的 3000 端口发送阶段名、状态、计时、模型和用量等信息，省略用户问题、论文正文、回答和异常文本。未上报的 Token 不作为零处理。观测开关为 PAPERAGENT_TRACE=1。凭据仅从 Ubuntu 用户主目录的 .paperagent-langfuse 读取。使用 Setup-PaperAgent-Langfuse.cmd 可重新绑定 PaperAgent 项目。

Trace 采用 OTLP HTTP JSON，评分走 ingestion 接口。Web 端异步发送，失败时保存到 .paperagent/telemetry，最多保留 500 个待发批次。恢复后可执行 python -m pipeline.observability --flush，每次最多处理 100 个文件。Docker 未运行时先启动本地 Langfuse。不要将 .env、凭据文件、数据库和缓存提交到 Git。
