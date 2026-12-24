"""Offline paired A/B ablation: Single-Passage (Top-1) vs Complementary Multi-Passage (Top-2) Reading.

Uses real hybrid retrieval top-5 chunks from the 80-paper workbench corpus, local Ollama
(`qwen3.5:4b`), and local multilingual NLI (`PAPERAGENT_NLI=guard`). Zero cloud API calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path
from statistics import mean

from pipeline import nli
from pipeline.research import MODEL, Supervisor, ollama, schema, TEXT
from pipeline.usage import summarize_usage
from retrieval.child_dense import local
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher

OUT_DIR = Path("benchmarks/multi-v3/multi-passage")

# 8 real multi-dimensional questions where Dimension 1 and Dimension 2 genuinely live in
# two distinct chunks of the paper's real hybrid-retrieved top-5 candidates.
CASES = [
    dict(
        id="mp01_selfrag",
        pid="selfrag",
        query="Self-RAG reflection token critic model PopQA PubHealth ASQA citation precision",
        question="说明 Self-RAG 奖励/评论模型与 GPT-4 反馈的预测一致率（超过 80%），以及消融实验中去掉 Retriever 或 Critic 后的结果变化。",
        dim1_re=r"higher than 80%|gpt-4 predicted feedback",
        dim2_re=r"no retriever|no critic|remove issup",
    ),
    dict(
        id="mp02_toolformer",
        pid="toolformer",
        query="Toolformer API call filtering loss batch size finetune Table 2",
        question="说明 Toolformer 用自监督损失筛选 API 调用的方法，以及微调阶段使用的 batch size 128 与 10% 线性 warmup 超参数。",
        dim1_re=r"self-supervised loss|predicting future tokens",
        dim2_re=r"batch size of 128|first 10% of training",
    ),
    dict(
        id="mp03_reflexion",
        pid="reflexion",
        query="Reflexion episodic memory verbal feedback ALFWorld HotpotQA 22% 20%",
        question="说明 Reflexion 在评估中采用的 6-shot / 2-shot 提示设置，以及它在决策、推理或编程任务上的具体定量提升百分比。",
        dim1_re=r"6-shot|2-shot prompting",
        dim2_re=r"22%|20%|11%",
    ),
    dict(
        id="mp04_flashattention2",
        pid="flashattention2",
        query="FlashAttention-2 work partitioning parallelism speedup TFLOPs",
        question="说明 FlashAttention-2 在 GPU 线程块与 warp 划分上的并行改进，以及 Table 1 相对无 FlashAttention 和第一代的具体加速比。",
        dim1_re=r"warp|thread block|work partitioning",
        dim2_re=r"2\.8×|2\.8x|1\.3×|1\.3x",
    ),
    dict(
        id="mp05_qlora",
        pid="qlora",
        query="QLoRA double quantization NF4 gradient checkpointing 5048 MB 99.3% Guanaco",
        question="说明 QLoRA 的双重量化与 4-bit 量化机制，以及单卡 48GB GPU 微调 65B 模型的效果。",
        dim1_re=r"double quantization|fp4 and int4",
        dim2_re=r"single 48gb gpu|65b parameter model",
    ),
    dict(
        id="mp06_react",
        pid="react",
        query="ReAct prompting few-shot 6 and 3 cases Fever 60.9 HotpotQA hallucination 56%",
        question="说明 ReAct 为 HotpotQA 和 FEVER 构造少样本提示所选用的示例数量（6 和 3 个），以及误差分析中无信息检索导致的错误占比（23%）。",
        dim1_re=r"6 and 3 cases|react-format trajectories",
        dim2_re=r"noninformative search|23% of the error cases",
    ),
    dict(
        id="mp07_dinov2",
        pid="dinov2",
        query="DINOv2 self-supervised data curation linear evaluation ImageNet",
        question="说明 DINOv2 在八类视觉任务上的参数缩放验证目标，以及其在 ImageNet-1k 线性评估（Table 4）中的冻结特征评测结果。",
        dim1_re=r"eight types of vision tasks|scaling in parameters",
        dim2_re=r"table 4|linear evaluation on imagenet-1k",
    ),
    dict(
        id="mp08_deepseekr1",
        pid="deepseekr1",
        query="DeepSeek-R1-Zero GRPO Dev1 instruction-following safety evaluation benchmark",
        question="说明 DeepSeek-R1 中 GRPO 计算组内优势函数的方式，以及 DeepSeek-R1-Zero 与 Dev1 在 IF-Eval 和 ArenaHard 指令遵循上的对比表现。",
        dim1_re=r"group of rewards|comparison of grpo and ppo",
        dim2_re=r"if-eval and arenahard|deepseek-r1 dev1",
    ),
]


def _resilient_ollama(role, task, data, output):
    last_exc = None
    for attempt in range(3):
        try:
            return ollama(role, task, data, output)
        except ConnectionError as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise last_exc


def _run_arm(searcher, case, docs, multi_passage: bool):
    sup = Supervisor(searcher, model=_resilient_ollama, scoped_reading=True, multi_passage=multi_passage)
    sup.calls = []
    sup.question = case["question"]
    t0 = time.perf_counter()
    card = sup.read(case["pid"], docs, case["query"])
    read_sec = round(time.perf_counter() - t0, 3)
    read_usage = summarize_usage(list(sup.calls))

    if card is None:
        return dict(
            multi_passage=multi_passage,
            read_ok=False,
            passage_count=0,
            cids=[],
            finding="",
            covers_dim1=False,
            covers_dim2=False,
            covers_both=False,
            supported=False,
            errors=["no_card"],
            nli_status="skipped",
            nli_blocked=False,
            read_seconds=read_sec,
            total_seconds=read_sec,
            usage=read_usage,
        )

    t1 = time.perf_counter()
    audit = sup.review([(card["finding"], [0])], [card])
    rev_sec = round(time.perf_counter() - t1, 3)
    claim = audit["claims"][0]
    joined_quotes = "\n".join(card.get("quotes") or [card["quote"]])
    d1 = bool(re.search(case["dim1_re"], joined_quotes, re.I))
    d2 = bool(re.search(case["dim2_re"], joined_quotes, re.I))
    nli_info = claim.get("nli") or {}
    return dict(
        multi_passage=multi_passage,
        read_ok=True,
        passage_count=len(card.get("cids") or [card["cid"]]),
        cids=card.get("cids") or [card["cid"]],
        finding=card["finding"],
        covers_dim1=d1,
        covers_dim2=d2,
        covers_both=d1 and d2,
        supported=bool(claim["supported"]),
        errors=list(claim.get("errors") or []),
        reason=claim.get("reason", ""),
        nli_status=nli_info.get("status", "skipped"),
        nli_label=nli_info.get("label"),
        nli_contra=round((nli_info.get("scores") or {}).get("contradiction", 0.0), 4)
        if nli_info.get("scores") else None,
        nli_blocked=bool(audit.get("nli", {}).get("blocked")),
        read_seconds=read_sec,
        review_seconds=rev_sec,
        total_seconds=round(read_sec + rev_sec, 3),
        usage=summarize_usage(list(sup.calls)),
    )


def main() -> None:
    os.environ["PAPERAGENT_NLI"] = "guard"
    os.environ["PAPERAGENT_NLI_ATOMIC"] = "1"
    if not os.getenv("PAPERAGENT_WINDOWS_OLLAMA"):
        os.environ["PAPERAGENT_WINDOWS_OLLAMA"] = "1"

    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    db = sqlite3.connect(data_dir / "workspace.sqlite3")
    active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()[0]
    db.close()

    searcher = HybridSearcher(RetrievalConfig(corpus_dir=Path(active), cache_dir=base / ".cache/models"))
    digest = next(m["digest"] for m in local("tags")["models"] if m["name"] == MODEL)

    # Pre-fetch all 8 real hybrid top-5 lists and verify strict cross-chunk split.
    retrieved = {}
    for case in CASES:
        rows = searcher.search(
            case["pid"] + " " + case["query"],
            top_k=5,
            mode="hybrid",
            filters={"paper_ids": [case["pid"]]},
        )
        single = any(
            re.search(case["dim1_re"], r["text"], re.I) and re.search(case["dim2_re"], r["text"], re.I)
            for r in rows
        )
        pool = (
            any(re.search(case["dim1_re"], r["text"], re.I) for r in rows)
            and any(re.search(case["dim2_re"], r["text"], re.I) for r in rows)
        )
        retrieved[case["id"]] = (rows, pool, single)
        print(f"PREP {case['id']:22s} pool={pool} single={single}", flush=True)

    # Warm up local NLI & Ollama once before timing.
    nli.score("A model learns.", "A model learns.")
    _resilient_ollama("Warmup", "输出OK", {}, schema(text=TEXT))

    results = []
    for case in CASES:
        rows, pool_covers_both, single_chunk_can_cover = retrieved[case["id"]]
        arm_a = _run_arm(searcher, case, rows, multi_passage=False)
        arm_b = _run_arm(searcher, case, rows, multi_passage=True)
        row = dict(
            id=case["id"],
            pid=case["pid"],
            question=case["question"],
            retrieved_cids=[r["chunk_id"] for r in rows],
            pool_covers_both=pool_covers_both,
            single_chunk_can_cover=single_chunk_can_cover,
            single_passage=arm_a,
            multi_passage=arm_b,
        )
        results.append(row)
        print(
            f"{case['id']}: A(cids={arm_a['passage_count']}, both={arm_a['covers_both']}, ok={arm_a['supported']}, nli={arm_a['nli_contra']}) "
            f"vs B(cids={arm_b['passage_count']}, both={arm_b['covers_both']}, ok={arm_b['supported']}, nli={arm_b['nli_contra']})",
            flush=True,
        )

    def summarize(key: str):
        arms = [r[key] for r in results]
        n = len(arms)
        return dict(
            cases=n,
            read_ok=sum(a["read_ok"] for a in arms),
            selected_two_passages=sum(a["passage_count"] == 2 for a in arms),
            covers_both_passages=sum(a["covers_both"] for a in arms),
            covers_both_and_supported=sum(a["covers_both"] and a["supported"] for a in arms),
            supported=sum(a["supported"] for a in arms),
            nli_blocked=sum(a["nli_blocked"] for a in arms),
            avg_total_tokens=round(mean(a["usage"]["total_tokens"] or 0 for a in arms), 1),
            avg_read_seconds=round(mean(a["read_seconds"] for a in arms), 2),
            avg_total_seconds=round(mean(a["total_seconds"] for a in arms), 2),
        )

    payload = dict(
        model=MODEL,
        model_digest=digest,
        nli_revision=nli.REV,
        corpus_papers=len({c["paper_id"] for c in searcher.chunks.values()}),
        corpus_chunks=len(searcher.chunks),
        source_hashes={
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in ("pipeline/research.py", "pipeline/atomic.py", "pipeline/nli.py", "eval/multi_passage_ab.py")
        },
        summary=dict(
            single_passage=summarize("single_passage"),
            multi_passage=summarize("multi_passage"),
            strictly_split_cases=sum(not r["single_chunk_can_cover"] and r["pool_covers_both"] for r in results),
        ),
        cases=results,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(payload["summary"], ensure_ascii=False, indent=2), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
