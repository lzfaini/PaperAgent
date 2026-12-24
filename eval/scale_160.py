"""Offline 160-paper scale evaluation:
  Suite 1: 45-case sister-paper disambiguation & auto-routing (incl. new DeepSeek/Qwen/Llama/FA-3/DepthAnything/SAM families)
  Suite 2: 32-case 4-domain hybrid retrieval (8 LLM + 8 RAG + 8 Agent + 8 CV) on ~13k+ chunks
  Suite 3: 12-case open-topic Planner candidate diversity (naive top_k=40 vs per-paper quota recall)
  Suite 4: 16-case named-entity pinned catalog retention at 160-paper scale
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.scale_80 import DISAMBIGUATION_CASES as SCALE80_DISAMBIGUATION, _legacy_match_papers
from pipeline.research import select_planner_catalog
from pipeline.router import COMPARISON_CUE, route_query
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher

OUT_DIR = ROOT / "benchmarks" / "scale-160"

NEW_160_DISAMBIGUATION_CASES = [
    # New high-collision family single-paper queries (9)
    ("FlashAttention-3 在 Hopper GPU 上的异步与低精度优化是什么？", ["flashattention3"], "single_agent"),
    ("DeepSeek-V3 的负载均衡与 FP8 训练策略是什么？", ["deepseekv3"], "single_agent"),
    ("DeepSeek-V2 的 MLA 多头潜在注意力如何压缩 KV Cache？", ["deepseekv2"], "single_agent"),
    ("Qwen2.5 相比前代在数据规模与能力上有哪些提升？", ["qwen25"], "single_agent"),
    ("Qwen2-VL 如何实现任意分辨率图像与视频理解？", ["qwen2vl"], "single_agent"),
    ("Llama 3 报告中模型规模与多模态扩展设计是什么？", ["llama3"], "single_agent"),
    ("Depth Anything V2 如何利用合成数据提升单目深度估计？", ["depthanythingv2"], "single_agent"),
    ("Grounded SAM 如何结合开放集检测与分割？", ["groundedsam"], "single_agent"),
    ("LLaVA-OneVision 如何统一单图、多图与视频视觉迁移？", ["llavaonevision"], "single_agent"),
    # New sister-vs-sister & multi-family comparisons (6)
    ("比较 FlashAttention-2 和 FlashAttention-3 的硬件与并行优化差异", ["flashattention2", "flashattention3"], "multi_agent"),
    ("比较 DeepSeek-V2 和 DeepSeek-V3 的架构与训练演进差异", ["deepseekv2", "deepseekv3"], "multi_agent"),
    ("比较 Llama 2 和 Llama 3 的预训练数据与架构区别", ["llama2", "llama3"], "multi_agent"),
    ("比较 Depth Anything 和 Depth Anything V2 的训练数据策略差异", ["depthanything", "depthanythingv2"], "multi_agent"),
    ("比较 GraphRAG、RAPTOR 和 HippoRAG 在结构化检索上的差异", ["graphrag", "raptor", "hipporag"], "multi_agent"),
    ("比较 OpenHands、SWE-agent 和 Agentless 在软件工程修复上的差异", ["openhands", "sweagent", "agentless"], "multi_agent"),
]

DISAMBIGUATION_CASES_160 = SCALE80_DISAMBIGUATION + NEW_160_DISAMBIGUATION_CASES

# 32 cross-domain single-paper retrieval queries (8 LLM + 8 RAG + 8 Agent + 8 CV)
RETRIEVAL_CASES_160 = [
    # LLM / Systems (8)
    ("LLM", "deepseekv2", "DeepSeek-V2 Multi-head Latent Attention MLA KV cache compression", "DeepSeek-V2 的 MLA 如何压缩 KV Cache？"),
    ("LLM", "deepseekv3", "DeepSeek-V3 auxiliary-loss-free load balancing multi-token prediction FP8", "DeepSeek-V3 的无辅助损失负载均衡与 MTP 训练机制是什么？"),
    ("LLM", "flashattention3", "FlashAttention-3 Hopper WGMMA TMA warp specialization asynchronous FP8", "FlashAttention-3 如何利用 Hopper 异步特性与 FP8 加速注意力？"),
    ("LLM", "sglang", "SGLang RadixAttention prefix caching structured generation KV cache reuse", "SGLang 的 RadixAttention 如何复用多轮共享前缀 KV Cache？"),
    ("LLM", "mamba2", "Structured State Space Duality SSD Mamba-2 Transformer equivalence", "Mamba-2 如何建立状态空间模型与注意力的结构化对偶？"),
    ("LLM", "eagle", "EAGLE speculative sampling feature uncertainty second-top-layer features", "EAGLE 为什么在特征层而非 token 层进行投机草稿预测？"),
    ("LLM", "streamingllm", "StreamingLLM attention sinks initial tokens infinite length streaming", "StreamingLLM 如何借助 Attention Sinks 实现无限长流式推理？"),
    ("LLM", "s1budget", "s1 budget forcing Wait token test-time scaling 1000 curated examples", "s1 如何通过 budget forcing 控制测试时推理思考预算？"),
    # RAG / Memory (8)
    ("RAG", "crag", "Corrective Retrieval Augmented Generation CRAG retrieval evaluator decompose-then-recompose", "CRAG 检索评估器如何对低质量检索结果进行纠错？"),
    ("RAG", "graphrag", "GraphRAG entity knowledge graph community summaries query-focused summarization", "GraphRAG 如何通过社区摘要解决全局主题汇总问答？"),
    ("RAG", "raptor", "RAPTOR recursive clustering summarization tree-organized retrieval", "RAPTOR 如何递归聚类并构建层次摘要树进行检索？"),
    ("RAG", "colbertv2", "ColBERTv2 late interaction residual compression denoised supervision", "ColBERTv2 如何通过残差压缩降低延迟交互检索的存储开销？"),
    ("RAG", "bgem3", "M3-Embedding BGE-M3 dense lexical multi-vector self-knowledge distillation", "BGE M3-Embedding 如何统一稠密、稀疏与多向量检索？"),
    ("RAG", "memgpt", "MemGPT virtual context management operating systems paging memory hierarchy", "MemGPT 如何借鉴操作系统虚拟内存管理 LLM 长程记忆？"),
    ("RAG", "adaptiverag", "Adaptive-RAG query complexity classifier single-step multi-step no retrieval", "Adaptive-RAG 如何按问题复杂度动态选择检索策略？"),
    ("RAG", "amem", "A-MEM agentic memory Zettelkasten note linking dynamic memory evolution", "A-MEM 如何借鉴卡片盒笔记法实现智能体动态记忆演化？"),
    # Agent / Coding / GUI (8)
    ("Agent", "agentless", "Agentless localization repair patch validation without autonomous agent loop", "Agentless 为什么不用复杂自主循环也能在 SWE-bench 取得高分？"),
    ("Agent", "openhands", "OpenHands event stream architecture sandboxed software developer agents", "OpenHands 平台如何通过事件流架构支持通用软件工程智能体？"),
    ("Agent", "got", "Graph of Thoughts GoT arbitrary graph aggregation thought transformations", "Graph of Thoughts 相比 Tree of Thoughts 在思维聚合上有什么优势？"),
    ("Agent", "webvoyager", "WebVoyager multimodal web agent screenshots Set-of-Mark real websites", "WebVoyager 如何在真实网站上结合截图与标注完成端到端任务？"),
    ("Agent", "uitars", "UI-TARS native GUI agent unified perception reasoning grounding action", "UI-TARS 原生 GUI 智能体如何统一感知、推理与界面动作？"),
    ("Agent", "osatlas", "OS-ATLAS foundation action model cross-platform GUI grounding dataset", "OS-ATLAS 如何构建跨平台 GUI 定位基础动作模型？"),
    ("Agent", "androidworld", "AndroidWorld dynamic benchmarking real Android emulator tasks", "AndroidWorld 如何构建动态可复现的移动端智能体评测基准？"),
    ("Agent", "searchr1", "Search-R1 reinforcement learning interleaved search engine reasoning tokens", "Search-R1 如何用强化学习训练大模型在推理中自主调用搜索引擎？"),
    # CV / VLM (8)
    ("CV", "qwen2vl", "Qwen2-VL Naive Dynamic Resolution M-RoPE multimodal rotary position", "Qwen2-VL 的动态分辨率与 M-RoPE 如何处理任意尺寸图像与视频？"),
    ("CV", "internvl", "InternVL 6B vision encoder QLLaMA contrastive alignment progressive", "InternVL 如何扩展视觉基础编码器并与大语言模型对齐？"),
    ("CV", "florence2", "Florence-2 unified prompt-based representation FLD-5B vision tasks", "Florence-2 如何用统一提示序列架构覆盖多种视觉任务？"),
    ("CV", "depthanythingv2", "Depth Anything V2 synthetic labeled images teacher pseudo-labeling", "Depth Anything V2 为什么改用高质量合成数据训练教师模型？"),
    ("CV", "groundedsam", "Grounded SAM Grounding DINO Segment Anything open-world detect segment", "Grounded SAM 如何组合 Grounding DINO 与 SAM 实现开放世界检测分割？"),
    ("CV", "rtdetr", "RT-DETR hybrid encoder IoU-aware query selection beats YOLOs real-time", "RT-DETR 如何消除 NMS 后处理并在实时检测速度上超越 YOLO？"),
    ("CV", "cambrian1", "Cambrian-1 Spatial Vision Aggregator SVA vision-centric MLLM", "Cambrian-1 的空间视觉聚合器 SVA 如何融合多视觉编码器特征？"),
    ("CV", "llavaonevision", "LLaVA-OneVision AnyRes single-image multi-image video transfer learning", "LLaVA-OneVision 如何实现单图、多图到视频的能力迁移？"),
]

# 12 open-topic queries (no explicit paper IDs) testing naive top_k=40 vs per-paper quota recall
OPEN_TOPIC_DIVERSITY_CASES = [
    ("对比主流视觉语言模型的动态分辨率与跨模态对齐设计", {"qwen2vl", "llavaonevision", "internvl", "cambrian1", "llava15", "blip2"}),
    ("对比主流检索增强生成中的树状、图状与纠错检索策略", {"graphrag", "raptor", "crag", "hipporag", "selfrag", "adaptiverag"}),
    ("对比大模型推理加速中的投机解码与并行多头预测方法", {"speculative", "medusa", "eagle", "sglang", "vllm"}),
    ("对比大模型低比特量化在权重与激活值上的不同优化思路", {"awq", "gptq", "smoothquant", "qlora"}),
    ("对比软件工程自动化代码修复智能体的典型架构差异", {"sweagent", "openhands", "agentless", "autocoderover", "repairagent", "chatdev"}),
    ("对比移动端与桌面端 GUI 视觉定位智能体的训练与评测方式", {"seeclick", "uitars", "osatlas", "cogagent", "appagent", "androidworld", "osworld"}),
    ("对比长上下文位置编码扩展与流式 KV Cache 压缩方法", {"yarn", "longrope", "ringattention", "streamingllm", "lostinmiddle"}),
    ("对比基于偏好优化的大模型对齐算法及其无参考模型改进", {"dpo", "simpo", "orpo", "kto", "spin", "instructgpt"}),
    ("对比开源通用大语言模型在 MoE 稀疏路由与注意力压缩上的演进", {"deepseekv2", "deepseekv3", "deepseekmoe", "mixtral", "gqa"}),
    ("对比扩散模型架构演进与少步加速生成方法", {"dit", "sd3", "sdxl", "lcm", "rectifiedflow", "pixartalpha", "controlnet"}),
    ("对比大模型测试时计算扩展与强化学习推理激发范式", {"deepseekr1", "testtimecompute", "s1budget", "prm", "deepseekmath", "star"}),
    ("对比智能体长期记忆管理与工作流经验复用机制", {"memgpt", "amem", "hipporag", "agentworkflowmemory", "longmemeval", "generativeagents"}),
]

PINNED_RETENTION_CASES_160 = [
    ("比较 SAM、SAM 2 和 Grounded SAM 的分割能力演进", ["sam", "sam2", "groundedsam"]),
    ("比较 FlashAttention、FlashAttention-2 和 FlashAttention-3 的优化演进", ["flashattention", "flashattention2", "flashattention3"]),
    ("比较 DeepSeek-V2、DeepSeek-V3 和 DeepSeek-R1 的核心创新", ["deepseekv2", "deepseekv3", "deepseekr1"]),
    ("比较 Llama 2 和 Llama 3 的架构与数据差异", ["llama2", "llama3"]),
    ("比较 Qwen2、Qwen2.5 和 Qwen2-VL 的定位差异", ["qwen2", "qwen25", "qwen2vl"]),
    ("比较 LLaVA、LLaVA-1.5 和 LLaVA-OneVision 的视觉指令微调演进", ["llava", "llava15", "llavaonevision"]),
    ("比较 Depth Anything 和 Depth Anything V2 的训练范式差异", ["depthanything", "depthanythingv2"]),
    ("比较 GraphRAG、RAPTOR 和 HippoRAG 的结构化索引设计", ["graphrag", "raptor", "hipporag"]),
    ("比较 CRAG、Self-RAG 和 Adaptive-RAG 的自适应检索决策", ["crag", "selfrag", "adaptiverag"]),
    ("比较 OpenHands、SWE-agent 和 Agentless 的代码修复路径", ["openhands", "sweagent", "agentless"]),
    ("比较 UI-TARS、OS-ATLAS 和 SeeClick 的 GUI 定位能力", ["uitars", "osatlas", "seeclick"]),
    ("比较 vLLM 和 SGLang 在大模型服务与 KV Cache 管理上的差异", ["vllm", "sglang"]),
    ("比较 AWQ、GPTQ 和 SmoothQuant 的量化侧重点差异", ["awq", "gptq", "smoothquant"]),
    ("比较 EAGLE、Medusa 和 Speculative Decoding 的推理加速原理", ["eagle", "medusa", "speculative"]),
    ("比较 MemGPT 和 A-MEM 的智能体长期记忆组织方式", ["memgpt", "amem"]),
    ("比较 DINOv2、MAE 和 V-JEPA 的自监督视觉表征学习差异", ["dinov2", "mae", "vjepa"]),
]


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    db = sqlite3.connect(data_dir / "workspace.sqlite3")
    active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()[0]
    catalog = {r[0]: json.loads(r[1]).get("title", "") for r in db.execute("SELECT id, metadata FROM papers").fetchall()}
    db.close()

    assert len(catalog) == 160, f"Expected 160 papers in workbench DB, got {len(catalog)}"

    # Suite 1: 45-case Sister-Paper Disambiguation & Routing
    before_match = before_route = after_match = after_route = 0
    s1_rows = []
    s1_mismatches = []
    for q, exp_ids, exp_route in DISAMBIGUATION_CASES_160:
        b_ids = _legacy_match_papers(q, catalog)
        b_route = "multi_agent" if (2 <= len(b_ids) <= 4 and COMPARISON_CUE.search(q)) else "single_agent"
        dec = route_query(q, catalog)
        a_ids, a_route = dec["named"], dec["route"]
        ok_m = set(a_ids) == set(exp_ids)
        ok_r = a_route == exp_route
        before_match += int(set(b_ids) == set(exp_ids))
        before_route += int(b_route == exp_route)
        after_match += int(ok_m)
        after_route += int(ok_r)
        row = dict(query=q, expected_ids=exp_ids, expected_route=exp_route,
                   before_ids=b_ids, before_route=b_route, after_ids=a_ids, after_route=a_route)
        s1_rows.append(row)
        if not (ok_m and ok_r):
            s1_mismatches.append(row)

    print(f"Suite 1 (Disambiguation n={len(s1_rows)}): entity {before_match}->{after_match}, route {before_route}->{after_route}", flush=True)
    if s1_mismatches:
        print("Suite 1 mismatches:", json.dumps(s1_mismatches, ensure_ascii=False, indent=2), flush=True)

    # Load live 160-paper HybridSearcher & warm up BGE-M3 once so latency reflects steady-state
    cfg = RetrievalConfig(corpus_dir=Path(active), cache_dir=base / ".cache/models")
    searcher = HybridSearcher(cfg)
    searcher.search("language model warmup", top_k=1, mode="hybrid")
    total_chunks = len(searcher.chunks)
    print(f"Loaded live 160-paper index: {len(catalog)} papers, {total_chunks} chunks", flush=True)

    # Suite 2: 32-case 4-domain Hybrid Retrieval
    latencies: list[float] = []
    hit1 = hit5 = 0
    rr_list: list[float] = []
    by_domain: dict[str, dict[str, Any]] = {}
    s2_rows = []
    for domain, target_pid, en_q, zh_q in RETRIEVAL_CASES_160:
        t0 = time.perf_counter()
        rows = searcher.search(zh_q, top_k=5, mode="hybrid", sparse_query=en_q)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        latencies.append(ms)
        top_pids = [r["paper_id"] for r in rows]
        h1 = bool(top_pids and top_pids[0] == target_pid)
        h5 = target_pid in top_pids
        rr = (1.0 / (top_pids.index(target_pid) + 1)) if h5 else 0.0
        hit1 += int(h1)
        hit5 += int(h5)
        rr_list.append(rr)
        d = by_domain.setdefault(domain, {"n": 0, "hit1": 0, "hit5": 0, "rrs": []})
        d["n"] += 1
        d["hit1"] += int(h1)
        d["hit5"] += int(h5)
        d["rrs"].append(rr)
        s2_rows.append(dict(domain=domain, target=target_pid, top_papers=top_pids, hit1=h1, hit5=h5, rr=round(rr, 3), ms=ms))

    by_domain_summary = {
        dom: {"n": v["n"], "hit1": v["hit1"], "hit5": v["hit5"], "mrr5": round(mean(v["rrs"]), 4)}
        for dom, v in by_domain.items()
    }
    print(
        f"Suite 2 (Retrieval n={len(s2_rows)}): Hit@1={hit1}/{len(s2_rows)}, Hit@5={hit5}/{len(s2_rows)}, "
        f"MRR@5={mean(rr_list):.4f}, P50={median(latencies):.1f}ms, P95={_p95(latencies):.1f}ms",
        flush=True,
    )

    # Suite 3: Open-Topic Planner Candidate Diversity (Pre-fix 20-chunk cap vs Wide Per-Paper Quota Recall)
    naive_distinct_list = []
    quota_distinct_list = []
    naive_family_hits = []
    quota_family_hits = []
    s3_rows = []
    for q, target_family in OPEN_TOPIC_DIVERSITY_CASES:
        naive_ranked = searcher.candidates(q, mode="hybrid")
        naive_pids = list(dict.fromkeys(r["paper_id"] for r in naive_ranked))
        quota_cat = select_planner_catalog(searcher, q, catalog, [], max_papers=32, per_paper_cap=2, search_k=120)
        quota_pids = list(quota_cat.keys())
        n_cov = len(set(naive_pids) & target_family)
        q_cov = len(set(quota_pids) & target_family)
        naive_distinct_list.append(len(naive_pids))
        quota_distinct_list.append(len(quota_pids))
        naive_family_hits.append(n_cov / len(target_family))
        quota_family_hits.append(q_cov / len(target_family))
        s3_rows.append(dict(
            query=q,
            family_size=len(target_family),
            naive_distinct=len(naive_pids),
            quota_distinct=len(quota_pids),
            naive_family_hits=n_cov,
            quota_family_hits=q_cov,
        ))
    print(
        f"Suite 3 (Open-Topic Diversity n={len(s3_rows)}): "
        f"distinct papers {mean(naive_distinct_list):.1f} -> {mean(quota_distinct_list):.1f}, "
        f"target family recall {mean(naive_family_hits)*100:.1f}% -> {mean(quota_family_hits)*100:.1f}%",
        flush=True,
    )

    # Suite 4: Named-Entity Pinned Catalog Retention (16 cases)
    unpinned_full = pinned_full = 0
    s4_rows = []
    for q, targets in PINNED_RETENTION_CASES_160:
        named = route_query(q, catalog)["named"]
        naive_pids = {r["paper_id"] for r in searcher.search(q, top_k=40, mode="hybrid")}
        pinned_pids = set(select_planner_catalog(searcher, q, catalog, named))
        u_ok = set(targets).issubset(naive_pids)
        p_ok = set(targets).issubset(pinned_pids)
        unpinned_full += int(u_ok)
        pinned_full += int(p_ok)
        s4_rows.append(dict(query=q, targets=targets, named=named, unpinned_retained=u_ok, pinned_retained=p_ok))
    print(f"Suite 4 (Pinned Retention n={len(s4_rows)}): {unpinned_full} -> {pinned_full}/{len(s4_rows)}", flush=True)

    payload = {
        "paper_count": len(catalog),
        "chunk_count": total_chunks,
        "active_index": Path(active).name,
        "suite1_disambiguation": {
            "n": len(s1_rows),
            "before_entity_match": before_match,
            "after_entity_match": after_match,
            "before_route_acc": before_route,
            "after_route_acc": after_route,
            "mismatches": s1_mismatches,
            "rows": s1_rows,
        },
        "suite2_retrieval": {
            "hybrid": {
                "n": len(s2_rows),
                "hit1": hit1,
                "hit5": hit5,
                "mrr5": round(mean(rr_list), 4),
                "mean_ms": round(mean(latencies), 1),
                "p50_ms": round(median(latencies), 1),
                "p95_ms": round(_p95(latencies), 1),
                "by_domain": by_domain_summary,
                "rows": s2_rows,
            }
        },
        "suite3_open_topic_diversity": {
            "n": len(s3_rows),
            "naive_avg_distinct_papers": round(mean(naive_distinct_list), 1),
            "quota_avg_distinct_papers": round(mean(quota_distinct_list), 1),
            "naive_family_recall_pct": round(mean(naive_family_hits) * 100, 1),
            "quota_family_recall_pct": round(mean(quota_family_hits) * 100, 1),
            "rows": s3_rows,
        },
        "suite4_pinned_retention": {
            "n": len(s4_rows),
            "unpinned_full_retention": unpinned_full,
            "pinned_full_retention": pinned_full,
            "rows": s4_rows,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'metrics.json'}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
