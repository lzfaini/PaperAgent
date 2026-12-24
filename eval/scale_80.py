"""Offline 80-paper scale evaluation: sister-paper disambiguation, routing, hybrid recall, and >40 catalog retention."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from pathlib import Path
from statistics import mean, median

from pipeline.router import GENERIC_PREFIXES, match_papers, route_query
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.scoped_budget import normalize

OUT_DIR = Path("benchmarks/scale-80")

DISAMBIGUATION_CASES = [
    # Sister single-paper queries (10)
    ("SAM 2 的视频分割核心机制是什么？", ["sam2"], "single_agent"),
    ("FlashAttention 2 如何提升并行度？", ["flashattention2"], "single_agent"),
    ("FlashAttention-2 相比第一代有哪些改进？", ["flashattention2"], "single_agent"),
    ("LLaVA 1.5 做了哪些基线改进？", ["llava15"], "single_agent"),
    ("LLaVA-1.5 的视觉指令微调方法？", ["llava15"], "single_agent"),
    ("Visual WebArena 如何评估多模态网页智能体？", ["visualwebarena"], "single_agent"),
    ("Improved Baselines with Visual Instruction Tuning 的核心贡献？", ["llava15"], "single_agent"),
    ("τ-bench 如何评估工具智能体与用户交互？", ["taubench"], "single_agent"),
    ("Segment Anything 的提示分割架构是什么？", ["sam"], "single_agent"),
    ("Let's Verify Step by Step 提出了什么奖励模型？", ["prm"], "single_agent"),
    # Sister-vs-sister comparisons (7)
    ("比较 SAM 和 SAM 2 在图像与视频分割上的差异", ["sam", "sam2"], "multi_agent"),
    ("比较 FlashAttention 和 FlashAttention 2 的并行优化差异", ["flashattention", "flashattention2"], "multi_agent"),
    ("比较 LLaVA 和 LLaVA 1.5 的核心改进与差异", ["llava", "llava15"], "multi_agent"),
    ("比较 WebArena 和 Visual WebArena 的任务环境差异", ["webarena", "visualwebarena"], "multi_agent"),
    ("比较 LoRA 和 QLoRA 如何降低微调显存开销", ["lora", "qlora"], "multi_agent"),
    ("比较 DPO 和 SimPO 在偏好优化上的差异", ["dpo", "simpo"], "multi_agent"),
    ("比较 DeepSeek-R1 和 DeepSeekMoE 的架构或训练侧重点差异", ["deepseekr1", "deepseekmoe"], "multi_agent"),
    # Cross-domain sister + other comparisons (11)
    ("比较 SAM 2 和 DINOv2 在视觉表征与分割上的差异", ["sam2", "dinov2"], "multi_agent"),
    ("比较 FlashAttention 2 和 vLLM 在推理加速上的侧重点差异", ["flashattention2", "vllm"], "multi_agent"),
    ("比较 LLaVA 1.5 和 BLIP-2 在视觉语言对齐上的区别", ["llava15", "blip2"], "multi_agent"),
    ("比较 Visual WebArena 和 OSWorld 的多模态环境差异", ["visualwebarena", "osworld"], "multi_agent"),
    ("比较 HippoRAG 和 Self-RAG 如何利用外部记忆或检索", ["hipporag", "selfrag"], "multi_agent"),
    ("比较 CodeAct、ReAct 和 Reflexion 的智能体决策差异", ["codeact", "react", "reflexion"], "multi_agent"),
    ("比较 Tree of Thoughts 和 LATS 的树搜索规划差异", ["tot", "lats"], "multi_agent"),
    ("比较 DiT 和 SD3 在扩散模型架构上的差异", ["dit", "sd3"], "multi_agent"),
    ("比较 Grounding DINO 和 SAM 在开放集视觉任务中的区别", ["groundingdino", "sam"], "multi_agent"),
    ("比较 SeeClick 和 OSWorld 在 GUI 智能体上的侧重点差异", ["seeclick", "osworld"], "multi_agent"),
    ("比较 τ-bench 和 AgentBench 在智能体评测上的不同", ["taubench", "agentbench"], "multi_agent"),
    # Guardrail exclusions (2)
    ("This sample uses the same method to evaluate data.", [], "single_agent"),
    ("比较 SAM、SAM 2、DINOv2、LLaVA 和 BLIP-2 的区别", ["sam", "sam2", "dinov2", "llava", "blip2"], "single_agent"),
]

# 24 cross-domain single-paper retrieval queries (8 LLM + 8 Agent + 8 CV)
RETRIEVAL_CASES = [
    # LLM (8)
    ("LLM", "lora", "LoRA low-rank adaptation trainable parameters frozen weights", "LoRA 如何通过低秩分解减少大模型微调参数量？"),
    ("LLM", "dpo", "Direct Preference Optimization DPO reward model closed form loss", "DPO 为什么不需要显式训练奖励模型？"),
    ("LLM", "simpo", "SimPO reference-free reward average log probability target margin", "SimPO 如何消除对参考模型的依赖？"),
    ("LLM", "deepseekr1", "DeepSeek-R1 reinforcement learning reasoning emergence GRPO", "DeepSeek-R1 如何通过纯强化学习激发推理能力？"),
    ("LLM", "flashattention2", "FlashAttention-2 work partitioning parallelism sequence length", "FlashAttention-2 相比第一代如何改进并行与工作划分？"),
    ("LLM", "vllm", "PagedAttention vLLM KV cache memory fragmentation serving", "vLLM 的 PagedAttention 如何解决 KV Cache 显存碎片？"),
    ("LLM", "awq", "AWQ activation-aware weight quantization salient weights scaling", "AWQ 如何识别并保护显著权重进行量化？"),
    ("LLM", "mamba", "Mamba selective state space model linear time sequence modeling", "Mamba 的选择性状态空间模型如何实现线性复杂度？"),
    # Agent (8)
    ("Agent", "react", "ReAct synergizing reasoning traces and task-specific actions", "ReAct 如何结合推理轨迹与环境动作？"),
    ("Agent", "hipporag", "HippoRAG hippocampal indexing personalized PageRank long-term memory", "HippoRAG 如何借鉴海马体索引实现多跳长程记忆检索？"),
    ("Agent", "codeact", "CodeAct executable Python code actions LLM agents", "CodeAct 为什么用可执行 Python 代码统一智能体动作空间？"),
    ("Agent", "taubench", "tau-bench tool-agent-user interaction retail airline domain policy", "tau-bench 如何评估智能体与用户及领域规则的交互？"),
    ("Agent", "gaia", "GAIA benchmark general AI assistants real-world questions tool use", "GAIA 基准的设计目标与难度分层是什么？"),
    ("Agent", "metagpt", "MetaGPT standard operating procedures SOP multi-agent software", "MetaGPT 如何用 SOP 规范多智能体软件开发协作？"),
    ("Agent", "visualwebarena", "VisualWebArena multimodal web agents visual grounding tasks", "VisualWebArena 如何评测多模态网页智能体的视觉任务？"),
    ("Agent", "seeclick", "SeeClick GUI grounding pre-training visual GUI agents", "SeeClick 如何通过 GUI 定位预训练提升视觉智能体能力？"),
    # CV / Multimodal (8)
    ("CV", "mae", "Masked Autoencoders MAE asymmetric encoder-decoder high masking ratio", "MAE 为什么采用高掩码率与非对称编解码器架构？"),
    ("CV", "sam", "Segment Anything SAM promptable segmentation SA-1B dataset", "SAM 的可提示图像分割架构包含哪些组件？"),
    ("CV", "sam2", "SAM 2 streaming memory bank video object segmentation", "SAM 2 如何引入记忆机制扩展到视频分割？"),
    ("CV", "dit", "Diffusion Transformers DiT adaptive layer norm adaLN-Zero latent patches", "DiT 如何用 Transformer 替代扩散模型中的 U-Net？"),
    ("CV", "dinov2", "DINOv2 self-supervised visual features curated dataset LVD-142M", "DINOv2 如何构建无监督通用视觉表征？"),
    ("CV", "gsplat", "3D Gaussian Splatting anisotropic Gaussians differentiable tile rasterizer", "3D Gaussian Splatting 如何实现实时辐射场渲染？"),
    ("CV", "llava15", "LLaVA 1.5 MLP cross-modal connector academic task oriented data", "LLaVA-1.5 相比 LLaVA 做了哪些关键基线改进？"),
    ("CV", "sd3", "Rectified Flow Transformers Multimodal Diffusion Transformer MMDiT", "SD3 的 Rectified Flow 与 MMDiT 架构特点是什么？"),
]

# 12 cross-domain comparison queries testing >40 catalog truncation retention on 80-paper library
CATALOG_RETENTION_CASES = [
    ("比较 SAM 和 SAM 2 在图像与视频分割上的差异", ["sam", "sam2"]),
    ("比较 FlashAttention 和 FlashAttention 2 的并行优化差异", ["flashattention", "flashattention2"]),
    ("比较 LLaVA 和 LLaVA 1.5 的视觉指令微调改进", ["llava", "llava15"]),
    ("比较 WebArena 和 Visual WebArena 的任务环境差异", ["webarena", "visualwebarena"]),
    ("比较 SAM 2 和 DINOv2 在视觉表征与分割上的差异", ["sam2", "dinov2"]),
    ("比较 DiT 和 SD3 在扩散 Transformer 架构上的差异", ["dit", "sd3"]),
    ("比较 LoRA 和 QLoRA 如何降低大模型微调显存开销", ["lora", "qlora"]),
    ("比较 DPO 和 SimPO 在偏好优化上的差异", ["dpo", "simpo"]),
    ("比较 HippoRAG 和 Self-RAG 如何利用外部记忆或检索", ["hipporag", "selfrag"]),
    ("比较 CodeAct、ReAct 和 Reflexion 的智能体决策差异", ["codeact", "react", "reflexion"]),
    ("比较 τ-bench 和 AgentBench 在智能体评测上的不同", ["taubench", "agentbench"]),
    ("比较 SeeClick 和 OSWorld 在 GUI 智能体上的侧重点差异", ["seeclick", "osworld"]),
]


def _legacy_match_papers(query: str, catalog: dict[str, str]) -> list[str]:
    """Previous bag-of-ngrams matcher kept strictly for before/after ablation."""
    raw_words = re.findall(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*", query)
    words = {normalize(w) for w in raw_words}
    for n in (2, 3, 4):
        for i in range(len(raw_words) - n + 1):
            words.add(normalize("".join(raw_words[i:i + n])))
    phrase = normalize(query)
    matched = []
    for pid, title in catalog.items():
        key = normalize(pid)
        full = normalize(title or "")
        prefix_raw = (title or "").split(":", 1)[0].strip() if ":" in (title or "") else (title or "").strip()
        prefix = normalize(prefix_raw)
        by_id = len(key) >= 3 and key in words
        by_full = len(full) >= 12 and full in phrase
        by_prefix = (
            ":" in (title or "")
            and len(prefix) >= 4
            and prefix_raw.casefold() not in GENERIC_PREFIXES
            and (prefix in words or (len(prefix) >= 8 and prefix in phrase))
        )
        if by_id or by_full or by_prefix:
            matched.append(pid)
    return matched


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def main() -> None:
    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    db = sqlite3.connect(data_dir / "workspace.sqlite3")
    active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()[0]
    catalog = {r[0]: json.loads(r[1]).get("title", "") for r in db.execute("SELECT id, metadata FROM papers").fetchall()}
    assert len(catalog) == 80, f"Expected 80 papers, got {len(catalog)}"

    # Suite 1: Sister-paper disambiguation & routing (Before vs After)
    before_match = before_route = after_match = after_route = 0
    suite1_rows = []
    for q, exp_ids, exp_route in DISAMBIGUATION_CASES:
        b_ids = _legacy_match_papers(q, catalog)
        from pipeline.router import COMPARISON_CUE
        b_route = "multi_agent" if (2 <= len(b_ids) <= 4 and COMPARISON_CUE.search(q)) else "single_agent"
        a_dec = route_query(q, catalog)
        a_ids, a_route = a_dec["named"], a_dec["route"]
        before_match += int(set(b_ids) == set(exp_ids))
        before_route += int(b_route == exp_route)
        after_match += int(set(a_ids) == set(exp_ids))
        after_route += int(a_route == exp_route)
        suite1_rows.append(dict(
            query=q, expected_ids=exp_ids, expected_route=exp_route,
            before_ids=b_ids, before_route=b_route,
            after_ids=a_ids, after_route=a_route,
        ))

    # Suite 2: Real 80-paper hybrid retrieval (mode="hybrid" & mode="hybrid_rerank")
    cfg = RetrievalConfig(corpus_dir=Path(active), cache_dir=base / ".cache/models")
    searcher = HybridSearcher(cfg)
    searcher.search("language model warmup", top_k=1, mode="hybrid_rerank")
    chunk_count = len(searcher.chunks)

    retrieval_by_mode = {}
    for mode in ("hybrid", "hybrid_rerank"):
        rows = []
        for domain, target_pid, en_query, zh_query in RETRIEVAL_CASES:
            t0 = time.perf_counter()
            hits = searcher.search(zh_query, top_k=5, sparse_query=en_query, mode=mode)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            pids = [h["paper_id"] for h in hits]
            rank = pids.index(target_pid) + 1 if target_pid in pids else 0
            rows.append(dict(
                domain=domain, target=target_pid, query=zh_query, top5_papers=pids,
                hit1=rank == 1, hit5=rank > 0, rr=round(1.0 / rank, 4) if rank else 0.0, ms=ms,
            ))
        lat = [r["ms"] for r in rows]
        by_domain = {}
        for dom in ("LLM", "Agent", "CV"):
            sub = [r for r in rows if r["domain"] == dom]
            by_domain[dom] = dict(
                n=len(sub),
                hit1=sum(r["hit1"] for r in sub),
                hit5=sum(r["hit5"] for r in sub),
                mrr5=round(mean(r["rr"] for r in sub), 4),
            )
        retrieval_by_mode[mode] = dict(
            n=len(rows),
            hit1=sum(r["hit1"] for r in rows),
            hit5=sum(r["hit5"] for r in rows),
            mrr5=round(mean(r["rr"] for r in rows), 4),
            mean_ms=round(mean(lat), 1),
            p50_ms=round(median(lat), 1),
            p95_ms=round(_p95(lat), 1),
            by_domain=by_domain,
            rows=rows,
        )

    # Suite 3: >40 catalog truncation retention on 80-paper library
    ret_rows = []
    for q, targets in CATALOG_RETENTION_CASES:
        ranked = searcher.search(q, top_k=40, mode="hybrid")
        ranked_pids = list(dict.fromkeys(d["paper_id"] for d in ranked))
        named = match_papers(q, catalog)
        pinned_catalog = list(dict.fromkeys(named + ranked_pids))[:40]
        unpinned_ok = all(t in ranked_pids for t in targets)
        pinned_ok = all(t in pinned_catalog for t in targets)
        ret_rows.append(dict(
            query=q, targets=targets, named=named,
            unpinned_retained=unpinned_ok, pinned_retained=pinned_ok,
        ))

    metrics = dict(
        paper_count=len(catalog),
        chunk_count=chunk_count,
        active_index=Path(active).name,
        suite1_disambiguation=dict(
            n=len(DISAMBIGUATION_CASES),
            before_entity_match=before_match,
            after_entity_match=after_match,
            before_route_acc=before_route,
            after_route_acc=after_route,
            rows=suite1_rows,
        ),
        suite2_retrieval=retrieval_by_mode,
        suite3_catalog_retention=dict(
            n=len(CATALOG_RETENTION_CASES),
            unpinned_full_retention=sum(r["unpinned_retained"] for r in ret_rows),
            pinned_full_retention=sum(r["pinned_retained"] for r in ret_rows),
            rows=ret_rows,
        ),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "paper_count": metrics["paper_count"],
        "chunk_count": metrics["chunk_count"],
        "suite1": {k: v for k, v in metrics["suite1_disambiguation"].items() if k != "rows"},
        "suite2_hybrid": {k: v for k, v in metrics["suite2_retrieval"]["hybrid"].items() if k != "rows"},
        "suite2_hybrid_rerank": {k: v for k, v in metrics["suite2_retrieval"]["hybrid_rerank"].items() if k != "rows"},
        "suite3": {k: v for k, v in metrics["suite3_catalog_retention"].items() if k != "rows"},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
