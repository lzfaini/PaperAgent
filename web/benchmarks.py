"""Read-only benchmark & governance loader for the built-in Eval Dashboard.

Reads real persisted JSON artifacts from `benchmarks/` and `prompts/registry.json`,
strictly separating Cloud (`qwen/qwen3.8-max`), Local Ollama (`qwen3.5:4b`), and
Deterministic Offline evaluations. Never exposes raw prompt text, local paths, or secrets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pipeline.prompt_registry import PROMPTS, PromptDriftError, verify_registry

ROOT = Path(__file__).resolve().parents[1]

CI_GATES_SPEC = [
    {"id": "secrets_and_model_hygiene", "label": "密钥与模型卫生扫描", "scope": "静态扫描 70+ 运行时文件，拦截泄漏密钥与下线模型"},
    {"id": "frontend_security_and_csp", "label": "前端安全与零 innerHTML 门禁", "scope": "验证流式研究区零 innerHTML、CSP/CSRF 响应头完整"},
    {"id": "prompt_registry_integrity", "label": "Prompt SHA-256 防漂移锁", "scope": "校验全部 13 条生产 Prompt 与锁文件及变更日志一致"},
    {"id": "offline_agent_invariants", "label": "核心 Agent 不变量回放", "scope": "Reflect 隔离回放、原子 NLI、80 篇消歧 30/30、百炼单模型锁"},
    {"id": "benchmark_artifact_integrity", "label": "实验产物与账目校验", "scope": "核验云端 V3.1/V3.2、80 篇检索、双段消融真实 JSON 快照"},
    {"id": "pytest_offline_regression", "label": "全量离线回归测试集", "scope": "执行完整离线 pytest 回归套件，0 云端 API 费用"},
]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _pct_change(before: float, after: float) -> float | None:
    if not before:
        return None
    return round((after - before) / before * 100.0, 1)


def load_benchmark_dashboard(root: Path = ROOT) -> dict[str, Any]:
    bm = root / "benchmarks"

    # 1. Cloud qwen/qwen3.8-max (V3.1 A/B + V3.2 Verification)
    cloud_v31_raw = _read_json(bm / "multi-v3" / "cloud-qwen38-max" / "metrics.json")
    cloud_v31 = None
    if cloud_v31_raw and "A" in cloud_v31_raw and "B" in cloud_v31_raw:
        a, b = cloud_v31_raw["A"], cloud_v31_raw["B"]
        cloud_v31 = {
            "n": b.get("n", 0),
            "single_dual": a.get("dual", 0),
            "multi_dual": b.get("dual", 0),
            "single_avg_tokens": round(a.get("avg_tokens", 0)),
            "multi_avg_tokens": round(b.get("avg_tokens", 0)),
            "token_delta_pct": _pct_change(a.get("avg_tokens", 0), b.get("avg_tokens", 0)),
            "single_avg_seconds": round(a.get("avg_seconds", 0), 1),
            "multi_avg_seconds": round(b.get("avg_seconds", 0), 1),
            "latency_delta_pct": _pct_change(a.get("avg_seconds", 0), b.get("avg_seconds", 0)),
            "multi_p50_seconds": round(b.get("p50", 0), 1),
            "multi_p95_seconds": round(b.get("p95", 0), 1),
        }

    cloud_v32_raw = _read_json(bm / "multi-v3" / "cloud-v32-verify" / "metrics.json")
    c2_retest_raw = _read_json(bm / "multi-v3" / "cloud-v32-verify" / "c2_retest.json")
    cloud_v32 = None
    if cloud_v32_raw and isinstance(cloud_v32_raw.get("cases"), list) and len(cloud_v32_raw["cases"]) >= 2:
        c1, c2 = cloud_v32_raw["cases"][0], cloud_v32_raw["cases"][1]
        nli_list = c1.get("nli") or []
        c2_active = c2_retest_raw or c2
        ev_stage = next((s for s in (c2_active.get("stages") or []) if s and s[0] == "EvidenceTool"), None)
        cloud_v32 = {
            "model": cloud_v32_raw.get("model", "qwen/qwen3.8-max"),
            "c1_status": c1.get("status"),
            "c1_ttft_s": round(c1.get("ttft_first_reading_card_s", 0), 2),
            "c1_total_s": round(c1.get("total_seconds", 0), 2),
            "c1_ttft_reduction_pct": c1.get("ttft_reduction_pct"),
            "c1_top2_papers": c1.get("multi_passage_selected_papers", 0),
            "c1_total_papers": len(c1.get("references") or []),
            "c1_memory_facts": c1.get("memory_facts_written", 0),
            "c1_nli_blocked": sum(item.get("blocked", 0) for item in nli_list if isinstance(item, dict)),
            "c2_direct_hit": bool(c2_active.get("direct_retrieve_hit")),
            "c2_retrieve_ms": round(ev_stage[2], 2) if ev_stage and len(ev_stage) >= 3 else None,
            "c2_format_error_fixed": c2_active.get("grounding_failure_type") != "format",
        }

    # 2. Local Ollama qwen3.5:4b Ablations
    local_30_raw = _read_json(bm / "multi-v3" / "metrics.json")
    local_30 = None
    if local_30_raw and "multi" in local_30_raw and "scoped" in local_30_raw:
        m, sc = local_30_raw["multi"], local_30_raw["scoped"]
        local_30 = {
            "n": m.get("attempts", {}).get("n", 30),
            "legacy_generated": m.get("generated", 0),
            "legacy_retained": m.get("retained", 0),
            "scoped_generated": sc.get("generated", 0),
            "scoped_retained": sc.get("retained", 0),
            "parallel_faster": local_30_raw.get("parallel_faster", 0),
            "scoped_p50_seconds": round(sc.get("attempts", {}).get("p50", 0), 2),
        }

    mp_raw = _read_json(bm / "multi-v3" / "multi-passage" / "metrics.json")
    local_mp = None
    if mp_raw and isinstance(mp_raw.get("summary"), dict):
        sp = mp_raw["summary"].get("single_passage", {})
        mp = mp_raw["summary"].get("multi_passage", {})
        local_mp = {
            "model": mp_raw.get("model", "qwen3.5:4b"),
            "cases": mp.get("cases", 0),
            "strictly_split_cases": mp_raw["summary"].get("strictly_split_cases", 0),
            "single_two_passages": sp.get("selected_two_passages", 0),
            "multi_two_passages": mp.get("selected_two_passages", 0),
            "single_both_supported": sp.get("covers_both_and_supported", 0),
            "multi_both_supported": mp.get("covers_both_and_supported", 0),
            "nli_blocked": mp.get("nli_blocked", 0),
        }

    # 3. 80-Paper Cross-Domain Scale & PDF Table Extraction
    scale_raw = _read_json(bm / "scale-80" / "metrics.json")
    tables_raw = _read_json(bm / "scale-80" / "table_refresh_metrics.json")
    scale_80: dict[str, Any] = {}
    if scale_raw:
        s1 = scale_raw.get("suite1_disambiguation", {})
        s2 = (scale_raw.get("suite2_retrieval") or {}).get("hybrid", {})
        s3 = scale_raw.get("suite3_catalog_retention", {})
        scale_80["paper_count"] = scale_raw.get("paper_count", 80)
        scale_80["disambiguation"] = {
            "n": s1.get("n", 0),
            "before_entity": s1.get("before_entity_match", 0),
            "after_entity": s1.get("after_entity_match", 0),
            "before_route": s1.get("before_route_acc", 0),
            "after_route": s1.get("after_route_acc", 0),
        }
        scale_80["retrieval"] = {
            "n": s2.get("n", 0),
            "hit1": s2.get("hit1", 0),
            "hit5": s2.get("hit5", 0),
            "mrr5": s2.get("mrr5", 0.0),
            "p50_ms": s2.get("p50_ms"),
            "p95_ms": s2.get("p95_ms"),
            "by_domain": s2.get("by_domain", {}),
        }
        scale_80["catalog_retention"] = {
            "n": s3.get("n", 0),
            "unpinned": s3.get("unpinned_full_retention", 0),
            "pinned": s3.get("pinned_full_retention", 0),
        }
    if tables_raw:
        scale_80["pdf_tables"] = {
            "pdf_total": tables_raw.get("pdf_total", 0),
            "papers_with_tables": tables_raw.get("papers_with_tables", 0),
            "tables_extracted": tables_raw.get("total_table_blocks_extracted", 0),
            "total_chunks": tables_raw.get("total_chunks_after", 0),
            "table_chunks": tables_raw.get("table_chunks_after", 0),
            "reused_vectors": tables_raw.get("reused_vectors", 0),
            "vector_reuse_pct": tables_raw.get("vector_reuse_pct", 0.0),
        }

    # 3b. 160-Paper Cross-Domain Scale & Open-Topic Planner Diversity
    scale160_raw = _read_json(bm / "scale-160" / "metrics.json")
    ing160_raw = _read_json(bm / "scale-160" / "ingestion_metrics.json")
    scale_160: dict[str, Any] = {}
    if scale160_raw:
        s1 = scale160_raw.get("suite1_disambiguation", {})
        s2 = (scale160_raw.get("suite2_retrieval") or {}).get("hybrid", {})
        s3 = scale160_raw.get("suite3_open_topic_diversity", {})
        s4 = scale160_raw.get("suite4_pinned_retention", {})
        scale_160["paper_count"] = scale160_raw.get("paper_count", 160)
        scale_160["chunk_count"] = scale160_raw.get("chunk_count", 0)
        scale_160["disambiguation"] = {
            "n": s1.get("n", 0),
            "before_entity": s1.get("before_entity_match", 0),
            "after_entity": s1.get("after_entity_match", 0),
            "before_route": s1.get("before_route_acc", 0),
            "after_route": s1.get("after_route_acc", 0),
        }
        scale_160["retrieval"] = {
            "n": s2.get("n", 0),
            "hit1": s2.get("hit1", 0),
            "hit5": s2.get("hit5", 0),
            "mrr5": s2.get("mrr5", 0.0),
            "p50_ms": s2.get("p50_ms"),
            "p95_ms": s2.get("p95_ms"),
            "by_domain": s2.get("by_domain", {}),
        }
        scale_160["open_topic_diversity"] = {
            "n": s3.get("n", 0),
            "naive_avg_distinct": s3.get("naive_avg_distinct_papers", 0.0),
            "quota_avg_distinct": s3.get("quota_avg_distinct_papers", 0.0),
            "naive_recall_pct": s3.get("naive_family_recall_pct", 0.0),
            "quota_recall_pct": s3.get("quota_family_recall_pct", 0.0),
        }
        scale_160["pinned_retention"] = {
            "n": s4.get("n", 0),
            "unpinned": s4.get("unpinned_full_retention", 0),
            "pinned": s4.get("pinned_full_retention", 0),
        }
    if ing160_raw:
        scale_160["ingestion"] = {
            "total_papers": ing160_raw.get("total_papers", 160),
            "total_chunks": ing160_raw.get("total_chunks", 0),
            "table_chunks": ing160_raw.get("table_chunks", 0),
            "papers_with_tables": ing160_raw.get("papers_with_tables", 0),
            "total_table_blocks": ing160_raw.get("total_table_blocks", 0),
            "reused_from_80": ing160_raw.get("reused_from_80_paper_index", 0),
            "vector_reuse_pct": ing160_raw.get("vector_reuse_from_80_pct", 0.0),
            "atomic_publish_seconds": ing160_raw.get("atomic_publish_seconds", 0.0),
        }

    # 4. Live Prompt Registry Governance Verification (public metadata only — never prompt text!)
    try:
        reg_info = verify_registry(
            manifest_path=root / "prompts" / "registry.json",
            changelog_path=root / "prompts" / "CHANGELOG.md",
        )
        reg_verified = True
        reg_error = None
    except PromptDriftError as exc:
        reg_info = {
            "count": len(PROMPTS),
            "multi_agent": sum(1 for s in PROMPTS.values() if s.pipeline == "multi_agent"),
            "single_agent": sum(1 for s in PROMPTS.values() if s.pipeline == "single_agent"),
            "manifest_hash": "drifted",
        }
        reg_verified = False
        reg_error = str(exc)

    prompt_rows = [
        {
            "id": spec.id,
            "version": spec.version,
            "short_hash": spec.short_hash,
            "pipeline": spec.pipeline,
            "owner_stage": spec.owner_stage,
            "eval_suite": spec.eval_suite,
            "purpose": spec.purpose,
        }
        for spec in PROMPTS.values()
    ]

    return {
        "cloud": {
            "model": "qwen/qwen3.8-max",
            "v31_ab": cloud_v31,
            "v32_verify": cloud_v32,
        },
        "local": {
            "model": "qwen3.5:4b",
            "ablation_30": local_30,
            "multi_passage_8": local_mp,
        },
        "scale_80": scale_80,
        "scale_160": scale_160,
        "prompt_registry": {
            "verified": reg_verified,
            "error": reg_error,
            **reg_info,
            "items": prompt_rows,
        },
        "ci_gates": CI_GATES_SPEC,
    }
