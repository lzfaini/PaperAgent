"""Minimal 3-case V3.2 cloud verification on qwen/qwen3.8-max (80-paper workbench index).

Strictly capped at 3 targeted cases to verify V3.2 capabilities with minimal API spend:
  1. Multi-Agent auto-route + stage-level SSE TTFT + Top-2 complementary passages (Self-RAG vs Toolformer)
  2. Multi-Agent -> Single-Agent follow-up handoff in the SAME session state (ResearchMemory + bare chunk_id)
  3. Single-Agent regression replay of V3.0 3A (WebArena vs OSWorld — verifying NLU traceability + concise policy)

Writes isolated results to benchmarks/multi-v3/cloud-v32-verify/ without touching historical snapshots.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

from agent import AgentState
from local_env import load_local_env
from pipeline import nli
from pipeline.orchestrator import ResearchPipeline
from pipeline.research import Supervisor, record_research_turn, research_backend
from pipeline.router import catalog_from_searcher, route_query
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher

OUT_DIR = Path("benchmarks/multi-v3/cloud-v32-verify")


def _load_runtime():
    load_local_env(Path.home() / "PaperAgent" / ".env")
    os.environ["PAPERAGENT_TRACE"] = "0"
    os.environ["PAPERAGENT_HARNESS"] = "1"
    os.environ["PAPERAGENT_TRUSTED_RAG"] = "1"
    os.environ["PAPERAGENT_NLI"] = "guard"
    os.environ["PAPERAGENT_NLI_ATOMIC"] = "1"
    os.environ["PAPERAGENT_CONTEXT_V1"] = "1"
    os.environ["PAPERAGENT_SCOPED_READING"] = "1"
    os.environ["PAPERAGENT_MULTI_PASSAGE"] = "1"
    os.environ["PAPERAGENT_AUTO_ROUTE"] = "1"
    os.environ["PAPERAGENT_RESEARCH_MODEL"] = "bailian"

    home = Path.home()
    data_dir = home / "antigravity-runtime" / ".paperagent"
    base = home / "PaperAgent"
    db = sqlite3.connect(data_dir / "workspace.sqlite3")
    active = db.execute("SELECT value FROM settings WHERE key='active_index'").fetchone()[0]
    db.close()

    cfg = RetrievalConfig(corpus_dir=Path(active), cache_dir=base / ".cache/models")
    searcher = HybridSearcher(cfg)
    # Warm up local embedder & NLI before timing cloud cases so cold-load isn't mixed into TTFT.
    searcher.search("language model warmup", top_k=1, mode="hybrid_rerank")
    nli.score("A model learns.", "A model learns.")

    runtime = {
        "model": "qwen/qwen3.8-max",
        "evidence_harness": True,
        "qwen_enable_thinking": False,
        "temperature": 0,
        "_retry_timeout": 90,
        "retrieval": {
            "corpus_dir": str(active),
            "cache_dir": str(base / ".cache/models"),
        },
    }
    return runtime, searcher


def _summarize_stage_timings(trace):
    return [(s.stage, s.status, s.duration_ms) for s in trace.stages]


def main() -> None:
    runtime, searcher = _load_runtime()
    catalog = catalog_from_searcher(searcher)
    assert len(catalog) == 80, f"Expected 80 papers, got {len(catalog)}"

    state = AgentState()

    # ------------------------------------------------------------------
    # Case 1: Auto-routed Multi-Agent V3.2 (TTFT + Top-2 passages + NLI)
    # ------------------------------------------------------------------
    q1 = "比较 Self-RAG 和 Toolformer 在核心机制、训练方式与实验特点上的差异。"
    r1_route = route_query(q1, catalog, has_history=bool(state.messages))
    assert r1_route["route"] == "multi_agent" and r1_route["reason"] == "auto_multi_paper_comparison", r1_route

    timeline: list[dict] = []
    t0 = time.perf_counter()

    def on_event(ev: dict):
        if ev.get("type") == "research_stage":
            timeline.append({
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "stage": ev.get("stage"),
                "paper_id": ev.get("paper_id"),
                "passage_count": len(ev.get("quotes") or []) if ev.get("stage") == "reading_card" else None,
                "approved": ev.get("approved"),
                "total": ev.get("total"),
            })

    backend = research_backend(runtime)
    sup = Supervisor(searcher, model=backend, publish=on_event)
    res1 = sup.run(r1_route["topic"], state.turn_count)
    c1_total = round(time.perf_counter() - t0, 3)

    first_card_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "reading_card"), None)
    plan_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "plan"), None)
    reading_done_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "reading_done"), None)
    comparison_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "comparison"), None)
    summary_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "summary"), None)
    review_s = next((e["elapsed_s"] for e in timeline if e["stage"] == "review"), None)

    mem_after_1 = record_research_turn(
        state, q1, res1, topic=r1_route["topic"], route_reason=r1_route["reason"]
    )
    reading_stage = next((s for s in res1.trace.stages if s.stage == "Reading"), None)
    reading_cards = (reading_stage.output or {}).get("result", []) if reading_stage else []
    passage_counts = {c["pid"]: len(c.get("cids") or [c["cid"]]) for c in reading_cards}
    reviewer_stages = [s for s in res1.trace.stages if s.stage == "Reviewer"]
    nli_stats_1 = [((s.output or {}).get("result") or {}).get("nli") for s in reviewer_stages]

    case1 = {
        "id": "C1_multi_agent_v32",
        "question": q1,
        "route": r1_route,
        "status": res1.trace.status,
        "action": res1.action,
        "total_seconds": c1_total,
        "ttft_plan_s": plan_s,
        "ttft_first_reading_card_s": first_card_s,
        "reading_done_s": reading_done_s,
        "comparison_s": comparison_s,
        "summary_s": summary_s,
        "review_s": review_s,
        "ttft_reduction_pct": round((1 - first_card_s / c1_total) * 100, 1) if first_card_s and c1_total else None,
        "passage_counts_by_paper": passage_counts,
        "multi_passage_selected_papers": sum(v >= 2 for v in passage_counts.values()),
        "references": res1.references,
        "memory_facts_written": len(mem_after_1.get("facts", [])),
        "state_bare_citations": list(state.citations),
        "nli": nli_stats_1,
        "stages": _summarize_stage_timings(res1.trace),
        "timeline": timeline,
        "usage": res1.usage,
        "answer": res1.answer,
    }
    print(
        f"C1 DONE: status={case1['status']} total={c1_total}s first_card={first_card_s}s "
        f"passages={passage_counts} mem_facts={case1['memory_facts_written']} "
        f"tokens={(res1.usage or {}).get('total_tokens')}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Case 2: Single-Agent Provenance Follow-up on Case 1's Multi-Agent Report
    # ------------------------------------------------------------------
    q2 = "刚才报告里第一篇 Self-RAG 的核心机制在原文哪一段有直接依据？请简要说明。"
    r2_route = route_query(q2, catalog, has_history=bool(state.messages))
    assert r2_route["route"] == "single_agent" and r2_route["reason"] == "follow_up_provenance", r2_route

    pipe2 = ResearchPipeline.with_native_provider(runtime, searcher=searcher)
    t2 = time.perf_counter()
    res2 = pipe2.run(q2, state)
    c2_total = round(time.perf_counter() - t2, 3)

    tools2 = [
        {"tool": s.meta.get("tool"), "status": s.status, "chunk_id": (s.input or {}).get("chunk_id"),
         "returned_ids": [r.get("chunk_id") for r in (s.output or []) if isinstance(r, dict)]}
        for s in res2.trace.stages if s.stage == "EvidenceTool"
    ]
    nlu2 = next((s.output for s in res2.trace.stages if s.stage == "NLU"), {})
    gen2 = next((s.output for s in res2.trace.stages if s.stage == "Generate"), {})
    case2 = {
        "id": "C2_followup_handoff",
        "question": q2,
        "route": r2_route,
        "status": res2.trace.status,
        "action": res2.action,
        "total_seconds": c2_total,
        "nlu_intent": (nlu2 or {}).get("intent"),
        "nlu_resolved_references": (nlu2 or {}).get("resolved_references"),
        "tools": tools2,
        "direct_retrieve_hit": any(
            t["tool"] == "retrieve_chunk" and t["status"] == "ok" and t["chunk_id"] in case1["state_bare_citations"]
            for t in tools2
        ),
        "references": res2.references,
        "citations": res2.citations,
        "grounding_valid": ((gen2 or {}).get("grounding_validation") or {}).get("valid"),
        "nli": ((gen2 or {}).get("grounding_validation") or {}).get("nli"),
        "stages": _summarize_stage_timings(res2.trace),
        "usage": res2.usage,
        "answer": res2.answer,
    }
    print(
        f"C2 DONE: status={case2['status']} action={res2.action} total={c2_total}s "
        f"direct_retrieve_hit={case2['direct_retrieve_hit']} refs={len(res2.references)} "
        f"tokens={(res2.usage or {}).get('total_tokens')}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Case 3: Single-Agent V3.0 3A Replay (WebArena vs OSWorld)
    # ------------------------------------------------------------------
    q3 = "比较 WebArena 和 OSWorld 的核心贡献。两者支持的交互环境有何差别？ 请分别说明两篇论文的方法或贡献，明确指出差异，并引用两篇论文。"
    fresh_state = AgentState()
    pipe3 = ResearchPipeline.with_native_provider(runtime, searcher=searcher)
    t3 = time.perf_counter()
    res3 = pipe3.run(q3, fresh_state)
    c3_total = round(time.perf_counter() - t3, 3)

    nlu3_stage = next((s for s in res3.trace.stages if s.stage == "NLU"), None)
    ref3_stage = next((s for s in res3.trace.stages if s.stage == "Reflect"), None)
    gen3_stage = next((s for s in res3.trace.stages if s.stage == "Generate"), None)
    case3 = {
        "id": "C3_single_agent_3A_retest",
        "question": q3,
        "status": res3.trace.status,
        "action": res3.action,
        "total_seconds": c3_total,
        "nlu_status": nlu3_stage.status if nlu3_stage else None,
        "nlu_source": ((nlu3_stage.output or {}) if nlu3_stage else {}).get("source"),
        "nlu_comparison_targets": ((nlu3_stage.output or {}) if nlu3_stage else {}).get("comparison_targets"),
        "reflect_isolated_decision": (ref3_stage.meta if ref3_stage else {}).get("isolated_decision"),
        "grounding_valid": (((gen3_stage.output or {}) if gen3_stage else {}).get("grounding_validation") or {}).get("valid"),
        "nli": (((gen3_stage.output or {}) if gen3_stage else {}).get("grounding_validation") or {}).get("nli"),
        "references": res3.references,
        "citations": res3.citations,
        "stages": _summarize_stage_timings(res3.trace),
        "usage": res3.usage,
        "answer": res3.answer,
    }
    print(
        f"C3 DONE: status={case3['status']} action={res3.action} total={c3_total}s "
        f"nlu={case3['nlu_status']} refs={len(res3.references)} "
        f"tokens={(res3.usage or {}).get('total_tokens')}",
        flush=True,
    )

    total_tokens = sum((c.get("usage") or {}).get("total_tokens") or 0 for c in (case1, case2, case3))
    payload = {
        "model": "qwen/qwen3.8-max",
        "corpus_papers": len(catalog),
        "corpus_chunks": len(searcher.chunks),
        "nli_revision": nli.REV,
        "total_tokens_all_3_cases": total_tokens,
        "source_hashes": {
            p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (
                "pipeline/research.py",
                "pipeline/evidence_loop.py",
                "pipeline/stages.py",
                "pipeline/router.py",
                "pipeline/atomic.py",
                "pipeline/nli.py",
                "eval/v32_cloud_verify.py",
            )
        },
        "cases": [case1, case2, case3],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL 3 CASES COMPLETE. Total tokens across 3 cases: {total_tokens}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
