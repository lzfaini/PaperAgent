"""Tests for the read-only Eval Dashboard API (/api/benchmarks)."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from pipeline.prompt_registry import PROMPTS
from web.app import create_app
from web.benchmarks import load_benchmark_dashboard


def test_load_benchmark_dashboard_reads_real_metrics_and_never_leaks_prompts():
    data = load_benchmark_dashboard()

    # Cloud vs Local strictly separated
    assert data["cloud"]["model"] == "qwen/qwen3.8-max"
    assert data["cloud"]["v31_ab"]["multi_dual"] == 4
    assert data["cloud"]["v31_ab"]["n"] == 4
    assert data["cloud"]["v32_verify"]["c1_status"] == "ok"
    assert data["cloud"]["v32_verify"]["c1_ttft_reduction_pct"] == 51.8
    assert data["cloud"]["v32_verify"]["c2_direct_hit"] is True

    assert data["local"]["model"] == "qwen3.5:4b"
    assert data["local"]["ablation_30"]["scoped_retained"] == 27
    assert data["local"]["multi_passage_8"]["multi_two_passages"] == 4
    assert data["local"]["multi_passage_8"]["nli_blocked"] == 0

    # 80-paper & 160-paper scale & table parsing
    assert data["scale_80"]["disambiguation"]["after_entity"] == 30
    assert data["scale_80"]["retrieval"]["hit1"] == 24
    assert data["scale_80"]["pdf_tables"]["tables_extracted"] == 771
    assert data["scale_160"]["paper_count"] == 160
    assert data["scale_160"]["disambiguation"]["after_entity"] == 45
    assert data["scale_160"]["retrieval"]["hit1"] == 32
    assert data["scale_160"]["open_topic_diversity"]["quota_recall_pct"] > data["scale_160"]["open_topic_diversity"]["naive_recall_pct"]
    assert data["scale_160"]["ingestion"]["total_table_blocks"] == 1617

    # Prompt registry verified & zero raw prompt text leaked
    reg = data["prompt_registry"]
    assert reg["verified"] is True
    assert reg["count"] == len(PROMPTS)
    assert len(reg["items"]) == len(PROMPTS)
    dumped = json.dumps(data, ensure_ascii=False)
    for spec in PROMPTS.values():
        assert spec.text not in dumped


def test_api_benchmarks_endpoint_returns_200(tmp_path):
    cfg = {
        "model": "qwen/qwen3.8-max",
        "retrieval": {
            "chunks_path": str(tmp_path / "chunks.jsonl"),
            "index_path": str(tmp_path / "faiss.index"),
            "chunk_ids_path": str(tmp_path / "chunk_ids.json"),
            "bm25_path": str(tmp_path / "bm25.pkl"),
            "manifest_path": str(tmp_path / "manifest.json"),
        },
    }
    app = create_app(cfg, tmp_path / "data")
    with TestClient(app) as client:
        resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    body = resp.json()
    assert body["prompt_registry"]["verified"] is True
    assert len(body["ci_gates"]) == 6
