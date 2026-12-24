"""Tests for Prompt-as-Code registry, SHA-256 drift detection, and Trace binding."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pipeline import evidence_loop, research
from pipeline.prompt_registry import (
    PROMPTS,
    PromptDriftError,
    get_prompt,
    verify_registry,
)
from pipeline.trace import TurnTrace
from web.presentation import readable_trace


def test_production_prompt_registry_matches_locked_manifest_and_changelog():
    info = verify_registry()
    assert info["count"] == len(PROMPTS) >= 13
    assert info["multi_agent"] >= 9
    assert info["single_agent"] >= 4
    assert len(info["manifest_hash"]) == 8


def test_single_char_prompt_drift_is_rejected_with_eval_hint(tmp_path):
    drifted = dict(PROMPTS)
    target = drifted["multi.writer.summary"]
    drifted["multi.writer.summary"] = replace(target, text=target.text + " ")

    with pytest.raises(PromptDriftError) as exc_info:
        verify_registry(specs=drifted)

    msg = str(exc_info.value)
    assert "multi.writer.summary" in msg
    assert "drift" in msg
    assert target.eval_suite in msg


def test_version_mismatch_or_missing_changelog_entry_is_rejected(tmp_path):
    manifest_file = tmp_path / "registry.json"
    changelog_file = tmp_path / "CHANGELOG.md"
    manifest_file.write_text(
        json.dumps(
            {"prompts": {pid: spec.manifest_entry() for pid, spec in PROMPTS.items()}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    changelog_file.write_text("# Empty Changelog\n", encoding="utf-8")

    with pytest.raises(PromptDriftError) as exc_info:
        verify_registry(manifest_path=manifest_file, changelog_path=changelog_file)
    assert "missing entry in CHANGELOG.md" in str(exc_info.value)


def test_runtime_constants_stay_bound_to_registry():
    assert research.PLANNER_TASK == get_prompt("multi.planner").text
    assert research.SCOPED_READ_TASK == get_prompt("multi.reading.scoped_single").text
    assert research.MULTI_PASSAGE_SCOPED_READ_TASK == get_prompt("multi.reading.scoped_multi_passage").text
    assert research.COMPARISON_TASK == get_prompt("multi.comparison").text
    assert research.WRITER_TASK == get_prompt("multi.writer.summary").text
    assert research.REVIEWER_TASK == get_prompt("multi.reviewer").text
    assert evidence_loop.SYSTEM == get_prompt("single.evidence_loop.system").text


def test_turn_trace_prompt_version_roundtrip_and_public_projection():
    trace = TurnTrace(turn_index=3, user_message="对比 Self-RAG 和 Toolformer")
    tag = trace.bind_prompt("multi.writer.summary")
    trace.record(
        "Writer",
        None,
        {"message": "撰写研究报告摘要", "result": "摘要内容"},
        120.0,
        prompt_version=tag,
    )
    trace.finish("ok")

    dumped = trace.to_dict()
    assert dumped["prompt_versions"]["multi.writer.summary"] == get_prompt("multi.writer.summary").version_badge

    restored = TurnTrace.from_dict(dumped)
    assert restored.prompt_versions == trace.prompt_versions

    # Legacy trace JSON without prompt_versions must restore cleanly
    legacy = dict(dumped)
    legacy.pop("prompt_versions")
    assert TurnTrace.from_dict(legacy).prompt_versions == {}

    # Public projection exposes version IDs only, NEVER prompt text
    public = readable_trace(restored)
    assert public["prompt_versions"]["multi.writer.summary"] == get_prompt("multi.writer.summary").version_badge
    serialized = json.dumps(public, ensure_ascii=False)
    assert get_prompt("multi.writer.summary").text not in serialized
    assert any(
        d["label"] == "Prompt 版本" and d["value"] == tag
        for d in public["stages"][0]["details"]
    )


def test_supervisor_multi_agent_run_records_all_prompt_versions(monkeypatch):
    monkeypatch.setattr(research.nli, "review", lambda audit: audit)

    class FakeSearcher:
        chunks = {
            "p1:c1": {
                "paper_id": "p1",
                "chunk_id": "p1:c1",
                "title": "Self-RAG",
                "section": "Introduction",
                "text": "SELF-RAG uses reflection tokens to retrieve passages on-demand.",
            },
            "p1:c2": {
                "paper_id": "p1",
                "chunk_id": "p1:c2",
                "title": "Self-RAG",
                "section": "Experiments",
                "text": "SELF-RAG improves PopQA accuracy by 15 percent over standard RAG.",
            },
            "p2:c1": {
                "paper_id": "p2",
                "chunk_id": "p2:c1",
                "title": "Toolformer",
                "section": "Method",
                "text": "Toolformer trains in a self-supervised way to decide when to call APIs.",
            },
        }

        def search(self, query, top_k=5, mode="hybrid", filters=None):
            pid = (filters or {}).get("paper_ids", [None])[0]
            return [c for c in self.chunks.values() if pid is None or c["paper_id"] == pid][:top_k]

    def fake_model(role, task, data, output):
        if role == "Planner":
            return {"papers": [{"id": "p1", "query": "reflection tokens"}, {"id": "p2", "query": "API calls"}]}
        if role == "Reading":
            if data["paper"] == "p1":
                return {
                    "finding": "Self-RAG 使用反思标记按需检索段落。",
                    "index": 0,
                    "secondary_finding": "Self-RAG 在 PopQA 提升 15%。",
                    "secondary_index": 1,
                }
            return {"finding": "Toolformer 以自监督方式决定何时调用 API。", "index": 0}
        if role == "Comparison":
            return {"text": "Self-RAG 使用反思标记按需检索，Toolformer 以自监督方式决定调用 API。"}
        if role == "Writer":
            return {"text": "Self-RAG 借助反思标记按需检索，Toolformer 通过自监督学习决定 API 调用时机。"}
        if role == "Reviewer":
            return {k: {"reason": "原文明确支持该结论。", "supported": True} for k in data}
        raise AssertionError(f"unexpected role {role}")

    sup = research.Supervisor(FakeSearcher(), model=fake_model, scoped_reading=True, multi_passage=True)
    result = sup.run("对比 Self-RAG 和 Toolformer 的机制差异")

    pv = result.trace.prompt_versions
    assert set(pv) == {
        "multi.planner",
        "multi.reading.scoped_multi_passage",
        "multi.comparison",
        "multi.writer.summary",
        "multi.reviewer",
    }
    public = readable_trace(result.trace)
    assert public["prompt_versions"] == pv
    assert any(
        any(d["label"] == "Prompt 版本" and "multi.reading.scoped_multi_passage@" in d["value"] for d in s["details"])
        for s in public["stages"]
        if s["name"] == "Reading"
    )
