"""Offline unit and accuracy tests for complexity-aware automatic routing."""
import pytest
from fastapi.testclient import TestClient

from pipeline import research
from pipeline.orchestrator import ResearchPipeline
from pipeline.router import match_papers, route_query
from tests.support import WEB_HEADERS, standard_client, wait_web_job
from web.app import create_app

CATALOG = {
    "selfrag": "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    "toolformer": "Toolformer: Language Models Can Teach Themselves to Use Tools",
    "lats": "Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models",
    "reflexion": "Reflexion: language agents with verbal reinforcement learning",
    "tot": "Tree of Thoughts: Deliberate Problem Solving with Large Language Models",
    "dpo": "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
    "simpo": "SimPO: Simple Preference Optimization with a Reference-Free Reward",
    "deepseekr1": "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
    "sam": "Segment Anything",
    "dinov2": "DINOv2: Learning Robust Visual Features without Supervision",
}


@pytest.mark.parametrize(
    "question,kwargs,expected_route,expected_reason",
    [
        # Explicit /research always goes to multi_agent.
        ("/research 比较 Self-RAG 和 Toolformer", {}, "multi_agent", "explicit_command"),
        ("/research 对比 DPO 与 SimPO", {"online_enabled": True}, "multi_agent", "explicit_command"),
        # Automatic multi-paper comparison routing without /research prefix.
        ("比较 Self-RAG 和 Toolformer 如何利用外部信息？", {}, "multi_agent", "auto_multi_paper_comparison"),
        ("对比 Tree of Thoughts 和 LATS 的搜索机制差异", {}, "multi_agent", "auto_multi_paper_comparison"),
        ("Compare DPO vs SimPO on preference optimization.", {}, "multi_agent", "auto_multi_paper_comparison"),
        ("比较 ReAct、Reflexion、LATS 和 Self-RAG 各自差异", {}, "multi_agent", "auto_multi_paper_comparison"),
        ("DeepSeek-R1 和 DPO 在训练目标上有什么区别？", {}, "multi_agent", "auto_multi_paper_comparison"),
        ("对比 Segment Anything 和 DINOv2 在视觉表征上的异同", {}, "multi_agent", "auto_multi_paper_comparison"),
        # Single-paper, general QA, and non-comparative queries stay on single_agent.
        ("Self-RAG 的核心贡献是什么？", {}, "single_agent", "single_or_general"),
        ("介绍一下 DPO 的损失函数", {}, "single_agent", "single_or_general"),
        ("什么是检索增强生成？", {}, "single_agent", "single_or_general"),
        ("比较这两种方法哪个更好？", {}, "single_agent", "single_or_general"),
        # Too many papers (>4) stay on single_agent to respect bounded multi-agent budget.
        (
            "比较 Self-RAG、Toolformer、LATS、Reflexion 和 DPO 的区别",
            {},
            "single_agent",
            "single_or_general",
        ),
        # Guardrail exclusions: online search, profile update, and follow-up provenance stay on single_agent.
        (
            "比较 Self-RAG 和 Toolformer 的差异",
            {"online_enabled": True},
            "single_agent",
            "online_enabled",
        ),
        (
            "比较 Self-RAG 和 Toolformer 的差异",
            {"profile_change": True},
            "single_agent",
            "profile_update",
        ),
        (
            "上一轮对比 Self-RAG 和 Toolformer 的回答引用了哪些段落？",
            {"has_history": True},
            "single_agent",
            "follow_up_provenance",
        ),
    ],
)
def test_complexity_aware_routing_matrix(question, kwargs, expected_route, expected_reason):
    decision = route_query(question, CATALOG, **kwargs)
    assert decision["route"] == expected_route
    assert decision["reason"] == expected_reason


def test_match_papers_handles_id_hyphen_title_prefix_and_no_substring_collision():
    assert set(match_papers("比较 Tree of Thoughts 和 LATS", CATALOG)) == {"tot", "lats"}
    assert set(match_papers("Self RAG vs DeepSeek-R1", CATALOG)) == {"selfrag", "deepseekr1"}
    # "sam" must not falsely match inside "sample" or "same".
    assert match_papers("This sample uses the same method.", CATALOG) == []


def test_sister_paper_span_subsumption_and_greek_aliases():
    from retrieval.scoped_budget import target

    sister_catalog = {
        "sam": "Segment Anything",
        "sam2": "SAM 2: Segment Anything in Images and Videos",
        "flashattention": "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        "flashattention2": "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
        "llava": "Visual Instruction Tuning",
        "llava15": "Improved Baselines with Visual Instruction Tuning",
        "webarena": "WebArena: A Realistic Web Environment for Building Autonomous Agents",
        "visualwebarena": "VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks",
        "taubench": "tau-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains",
        "dinov2": "DINOv2: Learning Robust Visual Features without Supervision",
    }
    # Newer sister alone must not pull in older sibling.
    assert match_papers("SAM 2 的视频分割核心机制是什么？", sister_catalog) == ["sam2"]
    assert match_papers("FlashAttention 2 如何提升并行度？", sister_catalog) == ["flashattention2"]
    assert match_papers("LLaVA 1.5 做了哪些基线改进？", sister_catalog) == ["llava15"]
    assert match_papers("Visual WebArena 如何评估多模态网页智能体？", sister_catalog) == ["visualwebarena"]
    assert match_papers("Improved Baselines with Visual Instruction Tuning 的贡献", sister_catalog) == ["llava15"]
    # Single-paper comparative phrasing about FlashAttention-2 must NOT mis-route to multi_agent.
    single_dec = route_query("FlashAttention-2 相比第一代有哪些改进？", sister_catalog)
    assert single_dec["named"] == ["flashattention2"] and single_dec["route"] == "single_agent"
    # Genuine co-mention of both siblings keeps both and routes to multi_agent.
    both_dec = route_query("比较 SAM 和 SAM 2 在图像与视频分割上的差异", sister_catalog)
    assert both_dec["named"] == ["sam", "sam2"] and both_dec["route"] == "multi_agent"
    assert match_papers("比较 FlashAttention 和 FlashAttention 2 的差异", sister_catalog) == [
        "flashattention", "flashattention2"
    ]
    assert match_papers("比较 LLaVA 和 LLaVA 1.5 的区别", sister_catalog) == ["llava", "llava15"]
    # Cross-paper with sister + third paper must not drag in older sibling.
    assert match_papers("比较 SAM 2 和 DINOv2 的差异", sister_catalog) == ["sam2", "dinov2"]
    # Greek tau symbol normalizes to taubench.
    assert match_papers("τ-bench 如何评估智能体？", sister_catalog) == ["taubench"]
    # Single-paper scoped retrieval target() shares the same disambiguation.
    assert target("SAM 2 的记忆机制？", sister_catalog) == "sam2"
    assert target("比较 SAM 和 SAM 2", sister_catalog) is None


def test_auto_route_toggle_disables_automatic_multi_agent(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_AUTO_ROUTE", "0")
    decision = route_query("比较 Self-RAG 和 Toolformer 的差异", CATALOG)
    assert decision["route"] == "single_agent"
    assert decision["reason"] == "auto_route_disabled"


def test_web_auto_routes_multi_paper_comparison_without_slash_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERAGENT_NLI", "off")
    monkeypatch.setenv("PAPERAGENT_AUTO_ROUTE", "1")

    class TwoPaperLibrary:
        chunks = {
            "selfrag:0": dict(
                paper_id="selfrag", title="Self-RAG: Learning to Retrieve", chunk_id="selfrag:0",
                section="Abstract", text="Self-RAG uses reflection tokens for adaptive retrieval.",
            ),
            "toolformer:0": dict(
                paper_id="toolformer", title="Toolformer: Language Models", chunk_id="toolformer:0",
                section="Abstract", text="Toolformer learns to call external APIs via self-supervision.",
            ),
        }

        def search(self, query, **kwargs):
            pid = kwargs["filters"]["paper_ids"][0]
            return [self.chunks[f"{pid}:0"]]

    def fake_model(role, task, data, schema):
        if role == "Planner":
            return dict(papers=[dict(id="selfrag", query="retrieval"), dict(id="toolformer", query="api")])
        if role == "Reading":
            return dict(index=0, finding="使用检索或工具。")
        if role == "Reviewer":
            return {k: dict(supported=True, reason="有原文依据") for k in data}
        return dict(text="Self-RAG 通过反思标记按需检索，Toolformer 通过自监督调用 API。")

    monkeypatch.setattr(research, "ollama", fake_model)
    config = {"model": "deepseek-flash", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    app = create_app(
        config,
        tmp_path / "data",
        pipeline_factory=lambda cfg: ResearchPipeline(cfg, client=standard_client(), searcher=TwoPaperLibrary()),
    )
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        # Notice: NO "/research" prefix!
        job = client.post(
            f"/api/sessions/{sid}/messages",
            json={"question": "比较 Self-RAG 和 Toolformer 的核心差异"},
        ).json()
        result = wait_web_job(client, job)
        assert result["status"] == "completed", result
        assert "跨论文比较" in result["result"]["answer_html"]
        assert 'data-reference="2"' in result["result"]["answer_html"]
