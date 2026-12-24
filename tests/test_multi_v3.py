import json
import pytest
from providers import AssistantTurn
from eval.reflect_replay import replay, fixture
from eval.multi_ablation import fixtures, PAIRS


def answer(ids):
    return AssistantTurn(json.dumps(dict(action="answer",reason="direct support",
                                         missing_information="",evidence_ids=ids)),[],10,4)


def test_recorded_budget_failure_and_isolation():
    record,chunks=fixture()
    before=replay(record,chunks,lambda kw:pytest.fail("unexpected isolated decision"),enabled=False)
    assert before["decision"]["reason"]=="model requested tools during the final tool-free turn"
    def decide(kw):
        assert len(kw["messages"])==1
        assert kw["messages"][0]["role"]=="user"
        assert kw["tool_schemas"]==[]
        return answer(["selfrag:0004:6b66557d0f52","toolformer:0001:3c577cb0e159"])
    after=replay(record,chunks,decide)
    assert after["decision"]["action"]=="answer"
    assert after["selected"]==["selfrag","toolformer"]
    assert after["state"]==before["state"]==dict(position=4,final=1)
    assert after["calls"][-1]["stage"]=="EvidenceDecision"
    assert after["meta"]["isolated_decision"]


@pytest.mark.parametrize("value",[
    answer(["unread"]), answer(["selfrag:0004:6b66557d0f52"]),
    answer(["selfrag:0004:6b66557d0f52","memorysurvey:0072:8678b7c7d844"]),
    AssistantTurn("bad json",[],2,1),
    AssistantTurn("",[dict(id="x",name="retrieve_chunk",input={})],2,1)])
def test_bad_decision_never_gets_more_tools_or_evidence(value):
    result=replay(*fixture(),lambda kw:value)
    assert result["state"]==dict(position=4,final=1)
    assert result["decision"]["action"]=="refuse"
    assert not result["selected"]


def test_pairs_have_distinct_real_evidence():
    _,papers=fixtures()
    assert len({frozenset(pair) for pair in PAIRS})==len(PAIRS)==30
    assert all(papers[a]["pid"]!=papers[b]["pid"] for a,b in PAIRS)


def test_scoped_reading_preserves_question_dimension_and_toggle(monkeypatch):
    from types import SimpleNamespace
    from pipeline import research

    seen = []
    chunks = {
        "c1": dict(paper_id="selfrag", title="Self-RAG", chunk_id="c1",
                   text="Self-RAG uses reflection tokens to decide retrieval."),
    }

    def model(role, task, data, output):
        seen.append((role, task, data))
        return dict(index=0, finding="Self-RAG 使用反思标记决定检索。")

    monkeypatch.delenv("PAPERAGENT_SCOPED_READING", raising=False)
    sup = research.Supervisor(SimpleNamespace(chunks=chunks), model=model)
    sup.calls = []
    sup.question = "比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？"
    card = sup.read("selfrag", [chunks["c1"]], "Self-RAG retrieval")
    assert card is not None and card["pid"] == "selfrag"
    assert sup.scoped_reading is True
    assert "不负责跨论文比较" in seen[-1][2]["question"]
    assert "如何学习在生成过程中使用外部信息" in seen[-1][2]["question"]
    assert "贡献或讨论要点" in seen[-1][1]

    monkeypatch.setenv("PAPERAGENT_SCOPED_READING", "0")
    legacy = research.Supervisor(SimpleNamespace(chunks=chunks), model=model)
    legacy.calls = []
    legacy.question = sup.question
    legacy.read("selfrag", [chunks["c1"]], "Self-RAG retrieval")
    assert legacy.scoped_reading is False
    assert seen[-1][2]["question"] == sup.question
    assert seen[-1][1] == research.LEGACY_READ_TASK


def test_review_short_circuits_deterministic_errors(monkeypatch):
    from types import SimpleNamespace
    from pipeline import research

    monkeypatch.setenv("PAPERAGENT_NLI", "off")
    chunks = {
        "c1": dict(paper_id="p1", title="P1", chunk_id="c1", text="P1 requires a handful of examples."),
        "c2": dict(paper_id="p2", title="P2", chunk_id="c2", text="P2 uses linguistic feedback."),
    }
    cards = [
        dict(pid="p1", cid="c1", quote="P1 requires a handful of examples."),
        dict(pid="p2", cid="c2", quote="P2 uses linguistic feedback."),
    ]
    calls = []

    def model(role, task, data, output):
        calls.append(list(data.keys()))
        return {k: dict(supported=True, reason="有原文依据") for k in data}

    sup = research.Supervisor(SimpleNamespace(chunks=chunks), model=model)
    sup.calls = []

    empty_audit = sup.review([("", [0, 1])], cards)
    assert calls == []
    assert empty_audit["claims"][0]["supported"] is False
    assert "invalid_text" in empty_audit["claims"][0]["errors"]
    assert empty_audit["claims"][0]["reason"].startswith("规则校验未通过")

    mixed_audit = sup.review([("无需示例", [0]), ("P2 使用语言反馈", [1])], cards)
    assert calls == [["claim1"]]
    assert mixed_audit["claims"][0]["supported"] is False
    assert "unsupported_negation" in mixed_audit["claims"][0]["errors"]
    assert mixed_audit["claims"][1]["supported"] is True


def test_nli_multi_quote_advisory_vs_single_quote_guard(monkeypatch):
    from pipeline import nli

    monkeypatch.setenv("PAPERAGENT_NLI", "guard")
    monkeypatch.delenv("PAPERAGENT_NLI_MULTI_GUARD", raising=False)
    monkeypatch.setattr(
        nli, "score",
        lambda premise, hypothesis: dict(
            status="ok", label="contradiction",
            scores=dict(entailment=0.02, neutral=0.06, contradiction=0.92),
        ),
    )

    single = dict(kind="paper", supported=True, text="单篇结论", quotes=[{"quote": "source A"}])
    multi = dict(kind="paper", supported=True, text="双篇对比结论",
                 quotes=[{"quote": "source A"}, {"quote": "source B"}])
    audit = {"claims": [single, multi]}
    nli.review(audit)
    assert single["supported"] is False
    assert multi["supported"] is True
    assert multi["nli"]["advisory"] == "multi_quote_contradiction_not_blocked"
    assert audit["nli"]["blocked"] == 1
    assert audit["nli"]["advisory"] == 1

    monkeypatch.setenv("PAPERAGENT_NLI_MULTI_GUARD", "1")
    multi_strict = dict(kind="paper", supported=True, text="双篇对比结论",
                        quotes=[{"quote": "source A"}, {"quote": "source B"}])
    strict_audit = {"claims": [multi_strict]}
    nli.review(strict_audit)
    assert multi_strict["supported"] is False
    assert strict_audit["nli"]["blocked"] == 1


def test_research_ab_sanitized_reflect_diagnostics():
    from eval.research_ab import reflect_diagnostic
    from pipeline.trace import TurnTrace

    trace = TurnTrace(0, "compare A and B")
    trace.record("EvidenceTool", {"query": "A"}, [{"chunk_id": "a:1", "text": "raw"}], 10, tool="search_papers")
    trace.record("Reflect", {"query": "compare"},
                 {"action": "partial_answer", "source": "evidence_loop", "reason": "ok", "evidence_ids": ["a:1"]},
                 20, isolated_decision=True, stop_reason="partial_answer", suppressed=1, prefetch=False,
                 available_ids=["a:1", "b:1"])
    diag = reflect_diagnostic(trace)
    assert diag["tools"] == [{"tool": "search_papers", "status": "ok", "ids": ["a:1"]}]
    assert diag["reflect"][0]["isolated_decision"] is True
    assert diag["reflect"][0]["available_count"] == 2
    assert "raw" not in json.dumps(diag)


def test_writer_and_comparison_prompts_avoid_decision_bias_and_joint_overclaim():
    from pipeline import research

    assert "学习的决策" not in research.WRITER_TASK
    assert "两者均/共同" in research.WRITER_TASK
    assert "两者均/共同" in research.COMPARISON_TASK


def test_decompose_attributed_routes_contrastive_and_expands_joint_claims():
    from pipeline import atomic

    q_selfrag = dict(citation="[selfrag/selfrag:0001:x]", quote="SELF-RAG uses retrieval and self-reflection.")
    q_reflexion = dict(citation="[reflexion/reflexion:0001:y]", quote="Reflexion reinforces agents not by updating weights.")
    q_dsagent = dict(citation="[dsagent/dsagent:0001:z]", quote="DS-Agent harnesses LLM agent and CBR.")

    # Contrastive sentence containing "而非" must stay intact inside reflexion's clause.
    u27 = atomic.decompose_attributed(
        "DS-Agent 提出结合大语言模型代理与案例推理的自动框架，而 Reflexion 则通过语言反馈而非更新权重来强化智能体。",
        [q_dsagent, q_reflexion],
    )
    assert [(u["paper_id"], u["kind"]) for u in u27] == [("dsagent", "single"), ("reflexion", "single")]
    assert "而非更新权重" in u27[1]["text"]

    # Joint quantifier clause ("两者均...") expands to every cited paper individually.
    u29 = atomic.decompose_attributed(
        "Self-RAG 利用检索与自反思提升模型质量，而 Reflexion 则通过语言反馈强化智能体，两者均避免直接更新权重。",
        [q_selfrag, q_reflexion],
    )
    assert [(u["paper_id"], u["kind"]) for u in u29] == [
        ("selfrag", "single"),
        ("reflexion", "single"),
        ("selfrag", "joint_expanded"),
        ("reflexion", "joint_expanded"),
    ]
    assert u29[2]["text"] == "Self-RAG 避免直接更新权重"
    assert u29[3]["text"] == "Reflexion 避免直接更新权重"


def test_nli_atomic_multi_blocks_false_joint_attribution_and_passes_valid_comparison(monkeypatch):
    from pipeline import nli

    monkeypatch.setenv("PAPERAGENT_NLI", "guard")
    monkeypatch.setenv("PAPERAGENT_NLI_ATOMIC", "1")
    monkeypatch.delenv("PAPERAGENT_NLI_MULTI_GUARD", raising=False)

    def fake_score(premise, hypothesis):
        if "Self-RAG 避免直接更新权重" in hypothesis:
            return dict(status="ok", label="contradiction",
                        scores=dict(entailment=0.01, neutral=0.07, contradiction=0.92))
        return dict(status="ok", label="entailment",
                    scores=dict(entailment=0.72, neutral=0.18, contradiction=0.10))

    monkeypatch.setattr(nli, "score", fake_score)
    quotes = [
        dict(citation="[selfrag/selfrag:0001:x]", quote="SELF-RAG uses retrieval and self-reflection."),
        dict(citation="[reflexion/reflexion:0001:y]", quote="Reflexion reinforces agents not by updating weights."),
    ]
    good = dict(
        kind="paper", supported=True, quotes=quotes,
        text="Self-RAG 利用检索与自反思提升模型质量，而 Reflexion 则通过语言反馈强化智能体。",
    )
    bad = dict(
        kind="paper", supported=True, quotes=quotes,
        text="Self-RAG 利用检索与自反思提升模型质量，而 Reflexion 则通过语言反馈强化智能体，两者均避免直接更新权重。",
    )
    audit = {"claims": [good, bad]}
    nli.review(audit)
    assert good["supported"] is True
    assert good["nli"]["mode"] == "atomic"
    assert bad["supported"] is False
    assert "selfrag" in bad["reason"] and "Self-RAG 避免直接更新权重" in bad["reason"]
    assert audit["nli"]["blocked"] == 1

    # Disabling atomic NLI falls back to whole-sentence advisory mode for multi-quote claims.
    monkeypatch.setenv("PAPERAGENT_NLI_ATOMIC", "0")
    monkeypatch.setattr(
        nli, "score",
        lambda p, h: dict(status="ok", label="contradiction",
                          scores=dict(entailment=0.02, neutral=0.06, contradiction=0.92)),
    )
    fallback = dict(kind="paper", supported=True, quotes=quotes, text=good["text"])
    fb_audit = {"claims": [fallback]}
    nli.review(fb_audit)
    assert fallback["supported"] is True
    assert fallback["nli"]["advisory"] == "multi_quote_contradiction_not_blocked"


def test_multi_passage_reading_selects_complementary_passages_and_propagates_refs(monkeypatch):
    from pipeline import research

    monkeypatch.setenv("PAPERAGENT_NLI", "off")
    monkeypatch.delenv("PAPERAGENT_MULTI_PASSAGE", raising=False)

    class TwoChunkLibrary:
        chunks = {
            "alpha:m": dict(paper_id="alpha", title="AlphaNet", chunk_id="alpha:m", section="Method",
                            text="AlphaNet introduces adaptive routing layers for sparse computation."),
            "alpha:e": dict(paper_id="alpha", title="AlphaNet", chunk_id="alpha:e", section="Experiments",
                            text="On benchmark evaluations, AlphaNet improves accuracy by 25% over the dense baseline."),
            "beta:m": dict(paper_id="beta", title="BetaFormer", chunk_id="beta:m", section="Method",
                           text="BetaFormer uses block-wise KV compression with static windows."),
            "beta:e": dict(paper_id="beta", title="BetaFormer", chunk_id="beta:e", section="Experiments",
                           text="BetaFormer reduces peak memory footprint on long sequences."),
        }

        def search(self, query, **kwargs):
            pid = kwargs["filters"]["paper_ids"][0]
            return [self.chunks[f"{pid}:m"], self.chunks[f"{pid}:e"]]

    seen_schemas = []
    events = []

    def model(role, task, data, output):
        if role == "Planner":
            return dict(papers=[dict(id="alpha", query="method accuracy"), dict(id="beta", query="method memory")])
        if role == "Reading":
            seen_schemas.append(output)
            if data["paper"] == "alpha":
                return dict(index=0, secondary_index=1,
                            finding="AlphaNet 采用自适应路由层并在基准上提升 25% 准确率。")
            # Beta chooses single passage (-1) and also test duplicate guard separately.
            return dict(index=0, secondary_index=-1,
                        finding="BetaFormer 采用分块 KV 压缩机制。")
        if role == "Comparison":
            # Verify non-duplicated multi-passage payload for alpha and compact single-passage for beta.
            ev = {item["pid"]: item for item in data["evidence"]}
            assert ev["alpha"]["cids"] == ["alpha:m", "alpha:e"]
            assert len(ev["alpha"]["quotes"]) == 2
            assert "quote" not in ev["alpha"]
            assert ev["beta"]["cid"] == "beta:m"
            return dict(text="AlphaNet 侧重自适应路由并提升 25% 准确率，BetaFormer 侧重分块 KV 压缩。")
        if role == "Writer":
            return dict(text="AlphaNet 用自适应路由提升 25% 准确率，BetaFormer 用分块 KV 压缩降显存。")
        if role == "Reviewer":
            return {k: dict(supported=True, reason="方法与实验两段原文均有明文依据") for k in data}
        raise AssertionError(role)

    sup = research.Supervisor(TwoChunkLibrary(), model=model, publish=events.append)
    result = sup.run("比较 AlphaNet 和 BetaFormer 的方法与实验效果")
    assert result.trace.status == "ok"
    assert all("secondary_index" in s["properties"] for s in seen_schemas)
    # Alpha reference carries BOTH complementary chunk_ids for multi-page PDF highlighting.
    assert result.references[0]["chunk_ids"] == ["alpha:m", "alpha:e"]
    assert result.references[1]["chunk_ids"] == ["beta:m"]
    assert "[alpha/alpha:m]" in result.citations and "[alpha/alpha:e]" in result.citations
    assert "alpha:m · Method" in result.answer and "alpha:e · Experiments" in result.answer
    assert "25%" in result.answer
    # Live SSE reading_card event carries both excerpts for alpha.
    alpha_cards = [e for e in events if e.get("stage") == "reading_card" and e.get("paper_id") == "alpha"]
    assert len(alpha_cards) == 1 and len(alpha_cards[0]["quotes"]) == 2

    # Disabling multi_passage via env reverts to single-passage schema and rejects 25% if missing from chunk 0.
    monkeypatch.setenv("PAPERAGENT_MULTI_PASSAGE", "0")
    single_schemas = []

    def single_model(role, task, data, output):
        if role == "Reading":
            single_schemas.append(output)
            return dict(index=0, finding="AlphaNet 采用自适应路由层。")
        if role == "Comparison":
            ev = {item["pid"]: item for item in data["evidence"]}
            assert ev["alpha"]["cid"] == "alpha:m" and "cids" not in ev["alpha"]
            return dict(text="AlphaNet 提升 25% 准确率，BetaFormer 采用分块 KV 压缩。")
        return model(role, task, data, output)

    sup_single = research.Supervisor(TwoChunkLibrary(), model=single_model)
    res_single = sup_single.run("比较 AlphaNet 和 BetaFormer 的方法")
    assert sup_single.multi_passage is False
    assert all("secondary_index" not in s["properties"] for s in single_schemas)
    assert res_single.references[0]["chunk_ids"] == ["alpha:m"]
    # Without the complementary Experiments passage, 25% fails deterministic percentage verification!
    assert "25%" not in res_single.answer and res_single.trace.status == "degraded"


def test_multi_passage_deduplicates_same_secondary_index():
    from types import SimpleNamespace
    from pipeline import research

    docs = [
        dict(paper_id="p1", title="P1", chunk_id="c1", section="Method", text="Method text for paper one."),
        dict(paper_id="p1", title="P1", chunk_id="c2", section="Experiments", text="Experiment text for paper one."),
    ]
    sup = research.Supervisor(
        SimpleNamespace(chunks={d["chunk_id"]: d for d in docs}),
        model=lambda role, task, data, output: dict(
            finding="只选同一段。", index=0, secondary_finding="重复段忽略", secondary_index=0),
        multi_passage=True,
    )
    sup.calls = []
    sup.question = "P1 做了什么？"
    card = sup.read("p1", docs, "method")
    assert card["cids"] == ["c1"] and len(card["quotes"]) == 1
    assert "重复段忽略" not in card["finding"]

    sup_merge = research.Supervisor(
        SimpleNamespace(chunks={d["chunk_id"]: d for d in docs}),
        model=lambda role, task, data, output: dict(
            finding="方法来自主段。", index=0, secondary_finding="实验来自互补段。", secondary_index=1),
        multi_passage=True,
    )
    sup_merge.calls = []
    sup_merge.question = "P1 方法与实验？"
    merged = sup_merge.read("p1", docs, "method experiment")
    assert merged["cids"] == ["c1", "c2"]
    assert merged["finding"] == "方法来自主段；实验来自互补段。"


def test_decompose_attributed_and_nli_group_same_paper_multi_passages(monkeypatch):
    from pipeline import atomic, nli

    q_sr1 = dict(citation="[selfrag/c1]", quote="SELF-RAG uses reflection tokens for adaptive retrieval.")
    q_sr2 = dict(citation="[selfrag/c2]", quote="SELF-RAG outperforms baselines by 15% on PopQA.")
    q_rx1 = dict(citation="[reflexion/c1]", quote="Reflexion reinforces agents via linguistic feedback without updating weights.")
    q_rx2 = dict(citation="[reflexion/c2]", quote="Reflexion achieves 91% pass@1 on HumanEval.")

    # Single-paper 2-passage claim must NOT be treated as cross-paper split.
    assert atomic.decompose_attributed("Self-RAG 使用反思标记并在 PopQA 提升 15%。", [q_sr1, q_sr2]) == []

    # Cross-paper claim with 2 quotes per paper groups quotes by paper_id (no duplicate expansions).
    units = atomic.decompose_attributed(
        "Self-RAG 使用反思标记并在 PopQA 提升 15%，而 Reflexion 通过语言反馈强化智能体，两者均避免直接更新权重。",
        [q_sr1, q_sr2, q_rx1, q_rx2],
    )
    assert [(u["paper_id"], u["kind"], len(u["quotes"])) for u in units] == [
        ("selfrag", "single", 2),
        ("reflexion", "single", 2),
        ("selfrag", "joint_expanded", 2),
        ("reflexion", "joint_expanded", 2),
    ]

    # NLI guard must still block contradictions on same-paper 2-passage claims AND expanded paper units.
    monkeypatch.setenv("PAPERAGENT_NLI", "guard")
    monkeypatch.setenv("PAPERAGENT_NLI_ATOMIC", "1")
    monkeypatch.delenv("PAPERAGENT_NLI_MULTI_GUARD", raising=False)

    def fake_score(premise, hypothesis):
        if "避免直接更新权重" in hypothesis and "SELF-RAG" in premise:
            return dict(status="ok", label="contradiction",
                        scores=dict(entailment=0.01, neutral=0.07, contradiction=0.93))
        if "无需检索" in hypothesis:
            return dict(status="ok", label="contradiction",
                        scores=dict(entailment=0.02, neutral=0.05, contradiction=0.94))
        return dict(status="ok", label="entailment",
                    scores=dict(entailment=0.80, neutral=0.15, contradiction=0.05))

    monkeypatch.setattr(nli, "score", fake_score)
    same_paper_bad = dict(kind="paper", supported=True, text="Self-RAG 无需检索即可工作。", quotes=[q_sr1, q_sr2])
    cross_paper_bad = dict(
        kind="paper", supported=True,
        text="Self-RAG 使用反思标记并在 PopQA 提升 15%，而 Reflexion 通过语言反馈强化智能体，两者均避免直接更新权重。",
        quotes=[q_sr1, q_sr2, q_rx1, q_rx2],
    )
    audit = {"claims": [same_paper_bad, cross_paper_bad]}
    nli.review(audit)
    assert same_paper_bad["supported"] is False
    assert cross_paper_bad["supported"] is False
    assert "selfrag" in cross_paper_bad["reason"]
    assert audit["nli"]["blocked"] == 2
    assert audit["nli"]["advisory"] == 0


def test_single_paper_budget_exhaustion_uses_isolated_evidence_decision(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pipeline.orchestrator import ResearchPipeline
    from pipeline.trace import TurnTrace

    chunks = [
        dict(chunk_id=f"c{i}", paper_id="selfrag", title="Self-RAG", section="Method", text=f"Passage {i} detail.")
        for i in range(4)
    ]
    search = Mock(config=SimpleNamespace(result_top_k=5), chunks={c["chunk_id"]: c for c in chunks})
    search.search.side_effect = [[c] for c in chunks]
    pipeline = ResearchPipeline.with_native_provider(
        dict(model="fixture", evidence_harness=True), searcher=search)

    calls = []
    def respond(**kwargs):
        calls.append(kwargs)
        if len(calls) <= 3:
            yield AssistantTurn("", [dict(name="search_papers", id=str(len(calls)),
                                          input=dict(query=f"probe {len(calls)}"))], 10, 4)
        else:
            # Final tool-free turn must be context-isolated (single user message, no tool history).
            assert kwargs["tool_schemas"] == []
            assert len(kwargs["messages"]) == 1 and kwargs["messages"][0]["role"] == "user"
            assert "1-3 个原样 chunk_id" in kwargs["messages"][0]["content"]
            yield AssistantTurn(json.dumps(dict(
                action="answer", evidence_ids=["c0", "c3"], reason="direct support",
                answerable_information="method and result", missing_information="")), [], 12, 6)

    monkeypatch.setattr("pipeline.client.stream", respond)
    nlu = dict(standalone_query="Self-RAG 的核心机制与实验结果？", sparse_query_en="Self-RAG method result",
               intent="new_search", comparison_targets=[])
    trace = TurnTrace(0, nlu["standalone_query"])
    res = pipeline.evidence_loop.run(nlu, {}, [], trace, lambda *a, **kw: None)
    assert res.reflection["action"] == "answer"
    assert [r["chunk_id"] for r in res.evidence] == ["c0", "c3"]
    assert trace.stages[-1].meta["isolated_decision"] is True
    assert pipeline.client.usage_calls[-1]["stage"] == "EvidenceDecision"


def test_nlu_traceability_tolerates_cjk_spacing_and_hyphen_while_blocking_fabrication():
    from pipeline.stages import _traceable_context, _validate_nlu_traceability

    src = _traceable_context("比较 WebArena 和 OSWorld 的核心贡献，分析 FlashAttention-2 的改进", [], {})
    good = dict(
        standalone_query="比较WebArena和OSWorld的核心贡献并分析FlashAttention 2的改进",
        resolved_references=[],
        constraints=["FlashAttention-2", "WebArena 和 OSWorld"],
        comparison_targets=["WebArena", "OSWorld"],
        excluded_titles=[],
    )
    assert _validate_nlu_traceability(good, src) == good

    fabricated = dict(good, constraints=["InventedMetric99"])
    with pytest.raises(ValueError, match="untraceable"):
        _validate_nlu_traceability(fabricated, src)


def test_ci_gate_fast_passes_offline():
    from scripts.ci_gate import run_gates

    results = run_gates(fast=True)
    assert len(results) == 5
    assert "prompt_registry_integrity" in {r.name for r in results}
    assert all(r.passed for r in results), [(r.name, r.detail) for r in results if not r.passed]


def test_record_research_turn_writes_only_audited_facts_and_bare_citations(monkeypatch):
    from agent import AgentState
    from pipeline import research
    from pipeline.memory import ResearchMemory

    monkeypatch.setenv("PAPERAGENT_NLI", "off")
    monkeypatch.delenv("PAPERAGENT_MULTI_PASSAGE", raising=False)

    class TwoPaperLib:
        chunks = {
            "alpha:m": dict(paper_id="alpha", title="AlphaNet", chunk_id="alpha:m", section="Method",
                            text="AlphaNet uses sparse adaptive routing layers."),
            "alpha:e": dict(paper_id="alpha", title="AlphaNet", chunk_id="alpha:e", section="Experiments",
                            text="AlphaNet improves accuracy by 25% on benchmarks."),
            "beta:m": dict(paper_id="beta", title="BetaFormer", chunk_id="beta:m", section="Method",
                           text="BetaFormer uses block-wise KV compression."),
        }

        def search(self, query, **kwargs):
            pid = kwargs["filters"]["paper_ids"][0]
            return [c for c in self.chunks.values() if c["paper_id"] == pid]

    def model(role, task, data, output):
        if role == "Planner":
            return dict(papers=[dict(id="alpha", query="routing accuracy"), dict(id="beta", query="kv compression")])
        if role == "Reading":
            if data["paper"] == "alpha":
                return dict(finding="AlphaNet 使用稀疏自适应路由层。", index=0,
                            secondary_finding="AlphaNet 在基准上提升 25% 准确率。", secondary_index=1)
            return dict(index=0, finding="BetaFormer 采用分块 KV 压缩。")
        if role == "Comparison":
            return dict(text="AlphaNet 侧重稀疏路由，BetaFormer 侧重分块 KV 压缩。")
        if role == "Writer":
            # Force summary to fail deterministic check (unsupported percentage 99%) on both initial and revision.
            return dict(text="两篇均提升 99% 准确率。")
        if role == "Reviewer":
            return {k: dict(supported=True, reason="有原文依据") for k in data}
        raise AssertionError(role)

    sup = research.Supervisor(TwoPaperLib(), model=model)
    result = sup.run("比较 AlphaNet 和 BetaFormer")
    assert result.trace.status == "degraded"  # 3/4 claims passed, summary blocked

    state = AgentState()
    research.record_research_turn(state, "比较 AlphaNet 和 BetaFormer", result,
                                  topic="比较 AlphaNet 和 BetaFormer", route_reason="auto_multi_paper_comparison")

    assert state.citations == ["alpha:m", "alpha:e", "beta:m"]
    assert all("[" not in cid and "/" not in cid for cid in state.citations)
    assert "参考文献\n[1] AlphaNet\n[2] BetaFormer" in state.messages[-1]["content"]
    assert state.semantic_state["comparison_targets"] == ["AlphaNet", "BetaFormer"]
    assert state.turn_count == 1

    mem = ResearchMemory.from_dict(state.research_memory, state.memory_mode)
    assert [p["paper_id"] for p in mem.confirmed_papers] == ["alpha", "beta"]
    assert mem.citations == ["alpha:m", "alpha:e", "beta:m"]
    assert len(mem.verified_facts) == 3
    assert all("99%" not in f["text"] for f in mem.verified_facts)
    alpha_fact = next(f for f in mem.verified_facts if f["source_paper_ids"] == ["alpha"])
    assert set(alpha_fact["source_chunk_ids"]) == {"alpha:m", "alpha:e"}


def test_record_research_turn_uses_revised_summary_verdict(monkeypatch):
    from agent import AgentState
    from pipeline import research
    from pipeline.memory import ResearchMemory

    monkeypatch.setenv("PAPERAGENT_NLI", "off")

    class MiniLib:
        chunks = {
            f"{p}:0": dict(paper_id=p, title=f"Paper {p}", chunk_id=f"{p}:0", section="Abstract",
                           text=f"Paper {p} requires a handful of demonstrations.")
            for p in ("one", "two")
        }

        def search(self, query, **kwargs):
            return [self.chunks[f"{kwargs['filters']['paper_ids'][0]}:0"]]

    def model(role, task, data, output):
        if role == "Planner":
            return dict(papers=[dict(id="one", query="one"), dict(id="two", query="two")])
        if role == "Reading":
            return dict(index=0, finding=f"{data['paper']} 需要少量示例")
        if role == "Comparison":
            return dict(text="one 和 two 都需要少量示例")
        if role == "Writer":
            if "approved" not in data:
                return dict(text="无需示例即可完成")  # blocked by scope_errors
            return dict(text="两篇均依赖少量示例完成任务")  # revised & approved
        if role == "Reviewer":
            return {k: dict(supported=True, reason="有原文依据") for k in data}
        raise AssertionError(role)

    result = research.Supervisor(MiniLib(), model=model).run("比较 one 和 two")
    assert result.trace.status == "ok"
    state = AgentState()
    research.record_research_turn(state, "比较 one 和 two", result)
    mem = ResearchMemory.from_dict(state.research_memory, state.memory_mode)
    fact_texts = [f["text"] for f in mem.verified_facts]
    assert len(fact_texts) == 4
    assert any("两篇均依赖少量示例完成任务" in t for t in fact_texts)
    assert all("无需示例" not in t for t in fact_texts)


def test_web_multi_agent_then_single_agent_followup_handoff(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from pipeline import research
    from pipeline.orchestrator import ResearchPipeline
    from tests.support import WEB_HEADERS, allow_guard, supported_audit, wait_web_job
    from web.app import create_app

    monkeypatch.setenv("PAPERAGENT_NLI", "off")
    monkeypatch.setenv("PAPERAGENT_RESEARCH_MODEL", "ollama")

    class TwoPaperLib:
        chunks = {
            "selfrag:0": dict(paper_id="selfrag", title="Self-RAG", chunk_id="selfrag:0", section="Method",
                              text="Self-RAG uses reflection tokens to decide when to retrieve."),
            "toolformer:0": dict(paper_id="toolformer", title="Toolformer", chunk_id="toolformer:0", section="Method",
                                 text="Toolformer learns to call APIs in a self-supervised way."),
        }

        def search(self, query, **kwargs):
            pids = (kwargs.get("filters") or {}).get("paper_ids")
            if pids:
                return [c for c in self.chunks.values() if c["paper_id"] in pids]
            return list(self.chunks.values())

        def passages(self, chunk_id, radius=0):
            return [self.chunks[chunk_id]] if chunk_id in self.chunks else []

    def research_model(role, task, data, output):
        if role == "Planner":
            return dict(papers=[dict(id="selfrag", query="reflection"), dict(id="toolformer", query="api")])
        if role == "Reading":
            return dict(index=0, finding=f"{data['paper']} 核心机制已提取")
        if role == "Comparison":
            return dict(text="Self-RAG 侧重反思标记，Toolformer 侧重自监督 API 调用。")
        if role == "Writer":
            return dict(text="Self-RAG 用反思标记控制检索，Toolformer 用自监督调用 API。")
        if role == "Reviewer":
            return {k: dict(supported=True, reason="原文支持") for k in data}
        raise AssertionError(role)

    monkeypatch.setattr(research, "ollama", research_model)
    observed = {}

    def single_stream(**request):
        sys_text = request["system"]
        if "Collect evidence" in sys_text:
            first_user = json.loads(request["messages"][0]["content"])
            observed["prior_citation_ids"] = first_user["prior_citation_ids"]
            tool_replies = [m for m in request["messages"] if m["role"] == "tool"]
            if not tool_replies:
                # Directly use the bare chunk_id handed off from Multi-Agent Turn 1!
                yield AssistantTurn("", [dict(id="1", name="retrieve_chunk",
                                              input=dict(chunk_id="selfrag:0", context=0))], 10, 4)
            else:
                observed["retrieved_passages"] = json.loads(tool_replies[0]["content"])["passages"]
                yield AssistantTurn(json.dumps(dict(
                    action="answer", evidence_ids=["selfrag:0"], reason="direct support",
                    answerable_information="reflection tokens", missing_information="")), [], 10, 4)
            return
        stage = sys_text.split("Execute only the ")[1].split(" contract")[0]
        if stage == "Guardrails":
            yield AssistantTurn(json.dumps(allow_guard()), [], 10, 4)
        elif stage == "NLU":
            observed["nlu_prompt"] = request["messages"][0]["content"]
            yield AssistantTurn(json.dumps(dict(
                intent="follow_up", knowledge_mode="paper", needs_retrieval=True,
                request_type="paper_qa", standalone_query="刚才报告里 Self-RAG 哪段原文支持反思标记？",
                sparse_query_en="Self-RAG reflection tokens", resolved_references=["Self-RAG"],
                constraints=[], comparison_targets=[], excluded_titles=[], reason="follow-up provenance",
            )), [], 10, 4)
        elif stage == "Generate":
            yield AssistantTurn("Self-RAG 通过反思标记决定何时检索 [selfrag/selfrag:0]。", [], 10, 4)
        elif stage == "Grounding":
            yield AssistantTurn(supported_audit("Self-RAG 通过反思标记决定何时检索 [selfrag/selfrag:0]。"), [], 10, 4)
        else:
            raise AssertionError(stage)

    monkeypatch.setattr("pipeline.client.stream", single_stream)

    config = {"model": "fixture", "retrieval": {"corpus_dir": str(tmp_path / "corpus")}}
    lib = TwoPaperLib()

    def factory(cfg):
        return ResearchPipeline.with_native_provider(cfg, searcher=lib)

    app = create_app(config, tmp_path / "workspace", pipeline_factory=factory)
    with TestClient(app, headers=WEB_HEADERS) as client:
        sid = client.post("/api/sessions").json()["id"]
        # Turn 1: Auto-routed Multi-Agent comparison
        j1 = client.post(f"/api/sessions/{sid}/messages", json={"question": "比较 Self-RAG 和 Toolformer 的方法差异"}).json()
        r1 = wait_web_job(client, j1)
        assert r1["status"] == "completed"
        sess1 = client.get(f"/api/sessions/{sid}").json()
        assert sess1["metrics"]["context"]["memory_tokens"] > 0

        # Turn 2: Single-Agent provenance follow-up referencing the prior Multi-Agent report
        j2 = client.post(f"/api/sessions/{sid}/messages", json={"question": "刚才报告里 [1] 和 [2] 哪段原文支持 Self-RAG 的反思标记？"}).json()
        r2 = wait_web_job(client, j2)
        assert r2["status"] == "completed", r2
        assert "selfrag:0" in observed["prior_citation_ids"] and "toolformer:0" in observed["prior_citation_ids"]
        assert observed["retrieved_passages"][0]["chunk_id"] == "selfrag:0"
        assert "参考文献" in observed["nlu_prompt"] and "Self-RAG" in observed["nlu_prompt"]
        assert "核心机制已提取" in observed["nlu_prompt"]



def test_select_planner_catalog_caps_dominant_papers_at_160_scale():
    from pipeline.research import select_planner_catalog

    catalog = {f"p{i:03d}": f"Paper {i:03d}" for i in range(160)}

    class SkewedSearcher:
        def search(self, query, top_k=40, mode="hybrid"):
            # Two verbose papers flood the first 30 slots, followed by 50 distinct papers
            rows = [{"paper_id": "p000"} for _ in range(15)] + [{"paper_id": "p001"} for _ in range(15)]
            rows.extend({"paper_id": f"p{i:03d}"} for i in range(2, 60))
            return rows[:top_k]

    selected = select_planner_catalog(
        SkewedSearcher(),
        "compare vision encoders",
        catalog,
        named=["p159"],
        max_papers=32,
        per_paper_cap=2,
        search_k=120,
    )
    assert "p159" in selected
    assert len(selected) == 32
    # Must include papers well beyond the flooded top-30 chunk slots
    assert "p030" in selected
