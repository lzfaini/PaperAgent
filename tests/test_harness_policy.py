import json
import pytest
from pipeline.evidence_loop import _decision
from types import SimpleNamespace
from unittest.mock import Mock

from pipeline.orchestrator import ResearchPipeline
from pipeline.trace import TurnTrace
from providers import AssistantTurn


def chunk(cid):
    return dict(chunk_id=cid, paper_id="test", title="Test", section="Intro", text="Evidence "+cid)


def decide(ids=("a",), action="answer"):
    return AssistantTurn(json.dumps(dict(action=action, evidence_ids=list(ids), reason="checked",
        missing_information="" if action=="answer" else "a missing fact")), [], 7, 4)


def tool(query, i=0, **kwargs):
    return AssistantTurn("",[dict(name="search_papers", id=str(i), input=dict(query=query, **kwargs))],6,2)


def run(monkeypatch, turns, *, enabled=True, compare=False, results=None):
    search = Mock(config=SimpleNamespace(result_top_k=5))
    search.search.side_effect = results or [[chunk("a")]]
    pipeline = ResearchPipeline.with_native_provider(dict(model="fixture",evidence_harness=enabled),searcher=search)
    inputs=[]
    def respond(**kwargs):
        inputs.append((kwargs["tool_schemas"], [json.loads(m["content"]) for m in kwargs["messages"] if m["role"]=="tool"]))
        yield turns[len(inputs)-1]
    monkeypatch.setattr("pipeline.client.stream", respond)
    nlu = dict(standalone_query="test",sparse_query_en="test",intent="new_search",
               comparison_targets=["test","other"] if compare else [])
    trace=TurnTrace(0,"test")
    result=pipeline.evidence_loop.run(nlu,{},[],trace,lambda *a,**kw:None)
    return result.reflection, trace.stages, inputs, search


def test_prefetch_answer_without_followup(monkeypatch):
    result, stages, inputs, search=run(monkeypatch,[decide()])
    assert result["action"]=="answer" and len(inputs)==1
    assert stages[-1].meta["prefetch"] and search.search.call_count==1


@pytest.mark.parametrize("gap", [None, [], ""])
def test_empty_gap_only_for_supported_answer(gap):
    data=dict(action="answer",evidence_ids=["a"],reason="checked",missing_information=gap)
    assert _decision(json.dumps(data), {"a":chunk("a")})["missing_information"]==""
    with pytest.raises(ValueError):
        _decision(json.dumps(data), {})
    with pytest.raises((ValueError,TypeError)):
        _decision(json.dumps(dict(data,action="partial_answer",answerable_information="x")), {"a":chunk("a")})


def test_cache_and_no_growth_stops_without_asserting_support(monkeypatch):
    result, stages, inputs, search=run(monkeypatch,[tool("test"),tool("test",1),decide([], "refuse")])
    assert result["action"]=="refuse" and search.search.call_count==1
    assert stages[-1].meta["stop_reason"]=="two_probes_without_new_chunks"
    assert stages[-1].meta["suppressed"]==2
    assert inputs[-1][0]==[]
    assert inputs[-1][1][0]=={"passages":[], "already_read_ids":["a"]}


def test_overlapping_results_and_filters(monkeypatch):
    result, stages, inputs, search=run(monkeypatch,[tool("test", filters={"sections":["Intro"]}),decide(("a","b"))],
        results=[[chunk("a")],[chunk("a"),chunk("b")]])
    assert result["evidence_ids"]==["a","b"] and search.search.call_count==2
    assert inputs[-1][1][0]["passages"]==[chunk("b")]
    assert stages[-1].meta["suppressed"]==1


def test_no_early_stop_on_empty_and_invalid_ids(monkeypatch):
    result, stages, inputs, search=run(monkeypatch,[tool("second"),tool("third",1),decide(("invented",))],
                                        results=[[],[],[chunk("a")]])
    assert inputs[-1][0] and search.search.call_count==3
    assert result["source"]=="evidence_error" and not result["evidence_ids"]


def test_legacy_and_comparison(monkeypatch):
    for enabled, compare in ((False,False),(True,True)):
        result, stages, inputs, search=run(monkeypatch,[tool("test"),tool("test",1),decide()],
            enabled=enabled,compare=compare,results=[[chunk("a")],[chunk("a")]])
        assert result["action"]=="answer" and not stages[-1].meta["prefetch"]
        assert search.search.call_count==(1 if enabled else 2)
        assert bool(inputs[-1][1][-1]["passages"])== (not enabled)
