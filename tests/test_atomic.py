import json
import pytest
from pipeline import atomic
from pipeline.stages import GenerateStage


@pytest.mark.parametrize("sentence", [
    "如果需要检索，并且存在证据，就执行检索 [p/a]。",
    "如果没有证据，就拒答 [p/a]。",
    "The model uses A and B [p/a].",
    "模型使用 A [p/a]，并且提升了准确率。",
])
def test_preserve(sentence):
    assert [u["text"] for u in atomic.split([sentence])] == [sentence]


def test_alignment():
    units = atomic.split(["模型提升召回率，并且降低成本 [p/a][p/b]。"])
    assert len(units) == 2
    claims = [dict(supported=True, quotes=[dict(citation=f"[p/{x}]")]) for x in "ab"]
    assert atomic.align(units[0], claims[0]["quotes"])["citations"] == [("p","a")]
    atomic.coverage(units, claims)
    with pytest.raises(ValueError):
        atomic.coverage(units, [claims[0]]*2)


def test_local_citations():
    units = atomic.split(["模型提升召回率 [p/a]，并且降低成本 [p/b]。"])
    assert [u["citations"] for u in units] == [[("p","a")],[("p","b")]]


@pytest.mark.parametrize("fixed", [True, False])
def test_compound(monkeypatch, fixed):
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG","1")
    monkeypatch.setenv("PAPERAGENT_ATOMIC","1")
    monkeypatch.setenv("PAPERAGENT_NLI","off")
    calls = []
    source = "Self-RAG decides when to retrieve."
    first = "Self-RAG 能自主决定何时检索"
    class Client:
        def complete(self, stage, prompt):
            calls.append(stage)
            corrected = len(calls) > 2 and fixed
            if stage == "Generate":
                if len(calls) > 1:
                    assert "keep" in prompt and "repair or remove" in prompt
                return first + ("" if corrected else "，并且将速度提升了30%") + " [p/a]。"
            return json.dumps(dict(action="answer", claims=[
                dict(id=i, kind="paper", supported=True, quotes=[dict(citation="[p/a]",quote=source)])
                for i in ([1] if corrected else [1,2])]))

    result = GenerateStage(Client()).run("检索？", dict(intent="new_search",standalone_query="检索？"),
        dict(action="answer",sufficient=True),[dict(paper_id="p",chunk_id="a",text=source)])
    audit = result["grounding_validation"]
    assert calls == ["Generate","Grounding"]*2
    assert [c["operation"] for c in audit["initial_plan"]] == ["keep","repair or remove"]
    assert "claim 2" in audit["initial_errors"][0]
    assert "30%" not in result["answer"]
    assert (first in result["answer"]) == fixed
