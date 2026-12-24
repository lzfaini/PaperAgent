import json
import pytest
from pipeline import nli
from pipeline.stages import GenerateStage


@pytest.mark.parametrize("mode,label,p,block", [
    ("guard","contradiction",0.95,True),
    ("guard","contradiction",0.80,False),
    ("observe","contradiction",0.99,False),
    ("guard","neutral",0.99,False),
    ("guard","entailment",0.99,False),
    ("guard","error",0,False),
])
def test_gate(monkeypatch, mode, label, p, block):
    monkeypatch.setenv("PAPERAGENT_NLI", mode)
    def fake(premise, hypothesis):
        assert premise == "original source" and hypothesis == "claim"
        if label == "error":
            raise OSError()
        return dict(status="ok", label=label, scores={label:p})
    monkeypatch.setattr(nli, "score", fake)
    item = dict(kind="paper", supported=True, text="claim [p/c]", quotes=[{"quote":"original source"}])
    audit = {"claims":[item, dict(item, supported=False)]}
    nli.review(audit)
    assert item["supported"] is not block
    assert not audit["claims"][1]["supported"]
    if label == "error":
        assert audit["nli"]["error"] == "OSError"


@pytest.mark.parametrize("repair", [True, False])
def test_pipeline(monkeypatch, repair):
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG","1")
    monkeypatch.setenv("PAPERAGENT_NLI","guard")
    calls = []
    source = "The model does not retrieve any external documents."
    def fake(premise, hypothesis):
        label = "entailment" if "不" in hypothesis else "contradiction"
        return dict(status="ok", label=label, scores={label:0.97})
    monkeypatch.setattr(nli, "score", fake)

    class Client:
        def complete(self, stage, prompt):
            calls.append(stage)
            if stage == "Generate":
                if len(calls) > 1 and repair:
                    return "该模型不检索外部文档 [p/c]。"
                return "该模型会检索外部文档 [p/c]。"
            return json.dumps(dict(action="answer", claims=[dict(
                id=1, kind="paper", supported=True, quotes=[dict(citation="[p/c]",quote=source)])]))

    result = GenerateStage(Client()).run("检索？", dict(intent="new_search", standalone_query="检索？"),
        dict(action="answer", sufficient=True), [dict(paper_id="p",chunk_id="c",text=source)])
    audit = result["grounding_validation"]
    assert calls == ["Generate","Grounding"] * 2
    assert audit["initial_nli"]["blocked"] == 1
    assert audit["valid"] == repair
    assert "会检索" not in result["answer"]
