import pytest
from pipeline import research
from pipeline.client import NativeProviderClient


def test_backend_switch(monkeypatch):
    monkeypatch.delenv("PAPERAGENT_RESEARCH_MODEL", raising=False)
    cloud = research.research_backend({})
    assert cloud.config["model"]=="qwen/qwen3.8-max"
    assert cloud.config["qwen_enable_thinking"] is False
    monkeypatch.setenv("PAPERAGENT_RESEARCH_MODEL","ollama")
    assert research.research_backend({}) is research.ollama
    monkeypatch.setenv("PAPERAGENT_RESEARCH_MODEL","typo")
    with pytest.raises(ValueError):
        research.research_backend({})


def test_native_json_and_metering(monkeypatch):
    def complete(self, role, prompt):
        self.usage_calls.append(dict(stage=role,input_tokens=10,output_tokens=3))
        return '~~~json\n{"text":"内容"}\n~~~'.replace("~~~",chr(96)*3)
    monkeypatch.setattr(NativeProviderClient,"complete",complete)
    cloud=research.Bailian({})
    assert cloud("Writer","",{},research.schema(text=research.TEXT))=={"text":"内容"}
    with pytest.raises(ConnectionError):
        cloud("Planner","",{},research.schema(papers={}))
    assert len(cloud.calls)==2


def test_score_excludes_bibliography_and_unlinked_excerpts():
    from eval.research_score import score
    row = dict(answer="正文[1]\n## 原文摘录\n[2]", references=[
        dict(number=1,paper_id="a",chunk_ids=["x"]),dict(number=2,paper_id="b",chunk_ids=["y"])],
        usage=dict(call_count=1,total_tokens=20),seconds=1)
    targets={"a":"x","b":"y"}
    chunks={"x":"a","y":"b"}
    result=score(row,targets,chunks)
    assert result["papers"]==1 and not result["dual"]
    row["answer"]="正文[1][2]"
    assert score(row,targets,chunks)["dual"]
    chunks["y"]="a"
    assert score(row,targets,chunks)["linked"]==1
