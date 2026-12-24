import json
from copy import deepcopy
import pytest
from pipeline.context_budget import project,excerpt
from pipeline.stages import GenerateStage


def test_projection():
    ctx = dict(user_message="笔记 N13",history=[{"content":"long "*100}]*6,
               recalled_facts=[dict(text=f"笔记 N{i} "+("paper "*30), source_paper_ids=["p"]) for i in range(30)])
    before = deepcopy(ctx)
    view,_,stats = project(ctx,[],dict(intent="follow_up",standalone_query="N13",sparse_query_en="paper"))
    assert ctx==before and view["history"][-2:]==ctx["history"][-2:]
    assert "N13" in view["recalled_facts"][0]["text"]
    assert stats["after"] < stats["before"]


def test_contiguous():
    text = "Intro. "*100+"Recall improved by 12.45% in trial A. "+"Conclusion. "*100
    out = excerpt(text,{"recall"},64)
    assert out in text and len(out)<len(text) and "12.45%" in out
    assert excerpt(text,{"unknown"},32)==text


@pytest.mark.parametrize("intent,query,mode",[
    ("new_search","paper","single"),("follow_up","why","follow_up"),("new_search","比较","compare")])
def test_budget(intent,query,mode):
    item = dict(text="Paper. "*500,title="Paper",citation="[paper/c]")
    _,docs,stats = project({},[item,item],dict(intent=intent,standalone_query=query))
    assert docs==[item,item] and stats["mode"]==mode
    assert stats["over_budget"] == (mode != "compare")


def test_generation_and_audit(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_CONTEXT_V1","1")
    monkeypatch.setenv("PAPERAGENT_TRUSTED_RAG","0")
    calls = []
    class Client:
        def complete(self,stage,prompt):
            calls.append(prompt)
            if stage=="Generate":
                return "The study reports accuracy [p/b]."
            return json.dumps(dict(action="answer",claims=[dict(id=1,kind="paper",supported=True)]))
    docs = [dict(paper_id="p",chunk_id="a",text="First. "*330),
            dict(paper_id="p",chunk_id="b",text="Accuracy was measured. "+"Other. "*310+"END_MARKER"),
            dict(paper_id="p",chunk_id="c",text="Control evidence. "*100)]
    out=GenerateStage(Client()).run("accuracy",dict(intent="new_search",standalone_query="accuracy"),
        dict(action="answer",sufficient=True),docs)
    assert out["context_budget"]["shortened"]==1
    assert "END_MARKER" not in calls[0] and "END_MARKER" in calls[1]
    assert calls[0].index("The current user request") < calls[0].index("Answer scope")
