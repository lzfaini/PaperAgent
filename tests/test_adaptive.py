from types import SimpleNamespace
import numpy as np
import pytest
from retrieval import adaptive,child_dense
from retrieval.hybrid_search import HybridSearcher


def fixture_docs(n):
    return [dict(chunk_id=str(i),paper_id="p",dense_score=10-i if i<5 else None,
                 sparse_score=10-i if i>=5-n else None,text="source") for i in range(10-n)]


@pytest.mark.parametrize("n,level",[(0,"low"),(1,"medium"),(3,"high")])
def test_gate(n,level):
    selected,weights=adaptive.plan(fixture_docs(n))
    assert selected==level
    assert ("hyde" in weights)==(level=="low")


def test_top1_shortcut(monkeypatch):
    docs=fixture_docs(0)
    docs[0]["sparse_score"]=20
    assert adaptive.run(None,docs,"q","en")[0] is docs


def test_weighted():
    scores=adaptive.weighted({"a":["x","x","y"],"b":["y"]},{"a":1,"b":0.4},5)
    assert scores[0][0]=="y"
    assert scores[1][1]==pytest.approx(1/6)


def test_windows_and_filter(monkeypatch):
    pairs=list(child_dense.windows({"x":{"text":"b"*1000}}))
    assert len(pairs)==3 and all(len(t)==400 for cid,t in pairs)
    child=object.__new__(child_dense.DenseChildren)
    child.parents=["a","x","x","y"]
    child.vectors=np.array([[4],[3],[2],[1]])
    monkeypatch.setattr(child_dense,"embed",lambda q:np.ones((1,1)))
    assert child.rank("q",lambda cid:cid!="a",2)==["x","y"]


def test_ollama_failure(monkeypatch):
    docs=fixture_docs(0)
    search=HybridSearcher(SimpleNamespace(rrf_k=5,rerank_top_n=40))
    search._chunks={d["chunk_id"]:d for d in docs}
    def unavailable(*args):
        raise OSError()
    monkeypatch.setattr(adaptive,"DenseChildren",unavailable)
    monkeypatch.setattr(adaptive,"generate",unavailable)
    monkeypatch.setattr(adaptive,"extra",lambda *args:[])
    result,trace=adaptive.run(search,docs,"question","translation")
    assert result==docs and set(trace["errors"])=={"generation","child"}


def test_adaptive_runtime(monkeypatch):
    docs=fixture_docs(0)
    search=HybridSearcher(SimpleNamespace(rrf_k=5,rerank_top_n=40,result_top_k=5))
    search._chunks={d["chunk_id"]:d for d in docs}
    monkeypatch.setenv("PAPERAGENT_RETRIEVAL","adaptive")
    monkeypatch.setattr(search,"candidates",lambda *a,**kw:docs)
    monkeypatch.setattr(adaptive,"generate",lambda *a:"fiction")
    monkeypatch.setattr(adaptive,"extra",lambda *a:["7"])
    search._dense_children=SimpleNamespace(rank=lambda *a:["7"])
    assert search.search("q",mode="hybrid")[0]["chunk_id"]=="7"
    assert search.search("q",mode="dense")==docs[:5]
    search.reset()
    assert search._dense_children is None
