from types import SimpleNamespace
import pytest
from retrieval.advanced import Children, expand, route
from eval.advanced_run import metrics


@pytest.mark.parametrize("query,branch", [("成功率是多少","parent"),("核心贡献","hyde"),
                                         ("如何设计","multi"),("定义","hybrid")])
def test_route(query,branch):
    assert route(query)==branch


def test_child_collapses_and_filters():
    docs={str(i):dict(text=("unique " if i<2 else "other ")*120) for i in range(10)}
    assert Children(docs).rank("unique",lambda cid:cid!="1",5)==["0"]


def test_hyde_is_not_evidence(monkeypatch):
    doc=dict(chunk_id="x",text="real evidence")
    search=SimpleNamespace(config=SimpleNamespace(rrf_k=5,rerank_top_n=40),chunks={"x":doc})
    def dense(text,mode,filters):
        assert text=="fiction" and mode=="dense" and filters=={"sections":["methods"]}
        return [doc]
    search.candidates=dense
    monkeypatch.setattr("retrieval.hypothesis.generate",lambda q:"fiction")
    out=expand(search,[doc],"question","query",{"sections":["methods"]},"hyde")
    assert len(out)==1 and out[0]["text"]=="real evidence"
    def fail(q):
        raise OSError()
    monkeypatch.setattr("retrieval.hypothesis.generate",fail)
    assert expand(search,[doc],"question","query",None,"hyde")==[doc]


def test_metrics_at_five():
    assert metrics(list("abcdef"),["f"])==dict(recall=0,mrr=0,ndcg=0)
    score=metrics(list("abcdef"),["b","f"])
    assert score["recall"]==score["mrr"]==0.5
    assert 0<score["ndcg"]<0.5
