from types import SimpleNamespace
import pytest
from retrieval.budget_rerank import select
from retrieval.hybrid_search import HybridSearcher


def candidates(high):
    return [dict(chunk_id=str(i),dense_score=50-i,
                 sparse_score=(50-i if high else i)) for i in range(35)]


@pytest.mark.parametrize("high,request_k,count",[(True,5,8),(True,12,12),(False,5,28),(False,32,32)])
def test_budget_keeps_order_and_requested_k(high,request_k,count):
    docs=candidates(high)
    shortened,level=select(docs,request_k)
    assert shortened==docs[:count]
    assert level==("high" if high else "low")


def test_dispatch(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_RETRIEVAL","budget")
    s=HybridSearcher(SimpleNamespace(result_top_k=5))
    docs=candidates(True)
    monkeypatch.setattr(s,"candidates",lambda *args,**kwargs:docs)
    def check(query,items,k,retrieval_weight):
        assert query=="english" and retrieval_weight==0.25 and len(items)==8
        return items[:k]
    monkeypatch.setattr(s,"rerank_candidates",check)
    rows=s.search("问题",sparse_query="english")
    assert rows[0]["adaptive_trace"]["candidates"]==8 and len(rows)==5
    assert s.search("问题",mode="dense")==docs[:5]
    assert s.search("问题",mode="hybrid")==docs[:5]
    assert "adaptive_trace" not in docs[0]
