import pytest
from types import SimpleNamespace
from retrieval.scoped_budget import target,select
from retrieval.hybrid_search import HybridSearcher

CAT={"selfrag":"Self-RAG: Learning to Retrieve","rap":"Reasoning via Planning"}


@pytest.mark.parametrize("q,expected",[
    ("Self-RAG 的贡献？","selfrag"),("selfrag 实验结果","selfrag"),
    ("RAP 与 Self-RAG 比较",None),("bootstrap results",None),
    ("Reasoning via Planning 的结果","rap"),("跨论文比较",None)])
def test_mentions(q,expected):
    assert target(q,CAT)==expected


def test_preserve_order_and_fallback():
    docs=[dict(paper_id="rap" if i%2 else "selfrag",chunk_id=str(i)) for i in range(50)]
    assert select(docs,"Self-RAG",CAT,5)==(docs[::2][:20],"scoped",.35)
    assert select(docs,"RAP",CAT,23)[0]==docs[1::2][:23]
    assert select(docs[:6],"RAP",CAT,5)[0]==docs[:6]
    assert select(docs,"Self-RAG 与 RAP",CAT,5)[0]==docs[:28]


def test_dispatch(monkeypatch):
    monkeypatch.setenv("PAPERAGENT_RETRIEVAL","scoped")
    docs=[dict(paper_id="rap",chunk_id=str(i),title=CAT["rap"]) for i in range(24)]
    s=HybridSearcher(SimpleNamespace(result_top_k=5))
    s._chunks={c["chunk_id"]:c for c in docs}
    monkeypatch.setattr(s,"candidates",lambda *args,**kwargs:docs)
    def check(q,pool,k,retrieval_weight):
        assert len(pool)==20 and retrieval_weight==.35
        return pool[:k]
    monkeypatch.setattr(s,"rerank_candidates",check)
    assert s.search("RAP")[0]["adaptive_trace"]["level"]=="scoped"
    assert s.search("RAP",mode="dense")==docs[:5]
