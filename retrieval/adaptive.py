"""Agreement routing with weighted RRF. Confidence is a heuristic, not a probability."""
from concurrent.futures import ThreadPoolExecutor
import logging
from time import perf_counter

from retrieval.advanced import extra
from retrieval.child_dense import DenseChildren
from retrieval.hypothesis import generate


def plan(base):
    def top(field):
        docs=[d for d in base if d.get(field) is not None]
        return [d["chunk_id"] for d in sorted(docs,key=lambda d:-d[field])[:5]]
    dense,sparse=top("dense_score"),top("sparse_score")
    overlap=len(set(dense)&set(sparse))
    if overlap>=3 or (dense and sparse and dense[0]==sparse[0]):
        return "high",{}
    if overlap:
        return "medium",{"child":0.40,"multi":0.30}
    return "low",{"child":0.55,"multi":0.40,"hyde":0.50}


def weighted(rankings,weights,k):
    scores={}
    for key,weight in weights.items():
        for rank,cid in enumerate(dict.fromkeys(rankings.get(key,[])),1):
            scores[cid]=scores.get(cid,0)+weight/(k+rank)
    return sorted(scores.items(),key=lambda item:-item[1])


def run(search,base,query,lexical,filters=None):
    level,weights=plan(base)
    stats=dict(level=level,weights=weights,errors={},ms={})
    if not weights:
        return base,stats
    def child():
        if getattr(search,"_dense_children",None) is None:
            search._dense_children=DenseChildren(search.chunks)
        return search._dense_children.rank(query,lambda cid:search._allowed(search.chunks[cid],filters),20)
    def timed(name,fn):
        start=perf_counter()
        try:
            return fn()
        except (OSError,ValueError,KeyError,RuntimeError) as exc:
            stats["errors"][name]=type(exc).__name__
            logging.getLogger(__name__).warning("Skipping %s: %s",name,type(exc).__name__)
            return None
        finally:
            stats["ms"][name]=round(1000*(perf_counter()-start),2)
    docs={d["chunk_id"]:d for d in base}
    ranks={"base":list(docs)}
    # Overlap Ollama requests with CPU retrieval. Keep shared BGE inference serial.
    with ThreadPoolExecutor(max_workers=2) as pool:
        future=pool.submit(timed,"child",child)
        hyde=pool.submit(timed,"generation",lambda:generate(query,12)) if "hyde" in weights else None
        ranks["multi"]=timed("multi",lambda:extra(search,"multi",query,lexical,filters)) or []
        ranks["child"]=future.result() or []
        if hyde and (text:=hyde.result()):
            ranks["hyde"]=timed("hyde",lambda:extra(search,"hyde",query,lexical,filters,text)) or []
    if not any(ranks.get(w) for w in weights):
        return base,stats
    items=weighted(ranks,{"base":1.0,**weights},search.config.rrf_k)
    stats["channels"]=ranks
    return [dict(docs.get(cid,search.chunks[cid]),score=score,rrf_score=score)
            for cid,score in items[:search.config.rerank_top_n]],stats
