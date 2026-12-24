"""Additional retrieval channels. Every returned ID belongs to the original corpus."""
import re
from rank_bm25 import BM25Okapi
from retrieval.sparse_index import tokenize
from retrieval.fuse import reciprocal_rank_fusion


def route(query):
    if re.search(r"多少|比例|成功率|准确率|百分|成本|数量|how many|percentage|rate\b",query,re.I):
        return "parent"
    if re.search(r"贡献|核心思想|主要思路|目的|motivation|contribution",query,re.I):
        return "hyde"
    if re.search(r"如何|为什么|区别|比较|差异|how\b|why\b|compare",query,re.I):
        return "multi"
    return "hybrid"


class Children:
    def __init__(self,chunks):
        self.parents=[]
        words=[]
        for cid,chunk in chunks.items():
            text=chunk["text"]
            for start in range(0,len(text),300):
                self.parents.append(cid)
                words.append(tokenize(text[start:start+400]) or ["__empty__"])
                if start+400>=len(text):
                    break
        self.index=BM25Okapi(words)

    def rank(self,query,allowed,k):
        best={}
        for cid,score in zip(self.parents,self.index.get_scores(tokenize(query))):
            if score>best.get(cid,0) and allowed(cid):
                best[cid]=float(score)
        return sorted(best,key=lambda cid:(-best[cid],cid))[:k]


def channels(mode):
    return {"hybrid":[], "multi":["multi"],"parent":["parent"],"hyde":["hyde"],
            "all":["multi","parent","hyde"]}[mode]


def extra(search,mode,query,lexical,filters,hypothesis=None):
    if mode=="parent":
        if getattr(search,"_children",None) is None:
            search._children=Children(search.chunks)
        return search._children.rank(lexical,lambda cid:search._allowed(search.chunks[cid],filters),
                                     search.config.sparse_top_k)
    if mode=="hyde":
        if hypothesis is None:
            from retrieval.hypothesis import generate
            hypothesis=generate(query)
        text=hypothesis
    elif mode=="multi":
        text=lexical
        if text.strip().casefold()==query.strip().casefold():
            text=" ".join(w for w in tokenize(query) if len(w)>3)
            if not text or text.casefold()==query.strip().casefold():
                return []
    else:
        raise ValueError(mode)
    return [c["chunk_id"] for c in search.candidates(text,mode="dense",filters=filters)]


def combine(search,base,rankings):
    if not any(rankings):
        return base
    cached={c["chunk_id"]:c for c in base}
    fused=reciprocal_rank_fusion([list(cached),*rankings],search.config.rrf_k)
    return [dict(cached.get(cid,search.chunks[cid]),score=score,rrf_score=score)
            for cid,score in fused[:search.config.rerank_top_n]]


def expand(search,base,query,lexical,filters,mode):
    if mode=="route":
        mode=route(query)
    ranks=[]
    for name in channels(mode):
        try:
            ranks.append(extra(search,name,query,lexical,filters))
        except (OSError,ValueError,KeyError) as exc:
            if name!="hyde":
                raise
            import logging
            logging.getLogger(__name__).warning("HyDE unavailable: %s",type(exc).__name__)
    return combine(search,base,ranks)
