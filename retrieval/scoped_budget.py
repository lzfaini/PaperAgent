"""Use an explicit paper mention to prioritize existing hits, without changing permissions."""
import re


def normalize(value):
    return re.sub(r"[^a-z0-9]","",value.casefold())


def target(query,catalogue):
    from pipeline.router import match_papers
    found=match_papers(query,catalogue)
    return found[0] if len(found)==1 else None


def pick(candidates,paper,cap,reserve,top_k=5):
    on=[d for d in candidates if d["paper_id"]==paper]
    if len(on)<top_k:
        return None
    off=[d for d in candidates if d["paper_id"]!=paper]
    return on[:max(top_k,cap-reserve)]+off[:reserve]


CAP, RESERVE, WEIGHT = 20, 0, 0.35


def select(candidates,query,catalogue,top_k):
    paper=target(query,catalogue)
    short=pick(candidates,paper,CAP,RESERVE,top_k)
    if short is not None:
        return short,"scoped",WEIGHT
    from retrieval.budget_rerank import select as fallback, WEIGHT as prior
    short,level=fallback(candidates,top_k)
    return short,level,prior
