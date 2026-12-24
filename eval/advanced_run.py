import json
import math
import time
from pathlib import Path
from statistics import mean
from eval.advanced_prepare import ROOT
from eval.compare_hybrid_fusion import paper_split
from retrieval.advanced import Children, channels, combine, extra, route
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher
from retrieval.query import english_sparse_query


def metrics(ids,gold):
    hits=[i+1 for i,c in enumerate(ids[:5]) if c in gold]
    dcg=lambda ranks:sum(1/math.log2(k+1) for k in ranks)
    return dict(recall=len(hits)/len(gold),mrr=1/hits[0] if hits else 0,
                ndcg=dcg(hits)/dcg(range(1,min(5,len(gold))+1)))


def timed(fn):
    start=time.perf_counter()
    result=fn()
    return result,(time.perf_counter()-start)*1000


def main():
    base=Path.home()/"PaperAgent"
    search=HybridSearcher(RetrievalConfig(corpus_dir=base/"corpus",cache_dir=base/".cache/models"))
    rows=[dict(r,gold=r["ground_truth_chunk_ids"]) for r in map(json.loads,Path("eval/data/R.jsonl").read_text().splitlines())]
    split=paper_split(rows)
    english=json.loads(Path("eval/r100_en.json").read_text())
    assert len(rows)==len(split)==100 and all(r["gold"] and set(r["gold"])<=search.chunks.keys() for r in rows)
    search._children=Children(search.chunks)
    print("parent/child",len(search.chunks),len(search._children.parents),flush=True)
    search.candidates("model evaluation")
    results=[]
    modes=["hybrid","parent","multi","hyde","all","route"]
    for i,row in enumerate(rows):
        q=row["query"]
        en=english_sparse_query(q,english[row["id"]])
        hyp=json.loads((ROOT/"hyde"/(row["id"]+".json")).read_text())
        assert hyp["query"]==q
        orig,ms=timed(lambda:search.candidates(q,sparse_query=en))
        additional={name:timed(lambda:extra(search,name,q,en,None,hyp["text"])) for name in channels("all")}
        record=dict(id=row["id"],query=q,lexical=en,gold=row["gold"],split=split[row["id"]],route=route(q),runs={})
        for mode in modes:
            chosen=channels(route(q) if mode=="route" else mode)
            ranked,merge=timed(lambda:combine(search,orig,[additional[name][0] for name in chosen]))
            ids=[d["chunk_id"] for d in ranked]
            lookup=ms+merge+sum(additional[name][1] for name in chosen)
            gen=hyp["ms"] if "hyde" in chosen else 0
            scores=metrics(ids,row["gold"])
            scores["mrr5"]=scores.pop("mrr")
            scores["mrr"]=next((1/r for r,cid in enumerate(ids,1) if cid in row["gold"]),0)
            record["runs"][mode]=dict(ids=ids,**scores,lookup_ms=lookup,
                                      gen_ms=gen,total_ms=lookup+gen)
        results.append(record)
        if (i+1)%10==0:
            print(i+1,flush=True)
            (ROOT/"runs.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
    summary={}
    for part in ("all","development","validation"):
        block=[r for r in results if part=="all" or r["split"]==part]
        summary[part]={mode:{key:round(mean(r["runs"][mode][key] for r in block),5)
                            for key in ("recall","mrr","mrr5","ndcg","lookup_ms","gen_ms","total_ms")} for mode in modes}
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
