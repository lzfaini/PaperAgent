"""Paired R100. Reuse frozen full baseline only after checking candidate identity."""
import json
from pathlib import Path
from time import perf_counter
from eval.advanced_run import metrics
from retrieval.adaptive import run
from retrieval.child_dense import ROOT,DenseChildren
from retrieval.config import RetrievalConfig
from retrieval.hybrid_search import HybridSearcher


def main():
    home=Path.home()/"PaperAgent"
    folder=ROOT/"runs"
    folder.mkdir(exist_ok=True,parents=True)
    s=HybridSearcher(RetrievalConfig(corpus_dir=home/"corpus",cache_dir=home/".cache/models"))
    s._dense_children=DenseChildren(s.chunks)
    s.search("model evaluation",top_k=1)
    cases=json.loads(Path("benchmarks/advanced/runs.json").read_text())
    for i,r in enumerate(cases):
        dest=folder/(r["id"]+".json")
        if dest.exists():
            continue
        cached=json.loads((home/"eval/results/bilingual/full"/dest.name).read_text())
        q,en=r["query"],r["lexical"]
        t=perf_counter()
        base=s.candidates(q,sparse_query=en)
        t1=perf_counter()
        assert cached["lexical"]==en and cached["query"]==q and cached["gold"]==r["gold"]
        assert cached["ranks"]["hybrid"]==[x["chunk_id"] for x in base]
        enhanced,stats=run(s,base,q,en)
        t2=perf_counter()
        if stats["errors"]:
            raise RuntimeError(stats["errors"])
        ranks={"base":cached["ranks"]["hybrid"],"baseline_ce":cached["ranks"]["blend-0.5"],
               "adaptive":[x["chunk_id"] for x in enhanced]}
        if stats["level"]=="high":
            ranks["adaptive_ce"]=ranks["baseline_ce"]
            ranks["base12_ce"]=ranks["baseline_ce"]
        else:
            from retrieval.rerank import blend_ranks
            order=[cid for cid in cached["ranks"]["blend-0"] if cid in ranks["base"][:12]]
            ranks["base12_ce"]=[x[0] for x in blend_ranks(ranks["base"][:12],order)]
            ranked=s.rerank_candidates(en,enhanced[:12],12)
            ranks["adaptive_ce"]=[x["chunk_id"] for x in ranked]
        t3=perf_counter()
        data=dict(id=r["id"],split=r["split"],query=q,gold=r["gold"],ranks=ranks,stats=stats,
                  metrics={name:metrics(ids,r["gold"]) for name,ids in ranks.items()},
                  base_ms=1000*(t1-t),adaptive_ms=1000*(t2-t),baseline_history_ms=cached["ms"],
                  adaptive_ce_ms=cached["ms"] if stats["level"]=="high" else 1000*(t3-t))
        dest.write_text(json.dumps(data,ensure_ascii=False,indent=2))
        if i%5==0:
            print(i+1,stats["level"],round(data["adaptive_ce_ms"]),flush=True)


if __name__=="__main__":
    main()
